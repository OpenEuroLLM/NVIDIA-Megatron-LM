# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron arguments."""

import argparse
import dataclasses
import json
import os
from pathlib import Path
import re
import types

import torch

from megatron.core.rerun_state_machine import RerunStateMachine
from megatron.core import packed_doc_static
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.transformer.cuda_graph_config import (
    ALLOWED_INFERENCE_SCOPES,
    get_deprecated_cuda_graph_modules_migration,
    normalize_cuda_graph_modules,
    normalize_inference_cuda_graph_scope,
    validate_deprecated_cuda_graph_modules_migration_inputs,
)
from megatron.core.transformer.enums import AttnBackend, CudaGraphModule, InferenceCudaGraphScope
from megatron.core.utils import (
    get_torch_version,
    is_flashinfer_min_version,
    is_te_min_version,
    is_torch_min_version,
)
from megatron.training.global_vars import set_global_variables
from megatron.training.utils import (
    get_device_arch_version,
    update_use_dist_ckpt,
    print_rank_0,
    warn_rank_0,
)
from megatron.core.msc_utils import MultiStorageClientFeature

from megatron.training.argument_utils import ArgumentGroupFactory, core_transformer_config_from_args  # noqa: F401 # pylint: disable=unused-import


def add_megatron_arguments(parser: argparse.ArgumentParser):
    """"Add Megatron-LM arguments to the given parser."""

    # Standard arguments.
    parser = _add_network_size_args(parser)
    parser = _add_regularization_args(parser)
    parser = _add_training_args(parser)
    parser = _add_rl_args(parser)
    parser = _add_initialization_args(parser)
    parser = _add_learning_rate_args(parser)
    parser = _add_checkpointing_args(parser)
    parser = _add_mixed_precision_args(parser)
    parser = _add_distributed_args(parser)
    parser = _add_validation_args(parser)
    parser = _add_data_args(parser)
    parser = _add_tokenizer_args(parser)
    parser = _add_autoresume_args(parser)
    parser = _add_biencoder_args(parser)
    parser = _add_vision_args(parser)
    parser = _add_moe_args(parser)
    parser = _add_mla_args(parser)
    parser = _add_experimental_attention_variant_args(parser)
    parser = _add_heterogeneous_args(parser)
    parser = _add_logging_args(parser)
    parser = _add_diagnostics_args(parser)
    parser = _add_logits_distillation_args(parser)
    parser = _add_straggler_detector_args(parser)
    parser = _add_workload_inspector_server_args(parser)
    parser = _add_inference_args(parser)
    parser = _add_transformer_engine_args(parser)
    parser = _add_experimental_args(parser)
    parser = _add_one_logger_args(parser)
    parser = _add_inprocess_restart_args(parser)
    parser = _add_ft_package_args(parser)
    parser = _add_rerun_machine_args(parser)
    parser = _add_msc_args(parser)
    parser = _add_kitchen_quantization_arguments(parser)
    parser = _add_sft_args(parser)

    parser = _add_fault_injector_args(parser)

    return parser

def parse_and_validate_args(extra_args_provider=None, ignore_unknown_args=False, args_defaults={}):
    args = parse_args(extra_args_provider, ignore_unknown_args)

    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        from megatron.training.checkpointing import load_args_from_checkpoint

        assert args.load is not None or args.pretrained_checkpoint is not None, "--use-checkpoint-args requires --load or --pretrained-checkpoint argument"
        assert args.non_persistent_ckpt_type != "local", (
            "--use-checkpoint-args is not supported with --non_persistent_ckpt_type=local. "
            "Two-stage checkpoint loading is not implemented, and all arguments must be defined "
            "before initializing LocalCheckpointManager."
        )
        load_args_from_checkpoint(args, load_arg='pretrained_checkpoint')
        load_args_from_checkpoint(args)

    if args.yaml_cfg is not None:
        from megatron.training.yaml_arguments import validate_yaml

        args = validate_yaml(args, args_defaults)
    else:
        validate_args(args, args_defaults)

    # set global args, build tokenizer, and set adlr-autoresume,
    # tensorboard-writer, and timers.
    set_global_variables(args)

    return args


def parse_args(extra_args_provider=None, ignore_unknown_args=False):
    """Parse all arguments."""
    parser = argparse.ArgumentParser(description='Megatron-LM Arguments',
                                     allow_abbrev=False)

    parser = add_megatron_arguments(parser)

    # Custom arguments.
    if extra_args_provider is not None:
        parser = extra_args_provider(parser)

    # Parse.
    if ignore_unknown_args:
        args, _ = parser.parse_known_args()
    else:
        args = parser.parse_args()

    args._is_global_batch_size_explicitly_specified = args.global_batch_size is not None

    # Experimental yaml
    if args.yaml_cfg is not None:
        from .yaml_arguments import load_yaml

        args = load_yaml(args.yaml_cfg)


    # Args from environment
    args.rank = int(os.getenv('RANK', '0'))
    args.world_size = int(os.getenv("WORLD_SIZE", '1'))

    # Args to enable MSC (opt-in: disabled by default)
    if args.disable_msc_deprecated:
        warn_rank_0(
            '--disable-msc is deprecated and will be removed in a future release. '
            'MSC is now disabled by default; pass --enable-msc to opt in.'
        )
        # Preserve legacy semantics: --disable-msc forces MSC off, even if
        # --enable-msc was also passed.
        args.enable_msc = False

    if args.enable_msc:
        MultiStorageClientFeature.enable()
        if not MultiStorageClientFeature.is_enabled():
            raise RuntimeError(
                "--enable-msc was passed but the multistorageclient package is not "
                "installed. Install it with `pip install multi-storage-client`."
            )
        warn_rank_0('The MSC feature is enabled.')
    else:
        MultiStorageClientFeature.disable()
        assert MultiStorageClientFeature.is_enabled() is False

    return args


def validate_model_config_args_from_heterogeneous_config(args):
    """Validate model config arguments from heterogeneous config.

    This function takes model arguments and validates them based on a heterogeneous layer configuration.
    The heterogeneous config can be provided either as a path to a JSON file or as an encoded JSON string.

    The function enforces certain model architecture choices like SiLU activation, RMSNorm, grouped query attention,
    and RoPE positional embeddings. It also sets model dimensions like number of layers, hidden size, and attention heads
    based on the heterogeneous config.

    Args:
        args: Model configuration arguments to be overridden. Expected to have attributes:
            - heterogeneous_layers_config_path (str): Path to JSON config file
            - heterogeneous_layers_config_encoded_json (str): Encoded JSON config string

    Returns:
        None
    """
    if (
        args.heterogeneous_layers_config_path is None
        and args.heterogeneous_layers_config_encoded_json is None
    ):
        return

    if args.heterogeneous_layers_config_encoded_json is None:
        args.heterogeneous_layers_config_encoded_json = Path(
            args.heterogeneous_layers_config_path
        ).read_text()

    hf_config_dict = types.SimpleNamespace(**json.loads(args.heterogeneous_layers_config_encoded_json))

    assert hf_config_dict.hidden_act == "silu", (
        f"hidden_act in heterogeneous config is {hf_config_dict.hidden_act}, should be silu"
    )

    n_kv_heads_in_group = [
        config["attention"]["n_heads_in_group"] for config in hf_config_dict.block_configs
        if config["attention"]["n_heads_in_group"] is not None
    ]
    assert all(num == n_kv_heads_in_group[0] for num in n_kv_heads_in_group), "num query head must be consistent across all layers"

    args_to_validate = {
        "swiglu": True,
        "normalization": "RMSNorm",
        "group_query_attention": True,
        "position_embedding_type": "rope",
        "rotary_percent": 1.0,
        "use_rope_scaling": True,
        "use_rotary_position_embeddings": True,
        "num_layers": hf_config_dict.num_hidden_layers,
        "hidden_size": hf_config_dict.hidden_size,
        "num_attention_heads": hf_config_dict.num_attention_heads,
        "untie_embeddings_and_output_weights": not hf_config_dict.tie_word_embeddings,
        "rotary_base": hf_config_dict.rope_theta,
        "rope_scaling_factor": hf_config_dict.rope_scaling["factor"],
        "num_query_groups": hf_config_dict.num_attention_heads // n_kv_heads_in_group[0],
    }

    incompatible_args = {}
    for key, value in args_to_validate.items():
        provided_value = getattr(args, key, None)
        if provided_value != value:
            incompatible_args[key] = (provided_value, value)

    if incompatible_args:
        incompatible_args_str = ', '.join([
            f"{k}: {provided_value} (provided) != {value} (expected)"
            for k, (provided_value, value) in incompatible_args.items()
        ])
        raise ValueError(
            f"Arguments differ from heterogeneous config: {incompatible_args_str}"
        )

def _eval_pattern(pattern):
    """ Validate and evaluate a string containing a Python list expression """
    assert isinstance(pattern, str)

    # validate input, only allow comma, digits, [, ], (, ), +, and *
    if bool(re.compile(r'[^,\d\[\]\(\)\+\*]').search(pattern)):
        raise ValueError(f"Invalid pattern: {pattern}")

    return eval(pattern)


def _parse_cuda_graph_modules_arg(scope):
    """Parse CUDA graph module CLI values while preserving deprecated spellings for migration."""
    if scope in {"full", "full_iteration", "full_iteration_inference"}:
        return scope
    return CudaGraphModule[scope]


def _normalize_cuda_graph_modules_args(args):
    """Normalize cuda_graph_modules to enums and apply deprecated scope migrations."""
    normalized_scopes, deprecated_scopes, used_full_scope = normalize_cuda_graph_modules(
        args.cuda_graph_modules
    )
    validate_deprecated_cuda_graph_modules_migration_inputs(
        deprecated_scopes,
        args.cuda_graph_impl,
        args.inference_cuda_graph_scope,
    )
    if used_full_scope:
        warn_rank_0('full scope is deprecated. Use empty cuda_graph_modules to capture the whole layer.')

    for scope, attr, value in deprecated_scopes:
        migration = get_deprecated_cuda_graph_modules_migration(
            scope, attr, value, args.cuda_graph_impl
        )
        if migration is None:
            warn_rank_0(
                f"--cuda-graph-modules '{scope}' is deprecated and has no effect when "
                "--cuda-graph-impl=none. Use --cuda-graph-impl=local with "
                "--inference-cuda-graph-scope=block to enable inference CUDA graphs."
            )
            continue
        migration_attr, migration_value = migration
        warn_rank_0(
            f"--cuda-graph-modules '{scope}' is deprecated. "
            f"Setting --{migration_attr.replace('_', '-')}={migration_value} instead."
        )
        setattr(args, migration_attr, migration_value)

    args.cuda_graph_modules = normalized_scopes


def _normalize_inference_cuda_graph_scope_arg(args):
    """Normalize inference_cuda_graph_scope and apply the impl-derived default."""
    args.inference_cuda_graph_scope = normalize_inference_cuda_graph_scope(
        args.inference_cuda_graph_scope, args.cuda_graph_impl
    )


def no_rope_freq_type(x):
    """ Controls which layers to skip performing Rotary Position Embedding.
    - An integer N: Represents a 1:N ratio, meaning RoPE is skipped every N-1 layers.
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([0]*3+[1]*1)*3" evaluates to [0,0,0,1,0,0,0,1,0,0,0,1]
      where 1 indicates rope is skipped on the layer.
      This allows defining arbitrary patterns of rope skipping.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([1]+[0]*23)": Only first layer has rope skipped for a 24-layer network.
          "([0]*3+[1]*1)*2": Every 4 layers the rope is skipped on the last layer. Repeat twice.
    """
    if x is None or isinstance(x, int):
        return x
    assert isinstance(x, str)
    if '[' in x:
        # it's a custom pattern
        return _eval_pattern(x)
    else:
        # it's a single int but in str
        return int(x)

def moe_freq_type(x):
    """Frequency between MoE layers and Dense layers.

    Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0]
      where 1 indicates an expert layer and 0 indicates a dense layer.
      This allows defining arbitrary patterns of expert and dense layers.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([0]+[1]*23)": 1 dense layer followed by 23 expert layers
          "([1]*3+[0]*2)*2": Three expert layers followed by two dense layers, repeated twice.
    """
    if isinstance(x, int):
        return x
    assert isinstance(x, str)
    if '[' in x:
        # it's a custom pattern
        return _eval_pattern(x)
    else:
        # it's a single int but in str
        return int(x)

def la_freq_type(x):
    """Frequency between LA (linear attention) layers and SDPA (scaled dot-product attention) layers.

    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A string "N": Same as above, but provided as a string
    - A string containing a Python list expression that defines a custom pattern, e.g.:
      "([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0]
      where 1 indicates an LA layer and 0 indicates a SDPA layer.
      This allows defining arbitrary patterns of LA and SDPA layers.
      The pattern length must match the total number of transformer layers.
      Examples:
          "([0]+[1]*23)": 1 SDPA layer followed by 23 LA layers
          "([1]*3+[0]*2)*2": Three LA layers followed by two SDPA layers, repeated twice.
    """
    if x is None or isinstance(x, int):
        return x
    assert isinstance(x, str)
    if '[' in x:
        # it's a custom pattern
        return _eval_pattern(x)
    else:
        # it's a single int but in str
        return int(x)

def tuple_type(x):
    """
    Convert a string to a tuple of integers.
    Examples:
        "1,2,3" -> (1, 2, 3)
        "(1,2,3)" -> (1, 2, 3)
    """
    if x is None or isinstance(x, tuple):
        return x
    assert isinstance(x, str)
    return tuple(int(i) for i in x.strip('()').split(','))

def _validate_packed_doc_attention(args):
    """OELLM PATCH: everything --dataloader-inter-document-masking silently needs.

    Masking documents by handing Transformer Engine cu_seqlens instead of a dense mask puts
    the model on TE's thd/varlen path, and that path has requirements the flag itself does
    not state. Each one below is a configuration that would otherwise fail deep inside a
    kernel, or -- worse -- run and be slower or wrong. See
    megatron/training/packed_doc_attention.py.

    NB --reset-attention-mask is NOT an alternative to this flag and never was: the GPT layer
    specs pin attn_mask_type to `causal` (models/gpt/gpt_layer_specs.py) and TE only reads
    `attention_mask` for `padding`/`arbitrary` mask types, so the dense [b, 1, s, s] mask the
    dataloader builds is discarded. Every OELLM run before this flag trained with full
    cross-document attention.
    """
    packed_length = args.seq_length * args.micro_batch_size

    # The 0.16 fork also asserted `not args.use_legacy_models` here. 0.19 removed the legacy
    # model path outright -- there is no such argument any more -- so the check is not merely
    # redundant, it raises AttributeError on a real Namespace.
    assert args.position_embedding_type in ('rope', 'yarn', 'none'), (
        f'--dataloader-inter-document-masking expects rotary or absent position embeddings, '
        f'got {args.position_embedding_type}. RoPE restarts per document via cu_seqlens; '
        'learned_absolute would instead need --reset-position-ids, which is a separate path.'
    )
    assert args.attention_backend not in (AttnBackend.local, AttnBackend.unfused), (
        f'--dataloader-inter-document-masking needs a TE varlen backend (flash, fused or '
        f'auto), got {args.attention_backend}.'
    )
    assert args.spec is None or args.spec[0] != 'local', (
        '--dataloader-inter-document-masking requires the transformer_engine spec, not '
        '--spec local.'
    )
    # The MoE router / preprocess partial graphs see the packed tokens only (a fixed [t, 1, h]),
    # never cu_seqlens: they are allowed; the attention / mixer layers are not.
    graph_modules = {str(getattr(m, 'name', m)) for m in (args.cuda_graph_modules or [])}
    # With PACKED_DOC_STATIC_SEGMENTS the cu_seqlens tensor keeps a fixed length (N + 1 entries per
    # sample, micro_batch_size * N + 1 merged), so whole-layer capture no longer needs a recapture
    # per step: allow the empty module scope (whole layer) in that mode.
    static_cu_seqlens = packed_doc_static.STATIC_SEGMENTS > 0
    assert (
        args.cuda_graph_impl == 'none'
        or (
            args.cuda_graph_impl == 'local'
            and graph_modules
            and graph_modules <= {'moe_router', 'moe_preprocess'}
        )
        or (args.cuda_graph_impl == 'local' and not graph_modules and static_cu_seqlens)
    ), (
        '--dataloader-inter-document-masking builds a cu_seqlens tensor whose length changes '
        'with the document count of every microbatch, which would force CUDA graph recapture '
        'each step. Set --cuda-graph-impl none, graph only the MoE router '
        '(--cuda-graph-impl local --cuda-graph-modules moe_router moe_preprocess), or set '
        'PACKED_DOC_STATIC_SEGMENTS=N so cu_seqlens has a fixed length.'
    )

    # === ROPE VARIANTS =======================================================
    # All three combinations are CORRECT; they differ in how much they cost.
    #
    #   rope/yarn + apply_rope_fusion  -> fused_apply_rotary_pos_emb_thd, cu_seqlens goes
    #                                    straight to TE. The intended path.
    #   rope/yarn, fusion off          -> _apply_rotary_pos_emb_thd, which per CALL does
    #                                    `((cu_seqlens[1:] - cu_seqlens[:-1]) // cp).tolist()`
    #                                    (rope_utils.py) and, on its offset-mapping branch,
    #                                    `cu_seqlens[i].item()` PER DOCUMENT. Those are device
    #                                    readbacks in upstream code, once per attention layer
    #                                    per microbatch -- strictly worse than the single
    #                                    per-iteration sync the scatter costs.
    #   none                           -> no rope at all; cu_seqlens still masks documents in
    #                                    the kernel. Nothing to do.
    #
    # yarn cannot satisfy this and is therefore unsupported: the "Legacy RoPE arguments" block
    # force-disables apply_rope_fusion whenever position_embedding_type is not exactly 'rope',
    # so it always lands in the unfused case and the user has no way to turn it back on. Say
    # so, rather than asking for a flag that has already been overridden.
    if args.position_embedding_type in ('rope', 'yarn') and not args.apply_rope_fusion:
        if args.position_embedding_type == 'yarn':
            remedy = (
                'yarn cannot be used with --dataloader-inter-document-masking: '
                'apply_rope_fusion is force-disabled for every position_embedding_type other '
                'than rope, so the fused thd path is unreachable. Use '
                'position_embedding_type=rope with --apply-rope-fusion, or none.'
            )
        else:
            remedy = 'Set --apply-rope-fusion, or position_embedding_type=none.'
        raise AssertionError(
            f'--dataloader-inter-document-masking with position_embedding_type='
            f'{args.position_embedding_type} and apply_rope_fusion off runs the UNFUSED thd '
            f'rope path, which reads cu_seqlens back to the host once per ATTENTION CALL '
            f'(rope_utils._apply_rotary_pos_emb_thd) instead of once per iteration -- one '
            f'stream drain per layer, ~60x more at 32B. Numerically correct but slower than '
            f'the dense mask it replaces, hence an error rather than a warning. {remedy}'
        )

    if args.sequence_parallel:
        assert packed_length % args.tensor_model_parallel_size == 0, (
            f'--dataloader-inter-document-masking folds the micro-batch into a single '
            f'{packed_length}-token sequence, which sequence parallelism must be able to '
            f'split across {args.tensor_model_parallel_size} tensor-parallel ranks.'
        )

    if args.context_parallel_size > 1 and not args.sft:
        # TE's context-parallel thd path asserts "cu_seqlens_padded is required for THD
        # format!" and partitions each document with thd_get_partitioned_indices, which needs
        # every document length divisible by 2 * cp_size. GPTDataset produces neither, so
        # packed_doc_attention.apply_cp_document_padding snaps the boundaries -- see its
        # docstring for what that costs. The packed length itself must already be divisible,
        # because the first and last boundaries are pinned.
        assert packed_length % (2 * args.context_parallel_size) == 0, (
            f'--dataloader-inter-document-masking at context_parallel_size='
            f'{args.context_parallel_size} folds the micro-batch into a single '
            f'{packed_length}-token sequence, which the context-parallel zigzag splits into '
            f'{2 * args.context_parallel_size} chunks. seq_length * micro_batch_size must be '
            f'divisible by 2 * context_parallel_size.'
        )
        warn_rank_0(
            f'--dataloader-inter-document-masking with context_parallel_size='
            f'{args.context_parallel_size}: document boundaries are snapped to multiples of '
            f'{2 * args.context_parallel_size} tokens so TE\'s thd context-parallel kernels '
            f'can partition them. Up to {2 * args.context_parallel_size - 1} tokens per '
            f'boundary therefore still attend into the neighbouring document. '
            f'See megatron/training/packed_doc_attention.py:snap_cu_seqlens_to_multiple.',
            args.rank,
        )

    # create_attention_mask_in_dataloader is already forced off far earlier in validate_args
    # (it has to be: the TP broadcast protocol is keyed off it). Asserted rather than set, so
    # that if that block ever moves this fails loudly instead of silently broadcasting a mask
    # TE would discard.
    assert not args.create_attention_mask_in_dataloader, (
        '--dataloader-inter-document-masking masks documents via cu_seqlens and must not also '
        'build a dense mask in the dataloader.'
    )


def apply_fixed_valid_args(args):
    """--fixed-valid-data-path / --valid-seq-length: the sets are evaluated independently and completely; at
    another sequence length the eval batch sizes default to the training ones at the same tokens."""
    if getattr(args, 'fixed_valid_data_path', None):
        args.multiple_validation_sets = True
        args.full_validation = True
        if args.validation_set_names:
            assert len(args.validation_set_names) == len(args.fixed_valid_data_path), \
                '--validation-set-names must name every --fixed-valid-data-path set'
        if getattr(args, 'fixed_valid_seq_lengths', None):
            assert len(args.fixed_valid_seq_lengths) == len(args.fixed_valid_data_path), \
                '--fixed-valid-seq-lengths needs one length per --fixed-valid-data-path set'
        # full validation samples ONE sequence per data-parallel rank per micro batch (and cycles), so the eval
        # step must be exactly that: otherwise every set is evaluated eval_num_microbatches times per pass.
        # One sequence of the set's length per rank -- a 64k set takes the memory of a 64k training micro batch.
        args.eval_micro_batch_size = 1
        args.eval_global_batch_size = args.data_parallel_size * getattr(args, 'gtp_weight_remat_size', 1)
        return
    vsl = getattr(args, 'valid_seq_length', None)
    if vsl is not None and vsl != args.seq_length:
        assert args.seq_length % vsl == 0, \
            f'--seq-length ({args.seq_length}) must be a multiple of --valid-seq-length ({vsl})'
        ratio = args.seq_length // vsl    # the same tokens per (micro) batch
        if args.eval_micro_batch_size is None:
            args.eval_micro_batch_size = args.micro_batch_size * ratio
        if args.eval_global_batch_size is None:
            args.eval_global_batch_size = args.global_batch_size * ratio


def validate_args(args, defaults={}):
    if args.optimizer == 'muown_classical':
        # explicit (non-default) angular settings: launchers omit defaults
        from megatron.core.optimizer.optimizer_config import OptimizerConfig

        ref = OptimizerConfig()
        changed = [
            name for name, value in vars(args).items()
            if name.startswith('angular_muown_u_decay_')
            and hasattr(ref, name) and value != getattr(ref, name)
        ]
        changed += [
            name for name, default in (('angular_muown_cooldown_fraction', 0.2),
                                       ('angular_muown_cooldown_end_ratio', 0.05))
            if getattr(args, name, default) != default
        ]
        assert not changed, (
            'muown_classical uses the ordinary LR schedule and has no angular decay or cooldown: '
            + ', '.join('--' + name.replace('_', '-') for name in changed)
        )
    if args.optimizer == 'angular_muown_simplified':
        assert (
            args.angular_muown_c is not None
        ), 'angular_muown_simplified requires --angular-muown-c'
        assert (
            args.rampup_batch_size is None
            and args.step_batch_size_schedule is None
            and not args.decrease_batch_size_if_needed
        ), 'C/t requires a fixed global batch, without schedules or automatic batch reduction'
        assert 0 <= args.angular_muown_c < float('inf'), 'C must be finite and nonnegative'
        assert 0 <= args.angular_muown_cooldown_fraction < 1, 'Cooldown fraction must be in [0, 1)'
        assert 0 <= args.angular_muown_cooldown_end_ratio <= 1, 'Cooldown end ratio must be in [0, 1]'
        # explicit settings of the original variant's schedule / scale (launchers omit defaults)
        from megatron.core.optimizer.optimizer_config import OptimizerConfig

        ref = OptimizerConfig()
        unsupported = [
            name for name, value in vars(args).items()
            if name.startswith('angular_muown_u_decay_')
            and hasattr(ref, name) and value != getattr(ref, name)
        ]
        if getattr(args, 'angular_muown_extra_scale_factor', None) not in (None, 1.0):
            unsupported.append('angular_muown_extra_scale_factor')
        assert not unsupported, (
            'These options are not supported by angular_muown_simplified: '
            + ', '.join('--' + name.replace('_', '-') for name in unsupported)
        )
    else:
        assert (
            getattr(args, 'angular_muown_c', None) is None
        ), '--angular-muown-c requires --optimizer angular_muown_simplified'

    # Prep for checkpoint conversion.
    if args.ckpt_convert_format is not None:
        assert args.ckpt_convert_save is not None
        assert args.load is not None
        args.exit_on_missing_checkpoint = True

    # Temporary
    assert args.non_persistent_ckpt_type in ['global', 'local', None], \
        'Currently only global and local checkpoints are supported'
    if args.non_persistent_ckpt_type == 'local':
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import \
                LocalCheckpointManager
        except ModuleNotFoundError as e:
            raise RuntimeError('nvidia_resiliency_ext is required for local checkpointing') from e

    # validate model config args from heterogeneous config (if provided).
    validate_model_config_args_from_heterogeneous_config(args)

    update_use_dist_ckpt(args)

    # GTP_remat counts toward total_model_size (an independent weight-shard axis), so the
    # args.data_parallel_size below is the replicate degree (matches
    # parallel_state). gtp_weight_remat_size is derived from --tensor-parallel-num-weight-shards.
    from megatron.core.model_parallel_config import resolve_tensor_parallel_weight_shards
    (args.tensor_parallel_num_weight_shards, args.gtp_weight_remat_size) = (
        resolve_tensor_parallel_weight_shards(
            args.tensor_model_parallel_size,
            args.tensor_parallel_num_weight_shards,
            getattr(args, "gtp_weight_remat_size", 1),
        )
    )
    total_model_size = (
        args.tensor_model_parallel_size
        * args.pipeline_model_parallel_size
        * args.context_parallel_size
        * args.gtp_weight_remat_size
    )

    # Total model size.
    assert args.world_size % total_model_size == 0, (
        f"world size ({args.world_size}) is not divisible by total_model_size ({total_model_size=})"
    )

    if args.attention_backend == AttnBackend.local:
        assert args.spec[0] == 'local' , '--attention-backend local is only supported with --spec local'

    # Pipeline model parallel size.
    args.transformer_pipeline_model_parallel_size = args.pipeline_model_parallel_size

    total_model_size = (
        args.tensor_model_parallel_size
        * args.pipeline_model_parallel_size
        * args.context_parallel_size
        * args.gtp_weight_remat_size
    )
    args.data_parallel_size = args.world_size // total_model_size

    if args.perform_rl_step:
        # ----------------------------------------------------------------
        # CUDA graphs
        #
        #   --cuda-graph-impl controls whether CUDA graphs are built.
        #   The sweep of various inference CUDA graphs is built inside inference, not the RL loop.
        #   Both training and inference CUDA graphs are gated by this flag.
        #
        #   --rl-training-cuda-graphs controls whether CUDA graphs are used during training.
        #   Toggling CUDA graphs on and off is done inside the RL loop.
        #
        #   --rl-persist-cuda-graphs controls whether CUDA graphs are built once, or repeatedly.
        #   When this flag is True, inference requires static memory pointers for the KV cache.
        #   When this flag is False, inference is in charge of deleting/rebuilding CUDA graphs.
        #
        # KV cache management (--rl-kv-cache-management-mode)
        #
        #   Inference initializes the KV cache, inside either a normal memory pool, UVM, or TMS.
        #
        #   On suspend (inference -> training):
        #     "persist"   — no-op; KV cache stays on GPU.
        #     "offload"   — KV cache is offloaded to CPU.
        #     "recompute" — KV cache is deleted entirely.
        #
        #   On resume (training → inference):
        #     "persist"   — no-op; KV cache is already on GPU.
        #     "offload"   — KV cache is restored from CPU.
        #     "recompute" — KV cache is recomputed from scratch.
        # ----------------------------------------------------------------

        # Persisting CGs only makes sense if we build any CGs.
        assert not args.rl_persist_cuda_graphs or args.cuda_graph_impl != "none", (
            "--rl-persist-cuda-graphs is set but no CUDA graphs are being built."
        )
        # Training CGs only makes sense if we build any CGs.
        assert not args.rl_training_cuda_graphs or args.cuda_graph_impl != "none", (
            "--rl-training-cuda-graphs is set but no CUDA graphs are being built."
        )
        # If CUDA graphs persist and KV cache memory address is not static, we need
        # either UVM or torch_memory_saver to maintain memory address stability for CGs.
        if args.rl_persist_cuda_graphs and args.rl_kv_cache_management_mode != "persist":
            try:
                from torch_memory_saver import torch_memory_saver
            except ImportError:
                assert args.inference_dynamic_batching_unified_memory_level > 0, (
                    "Persisting CUDA graphs requires static KV cache memory. Use "
                    "--rl-kv-cache-management-mode=persist, UVM, or install torch_memory_saver."
                )

        # Offload mode requires CG persistence: CG recapture runs dummy forward
        # passes that corrupt the preserved KV data.
        assert (
            (not args.rl_kv_cache_management_mode == "offload") or (args.rl_persist_cuda_graphs)
        ), "--rl-kv-cache-management-mode=offload requires --rl-persist-cuda-graphs"

        # There's no need to manually offload the KV cache with UVM.
        assert not (
            args.inference_dynamic_batching_unified_memory_level > 0
            and args.rl_kv_cache_management_mode == "offload"
        ), "--rl-kv-cache-management-mode=offload is incompatible with UVM"
        # We currently cannot recapture CGs in offload mode.
        assert not(
            not args.rl_persist_cuda_graphs and args.rl_kv_cache_management_mode == "offload"
        ), "Cannot recapture CUDA graphs while offloading KV cache."

        # Validate inference model offloading - requires either UVM or torch_memory_saver
        if args.rl_offload_inference_model_weights_when_idle:
            if args.rl_inference_model_unified_memory_level != 1:
                # Not using UVM, so we need torch_memory_saver
                try:
                    from torch_memory_saver import torch_memory_saver
                except ImportError:
                    raise AssertionError(
                        "To use --rl-offload-inference-model-weights-when-idle without UVM "
                        "(--rl-inference-model-unified-memory-level=1), `torch_memory_saver` must be "
                        "installed. See https://github.com/fzyzcjy/torch_memory_saver."
                    )

        submit_rollouts_at_rollout_granularity = (
            args.rl_submission_granularity == "R"
        )
        if args.rl_generation_lag > 0:
            assert args.rl_partial_rollouts, \
                "--rl-generation-lag requires --rl-partial-rollouts."
        if submit_rollouts_at_rollout_granularity:
            assert (
                args.rl_partial_rollouts
            ), "Rollout submission granularity requires streaming grouped rollouts."
        assert args.rl_consumption_granularity != "R", \
            "--rl-consumption-granularity R is not currently supported."
        assert not (
            args.rl_submission_granularity == "B"
            and args.rl_consumption_granularity == "G"
        ), "--rl-submission-granularity B with --rl-consumption-granularity G is not supported."

        args.grpo_samples_per_iteration = args.grpo_prompts_per_step * args.grpo_group_size

        if args.rl_use_sequence_packing:
            assert args.micro_batch_size == 1, \
                "micro_batch_size must be 1 when using sequence packing. To increase compute per micro batch increase the sequence length."

    print_rank_0('using world size: {}, data-parallel size: {}, '
                 'context-parallel size: {}, '
                 'hierarchical context-parallel sizes: {}, '
                 'tensor-model-parallel size: {}, '
                 'pipeline-model-parallel size: {}'.format(
                     args.world_size, args.data_parallel_size,
                     args.context_parallel_size,
                     args.hierarchical_context_parallel_sizes,
                     args.tensor_model_parallel_size,
                     args.pipeline_model_parallel_size))

    # Checks.

    if args.hierarchical_context_parallel_sizes:
        from numpy import prod
        assert args.context_parallel_size == prod(args.hierarchical_context_parallel_sizes)
    if "a2a+p2p" in args.cp_comm_type:
        assert args.hierarchical_context_parallel_sizes is not None, \
        "--hierarchical-context-parallel-sizes must be set when a2a+p2p is used in cp comm"

    if args.expert_tensor_parallel_size is None:
        args.expert_tensor_parallel_size = args.tensor_model_parallel_size

    # Deprecated arguments.
    assert args.batch_size is None, '--batch-size argument is no longer ' \
        'valid, use --micro-batch-size instead'
    del args.batch_size
    assert args.warmup is None, '--warmup argument is no longer valid, use ' \
        '--lr-warmup-fraction instead'
    del args.warmup
    assert args.model_parallel_size is None, '--model-parallel-size is no ' \
        'longer valid, use --tensor-model-parallel-size instead'
    del args.model_parallel_size

    if args.checkpoint_activations:
        print_rank_0('--checkpoint-activations is no longer valid, use --recompute-activations, '
                     'or, for more control, --recompute-granularity and --recompute-method.')
        exit()
    del args.checkpoint_activations

    if args.recompute_activations:
        args.recompute_granularity = 'selective'
    del args.recompute_activations

    if args.enable_cuda_graph or args.external_cuda_graph:
        assert (
            args.cuda_graph_impl == "none"
        ), "Do not use --enable-cuda-graph or --external-cuda-graph with --cuda-graph-impl."
        assert (
            not args.enable_cuda_graph or not args.external_cuda_graph
        ), "--enable-cuda-graph and --external-cuda-graph cannot be enabled at the same time."

        if args.enable_cuda_graph:
            print_rank_0(
                '--enable-cuda-graph is deprecated, use --cuda-graph-impl=local instead.', args.rank
            )
            args.cuda_graph_impl = "local"
            del args.enable_cuda_graph
        if args.external_cuda_graph:
            print_rank_0(
                '--external-cuda-graph is deprecated, use --cuda-graph-impl=transformer_engine instead.',
                args.rank,
            )
            args.cuda_graph_impl = "transformer_engine"
            del args.external_cuda_graph

    if getattr(args, 'cuda_graph_scope_deprecated', None) is not None:
        assert not args.cuda_graph_modules, (
            "--cuda-graph-scope and --cuda-graph-modules cannot be used together."
        )
        warn_rank_0(
            '--cuda-graph-scope is deprecated, use --cuda-graph-modules instead.'
        )
        args.cuda_graph_modules = args.cuda_graph_scope_deprecated
    del args.cuda_graph_scope_deprecated

    # Normalize cuda_graph_modules and inference_cuda_graph_scope early so that
    # all subsequent validation sees fully-typed enum values.
    _normalize_cuda_graph_modules_args(args)
    _normalize_inference_cuda_graph_scope_arg(args)
    assert (
        args.inference_cuda_graph_scope
        in ALLOWED_INFERENCE_SCOPES[args.cuda_graph_impl]
    ), (
        "Invalid inference CUDA graph scope "
        f"{args.inference_cuda_graph_scope.name!r} for "
        f"--cuda-graph-impl={args.cuda_graph_impl!r}."
    )

    # Set input defaults.
    for key in defaults:
        # For default to be valid, it should not be provided in the
        # arguments that are passed to the program. We check this by
        # ensuring the arg is set to None.
        if getattr(args, key, None) is not None:
            warn_rank_0('Overriding default arguments for {key}:{v} '
                        'with {key}:{v2}'.format(key=key, v=defaults[key],
                                                 v2=getattr(args, key)))
        else:
            setattr(args, key, defaults[key])

    if args.data_path is not None and args.split is None:
        legacy_default_split_value = '969, 30, 1'
        warn_rank_0('Please specify --split when using --data-path. Using legacy default value '
                    f'of "{legacy_default_split_value}"')
        args.split = legacy_default_split_value

    use_data_path = (args.data_path is not None) or (args.data_args_path is not None)
    if use_data_path:
        # Exactly one of the two has to be None if we use it.
        assert (args.data_path is None) or (args.data_args_path is None)
    use_per_split_data_path = any(
        elt is not None
        for elt in [args.train_data_path, args.valid_data_path, args.test_data_path]) or \
            args.per_split_data_args_path is not None
    if use_per_split_data_path:
        # Exactly one of the two has to be None if we use it.
        assert any(elt is not None
                   for elt in [args.train_data_path, args.valid_data_path, args.test_data_path]) is False or \
            args.per_split_data_args_path is None

    if args.phase_transition_variable_batch:
        assert args.phase_transition_iterations, \
            '--phase-transition-variable-batch requires --phase-transition-iterations'
        assert args.rampup_batch_size is None, \
            '--phase-transition-variable-batch: no batch-size rampup (the phase sets the batch size)'
        # the scheduler's lengths are in samples (x global batch size): take this phase's values
        assert not args.use_checkpoint_opt_param_scheduler, \
            '--phase-transition-variable-batch takes the scheduler from the arguments, not the checkpoint'
        args.override_opt_param_scheduler = True
    ref_gbs = getattr(args, 'data_sampler_reference_global_batch_size', None)
    if ref_gbs is not None:
        assert args.data_sampler_reference_dp_size, \
            '--data-sampler-reference-global-batch-size needs --data-sampler-reference-dp-size'
        assert (args.dataloader_type or 'single') == 'cyclic', \
            '--data-sampler-reference-global-batch-size: the reference-layout sampler is the cyclic one'
        assert args.rampup_batch_size is None and args.train_samples is None, \
            '--data-sampler-reference-global-batch-size: iteration-based training, no batch-size rampup'
        if args.phase_transition_iterations and ref_gbs != args.global_batch_size:
            assert getattr(args, 'phase_start_consumed_samples', None) is not None, (
                '--data-sampler-reference-global-batch-size other than --global-batch-size inside a phase '
                'needs --phase-start-consumed-samples (the data position = consumed samples - it)'
            )
            # this run's iterations advance at another rate than the reference run's: the phase (its
            # dataset, data position and end) must be located by the data position
            assert getattr(args, 'phase_start_iteration', None) is not None, (
                '--data-sampler-reference-global-batch-size other than --global-batch-size inside a phase '
                'needs --phase-start-iteration (the reference run\'s iteration at the phase start)'
            )
    if getattr(args, 'phase_start_consumed_samples', None) is not None:
        assert args.phase_transition_variable_batch, \
            '--phase-start-consumed-samples belongs to --phase-transition-variable-batch'
    if args.phase_transition_iterations:
        args.phase_transition_iterations = sorted(
            int(x.strip()) for x in args.phase_transition_iterations.split(",")
        )
    if getattr(args, 'phase_start_iteration', None) is not None:
        assert getattr(args, 'phase_start_consumed_samples', None) is not None, \
            '--phase-start-iteration needs --phase-start-consumed-samples'
        assert args.phase_start_iteration == 0 or args.phase_start_iteration in (
            args.phase_transition_iterations or []
        ), (
            f'--phase-start-iteration {args.phase_start_iteration} is not a phase start (0 or one of '
            f'--phase-transition-iterations {args.phase_transition_iterations})'
        )
    # Batch size.
    assert args.micro_batch_size is not None
    assert args.micro_batch_size > 0
    is_global_batch_size_explicitly_specified = getattr(
        args, '_is_global_batch_size_explicitly_specified', args.global_batch_size is not None
    )
    if args.step_batch_size_schedule is not None and is_global_batch_size_explicitly_specified:
        raise ValueError(
            'Cannot specify both --step-batch-size-schedule and --global-batch-size'
        )
    if args.global_batch_size is None:
        args.global_batch_size = args.micro_batch_size * args.data_parallel_size
        print_rank_0('setting global batch size to {}'.format(args.global_batch_size))
    assert args.global_batch_size > 0

    apply_fixed_valid_args(args)

    # Eval batch size defaults and validation.
    if args.eval_global_batch_size is None:
        args.eval_global_batch_size = args.global_batch_size
    if args.eval_micro_batch_size is None:
        args.eval_micro_batch_size = args.micro_batch_size
    assert args.eval_global_batch_size % (args.eval_micro_batch_size * args.data_parallel_size) == 0, \
        f"eval_global_batch_size ({args.eval_global_batch_size}) must be divisible by " \
        f"eval_micro_batch_size ({args.eval_micro_batch_size}) * data_parallel_size ({args.data_parallel_size})"

    if args.perform_rl_step and getattr(args, 'rl_fused_logprobs', False):
        assert args.liger_fused_linear_cross_entropy, \
            "--rl-fused-logprobs needs --liger-fused-linear-cross-entropy (the fused head)"
        assert not args.output_z_loss_coeff, \
            "--rl-fused-logprobs: set --output-z-loss-coeff 0 (the fused kernel adds the z-loss to its gradient)"

    if args.weight_avg_shape is not None:
        assert args.weight_avg_start is not None, '--weight-avg-shape needs --weight-avg-start'
        assert args.weight_avg_interval > 0, '--weight-avg-interval must be positive'
        assert 0.0 <= args.weight_avg_floor < 1.0, '--weight-avg-floor is a fraction in [0, 1)'
        assert args.weight_avg_floor == 0.0 or args.weight_avg_shape in ('1-sqrt', 'linear-decay', 'cosine'), \
            '--weight-avg-floor applies to the 1-sqrt / linear-decay / cosine shapes'
        assert 0.0 <= args.weight_avg_ema_beta < 1.0, '--weight-avg-ema-beta is in [0, 1)'
        assert args.ckpt_format == 'fsdp_dtensor', '--weight-avg-shape needs --ckpt-format fsdp_dtensor'

    if args.loss_token_floor:
        assert 0.0 <= args.loss_token_floor <= 1.0, '--loss-token-floor is a fraction in [0, 1]'
        assert not args.calculate_per_token_loss, \
            '--loss-token-floor sets the micro-batch divisor; drop --calculate-per-token-loss'

    if args.perform_rl_step:
        if getattr(args, 'grpo_loss_aggregation', 'legacy') != 'legacy':
            assert args.context_parallel_size == 1, \
                "--grpo-loss-aggregation other than legacy is implemented for context_parallel_size 1"
            assert not args.calculate_per_token_loss, \
                "--grpo-loss-aggregation sets its own normalization; drop --calculate-per-token-loss"
        if args.rl_tldr:
            assert args.rl_use_sequence_packing, "--rl-tldr needs --rl-use-sequence-packing"
        if args.rl_collection_deadline_frac > 0:
            assert args.rl_generation_segment_tokens > 0, \
                "--rl-collection-deadline-frac acts between segments: set --rl-generation-segment-tokens"
            assert not args.rl_partial_rollouts, "--rl-collection-deadline-frac: synchronous collections"
        if args.rl_routing_replay != 'off':
            assert args.rl_use_sequence_packing, "--rl-routing-replay needs --rl-use-sequence-packing"
            assert args.pipeline_model_parallel_size == 1 and args.context_parallel_size == 1 and \
                (args.tensor_model_parallel_size == 1 or not args.sequence_parallel), \
                "--rl-routing-replay: the router must see whole packed bins (PP 1, CP 1, no SP)"
            assert not args.moe_router_fusion, "--rl-routing-replay: no fused router top-k"
        if args.grpo_ngu_p > 0 or args.grpo_filter_groups_with_same_reward:
            assert not args.rl_partial_rollouts, \
                "dynamic sampling / NGU need synchronous collections (no --rl-partial-rollouts)"
            assert 0.0 <= args.grpo_ngu_p < 1.0, "--grpo-ngu-p must be in [0, 1)"
        num_generated_samples_per_inference_iteration = (
            args.grpo_samples_per_iteration * args.grpo_iterations)

        # Ensure that the number of prompts we collect is a multiple of the global batch size.
        assert num_generated_samples_per_inference_iteration % args.global_batch_size == 0, \
            f"grpo_group_size * grpo_prompts_per_step * grpo_iterations should be divisible by global_batch_size"

        # For now only exit/checkpoint on iterations where we generate data. We don't currently
        # have a way to checkpoint the generated data.
        num_training_iterations_per_inference_iteration = (
            num_generated_samples_per_inference_iteration // args.global_batch_size)
        if args.exit_interval is not None:
            assert args.exit_interval % num_training_iterations_per_inference_iteration == 0, \
                f"exit_interval should be divisible by number of global batches per inference iteration."
        if args.save_interval is not None:
            assert args.save_interval % num_training_iterations_per_inference_iteration == 0, \
                f"save_interval should be divisible by number of global batches per inference iteration."

    # === Hybrid layer pattern: deprecation handling and validation ===

    # Backward compat: --hybrid-override-pattern is deprecated in favor of --hybrid-layer-pattern
    used_hybrid_override_pattern = False
    if args.hybrid_override_pattern is not None:
        assert args.hybrid_layer_pattern is None, (
            '--hybrid-override-pattern and --hybrid-layer-pattern cannot both be specified. '
            '--hybrid-override-pattern is deprecated; use --hybrid-layer-pattern instead.'
        )
        warn_rank_0(
            "--hybrid-override-pattern is deprecated. Use --hybrid-layer-pattern instead.",
            args.rank,
        )
        args.hybrid_layer_pattern = args.hybrid_override_pattern
        used_hybrid_override_pattern = True

    if args.mtp_hybrid_override_pattern is not None:
        warn_rank_0(
            "--mtp-hybrid-override-pattern is deprecated. "
            "For new hybrid models with MTP, use unified --hybrid-layer-pattern instead. "
            "Example: 'M*M*/MM/MM' means main='M*M*', MTP pattern='MM' with 2 depths. "
            "This argument is kept only for loading old checkpoints.",
            args.rank,
        )

    from megatron.core.models.hybrid.hybrid_layer_allocation import (
        Symbols, parse_hybrid_pattern, get_hybrid_total_layer_count,
        get_hybrid_total_pipeline_segment_count,
    )
    sep = Symbols.MTP_SEPARATOR

    # Backward compat: convert legacy mtp_hybrid_override_pattern to unified format
    if (
        args.mtp_hybrid_override_pattern is not None
        and args.mtp_num_layers is not None
        and args.mtp_num_layers > 0
        and (args.hybrid_layer_pattern is None or sep not in args.hybrid_layer_pattern)
    ):
        main_pattern = args.hybrid_layer_pattern or ''
        mtp_pattern = args.mtp_hybrid_override_pattern
        args.hybrid_layer_pattern = main_pattern + sep + sep.join([mtp_pattern] * args.mtp_num_layers)
        args.mtp_hybrid_override_pattern = None
        print_rank_0(f"Converted legacy MTP pattern to unified: {args.hybrid_layer_pattern}")

    if args.hybrid_layer_pattern is not None:
        # Derive num_layers from pattern; hybrid_layer_pattern always overrides --num-layers when
        # both are present (e.g. when loading from checkpoint with --use-checkpoint-args).
        num_layers_in_pattern = get_hybrid_total_layer_count(args.hybrid_layer_pattern)
        if args.num_layers is not None and args.num_layers != num_layers_in_pattern:
            warn_rank_0(
                f'--hybrid-layer-pattern is set; ignoring --num-layers ({args.num_layers}) and '
                f'using the layer count derived from the pattern ({num_layers_in_pattern}).',
                args.rank,
            )
        args.num_layers = num_layers_in_pattern

        # first/last pipeline num layers are incompatible with pipe-separated patterns
        # (the pipe separators already define the pipeline layout explicitly), but are
        # allowed for pipe-free patterns where they control uneven PP splitting.
        has_pipes = Symbols.PIPE in args.hybrid_layer_pattern.split(sep)[0]
        if has_pipes:
            assert args.decoder_first_pipeline_num_layers is None, (
                'If --hybrid-layer-pattern contains pipe separators, '
                '--decoder-first-pipeline-num-layers should not be specified '
                'as the pipeline layout is explicitly defined.'
            )
            assert args.decoder_last_pipeline_num_layers is None, (
                'If --hybrid-layer-pattern contains pipe separators, '
                '--decoder-last-pipeline-num-layers should not be specified '
                'as the pipeline layout is explicitly defined.'
            )
        assert args.num_layers_per_virtual_pipeline_stage is None, (
            '--num-layers-per-virtual-pipeline-stage should not be used with '
            '--hybrid-layer-pattern. To specify virtual pipelining, describe a number of '
            'pipeline segments in --hybrid-layer-pattern that is a multiple of '
            '--pipeline-model-parallel-size greater than 1'
        )
        assert args.num_virtual_stages_per_pipeline_rank is None, (
            '--num-virtual-stages-per-pipeline-rank should not be used with '
            '--hybrid-layer-pattern. Virtual pipeline stages are derived from the '
            'number of | segments in the pattern.'
        )
        assert args.pipeline_model_parallel_layout is None, (
            '--pipeline-model-parallel-layout should not be used with --hybrid-layer-pattern. '
            'Pipeline stage layout is defined by | separators in the pattern.'
        )
        assert not args.account_for_embedding_in_pipeline_split, (
            '--account-for-embedding-in-pipeline-split should not be used with '
            '--hybrid-layer-pattern. Pipeline stage layout is defined by | separators '
            'in the pattern.'
        )
        assert not args.account_for_loss_in_pipeline_split, (
            '--account-for-loss-in-pipeline-split should not be used with '
            '--hybrid-layer-pattern. Pipeline stage layout is defined by | separators '
            'in the pattern.'
        )

        # Derive VPP from pipe segments in the pattern
        hybrid_pipeline_segments = get_hybrid_total_pipeline_segment_count(
            args.hybrid_layer_pattern
        )
        if hybrid_pipeline_segments == 1 and args.transformer_pipeline_model_parallel_size > 1:
            # No pipes in pattern -- PP will be handled by select_pipeline_segment
            # at model init time (for backwards compatibility).
            args.virtual_pipeline_model_parallel_size = None
        else:
            assert hybrid_pipeline_segments % args.transformer_pipeline_model_parallel_size == 0, (
                'The number of hybrid pipeline segments described by --hybrid-layer-pattern must '
                'be evenly divisible by --pipeline-model-parallel-size. '
                f'Got {hybrid_pipeline_segments} segments and '
                f'{args.transformer_pipeline_model_parallel_size} pipeline parallel size.'
            )
            if hybrid_pipeline_segments > args.transformer_pipeline_model_parallel_size:
                # Must be set here in order to assign virtual parallel ranks in
                # training.py/get_model
                args.virtual_pipeline_model_parallel_size = (
                    hybrid_pipeline_segments // args.transformer_pipeline_model_parallel_size
                )
            else:
                args.virtual_pipeline_model_parallel_size = None

    # Infer mtp_num_layers from unified pattern
    if args.hybrid_layer_pattern and sep in args.hybrid_layer_pattern:
        parsed = parse_hybrid_pattern(args.hybrid_layer_pattern)
        if parsed.mtp_pattern and parsed.mtp_num_depths > 0:
            inferred_mtp_num_layers = parsed.mtp_num_depths
            if args.mtp_num_layers is None:
                args.mtp_num_layers = inferred_mtp_num_layers
            elif args.mtp_num_layers != inferred_mtp_num_layers:
                warn_rank_0(
                    f"--mtp-num-layers ({args.mtp_num_layers}) conflicts with "
                    f"MTP depth count ({inferred_mtp_num_layers}) in pattern "
                    f"'{args.hybrid_layer_pattern}'. "
                    f"Using the inferred value ({inferred_mtp_num_layers}).",
                    args.rank
                )
                args.mtp_num_layers = inferred_mtp_num_layers

    # MTP validation
    if args.mtp_num_layers:
        assert args.position_embedding_type == "rope" or args.position_embedding_type == "none", (
            f"Multi-Token Prediction (MTP) is not supported with {args.position_embedding_type} position embedding type."
            + f"The supported position embedding types are rope and none."
        )

    # Validate MTP args for hybrid vs non-hybrid models
    if args.hybrid_layer_pattern is not None:
        # Mamba/hybrid model MTP validation
        if args.mtp_num_layers and not (args.hybrid_layer_pattern and sep in args.hybrid_layer_pattern):
            # Hybrid model wants MTP but no unified pattern - check for legacy args
            if args.mtp_hybrid_override_pattern is None:
                warn_rank_0(
                    "Hybrid model with --mtp-num-layers but no MTP pattern. "
                    "Use unified --hybrid-layer-pattern with '/' separator (e.g., 'M*M*/MM/MM') "
                    "or legacy --mtp-hybrid-override-pattern for old checkpoints.",
                    args.rank
                )
    else:
        # Non-hybrid (GPT) model MTP validation
        if args.mtp_hybrid_override_pattern is not None:
            warn_rank_0(
                "--mtp-hybrid-override-pattern is for Mamba/hybrid models only. "
                "For GPT models, MTP replicates the main transformer layer structure. "
                "This argument will be ignored.",
                args.rank
            )

    # Infer use of MLA from unified pattern
    if args.hybrid_layer_pattern and (
            Symbols.MLA in args.hybrid_layer_pattern
            or Symbols.DS_ATTENTION in args.hybrid_layer_pattern
    ):
        args.multi_latent_attention = True

    # === End of hybrid layer pattern: deprecation handling and validation ===

    # Uneven virtual pipeline parallelism
    assert (
        int(args.num_layers_per_virtual_pipeline_stage is not None)
        + int(args.num_virtual_stages_per_pipeline_rank is not None)
        + int(args.pipeline_model_parallel_layout is not None)
    ) <= 1, (
        'No more than one of the following arguments can be set at the same time: '
        '--num-layers-per-virtual-pipeline-stage, --num-virtual-stages-per-pipeline-rank,'
        '--pipeline-model-parallel-layout. '
        f'{args.num_layers_per_virtual_pipeline_stage=}, '
        f'{args.num_virtual_stages_per_pipeline_rank=}, '
        f'{args.pipeline_model_parallel_layout=}.'
    )

    if args.pipeline_model_parallel_layout is not None:
        # Parse the input flattened layout to a list and get the vpp size.
        # We will validate the layout more carefully in the TransformerConfig constructor.
        num_stages = PipelineParallelLayerLayout.get_num_stages_from_str(args.pipeline_model_parallel_layout)
        assert num_stages % args.pipeline_model_parallel_size == 0, (
            f"The length of pipeline_model_parallel_layout must be divisible"
            f" by pipeline_model_parallel_size ({num_stages=},"
            f" {args.pipeline_model_parallel_size=})"
        )
        args.virtual_pipeline_model_parallel_size = num_stages // args.pipeline_model_parallel_size
        if args.virtual_pipeline_model_parallel_size == 1:
            args.virtual_pipeline_model_parallel_size = None
    elif args.num_layers_per_virtual_pipeline_stage is not None or args.num_virtual_stages_per_pipeline_rank is not None:
        if args.num_virtual_stages_per_pipeline_rank is None:
            assert args.decoder_first_pipeline_num_layers is None and args.decoder_last_pipeline_num_layers is None, \
                'please use --num-virtual-stages-per-pipeline-rank to specify virtual pipeline parallel degree when enable uneven pipeline parallelism'
            if args.num_layers is not None:
                num_layers = args.num_layers
            else:
                num_layers = args.decoder_num_layers

            if args.account_for_embedding_in_pipeline_split:
                num_layers += 1

            if args.account_for_loss_in_pipeline_split:
                num_layers += 1

            assert num_layers % args.transformer_pipeline_model_parallel_size == 0, \
                'number of layers of the model must be divisible pipeline model parallel size'
            num_layers_per_pipeline_stage = num_layers // args.transformer_pipeline_model_parallel_size

            assert num_layers_per_pipeline_stage % args.num_layers_per_virtual_pipeline_stage == 0, \
                'number of layers per pipeline stage must be divisible number of layers per virtual pipeline stage'
            args.virtual_pipeline_model_parallel_size = num_layers_per_pipeline_stage // \
                args.num_layers_per_virtual_pipeline_stage
        else:
            args.virtual_pipeline_model_parallel_size = args.num_virtual_stages_per_pipeline_rank
        if args.virtual_pipeline_model_parallel_size == 1:
            args.virtual_pipeline_model_parallel_size = None
    else:
        # Only set VPP to None if it wasn't already derived from --hybrid-layer-pattern
        if args.hybrid_layer_pattern is None:
            args.virtual_pipeline_model_parallel_size = None

        if args.decoder_first_pipeline_num_layers is None and args.decoder_last_pipeline_num_layers is None:
            # Divisibility check not applicable for T5 models which specify encoder_num_layers
            # and decoder_num_layers, or for hybrid models using --hybrid-layer-pattern.
            if args.num_layers is not None and args.hybrid_layer_pattern is None:
                num_layers = args.num_layers

                if args.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if args.account_for_loss_in_pipeline_split:
                    num_layers += 1

                assert num_layers % args.transformer_pipeline_model_parallel_size == 0, \
                    'Number of layers should be divisible by the pipeline-model-parallel size'

    if args.virtual_pipeline_model_parallel_size is not None:
        if args.overlap_p2p_comm:
            assert args.pipeline_model_parallel_size > 1, \
                'When interleaved schedule is used, pipeline-model-parallel size '\
                'should be greater than 1'
        else:
            assert args.pipeline_model_parallel_size > 2, \
                'When interleaved schedule is used and p2p communication overlap is disabled, '\
                'pipeline-model-parallel size should be greater than 2 to avoid having multiple '\
                'p2p sends and recvs between same 2 ranks per communication batch'
    else:
        # Overlap P2P communication is disabled if not using the interleaved schedule.
        args.overlap_p2p_comm = False
        args.align_param_gather = False
        # Only print warning if PP size > 1.
        if args.rank == 0 and args.pipeline_model_parallel_size > 1:
            print('WARNING: Setting args.overlap_p2p_comm and args.align_param_gather to False '
                'since non-interleaved schedule does not support overlapping p2p communication '
                'and aligned param AG')

    print_rank_0(
        f"Number of virtual stages per pipeline stage: {args.virtual_pipeline_model_parallel_size}"
    )

    if args.overlap_param_gather:
        assert args.use_distributed_optimizer or args.use_megatron_fsdp \
            or args.optimizer == 'dist_muon', \
            '--overlap-param-gather only supported with distributed optimizer, megatron fsdp, or dist_muon'
        assert args.overlap_grad_reduce, \
            'Must use --overlap-param-gather with --overlap-grad-reduce'

    if args.use_torch_fsdp2:
        assert is_torch_min_version("2.4.0"), \
            'FSDP2 requires PyTorch >= 2.4.0 with FSDP 2 support.'
        assert args.pipeline_model_parallel_size == 1, \
            '--use-torch-fsdp2 is not supported with pipeline parallelism'
        assert args.expert_model_parallel_size == 1, \
            '--use-torch-fsdp2 is not supported with expert parallelism'
        assert not args.use_distributed_optimizer, \
            "--use-torch-fsdp2 is not supported with MCore's distributed optimizer"
        assert not args.gradient_accumulation_fusion, \
            '--use-torch-fsdp2 is not supported with gradient accumulation fusion'
        assert args.ckpt_format in ('torch_dist', 'torch_dcp'), \
            '--use-torch-fsdp2 requires --ckpt-format torch_dist or torch_dcp'
        assert args.untie_embeddings_and_output_weights, \
            '--use-torch-fsdp2 requires --untie-embeddings-and-output-weights'
        assert not args.fp16, \
            '--use-torch-fsdp2 not supported with fp16 yet'
        assert os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != "1", \
            'FSDP always requires CUDA_DEVICE_MAX_CONNECTIONS value large than one'

        if args.fp8_param_gather and is_te_min_version("2.0.0"):
            args.fp8_param_gather = False
            warn_rank_0(
                'FSDP2 FP8 param gather is not supported yet in TE 2.0, will fallback to bf16'
                'all_gather instead, turning off fp8_param_gather',
                args.rank,
            )
        if args.fp4_param_gather and not is_te_min_version("2.7.0.dev0"):
            args.fp4_param_gather = False
            warn_rank_0(
                'FSDP2 FP4 param gather is not supported yet in TE 2.0, will fallback to bf16'
                'all_gather instead, turning off fp4_param_gather',
                args.rank,
            )

    if args.overlap_param_gather_with_optimizer_step:
        assert args.use_distributed_optimizer, \
            '--overlap-param-gather-with-optimizer-step only supported with distributed optimizer'
        assert args.overlap_param_gather, \
            'Must use --overlap-param-gather-with-optimizer-step with --overlap-param-gather'
        assert args.virtual_pipeline_model_parallel_size is not None, \
            '--overlap-param-gather-with-optimizer-step only supported with interleaved pipeline parallelism'
        assert not args.use_dist_ckpt, \
            '--overlap-param-gather-with-optimizer-step not supported with distributed checkpointing yet'

    # Map string data-type to torch.dtype.
    dtype_map = {
        'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp8': torch.uint8, 'auto': None, None: None,
    }
    map_dtype = lambda d: d if isinstance(d, torch.dtype) else dtype_map[d]

    args.main_grads_dtype = map_dtype(args.main_grads_dtype)
    args.main_params_dtype = map_dtype(args.main_params_dtype)
    args.exp_avg_dtype = map_dtype(args.exp_avg_dtype)
    args.exp_avg_sq_dtype = map_dtype(args.exp_avg_sq_dtype)
    args.mamba_inference_conv_states_dtype = map_dtype(args.mamba_inference_conv_states_dtype)
    args.mamba_inference_ssm_states_dtype = map_dtype(args.mamba_inference_ssm_states_dtype)
    args.mamba_training_ssm_states_dtype = map_dtype(args.mamba_training_ssm_states_dtype)

    args.megatron_fsdp_main_params_dtype = map_dtype(args.megatron_fsdp_main_params_dtype)
    args.megatron_fsdp_main_grads_dtype = map_dtype(args.megatron_fsdp_main_grads_dtype)
    args.megatron_fsdp_grad_comm_dtype = map_dtype(args.megatron_fsdp_grad_comm_dtype)

    if args.fp8_param_gather:
        assert args.use_distributed_optimizer or args.use_torch_fsdp2 or args.use_megatron_fsdp or not torch.is_grad_enabled(), \
            '--fp8-param-gather only supported with distributed optimizer, torch fsdp2, megatron fsdp, or inference mode'

    # FP4 and FP8 are mutually exclusive
    if args.fp4 and args.fp8:
        raise ValueError("--fp4-format and --fp8-format cannot be used simultaneously. Please choose one.")

    # FP4 param requires FP4 mode
    if args.fp4_param_gather and not args.fp4:
        raise ValueError("--fp4-param-gather must be used together with --fp4-format.")

    # FP4 requires TE >= 2.7.0.dev0
    if args.fp4 and not is_te_min_version("2.7.0.dev0"):
        raise ValueError("--fp4-format requires Transformer Engine >= 2.7.0.dev0 for NVFP4BlockScaling support.")

    if (
        args.fp8_recipe == 'mxfp8'
        and args.transformer_impl == 'inference_optimized'
        and not is_flashinfer_min_version("0.6.4")
    ):
        raise ValueError("MXFP8 with inference optimized layers requires FlashInfer >= 0.6.4")

    # Streaming dequantize is unsafe with tensorwise (current) FP8 scaling.
    # The streaming planner does a BF16->FP8 ``copy_`` per slice; tensorwise
    # recomputes the per-tensor scale from each slice's amax, so multi-shard
    # destinations (e.g. resharded loads) end up with inconsistent scales
    # across slices and the loaded weights are corrupted. Block-scaled
    # recipes (mxfp8, blockwise, nvfp4) carry per-block scales and are
    # unaffected. Force the upfront ``force_all_tensors_to_non_fp8`` path
    # for tensorwise.
    if args.fp8 and args.fp8_recipe == "tensorwise" and args.stream_ckpt_dequant:
        warn_rank_0(
            "--fp8-recipe=tensorwise is incompatible with the streaming "
            "checkpoint dequantize path; falling back to the upfront "
            "dequantize pass. Pass --no-stream-ckpt-dequant to silence "
            "this warning."
        )
        args.stream_ckpt_dequant = False

    if args.use_megatron_fsdp:
        # NOTE: The flag `use_custom_fsdp` is deprecated and will be removed in future versions.
        #       Please use `use_megatron_fsdp` instead, as all functionality will be migrated there.
        #       Future updates will drop support for `use_custom_fsdp` to avoid confusion.
        args.use_custom_fsdp = True

        # Megatron-FSDP requires the DistributedOptimizer.
        if not args.use_distributed_optimizer:
            warn_rank_0(
                'Megatron-FSDP is only compatible with --use-distributed-optimizer. Using DistributedOptimizer...',
                args.rank,
            )
        args.use_distributed_optimizer = True
        # Optimizer step MXFP8 buffer operation that is not relevant or supported for Megatron-FSDP.
        args.reuse_grad_buf_for_mxfp8_param_ag = False
        if args.moe_single_grouped_weight or args.moe_single_grouped_bias:
            # Megatron-FSDP currently remaps module parameters through plain Tensor and TE
            # Float8Tensor/MXFP8Tensor storage paths. TE GroupedTensor parameters need their
            # grouped backing storage remapped instead; quantized grouped tensors also need
            # grouped scale/amax handling. DDP has a separate GroupedTensor-aware path.
            raise ValueError(
                "Megatron-FSDP does not currently support moe_single_grouped_weight or "
                "moe_single_grouped_bias. Disable single grouped MoE parameters or use the "
                "regular DDP/distributed optimizer path until Megatron-FSDP supports TE "
                "GroupedTensor param buffers."
            )
        # Optimizer compatibility check.
        # Muon family: row-sharded Newton-Schulz (megatron/core/optimizer/fsdp_row_exchange.py)
        assert args.optimizer in (
            'sgd', 'adam', 'muon', 'angular_muown', 'angular_muown_simplified', 'muown_classical'
        ), f"Megatron-FSDP does not support the {args.optimizer} optimizer yet."

        if (
            args.data_parallel_sharding_strategy in ["optim_grads_params", "optim_grads"]
            and args.gradient_accumulation_fusion
        ):
            warn_rank_0(
                'Verify that fused gradient accumulation is supported by TransformerEngine for Megatron-FSDP.',
                args.rank,
            )

        if args.data_parallel_sharding_strategy == "optim_grads_params":
            assert args.check_weight_hash_across_dp_replicas_interval is None, \
                'check_weight_hash_across_dp_replicas_interval is not supported with optim_grads_params'

        assert os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') != "1", \
            'FSDP requires CUDA_DEVICE_MAX_CONNECTIONS > 1 or unset.'

        assert args.ckpt_format == "fsdp_dtensor", \
            "Megatron-FSDP requires the `fsdp_dtensor` checkpointing format."

        if args.nccl_ub:
            # In Megatron-LM, required implementation for manual registration is already provided.
            # So we enable the manual registration by default when nccl-ub and use_megatron_fsdp is set.
            args.fsdp_manual_registration = True
            args.fsdp_double_buffer = True
            warn_rank_0('FSDP double buffer and manual registration is enabled by default when --nccl-ub is enabled!')

        if args.megatron_fsdp_max_pool_double_buffer:
            # MaxPoolAllocator is a type of FSDP double buffer.
            args.fsdp_double_buffer = True

        if args.init_model_with_meta_device and args.data_parallel_sharding_strategy == "no_shard":
            raise ValueError(
                "Meta device initialization (init_model_with_meta_device=True) is not "
                "supported or necessary for the 'no_shard' / 0 sharding strategy."
            )

    if args.fsdp_manual_registration:
        assert args.use_megatron_fsdp, "FSDP manual registration is only supported with Megatron FSDP."
        assert args.nccl_ub, "FSDP manual registration is only supported with --nccl-ub argument."

    # Parameters dtype.
    args.params_dtype = torch.float
    if args.fp16:
        assert not args.bf16
        args.params_dtype = torch.half
        # Turn off checking for NaNs in loss and grads if using dynamic loss scaling,
        # where NaNs in grads / loss are signal to the loss scaler.
        if not args.loss_scale:
            args.check_for_nan_in_loss_and_grad = False
            warn_rank_0('Setting args.check_for_nan_in_loss_and_grad to False since '
                        'dynamic loss scaling is being used')
    if args.bf16:
        assert not args.fp16
        args.params_dtype = torch.bfloat16
        # bfloat16 requires gradient accumulation and all-reduce to
        # be done in fp32.
        if args.accumulate_allreduce_grads_in_fp32:
            assert args.main_grads_dtype == torch.float32, \
                "--main-grads-dtype can only be fp32 when --accumulate-allreduce-grads-in-fp32 is set"

        if args.grad_reduce_in_bf16:
            args.accumulate_allreduce_grads_in_fp32 = False
        elif not args.accumulate_allreduce_grads_in_fp32 and args.main_grads_dtype == torch.float32:
            args.accumulate_allreduce_grads_in_fp32 = True
            print_rank_0('accumulate and all-reduce gradients in fp32 for bfloat16 data type.')
    if args.cuda_graph_impl == "full_iteration":
        assert not args.check_for_nan_in_loss_and_grad, \
        "--no-check-for-nan-in-loss-and-grad should be set with --cuda-graph-impl=full_iteration for training."

    if args.inference_cuda_graph_scope == InferenceCudaGraphScope.block:
        if args.fp8 is not None:
            assert args.transformer_impl == "inference_optimized", \
                "fp8 with --inference-cuda-graph-scope=block is only supported with " \
                "--transformer-impl=inference_optimized"
            assert args.fp8_recipe == "mxfp8", \
                "Only --fp8-recipe=mxfp8 is supported with --inference-cuda-graph-scope=block"

    if args.cuda_graph_impl == 'local':
        assert args.inference_dynamic_batching_num_cuda_graphs > 0 or args.inference_dynamic_batching_num_cuda_graphs == -1, \
            'inference_dynamic_batching_num_cuda_graphs should be a positive integer or -1' \
            '-1 means that we will automatically determine the number of CUDA graphs to capture based on the `max_requests` value.'

    print_rank_0('using {} for parameters ...'.format(args.params_dtype))

    if args.dataloader_type is None:
        args.dataloader_type = 'single'

    # data
    assert args.num_dataset_builder_threads > 0

    # Consumed tokens.
    args.consumed_train_samples = 0
    args.skipped_train_samples = 0
    args.consumed_valid_samples = 0
    if args.rl_use_sequence_packing:
        args.consumed_train_bins = 0

    # Support for variable sequence lengths across batches/microbatches.
    # set it if the dataloader supports generation of variable sequence lengths
    # across batches/microbatches. Due to additional communication overhead
    # during pipeline parallelism, it should not be set if sequence length
    # is constant during training.
    args.variable_seq_lengths = False

    # Iteration-based training.
    # Skip these checks when skip_train is set: LR config is irrelevant.
    if args.train_iters and not args.skip_train:
        # If we use iteration-based training, make sure the
        # sample-based options are off.
        assert args.train_samples is None, \
            'expected iteration-based training'
        assert args.lr_decay_samples is None, \
            'expected iteration-based learning rate decay'
        assert args.lr_warmup_samples == 0, \
            'expected iteration-based learning rate warmup'
        if args.lr_warmup_fraction is not None:
            assert args.lr_warmup_iters == 0, \
                'can only specify one of lr-warmup-fraction and lr-warmup-iters'

    # Sample-based training.
    if args.train_samples and not args.skip_train:
        # If we use sample-based training, make sure the
        # iteration-based options are off.
        assert args.train_iters is None, \
            'expected sample-based training'
        assert args.lr_decay_iters is None, \
            'expected sample-based learning rate decay'
        assert args.lr_warmup_iters == 0, \
            'expected sample-based learnig rate warmup'
        if args.lr_warmup_fraction is not None:
            assert args.lr_warmup_samples == 0, \
                'can only specify one of lr-warmup-fraction ' \
                'and lr-warmup-samples'

    if args.num_layers is not None:
        assert args.encoder_num_layers is None, \
            'cannot have both num-layers and encoder-num-layers specified'
        args.encoder_num_layers = args.num_layers
    else:
        assert args.encoder_num_layers is not None, \
            'either num-layers or encoder-num-layers should be specified'
        args.num_layers = args.encoder_num_layers

    # Check required arguments.
    required_args = ['num_layers', 'hidden_size', 'num_attention_heads',
                     'max_position_embeddings']
    for req_arg in required_args:
        _check_arg_is_not_none(args, req_arg)

    # Checks.
    if args.ffn_hidden_size is None:
        if args.swiglu:
            # reduce the dimnesion for MLP since projections happens on
            # two linear layers. this keeps the number of paramters in
            # the same ballpark as the counterpart with 4*h size
            # we keep it a multiple of 64, which means the actual tensor size
            # will be a multiple of 64 / tp_size
            args.ffn_hidden_size = int((4 * args.hidden_size * 2 / 3) / 64) * 64
        else:
            args.ffn_hidden_size = 4 * args.hidden_size

    if args.kv_channels is None:
        assert args.hidden_size % args.num_attention_heads == 0
        args.kv_channels = args.hidden_size // args.num_attention_heads

    if args.seq_length is not None and args.context_parallel_size > 1:
        assert args.seq_length % (args.context_parallel_size * 2) == 0, \
            'seq-length should be a multiple of 2 * context-parallel-size ' \
            'if context-parallel-size > 1.'

    if getattr(args, 'dataloader_inter_document_masking', False):
        # The dataset omits attention_mask when inter-document masking is
        # enabled; disable the flag to avoid a TP broadcast mismatch.
        if args.create_attention_mask_in_dataloader:
            args.create_attention_mask_in_dataloader = False

    if args.seq_length is not None:
        assert args.encoder_seq_length is None
        args.encoder_seq_length = args.seq_length
    else:
        assert args.encoder_seq_length is not None
        args.seq_length = args.encoder_seq_length

    if args.seq_length is not None:
        assert args.max_position_embeddings >= args.seq_length, \
            f"max_position_embeddings ({args.max_position_embeddings}) must be greater than " \
            f"or equal to seq_length ({args.seq_length})."
    if args.decoder_seq_length is not None:
        assert args.max_position_embeddings >= args.decoder_seq_length
    if args.lr is not None:
        assert args.min_lr <= args.lr
    if args.save is not None:
        assert args.save_interval is not None
        assert args.save_interval > 0
        if args.save_retain_interval is not None:
            assert args.save_retain_interval > 0
            assert args.save_retain_interval % args.save_interval == 0
        if args.save_params_interval is not None:
            assert not args.overlap_param_gather
    if args.log_memory_interval is not None:
        assert args.log_memory_interval % args.log_interval == 0
    # Mixed precision checks.
    if args.fp16_lm_cross_entropy:
        assert args.fp16, 'lm cross entropy in fp16 only support in fp16 mode.'
    if args.fp32_residual_connection:
        assert args.fp16 or args.bf16, \
            'residual connection in fp32 only supported when using fp16 or bf16.'

    if args.moe_grouped_gemm:
        dc = torch.cuda.get_device_capability()
        assert dc[0] >= 8, "Unsupported compute capability for GroupedGEMM kernels."

    if args.no_weight_decay_cond_type is not None:
        print_rank_0(
            'WARNING: --no-weight-decay-cond-type is deprecated. Please use --apply-wd-to-qk-layernorm instead.',
            args.rank,
        )
        if args.no_weight_decay_cond_type == "apply_wd_to_qk_layernorm":
            args.apply_wd_to_qk_layernorm = True
        else:
            raise ValueError(f"Invalid no_weight_decay_cond_type: {args.no_weight_decay_cond_type}")
        args.no_weight_decay_cond_type = None

    # --qk-layernorm-wd-mult / --residual-norm-wd-mult are the continuous
    # generalisation of --apply-wd-to-qk-layernorm, so the two would otherwise
    # install overlapping wd_mult overrides on the same parameters.
    assert not (
        (args.qk_layernorm_wd_mult != 0.0 or args.residual_norm_wd_mult != 0.0
         or args.final_norm_wd_mult is not None)
        and args.apply_wd_to_qk_layernorm
    ), \
        '--qk-layernorm-wd-mult/--residual-norm-wd-mult and --apply-wd-to-qk-layernorm ' \
        'are mutually exclusive; --qk-layernorm-wd-mult 1.0 with ' \
        '--residual-norm-wd-mult 0.0 reproduces --apply-wd-to-qk-layernorm for the norm ' \
        'gains (it differs only on a qk-layernorm bias, which these multipliers exempt).'

    if args.weight_decay_incr_style == 'constant':
        assert args.start_weight_decay is None
        assert args.end_weight_decay is None
        args.start_weight_decay = args.weight_decay
        args.end_weight_decay = args.weight_decay
    else:
        assert args.start_weight_decay is not None
        assert args.end_weight_decay is not None

    # Persistent fused layer norm.
    if not is_torch_min_version("1.11.0a0"):
        args.no_persist_layer_norm = True
        print_rank_0('Persistent fused layer norm kernel is supported from '
                     'pytorch v1.11 (nvidia pytorch container paired with v1.11). '
                     'Defaulting to no_persist_layer_norm=True')

    # Activation recomputing.
    if args.distribute_saved_activations:
        assert args.tensor_model_parallel_size > 1, 'can distribute ' \
            'recomputed activations only across tensor model ' \
            'parallel groups'
        assert args.recompute_granularity == 'full', \
            'distributed recompute activations is only '\
            'application to full recompute granularity'
        assert args.recompute_method is not None, \
            'for distributed recompute activations to work you '\
            'need to use a recompute method '
        assert is_torch_min_version("1.10.0a0"), \
            'distributed recompute activations are supported for pytorch ' \
            'v1.10 and above (Nvidia Pytorch container >= 21.07). Current ' \
            f'pytorch version is v{get_torch_version()}.'

    if args.recompute_granularity == 'selective':
        assert args.recompute_method is None, \
            'recompute method is not yet supported for ' \
            'selective recomputing granularity'

    # disable sequence parallelism when tp=1
    # to avoid change in numerics when
    # sequence_parallelism is enabled.
    if args.tensor_model_parallel_size == 1:
        if args.sequence_parallel:
            warn_rank_0(
                "Disabling sequence parallelism because tensor model parallelism is disabled",
                args.rank,
            )
        args.sequence_parallel = False

    if args.tp_comm_overlap:
        assert args.sequence_parallel == True, 'Tensor parallel communication/GEMM overlap can happen only when sequence parallelism is enabled'

    if args.hybrid_context_parallel:
        assert not args.pipeline_model_parallel_size > 1, 'Hybrid context parallelism not supported with pipeline parallelism'
        assert not args.enable_cuda_graph, 'Hybrid context parallelism not supported with CUDA Graph'
        assert not args.use_megatron_fsdp, 'Hybrid context parallelism not supported with Megatron FSDP'
        assert args.dataloader_type == 'single', 'Hybrid context parallelism only supported with single dataloader type'
        assert args.calculate_per_token_loss, 'Hybrid context parallelism must be used with --calculate-per-token-loss'

    # disable async_tensor_model_parallel_allreduce when
    # model parallel memory optimization is enabled
    if (args.tensor_model_parallel_size > 1 or args.context_parallel_size > 1) \
        and get_device_arch_version() < 10:
        # CUDA_DEVICE_MAX_CONNECTIONS requirement no longer exists since the Blackwell architecture
        if args.use_torch_fsdp2 or args.use_megatron_fsdp:
            fsdp_impl = "Torch-FSDP2" if args.use_torch_fsdp2 else "Megatron-FSDP"
            warn_rank_0(
                f"Using tensor model parallelism or context parallelism with {fsdp_impl} together. "
                "Try not to using them together since they require different CUDA_MAX_CONNECTIONS "
                "settings for best performance. sequence parallelism requires setting the "
                f"environment variable CUDA_DEVICE_MAX_CONNECTIONS to 1 while {fsdp_impl} "
                "requires not setting CUDA_DEVICE_MAX_CONNECTIONS=1 for better parallelization.",
                args.rank,
            )
        elif args.overlap_moe_expert_parallel_comm:
            warn_rank_0(
                "For Hopper and before, try not to use tensor model parallelism or context parallelism with overlap_moe_expert_parallel_comm. "
                "Using tensor/context model parallelism requires setting the environment "
                "variable CUDA_DEVICE_MAX_CONNECTIONS to 1 to maximize the performance. "
                "While overlap_moe_expert_parallel_comm requires setting a larger CUDA_DEVICE_MAX_CONNECTIONS "
                "for better parallelization. If you want to use both, you can set CUDA_DEVICE_MAX_CONNECTIONS to 1 or 32, "
                "which depends on which parallelization you want to prioritize.",
                args.rank,
            )
        else:
            assert os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') == "1", \
                "Using tensor model parallelism or context parallelism require setting the environment variable " \
                "CUDA_DEVICE_MAX_CONNECTIONS to 1"

    # Setting FSDP communication groups for high priority streams for Blackwell and later architectures
    # Assigning high priority to communication streams ensures that communication kernels are scheduled
    # with higher priority, minimizing the exposed communication when it is overlapped with other computation kernels.
    if args.use_torch_fsdp2 or args.use_megatron_fsdp and get_device_arch_version() >= 10:
        if 'dp_cp' not in args.high_priority_stream_groups:
            args.high_priority_stream_groups.append('dp_cp')
        if args.expert_model_parallel_size  > 1 and 'ep_dp' not in args.high_priority_stream_groups:
            args.high_priority_stream_groups.append('ep_dp')

    # Derive the internal gtp_weight_remat_size from the user-facing
    # --tensor-parallel-num-weight-shards. gtp_weight_remat_size has no CLI flag (it is excluded
    # from argument generation), so it is set here as a fresh attribute on args before it is
    # consumed below (and in initialize/training, which read args.gtp_weight_remat_size directly).
    # Mirrors ModelParallelConfig.__post_init__.
    from megatron.core.model_parallel_config import resolve_tensor_parallel_weight_shards
    (args.tensor_parallel_num_weight_shards, args.gtp_weight_remat_size) = (
        resolve_tensor_parallel_weight_shards(
            args.tensor_model_parallel_size,
            args.tensor_parallel_num_weight_shards,
            getattr(args, "gtp_weight_remat_size", 1),
        )
    )
    # Same for the expert layers: derive the internal expert_gtp_weight_remat_size from the
    # user-facing --expert-tensor-parallel-num-weight-shards (expert_tensor_parallel_size is
    # defaulted earlier in validate_args). expert_gtp_weight_remat_size has no CLI flag.
    (args.expert_tensor_parallel_num_weight_shards, args.expert_gtp_weight_remat_size) = (
        resolve_tensor_parallel_weight_shards(
            args.expert_tensor_parallel_size,
            args.expert_tensor_parallel_num_weight_shards,
            getattr(args, "expert_gtp_weight_remat_size", 1),
        )
    )

    if args.gtp_weight_remat_size > 1 or args.expert_gtp_weight_remat_size > 1:
        if args.fp4 and not args.fp4_param_gather:
            raise ValueError(
                "GTP (--tensor-parallel-num-weight-shards / "
                "--expert-tensor-parallel-num-weight-shards > 1) with --fp4-format requires "
                "--fp4-param-gather so NVFP4 weights are all-gathered as native NVFP4."
            )
        gtp_weight_remat_size = args.gtp_weight_remat_size
        egtp_weight_remat_size = args.expert_gtp_weight_remat_size
        if get_device_arch_version() >= 10:
            # Setting GTP communication groups for high priority streams for Blackwell and later
            # architectures. Assigning high priority to communication streams ensures that
            # communication kernels are scheduled with higher priority, minimizing the exposed
            # communication when it is overlapped with other computation kernels.
            if 'gtp_remat' not in args.high_priority_stream_groups:
                args.high_priority_stream_groups.append('gtp_remat')
                warn_rank_0("Setting 'gtp_remat' group for high priority streams.")
            if (
                egtp_weight_remat_size > 1
                and 'expt_gtp_remat' not in args.high_priority_stream_groups
            ):
                args.high_priority_stream_groups.append('expt_gtp_remat')
                warn_rank_0("Setting 'expt_gtp_remat' group for high priority streams.")

            # Sanity check for 'CUDA_GRAPHS_USE_NODE_PRIORITY'.
            if args.cuda_graph_impl != "none":
                assert os.environ.get('CUDA_GRAPHS_USE_NODE_PRIORITY') == "1", \
                    'GTP requires CUDA_GRAPHS_USE_NODE_PRIORITY=1 to make sure fine-grained GTP ' \
                    'comms can be well overlapped with GEMMs when CudaGraph is enabled for ' \
                    'Blackwell and later architecture.'

        # Sanity check for 'NCCL_PROTO'.
        if os.environ.get('NCCL_PROTO', '').lower() == "simple":
            warn_rank_0(
                "Generally GTP prefers 'NCCL_PROTO=LL128 or LL' while get 'NCCL_PROTO=simple', "
                "force setting NCCL_PROTO=Simple might introduce bad perf."
            )

        assert not args.ddp_average_in_collective, (
            "GTP requires --ddp-average-in-collective off (the default); averaged collectives "
            "would need per-buffer 1/gtp_remat scaling."
        )

        assert args.ckpt_format in ('torch', 'torch_dist'), (
            f"GTP supports only --ckpt-format 'torch' (legacy) or 'torch_dist', got "
            f"'{args.ckpt_format}'."
        )
        assert not (
            getattr(args, 'dist_ckpt_optim_fully_reshardable', False)
            and getattr(args, 'distrib_optim_fully_reshardable_mem_efficient', False)
        ), (
            "GTP does not support the distributed-optimizer fully-reshardable + "
            "mem-efficient checkpoint mode. Disable "
            "--distrib-optim-fully-reshardable-mem-efficient (or "
            "--dist-ckpt-optim-fully-reshardable)."
        )

        # GTP with the mxfp8 recipe requires --fp8-param-gather: GTP keeps no bf16 weight and
        # relies on the optimizer maintaining the fp8 shard (the forward all-gathers fp8 and does
        # not re-quantize). Without fp8-param-gather the fp8 forward weight would never be updated.
        if getattr(args, 'fp8_recipe', None) == 'mxfp8':
            assert getattr(args, 'fp8_param_gather', False), (
                "GTP + mxfp8 requires --fp8-param-gather (the optimizer maintains the fp8 shard; "
                "GTP does not keep or re-quantize a bf16 weight)."
            )
            # MXFP8 params cannot be mapped into the contiguous param buffer (TE's
            # replace_raw_data does not support the MXFP8 tile-scaling layout), so the param
            # all-gather must reuse the grad buffer instead.
            assert getattr(args, 'reuse_grad_buf_for_mxfp8_param_ag', False), (
                "GTP + mxfp8 + --fp8-param-gather requires --reuse-grad-buf-for-mxfp8-param-ag "
                "(MXFP8 params keep their own quantized storage; mapping them into the param "
                "buffer via replace_raw_data is unsupported)."
            )

    # Disable bias gelu fusion if we are disabling bias altogether
    if not args.add_bias_linear:
        args.bias_gelu_fusion = False

    # Keep the 'add bias' args in sync; add_qkv_bias is more targeted.
    if args.add_bias_linear:
        args.add_qkv_bias = True

    if args.qk_clip:
        assert is_te_min_version("2.9.0"), \
            '--qk-clip is only supported with TE >= 2.9.0.'
        assert 0.0 < args.qk_clip_alpha < 1.0, \
            '--qk-clip-alpha must be between 0.0 and 1.0 when using --qk-clip.'
        assert args.qk_clip_threshold > 0, \
            '--qk-clip-threshold must be greater than 0 when using --qk-clip.'

    # decoupled log max attention logit check
    if args.log_max_attention_logit:
        assert is_te_min_version("2.9.0"), \
            '--log-max-attention-logit is only supported with TE >= 2.9.0.'

    # Legacy RoPE arguments
    if args.use_rotary_position_embeddings:
        args.position_embedding_type = 'rope'
    if args.position_embedding_type != 'rope':
        args.apply_rope_fusion = False

    # OELLM PATCH: packed (thd) document attention. Deliberately placed AFTER the legacy RoPE
    # block above, because that block force-disables apply_rope_fusion and the check below
    # depends on its final value. See megatron/training/packed_doc_attention.py.
    if args.dataloader_inter_document_masking:
        _validate_packed_doc_attention(args)

    # Would just need to add 'NoPE' as a position_embedding_type to support this, but for now
    # don't allow it to keep things simple
    if not args.add_position_embedding and args.position_embedding_type != 'rope':
        raise RuntimeError('--no-position-embedding is deprecated, use --position-embedding-type')

    # Relative position embeddings arguments
    if args.position_embedding_type == 'relative':
        assert (
            args.transformer_impl == "transformer_engine"
        ), 'Local transformer implementation currently does not support attention bias-based position embeddings.'

    # MultiModal rotary embeddings arguments
    if args.position_embedding_type == "mrope":
        assert args.mrope_section is not None, \
            '--mrope-section should be set when using --position-embedding-type mrope.'

    # MoE Spec check
    if args.num_experts == 0:
        args.num_experts = None
    if args.num_experts is not None and args.moe_ffn_hidden_size is None:
        args.moe_ffn_hidden_size = args.ffn_hidden_size
        warn_rank_0("moe_ffn_hidden_size is not set, using ffn_hidden_size for MoE instead.")

    # Expert parallelism check
    if args.expert_model_parallel_size  > 1:
        assert args.num_experts is not None, "num_experts must be non None to use expert model parallelism"
        assert args.num_experts % args.expert_model_parallel_size == 0, \
            "Number of experts should be a multiple of expert model parallel_size."

    if getattr(args, "moe_expert_viability_metrics", False) and not args.moe_per_layer_logging:
        raise ValueError('--moe-expert-viability-metrics requires --moe-per-layer-logging')
    if getattr(args, "moe_masked_layer_validation", False) and not args.moe_expert_viability_metrics:
        raise ValueError('--moe-masked-layer-validation requires --moe-expert-viability-metrics')
    if getattr(args, "moe_masked_layer_validation", False) and not (
        getattr(args, 'do_valid', False) or (args.eval_interval and args.eval_iters > 0)
    ):
        raise ValueError('--moe-masked-layer-validation requires validation (--do-valid)')
    if getattr(args, "moe_masked_layer_eval_iters", 8) <= 0:
        raise ValueError('--moe-masked-layer-eval-iters must be positive')

    # MoE router check
    if isinstance(args.moe_router_load_balancing_type, list) and len(args.moe_router_load_balancing_type) == 1:
        args.moe_router_load_balancing_type = args.moe_router_load_balancing_type[0]
    if isinstance(args.moe_aux_loss_coeff, list) and len(args.moe_aux_loss_coeff) == 1:
        args.moe_aux_loss_coeff = args.moe_aux_loss_coeff[0]

    # torch_dcp (torch.distributed.checkpoint) checkpointing format checks.
    if args.ckpt_format == "torch_dcp":
        assert args.use_torch_fsdp2, "--ckpt-format torch_dcp is only tested with FSDP."
        assert args.tensor_model_parallel_size <= 1, \
            "--ckpt-format torch_dcp is not tested with megatron tensor parallelism."
        assert args.pipeline_model_parallel_size <= 1, \
            "--ckpt-format torch_dcp is not tested with megatron pipeline parallelism."

    # fsdp_dtensor checkpointing format checks.
    if args.ckpt_format == "fsdp_dtensor":
        assert args.use_megatron_fsdp, "--ckpt-format fsdp_dtensor is only tested with Megatron FSDP."

    # Data blend checks
    assert args.mock_data + \
           bool(args.data_path) + \
           any([args.train_data_path, args.valid_data_path, args.test_data_path]) \
           <= 1, "A single data source must be provided in training mode, else None"

    if args.fim_data:
        extra_tokens = [
            args.fim_prefix_token,
            args.fim_middle_token,
            args.fim_suffix_token,
            args.fim_pad_token,
            args.fim_eod_token,
        ]
        assert not args.mock_data, "Mock dataset is not supported with FIM dataset."
        assert args.fim_rate, "--fim-rate should be specified."
        assert args.fim_spm_rate, "--fim-spm-rate should be specified."
        assert all(token is not None for token in extra_tokens), "FIM extra tokens should be specified."

    assert not (
        args.cross_entropy_loss_fusion and args.cross_entropy_fusion_impl == 'te'
    ), (
        "Transformer Engine cross entropy loss fusion is disabled due to stability issues. "
        "Use --cross-entropy-fusion-impl native, or omit --cross-entropy-loss-fusion."
    )

    # Deterministic mode — env vars + config overrides + torch global state.
    # Implementation lives in ``megatron/training/determinism.py`` so the
    # same setup is reachable from tests / profiling scripts that don't go
    # through argparse.
    if args.deterministic_mode:
        from megatron.training.determinism import apply_determinism_to_args

        apply_determinism_to_args(args)

    # Update the printed args to reflect that `apply_query_key_layer_scaling` also controls `attention_softmax_in_fp32`
    if args.apply_query_key_layer_scaling:
        args.attention_softmax_in_fp32 = True

    if args.result_rejected_tracker_filename is not None:
        # Append to passed-in args.iterations_to_skip.
        iterations_to_skip_from_file = RerunStateMachine.get_skipped_iterations_from_tracker_file(
            args.result_rejected_tracker_filename
        )
        args.iterations_to_skip.extend(iterations_to_skip_from_file)

    # emerging optimizer check
    args.use_layer_wise_distributed_optimizer = False
    if args.optimizer not in ('sgd', 'adam'):
        if args.optimizer == 'dist_muon':
            warn_rank_0(
                "optimizer='dist_muon' is deprecated. "
                "Use --optimizer muon --use-distributed-optimizer instead."
            )
            args.optimizer = 'muon'
            args.use_layer_wise_distributed_optimizer = True

        assert not args.use_torch_fsdp2, "Emerging optimizer does not support Torch-FSDP2 for now."
        if args.use_megatron_fsdp:
            # Megatron-FSDP shards the optimizer itself (Muon family: row-sharded Newton-Schulz,
            # megatron/core/optimizer/fsdp_row_exchange.py); checked above for the optimizer
            assert not args.use_layer_wise_distributed_optimizer, (
                "Megatron-FSDP shards the optimizer itself: no layer-wise distributed optimizer"
            )
        else:
            if args.use_distributed_optimizer:
                args.use_layer_wise_distributed_optimizer = True
                args.use_distributed_optimizer = False
            assert args.ckpt_format in ["torch", "torch_dist"], "Emerging optimizer supports torch and torch_dist checkpoint format."

    # Make sure all functionality that requires Gloo process groups is disabled.
    if not args.use_gloo_process_groups:
        if args.use_distributed_optimizer:
            # If using distributed optimizer, must use distributed checkpointing.
            # Legacy checkpointing uses Gloo process groups to collect full distributed
            # optimizer state in the CPU memory of DP rank 0.
            assert args.use_dist_ckpt

            if args.dist_ckpt_optim_fully_reshardable:
                assert not args.distrib_optim_fully_reshardable_mem_efficient, \
                    '--distrib-optim-fully-reshardable-mem-efficient requires -enable-gloo-process-groups'

    if args.fake_process_group:
        assert args.moe_token_dispatcher_type != "flex", "Fake process group is not supported with flex token dispatcher."
        # Disable nan check for fake process group
        args.check_for_nan_in_loss_and_grad = False
        warn_rank_0('check_for_nan_in_loss_and_grad is set to False for fake process group.')
        # Disable gloo process groups for fake process group
        args.use_gloo_process_groups = False
        warn_rank_0('use_gloo_process_groups is set to False for fake process group.')

    # Checkpointing
    if args.ckpt_fully_parallel_save_deprecated and args.rank == 0:
        print('--ckpt-fully-parallel-save flag is deprecated and has no effect.'
              ' Use --no-ckpt-fully-parallel-save to disable parallel save.')
    if (
        args.use_dist_ckpt
        and not args.ckpt_fully_parallel_save
        and args.use_distributed_optimizer
        and args.rank == 0
    ):
        print('Warning: With non-parallel ckpt save and DistributedOptimizer,'
              ' it will be impossible to resume training with different parallelism.'
              ' Consider removing flag --no-ckpt-fully-parallel-save.')
    if args.use_dist_ckpt_deprecated and args.rank == 0:
        print('--use-dist-ckpt is deprecated and has no effect.'
              ' Use --ckpt-format to select the checkpoint format.')
    if args.dist_ckpt_format_deprecated and args.rank == 0:
        print('--dist-ckpt-format is deprecated and has no effect.'
              ' Use --ckpt-format to select the checkpoint format.')

    if args.use_dist_ckpt and args.ckpt_fully_parallel_load:
        if args.ckpt_fully_parallel_load_exchange_algo != "broadcast":
            warn_rank_0(
                "Currently only the 'broadcast' exchange algorithm is supported for fully parallel load. "
                "Other algorithms cannot guarantee numerical stability yet."
            )

    if args.load_main_params_from_ckpt:
        assert args.no_load_optim, '--load-main-params-from-ckpt must be used with --no-load-optim.'

    if args.use_dist_ckpt and args.async_save:
        if not args.use_persistent_ckpt_worker:
            warn_rank_0(
                '--async-save is not supported without --use-persistent-ckpt-worker. '
                'Disabling --async-save.'
            )
            args.async_save = False

    if not args.async_save:
        args.async_strategy = "mcore"

    if args.logits_save_dir is not None:
        assert args.logits_save_top_k is not None, '--logits-save-top-k is required when --logits-save-dir is set.'
        assert args.async_save, (
            '--logits-save-dir requires --async-save (and --use-persistent-ckpt-worker). '
            'Logits are flushed as an async request in the checkpoint queue.'
        )

    if args.freeze_all_layers:
        if args.use_distributed_optimizer:
            warn_rank_0(
                '--freeze-all-layers incompatible with use_distributed_optimizer. Disabling use_distributed_optimizer.'
            )
            args.use_distributed_optimizer = False
        if args.overlap_param_gather:
            warn_rank_0(
                '--freeze-all-layers incompatible with overlap_param_gather. Disabling overlap_param_gather.'
            )
            args.overlap_param_gather = False

    if args.override_ckpt_iteration is not None:
        assert not args.finetune, "Cannot override checkpoint iteration together with finetune flag."

    # Inference args
    if args.inference_batch_times_seqlen_threshold > -1:
        assert args.pipeline_model_parallel_size > 1, \
            "--inference-batch-times-seqlen-threshold requires setting --pipeline-model-parallel-size > 1."
        assert (
            args.cuda_graph_impl == "none"
        ), "Pipeline-parallel microbatched inference is incompatible with CUDA graphs"

    # MoE upcycling check
    if args.moe_use_upcycling:
        assert args.save is not None, "When using upcycling, the --save option must be specified."
        if not args.no_load_optim:
            args.no_load_optim = True
            warn_rank_0('enabling --no-load-optim for upcycling.')
        if not args.no_load_rng:
            args.no_load_rng = True
            warn_rank_0('enabling --no-load-rng for upcycling.')

    # --skip-train checks.
    # In RL inference-only mode, --no-load-optim is user-controlled: it determines whether the
    # optimizer is created (needed for --rl-offload-optimizer-during-inference) or skipped entirely.
    if args.skip_train and not args.perform_rl_step and not args.no_load_optim:
        args.no_load_optim = True
        warn_rank_0('enabling --no-load-optim when skipping training.')
    if args.skip_train and args.perform_rl_step and args.no_load_optim and args.rl_offload_optimizer_during_inference:
        assert False, \
            '--no-load-optim with --skip-train --perform-rl-step skips the optimizer; ' \
            '--rl-offload-optimizer-during-inference is incompatible (no optimizer to offload).'

    # Optimizer CPU offload check
    if args.optimizer_cpu_offload:
        assert args.use_precision_aware_optimizer, (
            "The optimizer cpu offload must be used in conjunction with `--use-precision-aware-optimizer`, "
            "as the hybrid device optimizer reuses the code path of this flag."
        )
        assert not args.fp8_param_gather or args.fp8_recipe == "delayed", (
            "When `--fp8-param-gather` is enabled, the optimizer cpu offload "
            "must be used in conjunction with `--fp8-recipe delayed`."
        )

    if args.non_persistent_ckpt_type == "local":
        assert args.non_persistent_local_ckpt_dir is not None, "Tried to use local checkpointing without specifying --local-ckpt-dir!"
    if args.replication:
        assert args.replication_jump is not None, "--replication requires the value of --replication-jump!"
        assert args.non_persistent_ckpt_type == "local", f"--replication requires args.non_persistent_ckpt_type == 'local', but got: {args.non_persistent_ckpt_type}"
    elif args.replication_jump:
        warn_rank_0("--replication-jump was specified despite not using replication. Ignoring.")
        args.replication_jump = None

    if args.delay_wgrad_compute:
        assert args.transformer_impl == 'transformer_engine', \
            "Delaying wgrad compute is only supported with transformer_engine implementation"
        if args.overlap_grad_reduce:
            assert is_te_min_version("2.8.0"), (
                "overlap_grad_reduce is only supported with TE >= 2.8.0 when enabling delay_wgrad_compute"
            )
            wgrad_in_graph_scope = CudaGraphModule.attn in args.cuda_graph_modules or (
                CudaGraphModule.moe_router in args.cuda_graph_modules
                and args.moe_shared_expert_intermediate_size is not None
                and not args.moe_shared_expert_overlap
            )
            if wgrad_in_graph_scope:
                assert is_te_min_version(
                    "2.12.0"
                ), "CUDA graph with delay_wgrad_compute requires TE version >= 2.12.0."
                assert args.gradient_accumulation_fusion, (
                    'CUDA graph with delay_wgrad_compute requires gradient_accumulation_fusion '
                    'to be enabled. This is because the default gradient accumulation does not '
                    'use static memory addresses, which breaks CUDA graph requirements.'
                )
                if CudaGraphModule.attn in args.cuda_graph_modules:
                    assert (
                        not args.add_bias_linear and not args.add_qkv_bias
                    ), "CUDA graph with delay_wgrad_compute doesn't support attn bias for now."

        if not args.gradient_accumulation_fusion:
            assert is_te_min_version("2.7.0"), (
                "disabling gradient_accumulation_fusion is only supported with TE >= 2.7.0 "
                "when enabling delay_wgrad_compute"
            )

    if args.fine_grained_activation_offloading:
        assert args.transformer_impl == 'transformer_engine', \
            "Fine-grained activation offloading is only supported with transformer_engine implementation"
        if is_te_min_version("2.10.0"):
            assert os.getenv("NVTE_CPU_OFFLOAD_V1", "0") == "1", \
                "For fine-grained activation offloading with TE >= 2.10.0, NVTE_CPU_OFFLOAD_V1 should be set to 1 to avoid offloading weights."

    if args.mtp_num_layers:
        # MTP is compatible with position embedding types that use position_ids.
        supported_position_types = ["learned_absolute", "rope", "mrope", "none"]
        assert args.position_embedding_type in supported_position_types, (
            f"Multi-Token Prediction (MTP) is not supported with '{args.position_embedding_type}' position embedding type. "
            f"The supported position embedding types are: {', '.join(supported_position_types)}."
        )

    if args.cpu_offloading_num_layers > 0:
        args.cpu_offloading = True

    # CUDA Graphs
    if args.cuda_graph_impl != "none":
        if (
            "transformer_engine" in (args.transformer_impl, args.cuda_graph_impl)
            and not args.te_rng_tracker
        ):
            args.te_rng_tracker = True
            warn_rank_0("te_rng_tracker is not enabled, enabling it for CUDA graphs.", args.rank)
        if args.cuda_graph_impl == "transformer_engine":
            assert (
                "expandable_segments:True" not in os.getenv("PYTORCH_CUDA_ALLOC_CONF", "")
                or os.getenv("NCCL_GRAPH_REGISTER", "") == "0"
            ), (
                "Setting NCCL_GRAPH_REGISTER=0 to avoid illegal memory access when using "
                "CUDA Graph with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True."
            )
    assert not (
        args.cuda_graph_impl == "full_iteration" and args.cuda_graph_modules
    ), '--cuda-graph-modules must be empty when --cuda-graph-impl=full_iteration.'

    if args.multi_latent_attention:
        assert not args.group_query_attention, "Group query attention is mutually exclusive with multi latent attention."

    if args.mla_down_proj_fusion:
        assert args.multi_latent_attention, "--mla-down-proj-fusion requires --multi-latent-attention"

    # MoE latent projections
    if args.moe_latent_size is not None:
        assert args.moe_latent_size > 0, "MoE latent projection dimension has to be greater than zero."
        assert args.num_experts is not None, "MoE latent projections are applicable only for MoE models."

    # Print arguments.
    _print_args("arguments", args)

    return args


def _print_args(title, args):
    """Print arguments."""
    from megatron.training.utils import is_rank0
    if is_rank0():
        print(f'------------------------ {title} ------------------------', flush=True)
        str_list = []
        for arg in vars(args):
            dots = '.' * (48 - len(arg))
            str_list.append('  {} {} {}'.format(arg, dots, getattr(args, arg)))
        for arg in sorted(str_list, key=lambda x: x.lower()):
            print(arg, flush=True)
        print(f'-------------------- end of {title} ---------------------', flush=True)


def _check_arg_is_not_none(args, arg):
    assert getattr(args, arg) is not None, '{} argument is None'.format(arg)


def _add_transformer_engine_args(parser):
    group = parser.add_argument_group(title='Transformer-Engine')

    # FP4 related arguments
    group.add_argument('--fp4-param-gather', action='store_true',
                       help='Keep the compute param in fp4 (do not use any other intermediate '
                            'dtype) and perform the param all-gather in fp4.')
    # FP8 related arguments
    group.add_argument('--fp8-param-gather', action='store_true',
                       help='Keep the compute param in fp8 (do not use any other intermediate '
                            'dtype) and perform the param all-gather in fp8.')
    # TE precision config file
    group.add_argument('--te-precision-config-file', default=None,
                       help='Configuration file to select per-module precision overrides. '
                       'See TransformerEngineMixedPrecision.md')
    return parser

def _add_inference_args(parser):
    group = parser.add_argument_group(title='inference')

    group.add_argument('--inference-batch-times-seqlen-threshold',
                       type=int, default=-1,
                       help='If (batch-size * sequence-length) is smaller than this threshold'
                       'then batches will not be split up for pipelining.'
                       'Requires setting --pipeline-model-parallel-size > 1.'
                       'Setting this to -1 indicates that batch pipelining is not used.')
    group.add_argument('--max-tokens-to-oom',
                       type=int, default=12000,
                       help='Maximum number of tokens during inference'
                       'tokens here is # in prompt + # to generate'
                       'Allows us to throw an error before OOM crashes server')
    group.add_argument('--output-bert-embeddings', action='store_true',
                       help='Output Bert embeddings (via mean pooling) from '
                       'model, rather than its binary head output or entire '
                       'hidden batch.')
    group.add_argument('--bert-embedder-type', default="megatron",
                       choices=["megatron", "huggingface"],
                       help='Select either Megatron or Huggingface as the '
                       'Bert embedder.')
    group.add_argument('--cuda-graph-scope', nargs='+', type=_parse_cuda_graph_modules_arg,
                       default=None, dest='cuda_graph_scope_deprecated',
                       help=argparse.SUPPRESS)  # hidden; use --cuda-graph-modules instead
    group.add_argument('--cuda-graph-modules', nargs='+', type=_parse_cuda_graph_modules_arg, default=[],
                       help='Selects training capture coverage within per-layer CUDA graphs '
                       '(local and transformer_engine implementations). '
                       'Valid values are "attn", "mlp", "moe", "moe_router", "moe_preprocess", and "mamba": '
                       '"attn": captures operations in TransformerLayer._forward_attention(). '
                       '"mlp": captures operations in TransformerLayer._forward_mlp() for a dense layer. '
                       '"moe": captures operations in TransformerLayer._forward_mlp() for a MoE layer. '
                       '"moe_router": captures operations in TransformerLayer._forward_mlp() up to MoELayer.router(), '
                       'including the shared experts if they are not overlapped with EP comm. '
                       '"moe_preprocess": captures operations in MoELayer.preprocess(). Must be used together with "moe_router". '
                       '"mamba": captures the mamba layer. '
                       'An empty list means capturing the whole Transformer layer. '
                       'This field is meaningless when --cuda-graph-impl=full_iteration and must be empty. '
                       'Backward compatibility: "full" is deprecated but kept for backward compatibility; '
                       'it is transformed to an empty list in validate_args. The deprecated values '
                       '"full_iteration" and "full_iteration_inference" are also accepted and migrated '
                       'to the new API in validate_args.')
    group.add_argument('--use-legacy-static-engine', action='store_true', default=False,
                       help='Use legacy static engine. (Current static engine uses dynamic engine under the hood)',
                       dest='use_legacy_static_engine')
    group.add_argument('--inference-max-requests', type=int, default=8,
                       help='Maximum number of requests for inference.',
                       dest='inference_max_requests')
    group.add_argument('--inference-max-seq-length', type=int, default=2560,
                       help='Maximum sequence length expected for inference (prefill + decode).',
                       dest='inference_max_seq_length')
    group.add_argument('--inference-dynamic-batching',
                       action='store_true', default=False,
                       help='Enable dynamic batching mode.')
    group.add_argument('--inference-dynamic-batching-buffer-size-gb',
                       type=float, default=40.,
                       help='Amount of on-GPU memory allocated for the KV cache. '
                       'The total amount of memory allocated for the KV cache '
                       '(CPU + GPU memory) depends on the value set for the '
                       'unified virtual memory (UVM) level (via '
                       '`--inference-dynamic-batching-unified-memory-level`).'
                       'If the UVM level is 0, then only GPU memory is used and '
                       'the total memory equals `buffer_size_gb`. If the UVM '
                       'level is 1, then additional memory is utilized on the '
                       'CPU and the total memory equals `buffer_size_gb + '
                       'paused_buffer_size_gb`.')
    group.add_argument('--inference-dynamic-batching-paused-buffer-size-gb',
                       type=float, default=None,
                       help='Amount of memory reserved for paused requests in '
                       'the dynamic inference context. Active requests are '
                       'paused when there are not enough active blocks available '
                       'to continue generating a request.')
    group.add_argument('--inference-dynamic-batching-mamba-memory-ratio', type=float, default=None,
                       help='Percentage of memory buffer to allocate for Mamba states. '
                       'If not specified, allocates Mamba state tensors for each KV cache block. '
                       'Only used for hybrid models.')
    group.add_argument('--inference-dynamic-batching-block-size',
                       type=int, default=256,
                       help='KV cache block size. '
                       'It should be a multiple of 256')
    group.add_argument('--inference-dynamic-batching-max-requests',
                       type=int, default=None,
                       help='Override the inference context\'s `max_requests`. '
                       'By default, `max_requests` is set to the number of '
                       'blocks in the context\'s memory buffer.')
    group.add_argument('--inference-dynamic-batching-max-tokens',
                       type=int, default=None,
                       help='Override the inference context\'s default `max_tokens`.')
    group.add_argument('--inference-dynamic-batching-num-cuda-graphs',
                       type=int, default=16,
                       help='Maximum number of cuda graphs to capture, where the '
                       'cuda graph batch sizes range from 1 to `max_requests`. '
                       '(See `dynamic_context.py` for details on how '
                       '`max_requests` is computed). Due to rounding, the actual '
                       'number of cuda graphs may not equal this argument.'
                       'The user can also pass -1, in which case we automatically determine the number of graphs ' \
                       'to capture based on the `max_requests`.')
    group.add_argument('--inference-dynamic-batching-track-paused-request-events',
                       action='store_true',
                       help='Track paused request ids by adding \'paused\' events '
                       'to each request\'s event history. This has a very minor '
                       'impact on latency.')
    group.add_argument('--inference-dynamic-batching-track-generated-token-events',
                       action='store_true',
                       help='Track per-token events with timestamps for each generated token. '
                       'When enabled, each generated token creates a GENERATED_TOKEN event '
                       'with a timestamp, useful for per-token latency analysis.')
    group.add_argument('--decode-only-cuda-graphs',
                       action='store_true', default=False,
                       help='Only use cuda graphs for decode-only steps, not prefill and mixed steps.')
    group.add_argument('--inference-cuda-graph-all-prefills',
                       action='store_true', default=False,
                       help='Extend prefill/mixed CUDA graph capture up to `max_tokens`. '
                       'By default, all graphs are limited by the decode limit of '
                       '`max_requests * (num_speculative_tokens + 1)`.')
    group.add_argument('--inference-cuda-graph-max-tokens', type=int, default=512,
                       dest='inference_cuda_graph_max_tokens',
                       help='Token ceiling for the largest captured prefill/mixed CUDA '
                       'graph (default: 512). Clamped to at least the decode limit '
                       '`max_requests * (num_speculative_tokens + 1)` and at most '
                       '`max_tokens`. Ignored when --inference-cuda-graph-all-prefills '
                       'is set (which extends capture to the full `max_tokens`).')
    group.add_argument('--inference-dynamic-batching-unified-memory-level',
                       type=int, default=0, choices=[0, 1],
                       help='Set unified memory usage within the dynamic '
                       'inference context. The levels are: 0) no unified memory, '
                       '1) allocate `memory_buffer` in unified memory. '
                       'Eventually, additional levels will be included to '
                       'control other tensors within the context.')
    group.add_argument('--enable-chunked-prefill', dest='enable_chunked_prefill',
                       action='store_true', default=False,
                       help="Enable chunked prefill (disabled by default)")
    group.add_argument('--num-speculative-tokens', type=int, default=0,
                       help='Number of speculative tokens generated during decode')
    group.add_argument('--inference-dynamic-batching-prefix-caching',
                       dest='inference_dynamic_batching_enable_prefix_caching',
                       action=argparse.BooleanOptionalAction,
                       default=False,
                       help='Enable/disable prefix caching for dynamic batching inference. '
                       'When disabled, KV cache blocks cannot be shared between '
                       'requests with identical prompt prefixes.')
    group.add_argument('--inference-dynamic-batching-prefix-caching-eviction-policy',
                       type=str, default='ref_zero',
                       choices=['ref_zero', 'lru'],
                       dest='inference_dynamic_batching_prefix_caching_eviction_policy',
                       help='Eviction policy for prefix caching blocks. '
                       '"ref_zero" (default) immediately returns blocks to the '
                       'free pool when ref_count hits 0. "lru" keeps blocks '
                       'cached and evicts via LRU only when space is needed.')
    group.add_argument('--inference-dynamic-batching-prefix-caching-coordinator-policy',
                       type=str, default='load_balanced',
                       choices=['longest_prefix', 'first_prefix_block', 'load_balanced'],
                       dest='inference_dynamic_batching_prefix_caching_coordinator_policy',
                       help='Coordinator routing policy for prefix caching. '
                       '"load_balanced" (default) routes to the rank with the fewest '
                       'in-flight requests, ignoring prefix affinity. '
                       '"first_prefix_block" routes based on the first block hash only. '
                       '"longest_prefix" routes to the rank with the longest matching '
                       'prefix. "first_prefix_block" and "longest_prefix" both combine '
                       'prefix affinity with load balancing and fall back to '
                       'load-balanced routing when prefix caching is disabled or no '
                       'prefix match exists.')
    group.add_argument('--inference-dynamic-batching-prefix-caching-routing-alpha',
                       type=float, default=0.5,
                       dest='inference_dynamic_batching_prefix_caching_routing_alpha',
                       help='Weight for prefix-aware routing score: '
                       'score = alpha * match + (1 - alpha) * normalized_load. '
                       'Higher alpha favors prefix cache hits; lower alpha '
                       'favors load balance. Default: 0.5.')
    group.add_argument('--inference-dynamic-batching-prefix-caching-mamba-gb',
                       type=float, default=None,
                       dest='inference_dynamic_batching_prefix_caching_mamba_gb',
                       help='GPU memory budget (in GB) for the Mamba state cache '
                       'used by prefix caching on hybrid models. When set, Mamba '
                       'states at block boundaries are cached for reuse. This budget '
                       'covers both the durable cache (the ssm_states/conv_states '
                       'slots reused across requests) and the per-step extraction '
                       'scratch (the intermediate_ssm_out/intermediate_conv_out '
                       'buffers, sized to min(ceil(max_tokens / block_size), '
                       '3 * max_requests) slots); the scratch is reserved first, so a '
                       'smaller max_tokens (or max_requests) shrinks the scratch and '
                       'leaves more durable slots.')
    group.add_argument('--inference-dynamic-batching-cuda-graph-mixed-prefill-count',
                       type=int, default=16,
                       help='Number of mixed prefill requests to capture in a cuda graph.')
    group.add_argument('--inference-dynamic-batching-cuda-graph-sizing-distribution',
                       type=str, default='exponential',
                       choices=['exponential', 'linear'],
                       dest='inference_dynamic_batching_cuda_graph_sizing_distribution',
                       help='Spacing of CUDA graph token counts. "exponential" (default) '
                            'halves from cuda_graph_max_tokens down to tp_size, giving a '
                            'log-spaced distribution with bounded relative padding. '
                            '"linear" uses varying linear strides across the range.')
    group.add_argument('--inference-dynamic-batching-sampling-backend',
                       type=str, default='torch',
                       choices=['torch', 'flashinfer'],
                       help='Which sampling kernels to use during inference. '
                            'Falls back to "torch" with a warning if "flashinfer" '
                            'is requested but the package is not installed.')
    group.add_argument('--use-same-sampling-seed-across-dp-ranks',
                       action='store_false', dest='offset_sampling_seed_by_dp_rank',
                       default=True,
                       help='Use the same inference sampling seed on every data-parallel rank. '
                            '--deterministic-mode also uses the same seed on every DP rank.')
    group.add_argument('--inference-dynamic-batching-async-sched-mode',
                       type=str, default='legacy',
                       choices=['legacy', 'async'],
                       help='Async scheduling mode for dynamic batching. '
                            '"legacy" (default) preserves the existing resolve-before-prepare '
                            'path. "async" overlaps asynchronous scheduling phases by reordering '
                            'them to prepare-before-resolve.')
    group.add_argument('--inference-dynamic-batching-logprobs-mode',
                       type=str, default='raw_logprobs',
                       choices=['raw_logprobs', 'processed_logprobs'],
                       help='How returned inference log-probs are computed engine-wide. '
                            '"raw_logprobs" (default) uses the unmodified model logits; '
                            '"processed_logprobs" uses temperature and filters by top-k/top-p.')
    group.add_argument('--inference-logging-step-interval', type=int, default=0,
                       help='Step interval for logging inference metrics. '
                            'Default to 0 to disable inference logging.')
    group.add_argument('--inference-text-gen-server-logging', action=argparse.BooleanOptionalAction,
                       required=False, default=False,
                       help='Enable per-request logging in the inference text generation server.')
    group.add_argument('--inference-wandb-logging', action=argparse.BooleanOptionalAction,
                       required=False, default=False, help='Enable inference wandb logging.')
    group.add_argument("--inference-coordinator-port", type=int,
                       help="This port will be used to setup the inference coordinator on node-0")
    group.add_argument('--mamba-inference-conv-states-dtype', type=str,
                       choices=['bf16', 'fp16', 'fp32'], default='bf16',
                       help='Dtype for the Mamba inference conv states tensor')
    group.add_argument('--mamba-inference-ssm-states-dtype', type=str,
                       choices=['bf16', 'fp16', 'fp32'], default='bf16',
                       help='Dtype for the Mamba inference SSM states tensor')
    group.add_argument('--inference-use-synchronous-zmq-collectives', action=argparse.BooleanOptionalAction,
                       required=False, default=False, help='Use synchronous ZMQ collectives for inference. Helps in reducing performance variability for MoEs.')
    group.add_argument('--inference-disable-ep-consensus', action=argparse.BooleanOptionalAction,
                       required=False, default=False,
                       help='Skip the EP-group consensus all-reduce in the inference engine control loop and step on local state only. '
                            'Pause/unpause take effect as soon as the signal is delivered to a rank. '
                            'Only safe when EP coordination is not required (e.g. ep_world_size == 1).')
    group.add_argument('--inference-shards', type=str, default=None, metavar='SPEC',
                       help='Partition the world into independent inference models, each with '
                            'its own parallelism, e.g. "tp=2,role=prefill+tp=1,dp=2,role=decode". '
                            'Shards are separated by "+" or ";"; per-shard keys are '
                            'tp,pp,ep,expt_tp,dp (each defaults to 1) and must partition the full '
                            'world. Tagging shards role=prefill|decode enables disaggregated '
                            'inference (prefill hands KV to the decode pool); a dp>1 decode shard '
                            'is several independent decode instances.')
    return parser


def _add_network_size_args(parser):
    exclude = [
        # cannot provide callables over CLI
        "timers",
        "finalize_model_grads_func",
        "grad_scale_func",
        "moe_grad_scale_func",
        "mtp_grad_scale_func",
        "no_sync_func",
        "grad_sync_func",
        "param_sync_func",
        "_cpu_offloading_context",
        "init_method",
        "output_layer_init_method",
        "embedding_init_method",
        "activation_func",
        "experimental_attention_variant_loss_scale_func",
        # types affect docstring
        "pipeline_model_parallel_layout",
        "window_size",
        "window_attn_skip_freq",
        "no_rope_freq",
        "moe_layer_freq",
        "linear_attention_freq",
        "moe_router_load_balancing_type",
        "moe_aux_loss_coeff",
        "cp_comm_type",
        "cuda_graph_modules",
        "cuda_graph_scope",  # deprecated alias; handled manually by --cuda-graph-scope flag
        # no CLI argument exists for these
        "virtual_pipeline_model_parallel_size",
        "params_dtype",
        "enable_autocast",
        "autocast_dtype",
        "num_microbatches_with_partial_activation_checkpoints",
        "tp_comm_overlap_disable_qkv",
        "tp_comm_overlap_disable_fc1",
        "pipeline_dtype",
        "variable_seq_lengths",
        "batch_p2p_comm",
        "batch_p2p_sync",
        "deallocate_pipeline_outputs",
        "cpu_offloading",
        "cpu_offloading_activations",
        "cpu_offloading_weights",
        "cpu_offloading_double_buffering",
        "num_layers_in_first_pipeline_stage",
        "num_layers_in_last_pipeline_stage",
        "softmax_scale",
        "gated_linear_unit",
        "bias_activation_fusion",
        "activation_func_fp8_input_store",
        "test_mode",
        "memory_efficient_layer_norm",
        "fused_single_qkv_rope",
        "fp8_dot_product_attention",
        "fp8_multi_head_attention",
        "tp_only_amax_red",
        "use_kitchen",
        "moe_token_dropping",
        "cuda_graph_use_single_mempool",
        "cuda_graph_retain_backward_graph",
        "disable_parameter_transpose_cache",
        "inference_sampling_seed",
        "use_inference_optimized_layers",
        "heterogeneous_block_specs",
        "hetereogenous_dist_checkpoint",
        "quant_recipe",
        # deprecated and no CLI arg exists
        "tp_comm_atomic_ag",
        "tp_comm_atomic_rs",
        "moe_router_topk_limited_devices",
        # already generated by another config
        "inference_rng_tracker",
        "use_te_rng_tracker",
        "log_max_attention_logit",
        "barrier_with_L1_time",
        # args uses same var with a different name
        "num_moe_experts",
        "fp8_param",
        "fp4_param",
        # incompatible defaults in dataclass
        "gradient_accumulation_fusion",
        "overlap_p2p_comm",
        "attention_softmax_in_fp32",
        "masked_softmax_fusion",
        "persist_layer_norm",
        "bias_dropout_fusion",
        "apply_rope_fusion",
        "mamba_training_ssm_states_dtype",
        # internal/derived: controlled only via --tensor-parallel-num-weight-shards
        "gtp_weight_remat_size",
        # internal/derived: controlled only via --expert-tensor-parallel-num-weight-shards
        "expert_gtp_weight_remat_size",
    ]
    transformer_factory = ArgumentGroupFactory(TransformerConfig, exclude=exclude)
    transformer_group = transformer_factory.build_group(parser, "transformer configuration")

    group = parser.add_argument_group(title='network size')

    group.add_argument('--encoder-num-layers', type=int, default=None,
                       help='Number of encoder transformer layers.')
    group.add_argument('--decoder-num-layers', type=int, default=None,
                       help='Number of decoder transformer layers.')
    group.add_argument('--group-query-attention', action='store_true',
                          help='Use group-query attention.')
    group.add_argument('--window-size', type=tuple_type, default=None,
                       help='Window size for window attention. If not provided, '
                            'window attention will be disabled.')
    group.add_argument('--window-attn-skip-freq', type=moe_freq_type, default=None,
                       help='Frequency of layers to skip window attention. Accepts either: '
                            '- An integer N: Represents a (N-1):1 ratio, meaning one full attention layer '
                            'after (N-1) SWA layers. '
                            '- A string containing a Python list expression that defines a custom pattern, '
                            'e.g.: "[1,1,1,0]*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0] '
                            'where 1 indicates SWA and 0 indicates full attention. ')
    group.add_argument('--max-position-embeddings', type=int, default=None,
                       help='Maximum number of position embeddings to use. '
                       'This is the size of position embedding.')
    group.add_argument('--position-embedding-type', type=str, default='learned_absolute',
                        choices=['learned_absolute', 'rope', 'yarn', 'mrope', 'relative', 'none'],
                        help='Position embedding type.')
    group.add_argument('--yarn-original-max-position-embeddings', type=int, default=None,
                       help='Original maximum position embeddings for YaRN RoPE frequency correction.')
    group.add_argument('--yarn-beta-fast', type=float, default=None,
                       help='Beta fast for YaRN RoPE frequency correction.')
    group.add_argument('--yarn-beta-slow', type=float, default=None,
                       help='Beta slow for YaRN RoPE frequency correction.')
    group.add_argument('--yarn-correction-range-round-to-int', action='store_true', default=None,
                       help='Round YaRN correction range endpoints to integers.')
    group.add_argument('--no-yarn-correction-range-round-to-int', action='store_false',
                       dest='yarn_correction_range_round_to_int',
                       help='Do not round YaRN correction range endpoints to integers.')
    group.add_argument('--relative-attention-num-buckets', type=int, default=32,
                        help='Number of buckets for relative position embeddings.')
    group.add_argument('--relative-attention-max-distance', type=int, default=128,
                        help='Maximum distance for relative position embeddings calculation.')
    group.add_argument('--use-rotary-position-embeddings', action='store_true',
                       help='Use rotary positional embeddings or not. '
                       'Deprecated: use --position-embedding-type')
    group.add_argument('--rotary-base', type=int, default=10000,
                       help='Base to use for rotary positional embeddings, default 10000')
    group.add_argument('--rotary-percent', type=float, default=1.0,
                       help='Percent of rotary dimension to use, default 100%%')
    group.add_argument('--rotary-seq-len-interpolation-factor', type=int, default=None,
                       help='Sequence length interpolation factor for rotary embeddings.')
    group.add_argument('--use-rope-scaling', action='store_true',
                       help='Apply rope scaling as used in llama3.x')
    group.add_argument('--rope-scaling-factor', type=float, default=8.0,
                       help='Rope scaling factor in llama3.x models')
    group.add_argument('--no-rope-freq', type=no_rope_freq_type, default=None,
                       help='Controls which layers to skip performing Rotary Position Embedding. Accepts either: '
                            '- An integer N: Represents a 1:N ratio, meaning RoPE is skipped every N-1 layers. '
                            '- A string containing a Python list expression that defines a custom pattern, e.g.: '
                            '"([0]*3+[1]*1)*3" evaluates to [0,0,0,1,0,0,0,1,0,0,0,1] '
                            'where 1 indicates no-rope layer. This patten is equivalent to --no-rope-freq=4.'
                            'By default this is disabled and set to None, indicating RoPE will be performed'
                            'on every layer.'
                       )
    group.add_argument('--no-position-embedding',
                       action='store_false',
                       help='Disable position embedding. Deprecated: use --position-embedding-type',
                       dest='add_position_embedding')
    group.add_argument('--make-vocab-size-divisible-by', type=int, default=128,
                       help='Pad the vocab size to be divisible by this value.'
                       'This is added for computational efficieny reasons.')
    group.add_argument('--openai-gelu', action='store_true',
                       help='Use OpenAIs GeLU implementation. This option'
                       'should not be used unless for backward compatibility'
                       'reasons.')
    group.add_argument('--squared-relu', action='store_true',
                       help='Use squared relu activation instead of default gelu')
    group.add_argument('--swiglu', action='store_true',
                       help='Use gated linear units and SiLU activation instead of default gelu')
    group.add_argument('--quick-geglu', action='store_true',
                       help='Use quick geglu activation instead of default gelu')
    group.add_argument('--onnx-safe', type=bool, required=False,
                       help='Use workarounds for known problems with '
                       'Torch ONNX exporter')
    group.add_argument('--bert-no-binary-head', action='store_false',
                       help='Disable BERT binary head.',
                       dest='bert_binary_head')
    group.add_argument('--untie-embeddings-and-output-weights', action='store_true',
                       help='Untie embeddings and output weights.')
    return parser

def _add_straggler_detector_args(parser):
    from megatron.training.config import StragglerDetectionConfig

    straggler_factory = ArgumentGroupFactory(StragglerDetectionConfig)
    group = straggler_factory.build_group(parser, "straggler")

    return parser

def _add_workload_inspector_server_args(parser):
    group = parser.add_argument_group(title='workload inspector')
    group.add_argument('--run-workload-inspector-server', action='store_true',
                       help='If set, enables workload inspector server for on-demand profiling.')
    return parser

def _add_inprocess_restart_args(parser):
    group = parser.add_argument_group(title='In-process restart')

    group.add_argument('--inprocess-restart', action='store_true',
                       help='Enables in-process restart.')

    group.add_argument('--inprocess-max-iterations', default=None, type=int,
                       help='Maximum number of in-process restart iterations.')
    group.add_argument('--inprocess-monitor-thread-interval', default=1.0, type=float,
                       help='Monitoring interval (in seconds) for the monitoring thread.')
    group.add_argument('--inprocess-monitor-process-interval', default=1.0, type=float,
                       help='Monitoring interval (in seconds) for the monitoring process.')
    group.add_argument('--inprocess-progress-watchdog-interval', default=1.0, type=float,
                       help='Interval (in seconds) for automatic progress watchdog timestamp '
                       'updates.')
    group.add_argument('--inprocess-heartbeat-interval', default=30, type=float,
                       help='Monitoring interval (in seconds) for detecting unresponsive ranks.')

    group.add_argument('--inprocess-soft-timeout', default=60, type=float,
                       help='Soft progress timeout (in seconds).')
    group.add_argument('--inprocess-hard-timeout', default=90, type=float,
                       help='Hard progress timeout (in seconds).')
    group.add_argument('--inprocess-heartbeat-timeout', default=60, type=float,
                       help='Timeout (in seconds) for a missing rank detection heartbeat.')

    group.add_argument('--inprocess-barrier-timeout', default=120, type=float,
                       help='Timeout (in seconds) for internal distributed barrier')
    group.add_argument('--inprocess-completion-timeout', default=120, type=float,
                       help='Timeout (in seconds) for barrier on completion on all ranks')

    group.add_argument('--inprocess-last-call-wait', default=1, type=float,
                       help='Time interval (in seconds) for other ranks to report concurrent '
                       'terminal failures.')
    group.add_argument('--inprocess-termination-grace-time', default=1, type=float,
                       help='Interval (in seconds) between SIGTERM and SIGKILL issued on hard '
                       'timeout')

    group.add_argument('--inprocess-granularity', default='node', type=str,
                       choices=['node', 'rank'],
                       help='Granularity for in-process restart.')
    group.add_argument('--inprocess-active-world-size',
                       default=int(os.getenv('WORLD_SIZE', '1')), type=int,
                       help='The number of ranks initially executing the workload. '
                       'The remaining ranks from the allocation are set aside '
                       'as warm reserve.')
    group.add_argument('--inprocess-empty-cuda-cache', action='store_true',
                       help='Release all unoccupied cached GPU memory on every in-process restart.')
    return parser

def _add_one_logger_args(parser):
    group = parser.add_argument_group(title='one logger')
    group.add_argument('--no-one-logger', action='store_false',
                       help='If set, disable using one_logger to track E2E metrics'
                       'Note that one_logger is an internal tool and not '
                       'available externally. For installation, please go to '
                       'https://confluence.nvidia.com/display/MLWFO/Package+Repositories'
                       'for more details',
                       dest='enable_one_logger')
    group.add_argument('--one-logger-project', type=str, default='megatron-lm',
                       help='The one-logger project name. Will ignore if '
                       '--no-one-logger is set')
    group.add_argument('--one-logger-run-name', type=str, default=None,
                       help='The one-logger run name displayed. Will ignore if '
                       '--no-one-logger is set')
    group.add_argument('--one-logger-async', action='store_true',
                       help='If set, forces one_logger to use async mode.')
    group.add_argument('--app-tag-run-name', type=str, default=None,
                       help='Jobs belonging to same training run, suppose to '
                       'have the same name. It will be used to track progress of '
                       'a training done over multiple different jobs')
    group.add_argument('--app-tag-run-version', type=str, default='0.0.0',
                       help='The version of the training of which current job is '
                       'part of. It will be used to track the changes in the '
                       'application side which might change the performance '
                       'baseline')
    return parser


def _add_ft_package_args(parser):
    group = parser.add_argument_group(title='ft_package')
    group.add_argument('--enable-ft-package', action='store_true',
                       help='If set, Fault Tolerance package is enabled. '
                       'Note: This feature is for Nvidia internal use only.')
    group.add_argument('--calc-ft-timeouts', action='store_true',
                       help='If set, FT package will try to automatically compute the timeouts. '
                       'Note: This feature is for Nvidia internal use only.')
    group.add_argument('--ft-num-warmup-iters', type=int, default=5,
                       help='Number of warmup iterations before monitoring step section and '
                       'out-of-section timeouts. The first N iterations are excluded from '
                       'timeout monitoring as they can be significantly slower than steady-state. '
                       'Default: 5. Note: This feature is for Nvidia internal use only.')
    return parser


def _add_logging_args(parser):
    from megatron.training.config import LoggerConfig

    log_factory = ArgumentGroupFactory(LoggerConfig, exclude = ["log_throughput_to_tensorboard", "throughput_window_size", "memory_keys", "log_l2_norm_grad_to_tensorboard", "log_runtime_to_tensorboard", "runtime_time_unit", "filter_warnings", "modules_to_filter", "set_level_for_all_loggers", "save_config_filepath"])
    group = log_factory.build_group(parser, title="logging")

    return parser


def _add_diagnostics_args(parser):
    """Opt-in per-layer training diagnostics (see megatron/training/diagnostics.py).

    All of these are OFF by default and cost nothing when off. They exist for
    long runs, where a degradation has to be localised in TIME (which iteration)
    and in DEPTH (which layer) and checkpoints are too coarse to do either.
    """
    group = parser.add_argument_group(title='diagnostics')

    group.add_argument('--diagnostics-interval', type=int, default=0,
                       help='Collect per-layer diagnostics every N iterations. '
                            '0 disables all of the --diag-* collectors below. '
                            'The activation collector is the only expensive one; '
                            '100 keeps its amortised cost under a thousandth of step time.')
    group.add_argument('--diag-nonfinite', action='store_true',
                       help='Scan every weight and gradient for NaN/Inf and print the '
                            'offending parameter names. Unlike '
                            '--check-for-nan-in-loss-and-grad this localises the '
                            'problem instead of only aborting on it.')
    group.add_argument('--gc-before-save', action='store_true',
                       help='Run gc.collect() and malloc_trim(0) immediately before every checkpoint '
                            'save (persistent and non-persistent), so the save allocates on top of a '
                            'smaller host footprint (megatron/training/host_gc.py). The v4b main run '
                            'was OOM-killed by the host kernel at 1000-step saves. Off by default; '
                            'costs a few seconds per save.')
    group.add_argument('--gc-before-val', action='store_true',
                       help='Run gc.collect() and malloc_trim(0) before validation, which allocates '
                            'on top of the training footprint. Off by default.')
    group.add_argument('--nan-trace', action='store_true',
                       help='On a NaN loss, name the first module whose output went non-finite: '
                            'print the bad module outputs in reverse (loss -> input), the origin in '
                            'forward order, and a reverse scan of the parameters (see '
                            'megatron/training/nan_trace.py). Counting hooks only, no retained '
                            'references, so autograd retention and host memory are unchanged. '
                            'Unlike --diag-nonfinite, which scans weights and gradients at the '
                            'diagnostics interval, this reports at the moment of failure and '
                            'includes the activations of the failing rank.')
    group.add_argument('--nan-watch', action='store_true',
                       help='Watch every decoder layer (and its direct children, see '
                            '--nan-watch-depth) for non-finite outputs on the device, without a host '
                            'sync: each output is summed into its own fp32 slot, and the slots are only '
                            'read when a rank\'s loss is NaN, which then names the first non-finite '
                            'module in forward order (megatron/training/nan_watch.py). Unlike '
                            '--nan-trace it sees inside recomputed layers.')
    group.add_argument('--nan-watch-capture-dir', type=str, default=None,
                       help='With --nan-watch: after a NaN loss, the in-place rerun of the step '
                            '(--rerun-mode retry_transient) saves the origin module\'s and its direct '
                            'children\'s inputs, outputs and gathered parameters on the failing rank '
                            'to this directory (nan_capture_r<rank>_f<forward>.pt, one per job), for an '
                            'offline replay of the exact failing computation.')
    group.add_argument('--nan-watch-depth', type=int, default=1,
                       help='Module depth below a decoder layer that --nan-watch covers (0: the layers '
                            'only; 1: also their direct children; each level adds kernels).')
    group.add_argument('--diag-norm-gains', action='store_true',
                       help='Log mean/std/min/max of every RMSNorm/LayerNorm gain, per '
                            'layer. Norm gains get wd_mult=0 by default, so nothing '
                            'opposes their drift; if they do go extreme the levers are '
                            '--residual-norm-wd-mult / --qk-layernorm-wd-mult or '
                            'zero-centred RMSNorm.')
    group.add_argument('--diag-layer-grad-norms', action='store_true',
                       help='Log the L2 gradient norm of every transformer layer '
                            'separately, plus embedding/output_layer. Exposes the '
                            'early-vs-late layer asymmetry that the single global '
                            'grad norm averages away.')
    group.add_argument('--diag-activations', action='store_true',
                       help='Log the RMSNorm denominator sqrt(mean(x^2)) and the mean of '
                            'the input to every norm, plus a non-finite count, from the '
                            'first microbatch of a diagnostic iteration. This is the one '
                            'collector with a real cost (bandwidth-bound, ~20 GB of reads '
                            'for a 64-layer 32B model).')
    group.add_argument('--diag-clip-events', action='store_true',
                       help='Track gradient-clipping events on EVERY step (a streak can '
                            'only be counted that way) and report the streak length, the '
                            'fired fraction, the smallest clip coefficient and the '
                            'mean/min/max of the pre-clip total norm -- the clip '
                            'denominator -- over the logging interval. Free, and '
                            'independent of --diagnostics-interval.')
    group.add_argument('--diag-weight-stats', action='store_true',
                       help='Log min/max/mean/rms of every linear_qkv / linear_proj / '
                            'linear_fc1 / linear_fc2 weight matrix per layer, plus the '
                            'embedding and output layer. One pass over the local weight '
                            'shards and three small all-reduces over the model-parallel '
                            'group on a diagnostic iteration.')
    group.add_argument('--diag-fp8-meta', action='store_true',
                       help='Log the FP8 delayed-scaling window-max amax and current '
                            'scale of the GEMM input, weight and output gradient of the '
                            'four TE GEMMs of every layer. Empty under recipes without '
                            'per-tensor state (blockwise, mxfp8) and for bf16 layers.')
    group.add_argument('--te-debug-config', type=str, default=None,
                       help='nvdlfw_inspect feature YAML applied to every Transformer '
                            'Engine module (LogTensorStats, LogFp8TensorStats, ...). '
                            'Writes PER-RANK statistics files, so use it only on small '
                            'probes (<= 16 nodes). See megatron/training/te_debug.py.')
    group.add_argument('--te-debug-log-dir', type=str, default=None,
                       help='Directory for the nvdlfw_inspect logs; defaults to '
                            '<tensorboard-dir>/te_debug.')
    group.add_argument('--diag-logit-stats', action='store_true',
                       help='Log mean/std/min/max of the output-layer logits, the mean '
                            'per-token max logit and the mean/std of the per-token '
                            'log-partition log Z on diagnostic iterations (forward hook '
                            'on the output layer).')
    group.add_argument('--diag-token-loss-dir', type=str, default=None,
                       help='Diagnostics only: on every diagnostic iteration write the '
                            'per-token CE loss, label, loss mask, log Z and max logit of '
                            'every microbatch to <dir>/it<iteration>_dp<rank>_cp<rank>.npz '
                            '(TP rank 0 of the last pipeline stage). For checkpoint probes '
                            'on a fixed batch.')
    group.add_argument('--diag-swap-checkpoint', type=str, default=None,
                       help='Diagnostics only: after the checkpoint load, reload the model '
                            'tensors selected by --diag-swap-keys from this torch_dist '
                            'checkpoint (checkpoint surgery for probes).')
    group.add_argument('--diag-swap-keys', type=str, default=None,
                       help='Comma-separated regexes matched against the checkpoint keys '
                            '(global layer numbering, e.g. ^output_layer[.]weight or '
                            '^decoder[.]layers[.]5[6-9][.]) selecting the tensors to reload '
                            'from --diag-swap-checkpoint.')
    group.add_argument('--diag-consumed-train-samples', type=int, default=None,
                       help='Diagnostics only: after the checkpoint load, position the '
                            'training dataloader at this consumed-sample count instead of '
                            'the checkpoint\'s own, so a probe can run the weights of '
                            'iteration X on the batches of iteration Y '
                            '(Y * global batch size). Never use for real training.')
    group.add_argument('--branch-resume-from-save', action='store_true', default=False,
                       help='A branch run (--load another run\'s checkpoint, pinned by --ckpt-step '
                            'and --diag-consumed-train-samples): once --save holds a checkpoint, '
                            'load that instead and drop both pins, so restarts (time limits, node '
                            'failures) resume the branch, not the branch point.')

    return parser


def _add_regularization_args(parser):
    group = parser.add_argument_group(title='regularization')

    group.add_argument('--weight-decay', type=float, default=0.01,
                       help='Weight decay coefficient for L2 regularization.')
    group.add_argument('--apply-wd-to-qk-layernorm', action='store_true',
                       help='Apply weight decay to qk layernorm as a special case.')
    group.add_argument('--qk-layernorm-wd-mult', type=float, default=0.0,
                       help='Multiplier on --weight-decay for the qk-layernorm gains (1-D '
                       'non-bias params whose name contains q_layernorm. or k_layernorm.). '
                       'These need a restoring force the most: attention logits scale with '
                       'gamma_q * gamma_k and nothing in the loss opposes their growth. '
                       'Default 0.0 = historical Megatron behaviour (no decay on 1-D params). '
                       'Use 1.0 to decay them like every other weight.')
    group.add_argument('--final-norm-wd-mult', type=float, default=None,
                       help='Separate final decoder RMSNorm decay multiplier; '
                            'unset inherits residual-norm-wd-mult.')
    group.add_argument('--residual-norm-wd-mult', type=float, default=0.0,
                       help='Multiplier on --weight-decay for the remaining norm gains: every '
                       '1-D non-bias param that is NOT a qk-layernorm gain, i.e. the '
                       'residual-stream norms (input_layernorm, pre_mlp_layernorm, the final '
                       'layernorm, and the TE-fused *.layer_norm_weight tensors). The final '
                       'layernorm gain matters most, since it multiplies the LM head input '
                       'directly. Default 0.0 = no decay. Use 1.0 to decay like every other '
                       'weight (as OLMo 2/3 do), or a fraction for weaker decay. Biases are '
                       'always excluded. Together with --qk-layernorm-wd-mult this generalises '
                       '--apply-wd-to-qk-layernorm, so they are mutually exclusive with it.')
    group.add_argument('--engram-lr-mult', type=float, default=5.0,
                       help='Learning-rate multiplier of the Engram (N-layer) tables, which '
                       'also get no weight decay.')
    group.add_argument('--engram-table-rowwise-v', action='store_true',
                       help='Sharded Engram / product-key tables (engram_table_parallel="dp"): '
                       'one Adam second moment per table row instead of per entry (saves 4 B '
                       'per table parameter).')
    group.add_argument('--engram-table-momentum-dtype', type=str, default='fp32',
                       choices=['fp32', 'bf16'],
                       help='Storage dtype of the sharded tables\' Adam first moment (the update '
                       'arithmetic stays fp32); bf16 saves 2 B per table parameter.')
    group.add_argument('--residual-mixer-lr-mult', type=float, default=1.0,
                       help='Learning-rate multiplier of the residual-stream mixers (mHC, routed '
                       'residual, block attention residuals). Under Muon-family optimizers these '
                       'parameters run on Adam at the shared lr.')
    group.add_argument('--embedding-wd-mult', type=float, default=1.0,
                       help='Multiplier on --weight-decay for the word-embedding matrix (2-D param '
                       'whose name contains word_embeddings). Default 1.0 = decay like every other '
                       'weight. 0.0 excludes the embeddings from weight decay as OLMo 2/3 and '
                       'Levanter/Marin do (decay erodes the rows of rare tokens). The untied '
                       'output layer is not affected.')
    group.add_argument('--moe-router-wd-mult', type=float, default=1.0,
                       help='Multiplier on --weight-decay for the MoE router weights '
                       '(*router.weight). 0.0 excludes them from weight decay: under '
                       'muown_classical the matrices get none, so a decayed router shrinks '
                       'against the hidden states it scores (Laguna M.1, arXiv:2605.27605).')
    group.add_argument('--embedding-lr-mult', type=float, default=1.0,
                       help='Learning-rate multiplier of the word-embedding matrix (max and min lr). '
                       'Conflicts with --decoupled-lr.')
    group.add_argument('--output-layer-lr-mult', type=float, default=1.0,
                       help='Learning-rate multiplier of the untied output layer (max and min lr). '
                       'No effect with tied embeddings. Conflicts with --decoupled-lr.')
    group.add_argument('--attention-lr-mult', type=float, default=1.0,
                       help='Learning-rate multiplier (max and min lr) of the softmax-attention '
                       'parameters: every parameter of a SelfAttention module (linear_qkv incl. '
                       'output-gate rows and a fused input norm, linear_proj, q / k norm) and of a '
                       'ckda_branch attention / kvshare branch incl. its gamma. Own param group; '
                       'a changed value on a Megatron-FSDP resume takes effect without '
                       '--override-opt-param-scheduler.')
    group.add_argument('--moe-router-lr-warmup-iters', type=int, default=0,
                       help='Linear lr warmup of the MoE router weights over this many steps, on '
                       'top of the schedule (0: off).')
    group.add_argument('--adam-lr-warmup-iters', type=int, default=0,
                       help='Linear lr warmup over this many steps of every parameter a Muon-family '
                       'optimizer hands to Adam (router, embedding, output layer, norms) and of the '
                       'Engram / PKM tables; the Muon-family matrices keep the schedule (0: off).')
    group.add_argument('--allow-new-param-groups-on-load', action='store_true',
                       help='When the loaded optimizer checkpoint has no param_group matching a '
                       'current group (a multiplier enabled mid-run creates a new group), load '
                       'the new group from the structurally equivalent saved group and keep the '
                       'current overrides instead of raising.')
    group.add_argument('--clip-grad', type=float, default=1.0,
                       help='Gradient clipping based on global L2 norm.')
    group.add_argument('--engram-table-optimizer', type=str, default='adam',
                       choices=['adam', 'sinkhorn'],
                       help='Update rule of the sharded Engram tables: adam (TableAdam) or '
                            'sinkhorn (DeepSeek-V4.1: Nesterov momentum + Sinkhorn row / column '
                            'balancing, --sinkhorn-momentum / --sinkhorn-iters / '
                            '--sinkhorn-lr-ratio; lr = base x --engram-lr-mult).')
    group.add_argument('--engram-clip-rownorm', type=float, default=None,
                       help='Cap on the L2 norm of every Engram table row: after each update, '
                            'rows above it are rescaled to it (Adam moments unchanged). Default: '
                            'off.')
    group.add_argument('--engram-clip-rownorm-start', type=float, default=None,
                       help='Start of a geometric ramp down to --engram-clip-rownorm (no cap before '
                            '--engram-clip-rownorm-ramp-start when set).')
    group.add_argument('--engram-clip-rownorm-ramp-start', type=int, default=0,
                       help='Table-optimizer step (~ iteration) at which the row-norm cap or its '
                            'ramp starts.')
    group.add_argument('--engram-clip-rownorm-ramp-steps', type=int, default=0,
                       help='Steps of the geometric ramp of the row-norm cap.')
    group.add_argument('--engram-clip-grad', type=float, default=None,
                       help='Clip the Engram tables separately: take them out of the global norm '
                            '(the dense parameters are then clipped with the norm of everything '
                            'else, --clip-grad) and clip them with their own norm against this '
                            'threshold. Default: off (tables in the global norm). The logged grad '
                            'norm stays the total.')
    group.add_argument('--adam-beta1', type=float, default=0.9,
                       help='First coefficient for computing running averages '
                       'of gradient and its square')
    group.add_argument('--adam-beta2', type=float, default=0.999,
                       help='Second coefficient for computing running averages '
                       'of gradient and its square')
    group.add_argument('--adam-eps', type=float, default=1e-08,
                       help='Term added to the denominator to improve'
                       'numerical stability')
    group.add_argument('--sgd-momentum', type=float, default=0.9,
                       help='Momentum factor for sgd')
    group.add_argument('--muon-momentum', type=float, default=0.9,
                       help='Momentum factor for Muon optimizer')
    group.add_argument('--muon-no-split-qkv', action='store_false', default=True,
                       dest='muon_split_qkv',
                       help='Whether to split QKV parameters for Muon optimizer')
    group.add_argument('--embedding-head-optimizer', type=str, default='adam',
                       choices=['adam', 'sinkhorn'],
                       help='Optimizer of the word embedding and prediction head under a '
                       'Muon-family optimizer (sinkhorn: DeepSeek-V4.1 Sinkhorn-balanced momentum).')
    group.add_argument('--sinkhorn-momentum', type=float, default=0.95)
    group.add_argument('--sinkhorn-iters', type=int, default=11)
    group.add_argument('--sinkhorn-lr-ratio', type=float, default=0.18)
    group.add_argument('--muon-qkv-headwise', action='store_true',
                       help='Orthogonalize Q / K / V (and the output gate) per attention head, and '
                       'the linear mixers\' q / k / v projections per head (Muon family).')
    group.add_argument('--muon-nesterov', action='store_true',
                       help='Whether to use Nesterov-style momentum in the internal SGD')
    group.add_argument('--muon-scale-mode', type=str, default='spectral',
                       choices=['spectral', 'unit_rms_norm', 'shape_scaling'],
                       help='Scale mode for Muon optimizer. With MuP, set '
                       '--muon-scale-mode unit_rms_norm to use unit_rms_norm scaling, '
                       'or set --muon-scale-mode spectral to keep spectral scaling.')
    group.add_argument('--muon-fp32-matmul-prec', type=str, default='medium',
                       choices=['low', 'medium', 'high'],
                       help='FP32 matmul precision for Newton-Schulz iteration')
    group.add_argument('--muon-coefficient-type', type=str, default='quintic',
                       help='Newton-Schulz coefficient type for the Muon optimizer. '
                       'Valid types are discovered from the installed emerging_optimizers '
                       'package (e.g. simple, quintic, polar_express, aol). '
                       'Validated at optimizer creation time.')
    group.add_argument('--muon-num-ns-steps', type=int, default=5,
                       help='Number of Newton-Schulz steps for Muon optimizer')
    group.add_argument('--muon-tp-mode', type=str, default='blockwise',
                       choices=['blockwise', 'duplicated', 'distributed'],
                       help='How to perform NS calculation for tensor model parallel weights')
    group.add_argument('--muon-batched-step', action='store_true', default=False,
                       dest='muon_batched_step',
                       help='Stack same-shape parameters and run the Muon update on the '
                       'whole stack (batched Newton-Schulz via bmm, foreach weight decay '
                       'and momentum). Off by default (upstream per-parameter behavior).')
    group.add_argument('--muon-extra-scale-factor', type=float, default=1.0,
                       help='Additional scale factor for the muon update')
    group.add_argument('--muon-scalar-optimizer', type=str, default='adam',
                       choices=['adam', 'lion'],
                       help='Optimizer for scalar parameters (embeddings, biases, norms) '
                       'when using muon. Defaults to adam.')
    group.add_argument('--muown-classical-v-weight-decay', type=float, default=0.0,
                       help='muown_classical: decoupled weight decay on the unnormalized direction '
                       'vectors v (not in the Muown paper): the rotation rate settles at about '
                       'sqrt(2 lr lambda) instead of annealing as t^-1/2.')
    group.add_argument('--muown-expert-orthogonal', action='store_true',
                       help='muown_classical: after each step, replace every routed-expert '
                       "matrix's direction part by its polar factor at kept row norms (Muon-like "
                       'weight balancing).')
    group.add_argument('--muown-expert-spectral-cap', type=float, default=0.0,
                       help='muown_classical: hold every routed-expert matrix at sigma_max <= this '
                       'factor x its init sigma_max (per shape) after each step (the matrix scaled '
                       'by min(1, cap / sigma_max); 0 = off). With --muown-expert-spectral-cap-end, '
                       'the factor at the start of the ramp.')
    group.add_argument('--muown-expert-spectral-cap-end', type=float, default=0.0,
                       help='muown_classical: the spectral-cap factor at the end of the ramp '
                       '(0 = no ramp). The factor moves geometrically from '
                       '--muown-expert-spectral-cap to this value over '
                       '--muown-expert-spectral-cap-ramp-steps optimizer steps.')
    group.add_argument('--muown-expert-spectral-cap-ramp-start', type=int, default=0,
                       help='muown_classical: the optimizer step (the parameters\' step counter: '
                       'iteration + 1 without skipped steps) at which the spectral-cap ramp '
                       'starts.')
    group.add_argument('--muown-expert-spectral-cap-ramp-steps', type=int, default=0,
                       help='muown_classical: length of the spectral-cap ramp in optimizer steps.')
    group.add_argument('--muown-expert-spectral-cap-source', type=str, default='owner',
                       choices=['owner', 'forward'],
                       help='muown_classical on Megatron-FSDP: measure the expert spectral cap at '
                       'the owner ranks (matrices exchanged per application) or in the experts\' '
                       'forward on the gathered weights (MoonEP experts; no exchange).')
    group.add_argument('--muown-expert-bound-interval', type=int, default=1,
                       help='muown_classical: apply the routed-expert bounds (floor, cap, '
                       'orthogonal) every this many optimizer steps (on Megatron-FSDP each '
                       'application exchanges every expert matrix with its owner rank).')
    group.add_argument('--muown-expert-stable-rank-floor', type=float, default=0.0,
                       help='muown_classical: hold every routed-expert matrix at stable rank '
                       '|W|_F^2 / sigma_max^2 >= this value after each step (rank-1 deflation of '
                       'the top singular direction at fixed row norms; 0 = off).')
    group.add_argument('--muown-classical-g-weight-decay', type=float, default=0.0,
                       help='muown_classical: decoupled weight decay on the row magnitudes g, '
                       'g <- g (1 - lr lambda): a soft cap at |g| ~ 1 / lambda against the Adam '
                       'drift of g.')
    group.add_argument(
        '--angular-muown-c',
        type=float,
        default=None,
        help='Independent angular C/(1 + updates since warmup), before matrix '
        'scaling, with extra factor fixed to 1. '
        'Required for angular_muown_simplified; fixed batch only.',
    )
    group.add_argument(
        '--angular-muown-cooldown-fraction',
        type=float,
        default=0.2,
        help='Final fraction of the LR horizon for linear angular cooldown. '
        'Zero continues inverse-time decay. Default: 0.2, used only with --angular-muown-c.',
    )
    group.add_argument(
        '--angular-muown-cooldown-end-ratio',
        type=float,
        default=0.05,
        help='Final angular rate / rate at cooldown start, in C/t mode. Default: 0.05.',
    )
    group.add_argument(
        '--angular-muown-momentum',
        type=float,
        default=0.95,
        help='Momentum coefficient for the U-gradient buffer in AngularMuown',
    )
    group.add_argument(
        '--angular-muown-no-nesterov',
        action='store_false',
        default=True,
        dest='angular_muown_nesterov',
        help='Disable Nesterov-style lookahead for the AngularMuown U update',
    )
    group.add_argument(
        '--angular-muown-beta1',
        type=float,
        default=0.9,
        help='Adam beta1 for the AngularMuown row magnitudes g. Default: 0.9.',
    )
    group.add_argument(
        '--angular-muown-beta2',
        type=float,
        default=0.95,
        help='Adam beta2 for the AngularMuown row magnitudes g. Default: 0.95.',
    )
    group.add_argument(
        '--angular-muown-no-split-qkv',
        action='store_false',
        default=True,
        dest='angular_muown_split_qkv',
        help='Whether to split fused QKV parameters for AngularMuown orthogonalization',
    )
    # None: the selected optimizer's default (angular_muown: spectral x 0.2; simplified: shape_scaling x 1).
    group.add_argument(
        '--angular-muown-scale-mode',
        type=str,
        default=None,
        choices=['spectral', 'unit_rms_norm', 'shape_scaling'],
        help='Shape-dependent scaling. Defaults to shape_scaling for angular_muown_simplified '
        'and spectral for angular_muown and muown. The C/t variant always uses extra factor 1.',
    )
    group.add_argument(
        '--angular-muown-extra-scale-factor',
        type=float,
        default=None,
        help='Extra factor for angular_muown and muown_classical; angular_muown_simplified fixes 1. The default '
        '0.2 pairs with spectral scaling to give the standard Muon 0.2 * sqrt(max(m, n)).',
    )
    group.add_argument(
        '--angular-muown-fp32-matmul-prec',
        type=str,
        default='medium',
        choices=['low', 'medium', 'high'],
        help='FP32 matmul precision for the AngularMuown Newton-Schulz iteration',
    )
    group.add_argument(
        '--angular-muown-coefficient-type',
        type=str,
        default='simple',
        help='Newton-Schulz coefficient type for AngularMuown. simple matches '
        'the original AngularMuown newtonschulz5 coefficients.',
    )
    group.add_argument(
        '--angular-muown-num-ns-steps',
        type=int,
        default=5,
        help='Number of Newton-Schulz steps for AngularMuown',
    )
    group.add_argument(
        '--angular-muown-tp-mode',
        type=str,
        default='duplicated',
        choices=['duplicated', 'distributed'],
        help='How to perform NS calculation for tensor parallel weights. Blockwise '
        'mode is not supported for AngularMuown or Muown.',
    )
    group.add_argument(
        '--angular-muown-u-decay-schedule',
        type=str,
        default='poly',
        choices=['poly', 'cosine', 'radius', 'hyper'],
        help='Internal decay schedule for the AngularMuown directional step multiplier: poly, '
        'cosine, or the adaptive radius (one shared radius state, growing with the steps and '
        'shrinking with --angular-muown-u-radius-lambda) or hyper (log multiplier learnt from '
        'the gradient / previous-momentum correlation)',
    )
    group.add_argument(
        '--angular-muown-u-decay-scale',
        type=float,
        default=0.001,
        help='Scale for the poly U-decay schedule. Set --angular-muown-u-decay-p 0 '
        'to disable decay.',
    )
    group.add_argument(
        '--angular-muown-u-decay-p',
        type=float,
        default=1.0,
        help='Exponent for the poly U-decay schedule',
    )
    group.add_argument(
        '--angular-muown-fixed-row-norm',
        type=float,
        default=None,
        help='angular_muown / muown_classical: pin every matrix row magnitude at this norm '
        '(weights rescaled at the first step, g not trained): nGPT-style normalized weights',
    )
    group.add_argument(
        '--angular-muown-u-decay-warmup-steps',
        type=int,
        default=0,
        help='Steps before the AngularMuown U-decay schedule begins',
    )
    group.add_argument(
        '--angular-muown-u-decay-steps',
        type=int,
        default=None,
        help='Post-warmup steps over which the cosine schedule decays to '
        '--angular-muown-u-decay-min-multiplier (required for cosine)',
    )
    group.add_argument(
        '--angular-muown-u-decay-min-multiplier',
        type=float,
        default=0.0,
        help='Floor of the cosine U-decay schedule',
    )
    group.add_argument(
        '--angular-muown-u-radius-lambda',
        type=float,
        default=0.0,
        help='radius schedule: shrink rate of the shared radius (a weight decay on it)',
    )
    group.add_argument(
        '--angular-muown-u-hyper-lr',
        type=float,
        default=0.02,
        help='hyper schedule: step on log kappa per unit gradient / momentum correlation',
    )
    group.add_argument(
        '--angular-muown-u-hyper-min-multiplier',
        type=float,
        default=0.02,
        help='hyper schedule: floor on the direction multiplier',
    )
    group.add_argument(
        '--angular-muown-no-batched-step',
        action='store_false',
        default=True,
        dest='angular_muown_batched_step',
        help='Disable the batched AngularMuown step and update one parameter at a time',
    )
    group.add_argument('--lion-beta1', type=float, default=0.95,
                       help='First beta coefficient for Lion optimizer '
                       '(used in sign update). Default: 0.95.')
    group.add_argument('--lion-beta2', type=float, default=0.98,
                       help='Second beta coefficient for Lion optimizer '
                       '(used in momentum EMA update). Default: 0.98.')

    group.add_argument('--no-weight-decay-cond-type', type=str, choices=['apply_wd_to_qk_layernorm'],
                       help='Type of no weight decay condition. Choices: '
                       'None (default): apply weight decay to 1D weights and biases.'
                       '"apply_wd_to_qk_layernorm": additionally apply weight decay to '
                       'qk layernorm as a special case.'
                       'DEPRECATED. Please use --apply-wd-to-qk-layernorm instead. ')
    return parser


def _add_rl_args(parser):
    group = parser.add_argument_group(title='rl')
    group.add_argument('--perform-rl-step', action='store_true',
                       help="Use the RL training step.")
    group.add_argument('--rl-prompts-per-eval', type=int, default=32,
                       help='Number of prompts to evaluate for for each RL task.'
                        'This evaluation can be very expensive when using environments'
                        'that evaluate pass@k so we default to a lower number.')
    # TODO(rkirby): allow for "complete" evaluation when --rl-prompts-per-eval is set to -1
    group.add_argument('--grpo-prompts-per-step', type=int, default=32,
                       help="Number of GRPO groups (G in the paper).")
    group.add_argument('--grpo-group-size', type=int, default=2,
                       help="Number of samples per a GRPO group.")
    group.add_argument('--rl-generation-lag', type=int, default=0,
                       help='Number of trainer batches of rollout generation lag to allow. '
                            'The number of in-flight trainer batches is this value plus one. '
                            'Requires --rl-partial-rollouts when greater than 0.')
    # TODO: Refactor these string literals back to an enum after the megatron.training refactor.
    group.add_argument('--rl-submission-granularity', type=str,
                       default="B",
                       choices=["R", "G", "B"],
                       help='Granularity for submitting rollout generation work. '
                            'R submits individual rollouts independently while still yielding '
                            'complete rollout groups to training. '
                            'G submits one rollout group at a time. '
                            'B submits grpo_prompts_per_step rollout groups together.')
    group.add_argument('--rl-consumption-granularity', type=str,
                       default="B",
                       choices=["R", "G", "B"],
                       help='Granularity for consuming generated rollout groups. '
                            'G consumes groups as they complete. '
                            'B consumes complete trainer batches in submission order. '
                            'R is not currently supported.')
    group.add_argument('--grpo-iterations', type=int, default=2,
                       help="Number of iterations per a GRPO implementation.")
    # As in DAPO, we keep upper/lower eps different.
    # To have a vanilla GRPO, set them to be the same.
    group.add_argument('--grpo-clamp-eps-lower', type=float, default=0.01,
                       help="Lower GRPO clipping bound.")
    group.add_argument('--grpo-clamp-eps-upper', type=float, default=0.01,
                       help="Upper GRPO clipping bound. In vanilla implementation, equals to the lower one.")
    group.add_argument('--grpo-kl-beta', type=float, default=0.001,
                       help="KL term weight in the GRPO loss.")
    group.add_argument('--grpo-entropy-term-weight', type=float, default=0.0,
                       help="Entropy term weight in GRPO loss.")
    group.add_argument('--grpo-filter-groups-with-same-reward', action='store_true',
                       help="DAPO dynamic sampling: drop groups whose rewards are all equal and draw new "
                            "prompts until grpo_prompts_per_step informative groups are collected "
                            "(megatron/rl/agent/adaptive_sampling.py; synchronous collections only).")
    # Adaptive sampling, advantages, length shaping and loss aggregation
    # (megatron/rl/agent/adaptive_sampling.py, megatron/rl/advantages.py).
    group.add_argument('--grpo-ngu-p', type=float, default=0.0,
                       help='Never Give Up (arXiv 2609.13443): probability of sampling another round of '
                            'grpo_group_size completions for a prompt whose completions all failed '
                            '(geometric, mean K/(1-p) samples). 0 disables NGU. Implies dynamic sampling.')
    group.add_argument('--grpo-ngu-max-samples', type=int, default=None,
                       help='NGU: hard cap on the samples drawn for one prompt (default 8 x grpo_group_size).')
    group.add_argument('--grpo-ngu-staleness', type=int, default=1,
                       help='NGU: completions generated more than this many collections ago leave the '
                            'trainable group (their rewards stay in the baseline).')
    group.add_argument('--grpo-ngu-success-threshold', type=float, default=1.0,
                       help='A completion with reward >= this counts as correct (NGU easy-prompt filter, '
                            'Kimi length reward). For partial rewards set it to the full score.')
    group.add_argument('--grpo-ngu-rounds-per-collection', type=int, default=0,
                       help='NGU: rounds a prompt may use within one collection before it is carried over '
                            'to the next collection (async-lite). 0: keep sampling within the collection '
                            'until solved, given up or capped (synchronous NGU).')
    group.add_argument('--grpo-dynamic-sampling-max-draws', type=int, default=4,
                       help='Dynamic sampling / NGU: prompts one output group may draw per collection '
                            'before it accepts an uninformative group.')
    group.add_argument('--grpo-advantage-mode', type=str, default='group_mean',
                       choices=['group_mean', 'ngu_anchor'],
                       help='group_mean: A = r - mean(r); ngu_anchor: baseline over every sample of the '
                            'prompt incl. evicted stale ones, positives kept, negatives rescaled so the '
                            'group sums to zero (NGU "anchoring the positives").')
    group.add_argument('--grpo-adv-std-norm', action=argparse.BooleanOptionalAction, type=bool,
                       default=True,
                       help='Divide group advantages by the group reward std (GRPO). '
                            '--no-grpo-adv-std-norm is Dr. GRPO (arXiv 2503.20783).')
    group.add_argument('--grpo-loss-aggregation', type=str, default='legacy',
                       choices=['legacy', 'token_mean', 'seq_mean_token_mean', 'seq_sum_const'],
                       help='legacy: token mean per microbatch / packing bin, averaged over microbatches; '
                            'token_mean: every loss token of the collection weighs the same (DAPO); '
                            'seq_mean_token_mean: mean of per-sequence token means (GRPO); '
                            'seq_sum_const: per-sequence token sums / --grpo-loss-const-length (Dr. GRPO).')
    group.add_argument('--grpo-loss-const-length', type=int, default=None,
                       help='Constant length of seq_sum_const (default: seq_length).')
    group.add_argument('--rl-overlong-buffer', type=int, default=0,
                       help='DAPO overlong reward shaping: soft penalty ramping to -rl_overlong_penalty over '
                            'the last this-many tokens before the response budget. 0 disables.')
    group.add_argument('--rl-overlong-penalty', type=float, default=1.0,
                       help='DAPO overlong reward shaping: penalty at / beyond the budget.')
    group.add_argument('--rl-overlong-max-tokens', type=int, default=None,
                       help='DAPO overlong L_max (default: each rollout\'s own budget, seq_length - prompt).')
    group.add_argument('--rl-overlong-filter', action=argparse.BooleanOptionalAction, type=bool,
                       default=False,
                       help='DAPO overlong filtering: truncated responses get advantage 0.')
    group.add_argument('--rl-length-penalty-coef', type=float, default=0.0,
                       help='Kimi k1.5 group-relative length reward weight (correct: lambda, incorrect: '
                            'min(0, lambda), lambda = 0.5 - (len - min)/(max - min)). 0 disables.')
    group.add_argument('--rl-length-target-coef', type=float, default=0.0,
                       help='L1-Exact length control: reward -= coef x |len - target| for rollouts with a '
                            'token budget (rollout.length_budget or --rl-length-target). 0 disables.')
    group.add_argument('--rl-length-target', type=int, default=None,
                       help='Default token budget of --rl-length-target-coef.')
    group.add_argument('--rl-generation-segment-tokens', type=int, default=0,
                       help='vLLM backend: generate in segments of this many tokens (0 = one request). '
                            'Needed by the collection deadline and the marker-gated abort, which act '
                            'between segments.')
    group.add_argument('--rl-abort-after-tokens', type=int, default=0,
                       help='DUET-style abort: stop a completion that has no answer marker '
                            '(--rl-abort-markers) after this many generated tokens (finish "abort"; '
                            'it trains as a truncated sample). 0 = off.')
    group.add_argument('--rl-abort-trailing-tokens', type=int, default=0,
                       help='DUET-style trimming: stop a completion this many tokens after its first '
                            'answer marker. 0 = off.')
    group.add_argument('--rl-abort-markers', nargs='*', default=None,
                       help='Answer markers of the abort rules (default: </think> and \\boxed).')
    group.add_argument('--rl-collection-deadline-frac', type=float, default=0.0,
                       help='Async-lite deadline: once this fraction of the collection\'s groups is '
                            'complete, in-flight completions stop at their next segment; cut completions '
                            'are masked (or carried, --rl-deadline-carry). 0 = off. Needs adaptive '
                            'sampling\'s synchronous collections and --rl-generation-segment-tokens.')
    group.add_argument('--rl-deadline-carry', action='store_true',
                       help='Continue deadline-cut completions in the next collection (single-turn '
                            'agents; importance-corrected with their recorded per-segment logprobs).')
    group.add_argument('--rl-deadline-max-staleness', type=int, default=1,
                       help='Carried deadline-cut completions older than this many collections are '
                            'dropped.')
    group.add_argument('--grpo-positive-ratio-filter', type=float, default=0.0,
                       help='Positive-ratio filtering (RLTL;DR A.3.2): zero randomly chosen negative '
                            'advantages until this fraction of the nonzero ones is positive. 0 = off.')
    group.add_argument('--rl-tldr', action='store_true',
                       help='RLTL;DR (arXiv 2609.37633): grpo_group_size sequential attempts per task '
                            'with self-generated insights after failures (in context while the success '
                            'rate is <= --rl-tldr-success-cap) and an SFT loss on the insights given the '
                            'task. Needs the vLLM backend and sequence packing.')
    group.add_argument('--rl-tldr-success-cap', type=float, default=0.5)
    group.add_argument('--rl-tldr-insight-tokens', type=int, default=4096,
                       help='RLTL;DR: generation budget of one insight (thinking + JSON).')
    group.add_argument('--rl-tldr-export', type=str, default=None,
                       help='RLTL;DR: append each collection\'s (task, insights) pairs to this JSONL '
                            '(SFTL;DR data).')
    group.add_argument('--rl-tldr-sft-weight', type=float, default=0.5,
                       help='RLTL;DR: lambda of the insight SFT loss.')
    group.add_argument('--rl-routing-replay', type=str, default='off', choices=['off', 'on'],
                       help='Routing replay: force the MoE expert choices the rollout engine recorded '
                            '(vLLM --enable-return-routed-experts; all of them or, with the server\'s '
                            'OELLM_ROUTING_REPLAY=threshold, those with a selection margin below its tau) '
                            'in the old-logprob and training forward passes. Needs sequence packing.')
    group.add_argument('--rl-routing-replay-tau', type=float, default=0.02,
                       help='Routing replay: margin threshold for the statistics (flips the server\'s '
                            'threshold mode would leave unforced); use the server\'s tau.')
    group.add_argument('--rl-routing-replay-compare', action='store_true',
                       help='Routing replay diagnostic: also compute pi_old without replay and log its '
                            'mismatch to the engine logprobs (noreplay_*; one extra forward per collection).')
    group.add_argument('--rl-routing-replay-layer-offset', type=int, default=1,
                       help='Routing replay: Megatron layer_number = engine layer index + this.')
    group.add_argument('--langrl-env-config', type=str, default=None,
                       help="Path to YAML config file for RL environment configuration.")
    group.add_argument('--rl-default-temperature', type=float, default=1.0,
                       help="Default temperature for model inference.")
    group.add_argument('--rl-default-top-p', type=float, default=0,
                       help="Default top-p for model inference.")
    group.add_argument('--rl-default-top-k', type=int, default=-1,
                       help="Default top-k for model inference.")
    group.add_argument('--rl-offload-optimizer-during-inference', action='store_true',
                       help='Offload optimizer state to CPU during inference/rollout to save GPU memory')
    group.add_argument('--rl-kv-cache-management-mode', type=str, default='persist',
                       choices=['persist', 'offload', 'recompute'],
                       help='KV cache management mode during RL training: '
                            'persist: leave KV cache in GPU memory (default), '
                            'offload: offload KV cache to CPU during training, '
                            'recompute: deallocate KV cache and recompute from scratch each cycle')
    group.add_argument('--rl-persist-cuda-graphs', action=argparse.BooleanOptionalAction, type=bool, default=False,
                       help='Persist CUDA graphs when the inference engine is suspended. '
                            'If False, CUDA graphs are deleted on suspend and re-captured on resume.')
    group.add_argument('--rl-partial-rollouts', action=argparse.BooleanOptionalAction, default=False,
                       help='Allow inference to continue generating rollouts while training updates '
                            'the policy weights. This enables off-policy training where rollouts may '
                            'be generated with a stale version of the policy. Use '
                            '--rl-generation-lag to control the degree of staleness.')
    group.add_argument('--rl-inference-logprobs-is-correction', action=argparse.BooleanOptionalAction, type=bool, default=False,
                       help='If set, use inference logprobs in importance sampling correction of the loss.')
    group.add_argument('--rl-importance-sampling-truncation-coef', type=float, default=None,
                       help="If --inference-logprobs-is-correction is on and this coefficient is set, apply truncation for the IS correction at GRPO loss.")
    group.add_argument('--rl-use-sequence-packing', action=argparse.BooleanOptionalAction, type=bool, default=False,
                       help='Enable sequence packing')
    group.add_argument('--rl-sequence-packing-max-sequences-per-bin', type=int, default=50,
                       help='Maximum number of sequences that can be packed into a single bin. ')
    group.add_argument('--rl-sequence-packing-algo', type=str, default='fifo',
                       choices=['fifo', 'round-robin'],
                       help='Algorithm for distributing packed bins across ranks. '
                            'fifo: first-in-first-out sequential distribution, '
                            'round-robin: distribute bins cyclically across ranks for better load balancing')
    group.add_argument('--rl-training-cuda-graphs', action=argparse.BooleanOptionalAction, type=bool,
                       default=False,
                       help='If set, do not toggle CUDA graphs on/off between inference and training phases.')
    group.add_argument('--rl-inference-tensor-model-parallel-size', type=int, default=None,
                       help='Degree of tensor model parallelism for inference for RL.')
    group.add_argument(
        '--rl-inference-pipeline-model-parallel-size',
        type=int,
        default=None,
        help='Degree of pipeline model parallelism for inference for RL.',
    )
    group.add_argument(
        '--rl-inference-expert-model-parallel-size',
        type=int,
        default=None,
        help='Degree of expert model parallelism for inference for RL.',
    )
    group.add_argument(
        '--rl-inference-expert-tensor-model-parallel-size',
        type=int,
        default=None,
        help='Degree of expert tensor model parallelism for inference for RL. '
             'For MoE models, this controls the TP size for expert layers specifically. '
             'Defaults to training expert_tensor_parallel_size if not specified.',
    )
    group.add_argument(
        '--rl-inference-model-unified-memory-level',
        type=int,
        default=0,
        choices=[0, 1],
        help=(
            'Allocate the separate RL inference model parameters from a unified virtual memory (UVM) '
            'CUDA mempool. Level 0 disables UVM (default). Level 1 enables UVM allocation so the '
            'inference model weights can be prefetched to CPU when idle while keeping CUDA-graph-safe '
            'device pointers.'
        ),
    )
    group.add_argument(
        '--rl-offload-inference-model-weights-when-idle',
        action=argparse.BooleanOptionalAction,
        required=False,
        default=False,
        help=(
            'When using a separate RL inference model, offload its weights to CPU when not doing rollout '
            'inference, and restore to GPU right before inference. Works with two backends: '
            '1) UVM (when --rl-inference-model-unified-memory-level=1), or '
            '2) torch_memory_saver (when UVM is not enabled; requires torch_memory_saver to be installed).'
        ),
    )
    group.add_argument('--refit-method', type=str, default='gloo',
                       choices=['nccl', 'gloo', 'nvshmem'],
                       help=('Method to refit the model weights between training and inference models during RL. '
                             'nccl: use NCCLCopyService to refit using NCCL; '
                             'gloo: use GlooCopyService over CPU; '
                             'nvshmem: use NVSHMEMCopyService to refit using the NVSHMEM.'))
    group.add_argument('--rl-verify-model-weights-swap', action=argparse.BooleanOptionalAction, default=False,
                       help='If set, verify that the model weights were correctly transferred by comparing forward pass outputs on'
                       'the first swap of model weights.')

    group.add_argument('--rl-skip-bos-token', action=argparse.BooleanOptionalAction, type=bool, default=False,
                        help='Skip BOS token at the beginning of the sequences. Default is False.')
    group.add_argument('--rl-profile', action='store_true', default=False,
                        help='Enable RL profiling to collect detailed timer data (JSONL + CSV).')
    group.add_argument('--rl-profile-dir', type=str, default=None,
                        help='Directory to write RL profiling data. Defaults to {save}/profiles.')
    group.add_argument('--rl-inference-parsers', nargs='*', default=[],
                       help='List of response parsers to enable for RL inference '
                            '(e.g. --rl-inference-parsers deepseek-r1-reasoning qwen3-coder-tool).')
    group.add_argument('--rl-fused-logprobs', action=argparse.BooleanOptionalAction, type=bool,
                       default=False,
                       help='Compute the trainer\'s token logprobs as minus the per-token cross entropy of '
                            'the Liger fused head (--liger-fused-linear-cross-entropy) instead of from full '
                            'logits. Set --output-z-loss-coeff 0: the fused kernel adds the z-loss to the '
                            'gradient it returns, which the GRPO loss would scale by the advantage.')
    # Remote vLLM rollouts (megatron/rl/vllm): the trainer drives external vLLM servers
    # (OpenAI completions on token ids) and pushes its weights to them after each update.
    group.add_argument('--rl-inference-backend', type=str, default='megatron',
                       choices=['megatron', 'vllm'],
                       help='megatron: the in-process dynamic inference engine; vllm: remote vLLM '
                            'servers (--rl-vllm-endpoints), weights pushed by --rl-vllm-weight-sync.')
    group.add_argument('--rl-vllm-endpoints', type=str, default=None,
                       help='Comma-separated base URLs of the vLLM servers (http://host:port), or '
                            '@<file> with one URL per line (read at first use, so a launcher can '
                            'write it after the servers are up).')
    group.add_argument('--rl-vllm-workers-per-server', type=int, default=4,
                       help='Model workers (DP x TP x PP) behind each vLLM server, unless the '
                            'endpoint entry says otherwise ("url workers").')
    group.add_argument('--rl-vllm-tokenizer', type=str, default=None,
                       help='HF tokenizer directory with the chat template used to render prompts '
                            '(default: --tokenizer-model).')
    group.add_argument('--rl-vllm-model-name', type=str, default=None,
                       help='The served model name (default: the first entry of /v1/models).')
    group.add_argument('--rl-vllm-enable-thinking', action=argparse.BooleanOptionalAction,
                       type=bool, default=True,
                       help='Pass enable_thinking to the chat template.')
    group.add_argument('--rl-vllm-max-concurrency', type=int, default=256,
                       help='Maximum in-flight requests per vLLM server.')
    group.add_argument('--rl-vllm-request-timeout', type=float, default=3600.0,
                       help='Timeout of one generation request in seconds.')
    group.add_argument('--rl-vllm-weight-sync', type=str, default='nccl',
                       choices=['nccl', 'disk', 'none'],
                       help='How the trainer pushes its weights to the vLLM servers before each '
                            'rollout collection: nccl (a broadcast from trainer rank 0 to every '
                            'vLLM worker, vLLM backend oellm_nccl), disk (safetensors in '
                            '--rl-vllm-sync-dir, vLLM backend oellm_disk) or none (frozen policy, '
                            'for tests).')
    group.add_argument('--rl-vllm-sync-dir', type=str, default=None,
                       help='Shared directory for --rl-vllm-weight-sync disk.')
    group.add_argument('--rl-vllm-sync-keep', type=int, default=1,
                       help='Number of previous disk syncs to keep.')
    group.add_argument('--rl-vllm-weight-converter', type=str,
                       default='oellm_autoexp.hf_export.inmemory:AmbitiousConverter',
                       help='module:Class turning the gathered training tensors (checkpoint names) into '
                            'the served model\'s names (an HF export\'s layout).')
    group.add_argument('--rl-vllm-expert-dtype', type=str, default='bf16', choices=['bf16', 'fp8'],
                       help='Routed experts on the wire: bf16, or fp8 E4M3 tiles + scales (servers '
                            'running OELLM_MOE_FP8=w8a16).')
    group.add_argument('--rl-vllm-packed-buffer-mb', type=int, default=1024,
                       help='Packed NCCL broadcast buffer (MiB); must match the servers (sent at init).')
    # OELLM RL switches (megatron/rl/settings.py); each OELLM_RL_* environment variable, when set,
    # overrides its flag (back-compat of the job scripts and GPU test suites)
    group.add_argument('--rl-async-max-ahead', type=int, default=0,
                       help='> 0: full async RL (megatron/rl/async_rollouts.py), at most that many '
                            'rollout collections in flight ahead of the trainer; 0: synchronous. '
                            'Env OELLM_RL_ASYNC_MAX_AHEAD.')
    group.add_argument('--rl-vllm-server-wait-s', type=float, default=600.0,
                       help='How long a weight push waits for at least one reachable vLLM server '
                            'before failing (s). Env OELLM_RL_VLLM_SERVER_WAIT_S.')
    group.add_argument('--rl-vllm-probe-timeout', type=float, default=10.0,
                       help='Per-server /weight_info probe timeout before a push (s). '
                            'Env OELLM_RL_VLLM_PROBE_TIMEOUT.')
    group.add_argument('--rl-vllm-pause-mode', type=str, default='wait',
                       choices=['wait', 'keep', 'abort'],
                       help='vLLM pause mode around a synchronous weight push (async RL always '
                            'uses keep). Env OELLM_RL_VLLM_PAUSE_MODE.')
    group.add_argument('--rl-vllm-dp-ranks', type=int, default=None,
                       help='Data-parallel engines per vLLM server for the prefix-cache affinity '
                            'header (default: the smallest worker count of the endpoint entries). '
                            'Env OELLM_RL_VLLM_DP_RANKS.')
    group.add_argument('--rl-vllm-prefix-affinity', action=argparse.BooleanOptionalAction,
                       default=True,
                       help='Pin the requests of one prompt group to one DP engine of a server '
                            '(prefix-cache reuse). Env OELLM_RL_VLLM_AFFINITY (0 = off).')
    group.add_argument('--rl-vllm-mode-flag', action=argparse.BooleanOptionalAction, default=False,
                       help='Render rollout prompts with the chat template mode flag ("/think" or "/no_think" in '
                            'the system turn, matching --rl-vllm-enable-thinking). Env OELLM_RL_VLLM_MODE_FLAG.')
    group.add_argument('--rl-state-digest', action='store_true', default=False,
                       help='Log the RL state digest before every collection (resume tests). '
                            'Env OELLM_RL_STATE_DIGEST.')
    group.add_argument('--rl-freeze', type=str, default='none', choices=['none', 'experts'],
                       help='experts: routed experts get no gradient (small-scale RL validation '
                            'only). Env OELLM_RL_FREEZE.')
    group.add_argument('--rl-push-mtp', action='store_true', default=False,
                       help='Push the MTP head (mtp.*) with the policy weights; the vLLM servers '
                            'refit their speculative drafter in place. Env OELLM_RL_PUSH_MTP.')
    group.add_argument('--rl-infra-recollect', type=int, default=3,
                       help='A collection lost entirely to infrastructure errors is collected '
                            'again up to this many times. Env OELLM_RL_INFRA_RECOLLECT.')
    group.add_argument('--rl-infra-wait-s', type=float, default=30.0,
                       help='Wait before such a re-collection (s). Env OELLM_RL_INFRA_WAIT_S.')
    return parser

def _add_training_args(parser):
    from megatron.training.config import TrainingConfig
    from megatron.training.config import ProfilingConfig

    prof_factory = ArgumentGroupFactory(ProfilingConfig)
    prof_group = prof_factory.build_group(parser, "profiling")

    train_factory = ArgumentGroupFactory(TrainingConfig)
    group = train_factory.build_group(parser, "training")

    group.add_argument('--batch-size', type=int, default=None,
                       help='Old batch size parameter, do not use. '
                       'Use --micro-batch-size instead')
    group.add_argument('--recompute-activations', action='store_true',
                       help='recompute activation to allow for training '
                       'with larger models, sequences, and batch sizes.')
    group.add_argument('--no-check-for-nan-in-loss-and-grad', action='store_false',
                       help='Check for NaNs in loss and grad',
                       dest='check_for_nan_in_loss_and_grad')
    group.add_argument('--check-for-large-grads', action='store_true',
                       help='Check for unexpectedly large grads',
                       dest='check_for_large_grads')
    group.add_argument('--report-grads-above', type=float, default=None,
                       help='When the global grad norm exceeds this value, rank 0 logs the parameters with the '
                       'largest gradient norms (local shards summed over all ranks, one all-reduce on such '
                       'steps only). A non-finite grad norm always names the non-finite parameters.')
    group.add_argument('--result-rejected-tracker-filename', type=str, default=None,
                       help='Optional name of file tracking `result_rejected` events.')
    group.add_argument('--tp-comm-overlap-cfg', type=str, default=None,
                       help='Config file when tp_comm_overlap is enabled.')

    # deprecated
    group.add_argument('--checkpoint-activations', action='store_true',
                       help='Checkpoint activation to allow for training '
                       'with larger models, sequences, and batch sizes.')
    group.add_argument('--no-masked-softmax-fusion',
                       action='store_false',
                       help='Disable fusion of query_key_value scaling, '
                       'masking, and softmax.',
                       dest='masked_softmax_fusion')
    group.add_argument('--no-bias-gelu-fusion', action='store_false',
                       help='Disable bias and gelu fusion.',
                       dest='bias_gelu_fusion')
    group.add_argument('--no-bias-swiglu-fusion', action='store_false',
                       help='Disable bias and swiglu fusion, the fusion is '
                       'available only when using megatron-core.',
                       dest='bias_swiglu_fusion')
    group.add_argument('--no-bias-dropout-fusion', action='store_false',
                       help='Disable bias and dropout fusion.',
                       dest='bias_dropout_fusion')
    group.add_argument('--no-rope-fusion', action='store_false',
                       help='Disable rope fusion, the fusion is available '
                       'only when using megatron-core.',
                       dest='apply_rope_fusion')
    group.add_argument('--rope-type', type=str, default=None,
                      choices=['rope', 'yarn'],
                      help='Type of rope to use. Note that MLA takes yarn by default, '
                      'and common attention takes rope by default.')
    group.add_argument('--use-flash-attn', action='store_true',
                       help='use FlashAttention implementation of attention. '
                       'https://arxiv.org/abs/2205.14135')
    group.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'sgd', 'muon', 'dist_muon', 'lion', 'soap',
                                'adaptive_muon', 'angular_muown', 'muown',
                                'angular_muown_simplified', 'muown_classical'],
                       help='Optimizer function. '
                            'Note: dist_muon is deprecated; use --optimizer muon '
                            'with --use-distributed-optimizer instead. '
                            'muown is Muon with explicit row-magnitude control '
                            '(arXiv:2605.10797).')

    # Muown (row-norm controlled Muon, arXiv:2605.10797)
    group.add_argument('--muown-magnitude-lr-scale', type=float, default=1.0,
                       help='Multiplier on the base lr for the Muown row-magnitude '
                            '(l-infinity sign) update.')
    group.add_argument('--muown-momentum', type=float, default=0.95,
                       help='Momentum for both Muown components (direction and magnitude).')
    group.add_argument('--no-muown-nesterov', action='store_false',
                       dest='muown_nesterov',
                       help='Disable Nesterov lookahead momentum in Muown.')
    group.add_argument('--muown-num-ns-steps', type=int, default=5,
                       help='Newton-Schulz iterations for the Muown direction update.')
    group.add_argument('--muown-scale-mode', type=str, default='spectral',
                       choices=['spectral', 'unit'],
                       help='Scaling of the orthogonalized Muown direction update.')
    group.add_argument('--muown-extra-scale-factor', type=float, default=1.0,
                       help='Additional multiplier on the Muown direction update.')
    group.add_argument('--muown-max-row-norm', type=float, default=None,
                       help='Optional upper clamp on Muown row magnitudes.')
    group.add_argument('--muown-cpu-offload', action='store_true',
                       help='Keep the Muown momentum in pinned host memory, streamed through '
                            'the optimizer step (transfers overlapped with Newton-Schulz).')

    # nGPT weight normalizer (arXiv:2410.01131)
    group.add_argument('--weight-normalizer', action='store_true',
                       help='Renormalize weight matrices after every optimizer step (nGPT). '
                            'This is what keeps weights, and hence hidden states, on the unit '
                            'hypersphere when the trunk has no LayerNorm/RMSNorm.')
    group.add_argument('--weight-normalizer-row-norm-outputs', action='store_false',
                       dest='weight_normalizer_out_norm_dim_0',
                       help='Row-normalize output projections instead of column-normalizing '
                            'them. Column norm (the default) is the strict nGPT convention of '
                            'normalizing along the embedding dimension, and is also the '
                            'tensor-parallel-local choice.')
    group.add_argument('--weight-normalizer-bounded', action='store_true',
                       help='Project weights onto the ball (shrink-only) rather than pinning '
                            'every row to the sphere.')
    group.add_argument('--weight-normalizer-max-norm', type=float, default=1.0,
                       help='Target row/column norm for the weight normalizer.')
    group.add_argument('--weight-normalizer-skip-embeddings', action='store_false',
                       dest='weight_normalizer_normalize_embeddings',
                       help='Do not normalize the token embedding matrix.')
    group.add_argument('--weight-normalizer-constrain-head', action='store_false',
                       dest='weight_normalizer_head_unconstrained',
                       help='Normalize the LM head too. By default the head is left '
                            'unconstrained (qwen3-style row growth) and controlled by weight '
                            'decay instead.')
    group.add_argument('--ngpt-scaler-lr-mult', type=float, default=1.0,
                       help='Learning-rate multiplier for nGPT scaler parameters (LERP alphas, '
                            's_qk, s_uv). On a normalized architecture these carry all the '
                            'magnitude information, so they often want a larger step than the '
                            'direction-carrying weight matrices.')
    group.add_argument('--ngpt-scaler-wd-mult', type=float, default=0.0,
                       help='Weight-decay multiplier for nGPT scaler parameters. 0 by default: '
                            'decaying them toward zero fights the geometry.')
    group.add_argument('--weight-normalizer-every-n-steps', type=int, default=1,
                       help='Run the weight normalizer only every N optimizer steps.')
    group.add_argument('--optimizer-cpu-offload', action='store_true',
                       help='Offload optimizer state to CPU')
    group.add_argument('--optimizer-cuda-graph', action='store_true',
                       help='Enable CUDA graph for optimizer step')
    group.add_argument('--optimizer-offload-fraction', type=float, default=1.0,
                          help='Ratio of optimizer state to offload to CPU')
    group.add_argument('--use-torch-optimizer-for-cpu-offload', action='store_true',
                       help="Use torch.optim.Optimizer instead of Megatron's optimizer in optimizer cpu offload mode.")
    group.add_argument('--overlap-cpu-optimizer-d2h-h2d', action='store_true', default=False,
                       help='Overlap CPU optimizer step, gradients D2H and updated parameters H2D.')
    group.add_argument('--dump-param-to-param-group-map', type=str, default=None,
                        help="Path to a file containing parameter-to-parameter-group mapping. "
                        "Provide a JSON file that specifies which parameters belong to which "
                        "parameter group for global coordination.")
    group.add_argument('--no-pin-cpu-grads', action='store_false', dest='pin_cpu_grads',
                       help='Disable pinning of CPU memory for gradients.')
    group.add_argument('--no-pin-cpu-params', action='store_false', dest='pin_cpu_params',
                       help='Disable pinning of CPU memory for parameters.')
    group.add_argument('--dataloader-type', type=str, default=None,
                       choices=['single', 'cyclic', 'external'],
                       help='Single pass vs multiple pass data loader')
    group.add_argument('--no-persist-layer-norm', action='store_true',
                       help='Disable using persistent fused layer norm kernel. '
                       'This kernel supports only a set of hidden sizes. Please '
                       'check persist_ln_hidden_sizes if your hidden '
                       'size is supported.')
    group.add_argument('--no-gradient-accumulation-fusion',
                       action='store_false',
                       help='Disable fusing gradient accumulation to weight '
                       'gradient computation of linear layers',
                       dest='gradient_accumulation_fusion')
    group.add_argument('--use-mcore-models', action='store_true',
                       dest='deprecated_use_mcore_models',
                       help='DEPRECATED. Use the implementation from megatron core.'
                       'Now ignored and mcore models are the default.')

    return parser


def _add_rerun_machine_args(parser):
    from megatron.training.config import RerunStateMachineConfig

    rerun_factory = ArgumentGroupFactory(RerunStateMachineConfig, exclude=["check_for_nan_in_loss"])
    group = rerun_factory.build_group(parser, "rerun engine")

    return parser


def _add_initialization_args(parser):
    from megatron.training.config import RNGConfig

    rng_factory = ArgumentGroupFactory(RNGConfig)
    group = rng_factory.build_group(parser, "RNG and initialization")

    group.add_argument('--init-method-xavier-uniform', action='store_true',
                       help='Enable Xavier uniform parameter initialization')

    return parser


def _add_learning_rate_args(parser):
    from megatron.training.config import SchedulerConfig

    sched_factory = ArgumentGroupFactory(SchedulerConfig, exclude=["no_weight_decay_cond_type"])
    group = sched_factory.build_group(parser, title="learning rate and weight decay")

    group.add_argument('--lr', type=float, default=None,
                       help='Initial learning rate. Depending on decay style '
                       'and initial warmup, the learning rate at each '
                       'iteration would be different.')
    group.add_argument('--warmup', type=int, default=None,
                       help='Old lr warmup argument, do not use. Use one of the'
                       '--lr-warmup-* arguments above')
    group.add_argument('--min-lr', type=float, default=0.0,
                       help='Minimum value for learning rate. The scheduler'
                       'clip values below this threshold.')
    group.add_argument('--decoupled-lr', type=float, default=None,
                       help='Separate learning rate for the input and output layer')
    group.add_argument('--decoupled-min-lr', type=float, default=None,
                       help='Minimum value for learning rate for the input and output layer. The scheduler'
                       'clip values below this threshold')
    group.add_argument('--freeze-all-layers', action='store_true',
                       help='Freeze all layers of the model.')

    return parser


def _add_checkpointing_args(parser):
    from megatron.training.config import CheckpointConfig

    ckpt_factory = ArgumentGroupFactory(CheckpointConfig, exclude=["most_recent_k", "save_tokenizer_assets", "save_optim", "save_rng", "load_optim", "load_rng"])
    group = ckpt_factory.build_group(parser, "checkpointing")

    group.add_argument('--no-save-optim', action='store_true', default=None,
                       help='Do not save current optimizer.')
    group.add_argument('--no-save-rng', action='store_true', default=None,
                       help='Do not save current rng state.')
    group.add_argument('--no-load-optim', action='store_true', default=None,
                       help='Do not load optimizer when loading checkpoint.')
    group.add_argument('--no-load-rng', action='store_true', default=None,
                       help='Do not load rng state when loading checkpoint.')
    group.add_argument('--override-ckpt-iteration', type=int, default=None,
                       help='Override the iteration stored in the loaded checkpoint. '
                            'Also resets consumed_train_samples accordingly so the '
                            'data loader replays samples from that iteration onward.')
    group.add_argument('--use-dist-ckpt', action='store_true',
                       dest='use_dist_ckpt_deprecated',
                       help='Deprecated: see --ckpt-format.')
    group.add_argument('--dist-ckpt-format',
                       dest='dist_ckpt_format_deprecated',
                       help='Deprecated: see --ckpt-format.')
    group.add_argument('--dist-ckpt-workers', type=int, default=1,
                       help='Number of workers for distributed checkpointing. '
                       'Only used for async save. '
                       'If set to 1, the checkpointing is performed in a single process.')
    group.add_argument('--ckpt-fully-parallel-save', action='store_true',
                       dest='ckpt_fully_parallel_save_deprecated',
                       help='Deprecated: see --no-ckpt-fully-parallel-save.')
    # OELLM online weight averaging (megatron/training/weight_averaging.py)
    group.add_argument('--weight-avg-shape', type=str, default=None,
                       choices=['uniform', 'linear', '1-sqrt', 'linear-decay', 'cosine', 'ema'],
                       help='OELLM: keep a host-memory average of the model weights over snapshots every '
                       '--weight-avg-interval iterations from --weight-avg-start to --weight-avg-end, '
                       'weighted to emulate a decay (1-sqrt / linear-decay / cosine, optionally to '
                       '--weight-avg-floor x peak), uniform, linear (1:2:..:n) or an EMA; saved with the '
                       'fsdp_dtensor checkpoint as weight_avg.* (megatron/training/weight_averaging.py).')
    group.add_argument('--weight-avg-start', type=int, default=None,
                       help='OELLM: iteration of the first weight-averaging snapshot.')
    group.add_argument('--weight-avg-interval', type=int, default=50,
                       help='OELLM: iterations between weight-averaging snapshots.')
    group.add_argument('--weight-avg-end', type=int, default=None,
                       help='OELLM: last iteration a snapshot may fall on (default --train-iters).')
    group.add_argument('--weight-avg-floor', type=float, default=0.0,
                       help='OELLM: the emulated decay ends at this fraction of the peak (1-sqrt / '
                       'linear-decay / cosine shapes).')
    group.add_argument('--weight-avg-ema-beta', type=float, default=0.9,
                       help='OELLM: --weight-avg-shape ema: acc = beta acc + (1 - beta) theta per snapshot.')
    group.add_argument('--weight-avg-dtype', type=str, default='fp32', choices=['fp32', 'fp64'],
                       help='OELLM: dtype of the host accumulator (fp64: bit-identical to an offline '
                       'merge_megatron.py merge of the same saves).')
    group.add_argument('--log-lr-groups', action='store_true',
                       help='OELLM: append every optimizer param group\'s learning rate (and its '
                       'min_lr / max_lr bounds) to the iteration log line.')
    return parser


def _add_mixed_precision_args(parser):
    group = parser.add_argument_group(title='mixed precision')

    group.add_argument('--grad-reduce-in-bf16', action='store_true',
                       help='Reduce gradients in bfloat16.')
    group.add_argument('--loss-scale', type=float, default=None,
                       help='Static loss scaling, positive power of 2 '
                       'values can improve fp16 convergence. If None, dynamic'
                       'loss scaling is used.')
    group.add_argument('--initial-loss-scale', type=float, default=2**32,
                       help='Initial loss-scale for dynamic loss scaling.')
    group.add_argument('--min-loss-scale', type=float, default=1.0,
                       help='Minimum loss scale for dynamic loss scaling.')
    group.add_argument('--loss-scale-window', type=float, default=1000,
                       help='Window over which to raise/lower dynamic scale.')
    group.add_argument('--hysteresis', type=int, default=2,
                       help='hysteresis for dynamic loss scaling')
    group.add_argument('--attention-softmax-in-fp32', action='store_true',
                       help='Run attention masking and softmax in fp32.')
    group.add_argument('--accumulate-allreduce-grads-in-fp32',
                       action='store_true',
                       help='Gradient accumulation and all-reduce in fp32.')
    group.add_argument('--fp16-lm-cross-entropy', action='store_true',
                       help='Move the cross entropy unreduced loss calculation'
                       'for lm head to fp16.')
    group.add_argument('--reuse-grad-buf-for-mxfp8-param-ag', action='store_true',
                       help='If True, reuse the grad buffer for MXFP8 parameter all-gather.')
    group.add_argument('--mamba-training-ssm-states-dtype', type=str,
                       choices=['fp32', 'bf16'], default=None,
                       help='Dtype of the materialized inter-chunk SSM states in Mamba training')

    return parser


def _add_distributed_args(parser):
    from megatron.training.config import DistributedInitConfig

    dist_init_factory = ArgumentGroupFactory(DistributedInitConfig)
    group = dist_init_factory.build_group(parser, "distributed init")

    group.add_argument('--decoder-first-pipeline-num-layers',
                       type=int, default=None,
                       help=('The number of transformer layers on the first pipeline stage of the decoder. '
                       'Default None is even split of transformer layers across all pipeline stages'))
    group.add_argument('--decoder-last-pipeline-num-layers',
                       type=int, default=None,
                       help=('The number of transformer layers on the last pipeline stage of the decoder. '
                       'Default None is even split of transformer layers across all pipeline stages'))
    group.add_argument('--pipeline-model-parallel-layout',
                       type=str, default=None,
                       help=('A string that describes a custom pipeline model parallel layout. '
                       'e.g., "E|(t|)*3,m|m||L". E, L, t, m denotes embedding, loss, transformer '
                       'decoder layer, and mtp layer, respectively. Stages are split by "|". '
                       'Replicated stages or layers can be described with multiplication. '
                       'Commas can be used cosmetically. '
                       'Default None is not using this argument to set the layout.'))
    group.add_argument('--model-parallel-size', type=int, default=None,
                       help='Old model parallel argument, do not use. Use '
                       '--tensor-model-parallel-size instead.')
    group.add_argument('--num-layers-per-virtual-pipeline-stage', type=int, default=None,
                       help='Number of layers per virtual pipeline stage')
    group.add_argument('--num-virtual-stages-per-pipeline-rank', type=int, default=None,
                       help='Number of virtual pipeline stages per pipeline parallelism rank')
    group.add_argument('--no-overlap-p2p-communication', action='store_false',
                       help='overlap pipeline parallel communication with forward and backward chunks in 1F1B',
                       dest='overlap_p2p_comm')
    group.add_argument('--overlap-grad-reduce', action='store_true',
                       default=False, help='If set, overlap DDP grad reduce.')
    group.add_argument('--ddp-num-buckets', type=int, default=None,
                       help='Number of buckets for data-parallel communication')
    group.add_argument('--ddp-bucket-size', type=int, default=None,
                       help='Bucket size for data-parallel communication')
    group.add_argument('--ddp-pad-buckets-for-high-nccl-busbw', action='store_true',
                       default=False, help='If set, make sure the bucket size is divisible by a large power '
                       'of 2 (2^16) to ensure NCCL collectives have high bus bandwidth at large DP counts, '
                       'since NCCL message size (which for ring algorithms is bucket_size / dp_size) '
                       'apparently needs to be divisible by a power of 2 for high busbw.')
    group.add_argument('--ddp-reduce-scatter-with-fp32-accumulation', action='store_true',
                       default=False, help='If set, use a reduce-scatter implementation which sends lower-precision '
                       'values over the wire (using an all-to-all to keep total communication overhead in line '
                       'with the standard ring implementation) but performs accumulation locally in FP32.')
    group.add_argument('--ddp-param-name-patterns-for-fp32-local-accumulation', nargs='+', default=[],
                       help='List of param_name patterns (in Python\'s fnmatch format) to match against '
                       'to do local gradient accumulation in FP32. The special pattern \'all\' matches '
                       'every parameter.')
    group.add_argument('--ddp-average-in-collective', action='store_true',
                       default=False, help='If set, average directly in data-parallel communication collective.')
    group.add_argument('--overlap-param-gather', action='store_true',
                       default=False, help='If set, overlap param all-gather in distributed optimizer.')
    group.add_argument('--overlap-param-gather-with-optimizer-step', action='store_true',
                       default=False, help='If set, overlap param all-gather of first bucket with optimizer step.')
    group.add_argument('--no-align-param-gather', action='store_false',
                       help='If not set, all PP stages will launch param all-gathers simultaneously. '
                       'Otherwise, each PP stage will independently launch as needed.',
                       dest='align_param_gather')
    group.add_argument('--use-distributed-optimizer', action='store_true',
                       help='Use distributed optimizer.')
    group.add_argument('--no-use-layer-wise-param-layout',
                       action='store_false',
                       dest='use_layer_wise_param_layout',
                       help='Opt out of the precomputed LayerWise param layout. When set, '
                       'falls back to the legacy LayerWise ping-pong path: all params '
                       '(including non-Muon embeddings, biases, layernorm) live in a single '
                       'LayerWise buffer and the optimizer uses the allgather_params() codepath. '
                       'The default (precomputed layout) routes non-Muon params through a '
                       'separate DistributedOptimizer with byte-level sharding, which is faster '
                       'and uses less padding but produces different bf16 reduction ordering '
                       'and so will not match legacy-path loss curves bit-for-bit.')
    group.add_argument('--use-nccl-ub', action='store_true', dest='nccl_ub',
                       help='Use the userbuffer registration for DP/FSDP communication buffers.'
                       'This option will reduce GPU SM usage for the DP/FSDP communication,'
                       'which is improving the performance of the overlapped computation.')
    group.add_argument('--disable-symmetric-registration', action='store_true', dest='disable_symmetric_registration',
                       default=False, help='Disable symmetric (window) registration for NCCL userbuffer registration.'
                       'This option will force to use conventional (local) userbuffer registration when use-nccl-ub is set.')
    group.add_argument('--fsdp-manual-registration', action='store_true', dest='fsdp_manual_registration',
                       default=False, help='Manually register the FSDP communication buffers to NCCL user buffer.'
                       'This option is only effective when use-megatron-fsdp and use-nccl-ub is set.')
    group.add_argument('--create-all-gather-group', action='store_true',
                       help='Create a separate process group for all-gather operations '
                       'to overlap reduce-scatter and all-gather operations.')
    group.add_argument('--data-parallel-sharding-strategy', type=str, default='optim_grads_params',
                       choices=['no_shard', 'optim', 'optim_grads', 'optim_grads_params'],
                       help='Sharding strategy of data parallelism.')
    group.add_argument('--outer-dp-sharding-strategy', type=str, default='no_shard',
                       choices=['no_shard', 'optim'],
                       help='Sharding strategy for outer data parallel group in Hybrid Sharded Data Parallel (HSDP) mode. '
                            'Valid values are "no_shard" (DP Replication) and "optim" (Optimizer State Hybrid Sharding). '
                            'The "optim" option is only supported when --data-parallel-sharding-strategy is "optim_grads_params". '
                            'This option is only effective when Hybrid FSDP is enabled (i.e., when dp_outer_dim is not None). '
                            'Default: "no_shard".')
    group.add_argument('--no-gradient-reduce-div-fusion', action='store_false', dest='gradient_reduce_div_fusion',
                       help='If not set, fuse the division in gradient reduce.')
    group.add_argument('--fsdp-double-buffer', action='store_true',
                       help="Enable double buffering for temporary memory needed for Megatron FSDP communications. "
                        "Double-buffering the communication memory improves memory management efficiency by "
                        "reusing previously allocated buffers, rather than creating new buffers for each FSDP communication. "
                        "This is required for user buffer registration and is enabled by default when using NCCL user buffers.")
    group.add_argument('--fsdp-fp8-param-gather', type=str, default='none',
                       choices=['none', 'experts', 'all'],
                       help='Megatron-FSDP: all-gather bf16 weights through FP8 E4M3 with one fp32 '
                            'scale per 128 elements (~1.03 instead of 2 bytes per element); the '
                            'GEMMs stay bf16 on the dequantized weights. experts: only '
                            'expert-parallel buckets; all: every bf16 bucket.')
    group.add_argument('--fsdp-param-gather-format', type=str, default='fp8', choices=['fp8', 'int4'],
                       help='Wire format of --fsdp-fp8-param-gather: fp8 (E4M3) or int4 (symmetric, one '
                            'fp32 scale per 128 elements, ~0.53 bytes per element; the forward runs on '
                            'the INT4 weights: quantization-aware training for W4A16 deployment).')
    group.add_argument('--qat-format', type=str, default='none',
                       help='Quantization-aware training (megatron/core/quantization/int4_fake_quant.py): '
                            'fake-quantize the --qat-targets weights after every Megatron-FSDP parameter '
                            'all-gather (forward and backward see them, straight-through gradient to the '
                            'fp32 main weights). none | q4_k_m (llama.cpp Q4_K_M: Q4_K, the ffn_down tensors '
                            'it stores as Q6_K per --qat-q6k-tensors) | q4_k | q6_k | q4_0 | q5_0 | q8_0 | '
                            'sym<g> | asym<g> (INT4 RTN, groups of g).')
    group.add_argument('--qat-targets', nargs='+', default=['experts'],
                       choices=['experts', 'shared_experts', 'attention', 'dense_mlp'],
                       help='Weights --qat-format applies to (routed experts by default).')
    group.add_argument('--qat-start-iter', type=int, default=0,
                       help='First iteration (completed steps) whose forward runs fake-quantized.')
    group.add_argument('--qat-q6k-tensors', type=str, default='skip', choices=['skip', 'q6_k', 'q4_k'],
                       help='--qat-format q4_k_m: the ffn_down tensors llama.cpp Q4_K_M stores as Q6_K '
                            '(use_more_bits layers): not fake-quantized (skip), Q6_K, or Q4_K.')
    group.add_argument('--suggested-communication-unit-size', type=int, default=None,
                   help='Specifies the number of elements to communicate at once during FSDP (Fully Sharded Data Parallel) operations. '
                        'This flag also affects FSDP all-gather prefetch behavior. Setting a larger value increases the communication buffer size, '
                        'while a smaller value disables prefetching and may degrade performance. Adjust this value based on your system\'s memory '
                        'and performance requirements.')
    group.add_argument('--keep-fp8-transpose-cache', action='store_true',
                       help='If set, keep the fp8 transpose cache when using Megatron FSDP.')
    group.add_argument('--enable-full-sharding-in-hsdp', action='store_true',
                       help='If set, enable full sharding in megatron-fsdp Hybrid Sharded Data Parallel (HSDP) mode.')
    group.add_argument('--num-distributed-optimizer-instances', type=int, default=1,
                       help='Number of Distributed Optimizer copies across Data Parallel domain.')
    group.add_argument('--torch-fsdp2-no-reshard-after-forward', action='store_false', dest='torch_fsdp2_reshard_after_forward',
                       help='Whether to reshard weights after forward pass when using PyTorch FSDP2. '
                       'Set to enable FSDP ZeRO-2.')
    group.add_argument('--cp-comm-type', nargs='+', type=str, default=["p2p"],
                       help='Inter-gpu communication type for context parallelism: '
                       'p2p, a2a, allgather or a2a+p2p. If a single string is provided, '
                       'all layers will share the same communication type. Users can also '
                       'specify separated types for each layer like '
                       '--cp-comm-type p2p p2p a2a a2a a2a+p2p a2a+p2p')
    group.add_argument('--fake-process-group', action='store_true', default=False,
                       help='If set, initialize with fake distributed process group and all distributed communication operations will be skipped. \
                       This is quite useful for profiling memory usage of distributed training with just one GPU. \
                       Setting WORLD_SIZE and RANK to the specific values for target distribtued scale.')
    return parser


def _add_validation_args(parser):
    from megatron.training.config import ValidationConfig

    val_factory = ArgumentGroupFactory(ValidationConfig)
    group = val_factory.build_group(parser, "validation")

    return parser


def _add_tokenizer_args(parser):
    from megatron.training.config import TokenizerConfig

    tokenizer_factory = ArgumentGroupFactory(TokenizerConfig)
    group = tokenizer_factory.build_group(parser, "tokenizer")

    return parser


def _add_data_args(parser):
    group = parser.add_argument_group(title='data and dataloader')

    group.add_argument('--data-path', nargs='*', default=None,
                       help='The weight and prefix list for a set of train, validation, and test'
                       'datasets which split according to --split. The accepted formats are: '
                       '(1) a single prefix, '
                       '(2) a list of weight prefix pairs e.g. weight1 prefix1 weight2 prefix2, '
                       '(3) a list of prefixes e.g. prefix1 prefix2. '
                       'For (3), weights are inferred from the lengths of the contributing datasets. '
                       'This argument is exclusive to the other independent --*-data-path arguments.')
    group.add_argument('--phase-transition-iterations', type=str, default=None,
                       help='Comma-separated list of iterations where phase '
                       'transitions occur. Requires fixed global batch size across phases.')
    group.add_argument('--phase-transition-variable-batch', action='store_true', default=False,
                       help='Allow another global batch size in each phase (e.g. constant tokens per step '
                       'across a sequence-length curriculum): no global-batch-size check against the '
                       'checkpoint; the LR scheduler (which counts samples) continues at the same iteration '
                       '(num_steps = iteration x the current global batch size, its other settings from '
                       'the arguments: implies --override-opt-param-scheduler). Requires '
                       '--phase-transition-iterations.')
    group.add_argument('--phase-start-consumed-samples', type=int, default=None,
                       help='--phase-transition-variable-batch: consumed_train_samples at the start of the '
                       'current phase (e.g. 23691 x 8192 for a phase entered at iteration 23691 from a '
                       'phase at global batch 8192). The data position inside the phase is then '
                       'consumed_train_samples (from the checkpoint) minus this, instead of (iteration - '
                       'phase start) x the current global batch size -- which is wrong once the global '
                       'batch size changes inside a phase (it would replay or skip samples). Required '
                       'with a --data-sampler-reference-global-batch-size other than --global-batch-size.')
    group.add_argument('--phase-start-iteration', type=int, default=None,
                       help='With --phase-start-consumed-samples: the REFERENCE run\'s iteration at which the '
                       'current phase starts (0 or one of --phase-transition-iterations). The phase -- its '
                       'training dataset (size), the data position in it and its end (the exit at the next '
                       'phase transition) -- is then located from the data position, reference iteration = '
                       'this + (consumed_train_samples - --phase-start-consumed-samples) / reference global '
                       'batch size, instead of from this run\'s iteration counter, which advances faster at a '
                       'smaller global batch size (an arm at 1/8 of the batch from iteration 23300 of a phase '
                       'that ends at 23691 reaches iteration 23691 after 391 steps, the phase\'s data end only '
                       'after 3128). Required with a --data-sampler-reference-global-batch-size other than '
                       '--global-batch-size inside a phase.')
    group.add_argument('--split', type=str, default=None,
                       help='Comma-separated list of proportions for training,'
                       ' validation, and test split. For example the split '
                       '`90,5,5` will use 90%% of data for training, 5%% for '
                       'validation and 5%% for test.')
    group.add_argument('--train-data-path', nargs='*', default=None,
                       help='The weight and prefix list for an independent train dataset. '
                       'Follows the same pattern rules as --data-path.')
    group.add_argument('--valid-data-path', nargs='*', default=None,
                       help='The weight and prefix list for an independent validation dataset. '
                       'Follows the same pattern rules as --data-path.')
    group.add_argument('--fixed-valid-data-path', nargs='*', default=None,
                       help='Fixed held-out validation sets, one unweighted prefix each, evaluated independently '
                       'and completely at every evaluation (implies --multiple-validation-sets and '
                       '--full-validation; names: --validation-set-names). Training keeps its --data-path / '
                       '--data-args-path and --split: its datasets (and their cache) are built as without this '
                       'flag, only the split\'s validation part is not used.')
    group.add_argument('--fixed-valid-seq-lengths', nargs='*', type=int, default=None,
                       help='A sequence length per --fixed-valid-data-path set (e.g. 4096 for short-context sets and '
                       '65536 for a long-context set); default: --valid-seq-length for every set.')
    group.add_argument('--valid-seq-length', type=int, default=None,
                       help='Sequence length of the validation sets and of evaluation (default: --seq-length), '
                       'e.g. one short-context validation set across the stages of a sequence-length curriculum. '
                       'The eval micro / global batch sizes default to the training ones at the same tokens.')
    group.add_argument('--test-data-path', nargs='*', default=None,
                       help='The weight and prefix list for an independent test dataset. '
                       'Follows the same pattern rules as --data-path.')
    group.add_argument('--data-args-path', type=str, default=None,
                       help='Path to data-args. Instead of feeding `--data-path` '
                       'with weighted dataset, we pass in a file path from which '
                       'we read that argument. This is useful when the list of data is '
                       'too big.')
    group.add_argument('--per-split-data-args-path', type=str, default=None,
                       help='Path to per-split-data-args. Instead of feeding '
                       '`--(train|valid|test)-data-path` with weighted dataset, '
                       'we pass in a file path from which we read those arguments. '
                       'This is useful when the list of data is too big. Format is a '
                       'json file with `train`, `valid, `test` keys')
    group.add_argument('--per-dataset-sequences-path', default=None,
                       help='Path to a json file with the sequences per dataset. Check the tools/build_sequences_per_dataset.py script to build this file.')
    group.add_argument('--dataloader-fast-cache-load', action='store_true',
                       help='Option to use the fast cache loading path when building the datasets. Requires all the dataset caches to be built and stored in --data-cache-path.')
    group.add_argument('--dataloader-index-bundle', default=None,
                       help='Prefix of an index bundle (<prefix>.bin + <prefix>.json, built by '
                       'tools/prepare_cache.py --write-index-bundle): the cached dataset indices '
                       'it holds are byte-identical views of one file instead of one file each, '
                       'and no rank waits for rank 0 to build first. An index it lacks is loaded '
                       'from --data-cache-path.')
    group.add_argument('--dataloader-defer-npy-index-mmap', action='store_true',
                       help='Defer the mmap of the dataset indexes (.npy files) until the first access. Requires all the dataset caches to be built and stored in --data-cache-path.')
    group.add_argument('--data-cache-path', default=None,
                       help='Path to a directory to hold cached index files.')
    group.add_argument('--no-mmap-bin-files', action='store_false',
                       help='Disable mmap-ing of .bin files.',
                       dest='mmap_bin_files')
    group.add_argument('--mock-data', action='store_true',
                       help='Skip data loading and validation and opt for artificial '
                       'generation of mock data when an implementation is available.')
    group.add_argument('--seq-length', type=int, default=None,
                       help='Maximum sequence length to process.')
    group.add_argument('--encoder-seq-length', type=int, default=None,
                       help='Maximum encoder sequence length to process.'
                       'This should be exclusive of --seq-length')
    group.add_argument('--decoder-seq-length', type=int, default=None,
                       help="Maximum decoder sequence length to process.")
    group.add_argument('--sample-rate', type=float, default=1.0,
                       help='sample rate for training data. Supposed to be 0 '
                            ' < sample_rate < 1')
    group.add_argument('--mask-prob', type=float, default=0.15,
                       help='Probability of replacing a token with mask.')
    group.add_argument('--short-seq-prob', type=float, default=0.1,
                       help='Probability of producing a short sequence.')
    group.add_argument('--num-workers', type=int, default=2,
                       help="Dataloader number of workers.")
    group.add_argument('--dataloader-prefetch-factor', type=int, default=None,
                       help='Number of batches each dataloader worker keeps '
                       'prefetched. Deepens the buffer that absorbs parallel-'
                       'filesystem read-latency spikes without adding more '
                       'concurrent readers. Requires --num-workers > 0. '
                       'Unset = torch default (2).')
    group.add_argument('--reset-position-ids', action='store_true',
                       help='Reset posistion ids after end-of-document token.')
    group.add_argument('--reset-attention-mask', action='store_true',
                       help='Reset self attention mask after '
                       'end-of-document token.')
    group.add_argument('--dataloader-add-bos', action='store_true',
                       help='Prepend the tokenizer BOS token to every document at load time '
                       '(the tokenized data carries only an EOD at each document end).')
    group.add_argument('--dataloader-loss-mask-sidecar', action='store_true',
                       help='OELLM: multiply the loss mask by per-token loss weights read from '
                       '<prefix>.lossmask (+ .lossmask.json) wherever a dataset of the blend has that '
                       'sidecar (megatron/core/datasets/loss_mask_sidecar.py): masked chat documents '
                       '(assistant-only loss) blended with plain documents. Other datasets unchanged.')
    group.add_argument('--loss-token-floor', type=float, default=0.0, metavar='F',
                       help='OELLM: divide a micro-batch\'s summed loss by max(its loss tokens, '
                       'ceil(F x its label positions)) instead of its loss tokens. 0 (default): the '
                       'per-micro-batch mean. 1: a token mean with a constant denominator, so a '
                       'sparsely masked sample (assistant-only loss on a short answer after a long '
                       'prompt) is not up-weighted per token; MoE aux / z-loss scaling unchanged '
                       '(megatron/training/loss_groups.py floored_token_count). Not with '
                       '--calculate-per-token-loss.')
    group.add_argument('--log-loss-groups', nargs='+', type=str, default=None,
                       metavar='NAME=REGEX',
                       help='OELLM: also log the training loss per group of blend datasets as '
                       '"lm loss [NAME]"; a dataset belongs to the first group whose regex matches '
                       'its path (megatron/training/loss_groups.py; tensor-parallel size 1).')
    group.add_argument('--dataloader-inter-document-masking', action='store_true',
                       help='Return cu_seqlens marking document boundaries '
                       'within each sample so that attention is restricted '
                       'to individual documents. Note that --reset-attention-mask does NOT '
                       'achieve this: the GPT layer specs pin attn_mask_type to causal and TE '
                       'only reads attention_mask for padding and arbitrary mask types, so the '
                       'dataloader mask is silently discarded. This also restarts RoPE at every '
                       'document boundary, making --reset-position-ids redundant.')
    group.add_argument('--dataloader-document-segment-length', type=int, default=None,
                       help='With --dataloader-inter-document-masking: also cut every sample at '
                       'each multiple of this many tokens (a document boundary + position reset '
                       'there). A sample of k x N tokens then trains exactly as k contiguous '
                       'samples of N tokens in one packed micro-batch: fewer, larger micro-batches '
                       '(packed sequences take micro batch 1) at the same context length N.')
    group.add_argument('--packing-plan-path', nargs='+', default=None,
                       help='Packing plan directories (or directories of them): precomputed '
                       'sequences served in place of the training samples they list '
                       '(megatron/core/datasets/packing_plan.py; e.g. semantically grouped '
                       'documents for steps from a given checkpoint on). Sampler, consumed samples '
                       'and every unlisted sample stay as without the flag.')
    group.add_argument('--packing-plan-boundaries', choices=['doc', 'group', 'none'], default='doc',
                       help='cu_seqlens of plan sequences (with --dataloader-inter-document-masking): '
                       'doc = one segment per document piece, group = one per run of pieces of the '
                       'same plan group (semantic cluster), none = the whole sequence (attention '
                       'across documents).')
    group.add_argument('--packing-plan-at-end', choices=['exit', 'continue'], default='exit',
                       help='With --packing-plan-path: at the end of the planned steps save and exit '
                       '(exit; also refuses to start on an unplanned step) or train on the regular '
                       'samples from there on (continue).')
    group.add_argument('--packed-doc-attention-log-cu-seqlens', type=int, default=0,
                       help='With --dataloader-inter-document-masking, print this rank\'s '
                       'cu_seqlens for the first N calls to get_batch. cu_seqlens is a few '
                       'dozen bytes, so logging it is far cheaper than any runtime cross-check '
                       '-- and unlike a collective it cannot deadlock against the pipeline p2p '
                       'chain. Every rank sharing a data-parallel index must print identical '
                       'values for a given call index; verify with '
                       'scripts/korbi/check_cu_seqlens_agreement.py. DEBUG ONLY: the readback '
                       'it needs is the per-microbatch stream drain the scatter exists to '
                       'remove. OELLM patch, see megatron/training/packed_doc_attention.py.')
    group.add_argument('--eod-mask-loss', action='store_true',
                       help='Mask loss for the end of document tokens.')
    group.add_argument('--no-create-attention-mask-in-dataloader', action='store_false',
                       help='If set, do not create attention_masks in dataloader.',
                       dest='create_attention_mask_in_dataloader')
    group.add_argument('--num-dataset-builder-threads', type=int, default=1,
                       help='Number of parallel threads per rank for dataset builder')
    group.add_argument('--object-storage-cache-path', type=str, default=None,
                       help='Path to cache index files when using s3 or msc dataloader')
    group.add_argument('--mid-level-dataset-surplus', type=float, default=0.005,
                       help='The sample surplus to build for the mid-level datasets(s)')
    group.add_argument('--allow-ambiguous-pad-tokens', action='store_true',
                       help='Whether to prevent pad tokens already present in the dataset '
                       'from being masked out when the pad token incorrectly shares the same id '
                       'with other special tokens in the tokenizer. Note that this argument has '
                       'no effect when the tokenizer correctly provides a unique id for the pad. '
                       'Masking out such ambiguous pad tokens results in training instability. '
                       'Such a scenario is best resolved by fixing the tokenizer; leaving this '
                       'option as False provides a workaround. '
                       'When left to the default of False, any token ids that collide with the '
                       'pad token id - as provided by the tokenizer - will not be masked out of '
                       'the loss calculation: it cannot be determined whether they are truly pad. '
                       'If instead this argument is set, the training flow will treat all tokens '
                       'that share the same id as the pad token as true pad tokens, potentially '
                       'causing severe training instability.')
    group.add_argument('--fim-data', action='store_true', help='Whether to use the FIM dataset.')
    group.add_argument('--fim-rate', type=float, default=0.5,
                       help='Probability to convert a training sample into a FIM format.')
    group.add_argument('--fim-spm-rate', type=float, default=0.5,
                       help='Probability that the a FIM sample uses the SPM format over the PSM format.')
    group.add_argument('--fim-split-sample', type=str, default=None,
                       help='String around which to split the sample for FIM.')
    group.add_argument('--fim-fragment-rate', type=float, default=None,
                       help='Rate of FIM on each fragment when --fim-split-sample is not None.')
    group.add_argument('--fim-no-prefix', type=str, default=None,
                       help='Do not apply FIM to fragments that start with this prefix')
    group.add_argument('--fim-prefix-token', type=str, default='<fim_prefix>',
                       help='FIM prefix token')
    group.add_argument('--fim-middle-token', type=str, default='<fim_middle>',
                       help='FIM middle token')
    group.add_argument('--fim-suffix-token', type=str, default='<fim_suffix>',
                       help='FIM suffix token')
    group.add_argument('--fim-pad-token', type=str, default='<fim_pad>',
                       help='FIM PAD token')
    group.add_argument('--fim-eod-token', type=str, default='<|endoftext|>',
                       help='FIM EOD token')
    return parser


def _add_autoresume_args(parser):
    group = parser.add_argument_group(title='autoresume')

    group.add_argument('--adlr-autoresume', action='store_true',
                       help='Enable autoresume on adlr cluster.')
    group.add_argument('--adlr-autoresume-interval', type=int, default=1000,
                       help='Intervals over which check for autoresume'
                       'termination signal')

    return parser


def _add_biencoder_args(parser):
    group = parser.add_argument_group(title='biencoder')

    # network size
    group.add_argument('--ict-head-size', type=int, default=None,
                       help='Size of block embeddings to be used in ICT and '
                        'REALM (paper default: 128)')
    group.add_argument('--biencoder-projection-dim', type=int, default=0,
                       help='Size of projection head used in biencoder (paper'
                        ' default: 128)')
    group.add_argument('--biencoder-shared-query-context-model', action='store_true',
                        help='Whether to share the parameters of the query '
                        'and context models or not')

    # checkpointing
    group.add_argument('--ict-load', type=str, default=None,
                       help='Directory containing an ICTBertModel checkpoint')
    group.add_argument('--bert-load', type=str, default=None,
                       help='Directory containing an BertModel checkpoint '
                       '(needed to start ICT and REALM)')

    # data
    group.add_argument('--titles-data-path', type=str, default=None,
                       help='Path to titles dataset used for ICT')
    group.add_argument('--query-in-block-prob', type=float, default=0.1,
                       help='Probability of keeping query in block for '
                       'ICT dataset')
    group.add_argument('--use-one-sent-docs', action='store_true',
                       help='Whether to use one sentence documents in ICT')
    group.add_argument('--evidence-data-path', type=str, default=None,
                       help='Path to Wikipedia Evidence frm DPR paper')

    # training
    group.add_argument('--retriever-report-topk-accuracies', nargs='+', type=int,
                        default=[], help="Which top-k accuracies to report "
                        "(e.g. '1 5 20')")
    group.add_argument('--retriever-score-scaling', action='store_true',
                       help='Whether to scale retriever scores by inverse '
                        'square root of hidden size')

    # faiss index
    group.add_argument('--block-data-path', type=str, default=None,
                       help='Where to save/load BlockData to/from')
    group.add_argument('--embedding-path', type=str, default=None,
                       help='Where to save/load Open-Retrieval Embedding'
                        ' data to/from')

    # indexer
    group.add_argument('--indexer-batch-size', type=int, default=128,
                       help='How large of batches to use when doing indexing '
                       'jobs')
    group.add_argument('--indexer-log-interval', type=int, default=1000,
                       help='After how many batches should the indexer '
                       'report progress')
    return parser


def _add_vision_args(parser):
    group = parser.add_argument_group(title="vision")

    # general vision arguements
    group.add_argument('--num-classes', type=int, default=1000,
                       help='num of classes in vision classificaiton task')
    group.add_argument('--img-h', type=int, default=224,
                       help='Image height for vision classification task')
    group.add_argument('--img-w', type=int, default=224,
                       help='Image height for vision classification task')
    group.add_argument('--num-channels', type=int, default=3,
                       help='Number of channels in input image data')
    group.add_argument('--patch-dim', type=int, default=16,
                       help='patch dimension')
    group.add_argument('--classes-fraction', type=float, default=1.0,
                       help='training with fraction of classes.')
    group.add_argument('--data-per-class-fraction', type=float, default=1.0,
                       help='training with fraction of data per class.')
    group.add_argument('--no-data-sharding', action='store_false',
                       help='Disable data sharding.',
                       dest='data_sharding')
    group.add_argument('--data-sampler-reference-dp-size', type=int, default=None,
                       help='cyclic dataloader: serve the sample order of a reference layout '
                       'of this many data-parallel ranks (x --data-sampler-reference-micro-'
                       'batch-size), whatever the actual layout -- the same samples per step '
                       'across a node-count change (MegatronPretrainingReferenceLayoutSampler). '
                       'The global batch size must stay the same.')
    group.add_argument('--data-sampler-reference-micro-batch-size', type=int, default=None,
                       help='the reference layout\'s micro-batch size (default: the actual '
                       'one); see --data-sampler-reference-dp-size')
    group.add_argument('--data-sampler-reference-global-batch-size', type=int, default=None,
                       help='the reference run\'s global batch size (default: the actual one); see '
                       '--data-sampler-reference-dp-size. Another (e.g. smaller) --global-batch-size then '
                       'trains, step by step, on consecutive slices of the reference run\'s sample stream '
                       '(k steps at 1/k of the batch = one reference step), and the training dataset (its '
                       'index and cache entry) is sized as the reference run\'s (train iterations x this). '
                       'With phases: also --phase-start-consumed-samples.')
    group.add_argument('--head-lr-mult', type=float, default=1.0,
                       help='learning rate multiplier for head during finetuning')

    # pretraining type and backbone selection`
    group.add_argument('--vision-pretraining', action='store_true',
                       help='flag to indicate vision pretraining')
    group.add_argument('--vision-pretraining-type', type=str, default='classify',
                       choices=['classify', 'inpaint', 'dino'],
                       help='pretraining objectives')
    group.add_argument('--vision-backbone-type', type=str, default='vit',
                       choices=['vit', 'mit', 'swin'],
                       help='backbone types types')
    group.add_argument('--swin-backbone-type', type=str, default='tiny',
                       choices=['tiny', 'base', 'h3'],
                       help='pretraining objectives')
    # inpainting arguments
    group.add_argument('--mask-type', type=str, default='random',
                       choices=['random', 'row'],
                       help='mask types')
    group.add_argument('--mask-factor', type=float, default=1.0,
                       help='mask size scaling parameter')

    # dino arguments
    group.add_argument('--iter-per-epoch', type=int, default=1250,
                       help='iterations per epoch')
    group.add_argument('--dino-local-img-size', type=int, default=96,
                       help='Image size for vision classification task')
    group.add_argument('--dino-local-crops-number', type=int, default=10,
                       help='Number of local crops')
    group.add_argument('--dino-head-hidden-size', type=int, default=2048,
                       help='Hidden dimension size in dino head')
    group.add_argument('--dino-bottleneck-size', type=int, default=256,
                       help='Bottle neck dimension in dino head ')
    group.add_argument('--dino-freeze-last-layer', type=float, default=1,
                       help='Freezing last layer weights')
    group.add_argument('--dino-norm-last-layer', action='store_true',
                       help='Disable Norm in last layer.')
    group.add_argument('--dino-warmup-teacher-temp', type=float, default=0.04,
                       help='warump teacher temperature')
    group.add_argument('--dino-teacher-temp', type=float, default=0.07,
                       help='teacher temperature')
    group.add_argument('--dino-warmup-teacher-temp-epochs', type=int, default=30,
                       help='warmup teacher temperaure epochs')

    return parser

def _add_moe_args(parser):
    group = parser.add_argument_group(title="moe")
    # General arguments
    group.add_argument('--num-experts', type=int, default=None,
                       help='Number of Experts in MoE (None means no MoE)')
    group.add_argument('--moe-layer-freq', type=moe_freq_type, default=1,
                       help='Frequency between MoE layers and Dense layers. Accepts either: '
                            '- An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers '
                            '- A string containing a Python list expression that defines a custom pattern, e.g.: '
                            '"([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0] '
                            'where 1 indicates an expert layer and 0 indicates a dense layer. '
                            'Examples: "([0]+[1]*23)": 1 dense layer followed by 23 expert layers, '
                            '"([1]*3+[0]*2)*2": Three expert layers followed by two dense layers, repeated twice.')
    group.add_argument('--moe-use-upcycling', action='store_true',
                       help='Load a checkpoint of a dense model, convert it into an MoE model, and save the converted model to the path specified by --save. '
                       'Upcycling is implemented on the top of distributed checkpointing, so it supports parallel modes different from the dense model.')
    # Router arguments
    group.add_argument('--moe-router-load-balancing-type', nargs='+', type=str,
                       choices=['aux_loss', 'seq_aux_loss', 'global_aux_loss', 'sinkhorn', 'quantile_balancing', 'none'],
                       default='aux_loss',
                       help='Determines the load balancing strategy for the router. "aux_loss" corresponds to the load balancing loss used in GShard and SwitchTransformer; "seq_aux_loss" corresponds to the load balancing loss used in DeepSeekV2, which computes the loss for each individual sample; "sinkhorn" corresponds to the balancing algorithm used in S-BASE; "quantile_balancing" (QB) uses dual coordinate descent on a per-expert bias to handle load balance internally; "none" implies no load balancing. The default is "aux_loss".')
    group.add_argument('--moe-aux-loss-coeff', type=float, nargs='+', default=0.0,
                       help='Scaling coefficient for the aux loss: a starting value of 1e-2 is recommended.')
    # Token dispatcher arguments
    # MoE communication overlap arguments

    group.add_argument('--moe-upcycling-granularity', type=int, default=1,
                       help='This param sepecifics how many times smaller is the expert hidden size compared with the original dense FFN hidden size. '
                       'For using granular upcycling strategy, please set this param as a positive integer. If this param is set to 1, it means using the default upcycling strategy.')
    return parser

def _add_mla_args(parser):
    group = parser.add_argument_group(title="mla")
    group.add_argument('--q-lora-rank', type=int, default=None,
                       help="Rank of Query tensor's low rank representation.")
    group.add_argument('--kv-lora-rank', type=int, default=32,
                       help="Rank of Key and Value tensors' low rank representation.")
    group.add_argument('--qk-head-dim', type=int, default=128,
                       help="Dimension of the head in the QK projection. q_head_dim = qk_head_dim + qk_pos_emb_head_dim")
    group.add_argument('--qk-pos-emb-head-dim', type=int, default=64,
                       help="Dimension of the position embedding in the QK projection.")
    group.add_argument('--v-head-dim', type=int, default=128,
                       help="Dimension of the head in the V projection.")
    group.add_argument('--rotary-scaling-factor', type=float, default=1.0,
                       help="Rotary scaling factor for the rotary embeddings.")
    group.add_argument('--mscale', type=float, default=1.0,
                       help="Mscale for YaRN RoPE in multi-latent attention.")
    group.add_argument('--mscale-all-dim', type=float, default=0.0,
                       help="Mscale all dimensions for YaRN RoPE in multi-latent attention.")
    group.add_argument('--mla-num-query-groups', type=int, default=None,
                       help="Grouped-query MLA: key/value heads up-projected from the KV latent "
                       "(None = one per query head). --qk-pos-emb-head-dim 0 makes MLA NoPE.")
    group.add_argument('--cache-mla-latents', action='store_true', default=False,
                       help="If set caches the mla down projected latents with mla flash decode.")
    group.add_argument(
        '--mla-down-proj-fusion',
        action='store_true',
        default=False,
        help="Enable fused q/kv down-projection and fused input layernorm when backend supports. "
             "Otherwise fall back to the unfused MLA.",
    )

    return parser

def _add_experimental_attention_variant_args(parser):
    group = parser.add_argument_group(title="experimental_attention_variant")
    # Linear attention
    group.add_argument('--linear-attention-freq', type=la_freq_type, default=None,
                       help='Frequency between LA (linear attention) layers and'
                            ' SDPA (scaled dot-product attention) layers. Accepts either: '
                            '- An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer '
                            '- A string containing a Python list expression that defines a custom pattern, e.g.: '
                            '"([1]*3+[0]*1)*3" evaluates to [1,1,1,0,1,1,1,0,1,1,1,0] '
                            'where 1 indicates an LA layer and 0 indicates a SDPA layer. '
                            'Examples: "([0]+[1]*23)": 1 SDPA layer followed by 23 LA layers, '
                            '"([1]*3+[0]*2)*2": Three LA layers followed by two SDPA layers, repeated twice.')
    return parser

def _add_heterogeneous_args(parser):
    """
    Heterogeneous models refer to transformer architectures where individual layers can differ
    in configuration. Specifically:
        - Attention or MLP layers can be replaced with either a linear layer or a no-op
        - MLP intermediate dimensions can vary between layers
    We use the format of the HuggingFace config files in llama nemotron models to define the architecture.
    For example, https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1/resolve/main/config.json

    Most notably, the "block_config" maps to a list of attention and mlp configurations for each layer.
    For example, the "block_config" for a 2 layer model is:
     "block_configs": [
        {
            "attention": {
                "n_heads_in_group": 8,
                "no_op": false,
                "replace_with_linear": false,
            },
            "ffn": {
                "ffn_mult": 2.625,
                "no_op": false,
                "replace_with_linear": false,
            }
        },
        {
            "attention": {
                "n_heads_in_group": null,
                "no_op": true,
                "replace_with_linear": false,
            },
            "ffn": {
                "ffn_mult": 2.625,
                "no_op": false,
                "replace_with_linear": false,
            }
        }
    ]
    """
    group = parser.add_argument_group(title="heterogeneous architecture")
    group.add_argument('--heterogeneous-layers-config-path', type=str, default=None,
                       help='Path to json file containing heterogeneous model configuration. '
                       'Use the format of the HuggingFace config files in llama nemotron '
                       'models, e.g. https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1/resolve/main/config.json.')
    group.add_argument('--heterogeneous-layers-config-encoded-json', type=str, default=None,
                       help='This is encoded json string of the heterogeneous model configuration. Used to keep the content '
                       'of the heterogeneous model specification in args when the model is loaded from a checkpoint. '
                       'Use the format of the HuggingFace config files in llama nemotron '
                       'models, e.g. https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1/resolve/main/config.json.')
    return parser

def _add_experimental_args(parser):
    group = parser.add_argument_group(title='experimental')

    group.add_argument('--enable-experimental', action='store_true',
                       help='Enable experimental features.')
    group.add_argument('--spec', type=str, default=None, nargs='*',
                       help='Specify the <module_location function_name> pair '
                       'that returns a spec to customize a model, transformer '
                       'block, or transformer layer, depending on the use case.'
                       'To use local spec specify local as the argument.'
                       'For more details, see the model class, '
                       '`transformer_block.py`, or `transformer_layer.py`')
    group.add_argument('--hybrid-layer-pattern', type=str, default=None,
                       help='Specify a hybrid layer pattern using M (mamba), G (gdn), '
                       'L (the linear mixer named by --experimental-attention-variant), '
                       'C (gated short convolution), N (Engram n-gram memory), '
                       'P (product-key memory), '
                       '* (attention), W (sliding-window attention, --window-size), '
                       'D (dsa), - (mlp), E (moe). Use | to define pipeline '
                       'stage boundaries for flexible virtual pipeline parallel (fVPP). '
                       'Use / to separate MTP patterns. '
                       'Example: "M-M-|M-M*-|M-M-|M-M*-" or "M-M-|M-M*-/MM/MM". '
                       'When this flag is used, it is the sole indicator that a hybrid model '
                       'is being run.')
    group.add_argument('--hybrid-override-pattern', type=str, default=None,
                       help='Deprecated. Use --hybrid-layer-pattern instead. '
                       'If specified, its value will be forwarded to --hybrid-layer-pattern.')
    group.add_argument('--yaml-cfg', type=str, default=None,
                       help = 'Config file to add additional arguments')

    # Args of precision-aware optimizer.
    group.add_argument('--use-precision-aware-optimizer', action='store_true',
                       help='Use the precision-aware optimizer in TransformerEngine, which allows '
                       'setting the main params and optimizer states to lower precision, such as '
                       'fp16, bf16 and fp8.')
    group.add_argument('--main-grads-dtype', default='fp32', choices=['fp32', 'bf16'],
                       help='Dtype of main grads when enabling precision-aware-optimizer.')
    group.add_argument('--main-params-dtype', default='fp32', choices=['fp32', 'fp16'],
                       help='Dtype of main params when enabling precision-aware-optimizer.')
    group.add_argument('--exp-avg-dtype', default='fp32', choices=['fp32', 'fp16', 'bf16', 'fp8'],
                       help='Dtype of exp_avg (1st moment in adam optimizer) when enabling '
                            'precision-aware-optimizer. This dtype is used for storing the '
                            'optimizer state in memory during training but does not affect '
                            'the precision in the kernel computation.')
    group.add_argument('--exp-avg-sq-dtype', default='fp32', choices=['fp32', 'fp16', 'bf16', 'fp8'],
                       help='Dtype of exp_avg_sq (2nd moment in adam optimizer) when enabling '
                            'precision-aware-optimizer. This dtype is used for storing the '
                            'optimizer state in memory during training but does not affect '
                            'the precision in the kernel computation.')

    # Megatron-FSDP Arguments
    group.add_argument('--megatron-fsdp-main-params-dtype', default='fp32', choices=['fp32', 'bf16', 'fp16', 'auto'],
                       help="Data type for the main weight buffer utilized for distributed optimization "
                            "and quantization with Megatron-FSDP. If 'auto', then the native model parameter "
                            "data-type will be used for the main weight data-type. Replaces --main-params-dtype.")
    group.add_argument('--megatron-fsdp-main-grads-dtype', default='auto', choices=['fp32', 'bf16', 'fp16', 'auto'],
                       help="Data type for the main gradient buffer utilized for distributed optimization "
                            "with Megatron-FSDP. If 'auto', then the native model gradient data-type will "
                            "be used for the main gradient / accumulation data-type. Replaces --main-grads-dtype.")
    group.add_argument("--megatron-fsdp-grad-comm-dtype", default='auto', choices=['fp32', 'fp16', 'bf16', 'auto'],
                        help="When using Megatron-FSDP, this controls the data-type used when communicating "
                             "model gradients during FSDP. If 'auto', then the main gradient data-type will "
                             "be used for the gradient communication / reduction data-type. When using NCCL "
                             "v2.27+, reduction is always computed in FP32 if using NCCL Symmetric kernels.")
    group.add_argument('--megatron-fsdp-grad-comm-dtype-experts-only', action='store_true', default=False,
                       help="Apply --megatron-fsdp-grad-comm-dtype to the expert parameter groups only; the "
                            "dense groups reduce in the main gradient dtype. The reduce-scatter sums in the "
                            "wire dtype around the ring: bf16 over the expert-DP group (DP / EP ranks) stays "
                            "at a few percent relative error, bf16 over all DP ranks does not, and the expert "
                            "buckets carry most of the bytes.")
    group.add_argument(
            '--megatron-fsdp-enable-fine-grained-param-gather',
            action='store_true',
            default=False,
            dest='megatron_fsdp_enable_fine_grained_param_gather',
            help=(
                'If set, enables fine-grained parameter gathering for Megatron-FSDP. '
                'This allows greater overlap between parameter all-gather operations and '
                'forward computation, at the cost of additional communication calls. '
                'For MXFP8, this helps save memory during fine-grained activation '
                'recomputation, because MXFP8 forward and backward passes use different '
                'parameter representations (rowwise data for forward, colwise data for '
                'backward). Only the rowwise parameters of modules involved in '
                'recomputation will be unsharded.'
            ),
        )

    group.add_argument("--megatron-fsdp-max-pool-double-buffer", action='store_true',
                        help="When using Megatron-FSDP double buffering, use the MaxPoolAllocator instead of "
                             "the FixedPoolAllocator to support asymmetrical FSDP unit configurations. Will "
                             "increase memory overhead to recycle buffers that fit all FSDP units. Enables "
                             "NCCL user buffer registration and CUDA graph replay for mixed-arch models.")
    group.add_argument("--fsdp-db-use-persist-buf-on-alloc-fail", action='store_true',
                        help="When using Megatron-FSDP double buffering, persist non-unit modules that "
                             "are not included in the symmetric buffer pool. May be necessary for NCCL "
                             "UBR or CUDA Graphs on hybrid architectures.")

    return parser


def _add_msc_args(parser):
    group = parser.add_argument_group(title="msc")
    group.add_argument('--enable-msc', default=False, action='store_true', dest='enable_msc',
                       help='Enable the usage of Multi-Storage Client (MSC) in Megatron Core. '
                            'Disabled by default; pass this flag to opt in.')
    group.add_argument('--disable-msc', default=False, action='store_true',
                       dest='disable_msc_deprecated',
                       help='[DEPRECATED] MSC is disabled by default; this flag is a no-op '
                            'and will be removed in a future release.')
    return parser

def _add_kitchen_quantization_arguments(parser: argparse.ArgumentParser):
    """Add quant-specific arguments to the main parser

    If kitchen isn't available, nothing to do here, return unchanged parser
    """
    try:
        from megatron.core.extensions.kitchen import KitchenSpecProvider, HAVE_KITCHEN

    except (ImportError, ModuleNotFoundError):
        HAVE_KITCHEN = False

    if HAVE_KITCHEN:
        group = parser.add_argument_group(title="kitchen")
        recipe_or_config_group = group.add_mutually_exclusive_group(required=False)
        recipe_or_config_group.add_argument(
            '--kitchen-config-file',
            type=str,
            default=None,
            help="Use the config .yaml file at the specified location to "
            "configure kitchen quantization.",
        )
        recipe_or_config_group.add_argument(
            '--kitchen-recipe-number',
            type=int,
            default=None,
            help="Use a default kitchen recipe for all linear layers as defined by QAT_PARAMS index. "
            "The argument has no effect on attention layers.",
        )
    return parser

def _add_sft_args(parser):
    group = parser.add_argument_group(title='sft')
    group.add_argument('--sft', action="store_true", help='Megatron SFT training')
    group.add_argument('--sft-tokenizer-prompt-format', type=str, default="nemotron-h-aligned",
                       help='SFT prompt format.')
    return parser

def _add_logits_distillation_args(parser):
    group = parser.add_argument_group(title='Logits Distillation')

    group.add_argument('--logits-save-top-k', type=int, default=None,
                       help='Number of top logits to save.')
    group.add_argument('--logits-save-top-p', type=float, default=None,
                       help='Top-P (nucleus) threshold applied after top-K '
                            'selection when saving logits. Only the smallest '
                            'set of entries whose cumulative probability mass '
                            'reaches this threshold is kept. Must be in (0, 1].')
    group.add_argument('--logits-save-top-p-min-k', type=int, default=1,
                       help='Minimum number of entries kept per token when '
                            'top-P masking is active, regardless of '
                            'cumulative mass. Default: 1.')
    group.add_argument('--logits-save-dir', type=str, default=None,
                       help='Directory to save logits.')
    group.add_argument('--logits-save-dtype', type=str, default='fp16',
                       choices=['fp16', 'bf16', 'fp32'],
                       help='Dtype for on-disk top-K log-probabilities.')
    group.add_argument('--logits-load-dir', type=str, default=None,
                       help='Directory to load logits.')
    group.add_argument('--logits-load-decode-threads', type=int, default=4,
                       help='Number of decode threads for cached-logits zstd '
                            'decompression and torch.load processing.')
    group.add_argument('--logits-load-prefetch-factor', type=int, default=3,
                       help='PyTorch DataLoader prefetch factor for decoded '
                            'cached-logits iterations. (Non-MSC only)')
    group.add_argument('--logits-load-msc-prefetch-depth', type=int, default=2,
                       help='For MSC/object-storage logits tar shards, number '
                            'of whole tar shards to prefetch into the MSC '
                            'cache ahead of sequential tar consumption.')
    group.add_argument('--logits-load-kd-loss-alpha', type=float, default=1.0,
                       help='KD loss alpha for loading logits. Total loss is calculated as '
                            'alpha * kd_loss + (1 - alpha) * lm_loss.')
    group.add_argument('--logits-load-ignore-errors', action='store_true',
                       default=False,
                       help='When set, KD loss errors are logged as warnings and '
                            'training falls back to LM-only loss instead of crashing.')
    return parser


def _add_fault_injector_args(parser):
    from megatron.training.config import FaultInjectorConfig
    ArgumentGroupFactory(FaultInjectorConfig).build_group(parser, "fault injector")
    return parser

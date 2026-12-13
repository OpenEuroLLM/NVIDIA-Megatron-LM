# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pretrain utilities."""

# ``_TRAIN_START_TIME`` must be captured before the (expensive) imports below so
# that it reflects the true start time of the process.
import time

_TRAIN_START_TIME = time.time()  # The earliest we can measure the start time.

# Standard library.
import argparse
import copy
import dataclasses
import functools
import gc
import inspect
import logging
import math
import os
import sys
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# Third-party.
import torch
import torch.distributed
# Configure logging before importing first-party modules so that the MCore log
# filter is installed before those modules emit any records at import time.
from megatron.training.log_handler import CustomHandler

logging.basicConfig(handlers=[CustomHandler()], level=logging.INFO)

# ``_LEGACY_TRAIN_START_TIME`` is captured here, before the heavy first-party
# imports below, to preserve the historical "time to initialize megatron"
# measurement (kept for backwards compatibility).
_LEGACY_TRAIN_START_TIME = time.time()  # NOTE(asolergi-nv): Legacy timestamp

# First-party.
from megatron.core import mpu, nccl_allocator, tensor_parallel
from megatron.core.datasets.data_schedule import HybridCPDataLoaderWrapper
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import (DistributedDataParallelConfig,
                                       TorchFullyShardedDataParallelConfig,
                                       finalize_model_grads)
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import \
    FullyShardedDataParallel as megatron_FSDP
from megatron.core.enums import ModelType
from megatron.core.fp8_utils import correct_amax_history_if_needed
from megatron.core.full_cuda_graph import (FullCudaGraphWrapper,
                                           get_shared_capture_stream)
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.unified_memory import create_unified_mempool
from megatron.core.models.common.language_module.language_module import \
    OutputZLossLoggingHelper
from megatron.core.models.gpt.experimental_attention_variant_module_specs import \
    is_linear_attention_variant
from megatron.core.msc_utils import maybe_msc
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator, get_current_global_batch_size,
    get_current_running_global_batch_size, get_num_microbatches,
    update_num_microbatches)
from megatron.core.optimizer import (OptimizerConfig, ParamKey,
                                     get_megatron_optimizer,
                                     get_mup_config_overrides,
                                     get_ngpt_config_overrides,
                                     get_standard_config_overrides)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.layer_wise_optimizer import (
    LayerWiseDistributedOptimizer, tag_params_for_buffer_routing)
from megatron.core.optimizer.optimizer import param_group_identifier_keys
from megatron.core.optimizer.optimizer_cuda_graph import \
    OptimizerCudaGraphWrapper
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.optimizer_param_scheduler import (
    OptimizerParamScheduler, get_canonical_lr_for_logging)
from megatron.core.parallel_state import (
    create_all_gather_groups, destroy_global_memory_buffer,
    destroy_model_parallel, get_context_parallel_group,
    get_hybrid_data_context_parallel_groups, update_pg_timeout)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.utils import (is_pp_first_stage,
                                                   is_pp_last_stage,
                                                   is_vp_first_stage,
                                                   is_vp_last_stage)
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection, ProcessGroupCollection)
from megatron.core.rerun_state_machine import (RerunDataIterator, RerunMode,
                                               destroy_rerun_state_machine,
                                               get_rerun_state_machine)
from megatron.core.resharding.refit import swap_model_weights
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper
from megatron.core.transformer.experimental_attention_variant.dsa import \
    DSAIndexerLossLoggingHelper
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe import upcycling_utils
from megatron.core.transformer import arch_metrics
from megatron.core.transformer.moe.moe_health import (
    capture_expert_viability_parameter_stats,
    report_moe_health_metrics,
    run_masked_layer_validation,
)
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.paged_stash import PagedStashRunner
from megatron.core.transformer.moe.router_trace import (get_moe_router_tracer,
                                                        init_moe_router_tracer)
from megatron.core.transformer.multi_token_prediction import \
    MTPLossLoggingHelper
from megatron.core.utils import (StragglerDetector,
                                 check_param_hashes_across_dp_replicas,
                                 configure_nvtx_profiling,
                                 get_attr_wrapped_model,
                                 get_batch_on_this_cp_rank,
                                 get_batch_on_this_tp_rank, get_model_config,
                                 get_pg_rank, get_pg_size, unwrap_model)
from megatron.training import packed_doc_attention
from megatron.training.checkpointing import (checkpoint_exists,
                                             get_loaded_iteration,
                                             load_checkpoint, save_checkpoint,
                                             save_grads)
from megatron.training.config import FaultInjectorConfig
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.datasets.data_samplers import \
    build_pretraining_data_loader
from megatron.training.initialize import (initialize_megatron,
                                          set_jit_fusion_options,
                                          write_args_to_tensorboard)
from megatron.training.utils import (is_gtp_remat_active, is_hybrid_model,
                                     warn_rank_0)

# Local.
from . import ft_integration, one_logger_utils
from .activation_logging import (disable_activation_logging,
                                 disable_tokens_per_expert_logging,
                                 enable_activation_logging,
                                 enable_tokens_per_expert_logging,
                                 save_activations, save_tokens_per_expert)
from .async_utils import maybe_finalize_async_save
from .dgrad_logging import (disable_dgrad_logging, enable_dgrad_logging,
                            save_dgrads)
from .diagnostics import get_diagnostics, setup_diagnostics
from . import host_gc
from .global_vars import (destroy_global_vars, get_args, get_energy_monitor,
                          get_one_logger, get_signal_handler,
                          get_tensorboard_writer, get_timers, get_tokenizer,
                          get_wandb_writer)
from .te_debug import attach_te_debug, init_te_debug, te_debug_step
from .theoretical_memory_usage import report_theoretical_memory
from .utils import (append_to_progress_log, calc_params_l2_norm,
                    check_adlr_autoresume_termination, is_last_rank,
                    logical_and_across_model_parallel_group, print_rank_0,
                    print_rank_last,
                    reduce_max_stat_across_model_parallel_group, report_memory,
                    to_empty_if_meta_device, update_use_dist_ckpt)

# Optional dependencies. Each is guarded so the module imports cleanly when the
# dependency is unavailable; the ``has_*``/``HAVE_*`` flags gate later usage.
try:
    from megatron.rl import rl_utils
    from megatron.rl.rl_profiling import (RL_LOGGABLE_TIMER_NAMES,
                                          initialize_rl_profiler,
                                          log_iteration_profile,
                                          shutdown_rl_profiler)

    has_rl_utils = True
except ImportError:
    has_rl_utils = False

try:
    from megatron.post_training.utils import maybe_enable_modelopt
    from modelopt.torch.distill.plugins.megatron import \
        get_tensor_shapes_adjust_fn_for_distillation

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False

try:
    from megatron.core.distributed import \
        TorchFullyShardedDataParallel as torch_FSDP

    HAVE_FSDP2 = True
except ImportError:
    HAVE_FSDP2 = False

try:
    from torch_memory_saver import torch_memory_saver

    torch_memory_saver.hook_mode = "torch"
    HAVE_TORCH_MEMORY_SAVER = True
except ImportError:
    HAVE_TORCH_MEMORY_SAVER = False

# Module-level globals.
# Startup timestamps for tracking program initialization phases.
_STARTUP_TIMESTAMPS = {
    'program_start': None,  # Set by entry script before imports
    'main_entry': None,  # Set by entry script at start of __main__
    'pretrain_entry': None,  # Set at top of pretrain()
}

stimer = StragglerDetector()

# Per-iteration packed-sequence (THD) accumulator. The tensor holds TWO stats,
# both computed from the REAL ``cu_seqlens`` (i.e. unpadded sub-sequence lengths
# -- ``cu_seqlens_padded`` is intentionally ignored so that neither the
# per-chunk CP alignment padding nor any end-of-sequence padding is counted as
# useful work):
#   index 0 -> ``sum_i(L_i)``   (total real tokens; used for token-linear FLOPs:
#                               projections, MLP, MoE, MTP, logits)
#   index 1 -> ``sum_i(L_i**2)`` (used for core-attention FLOPs)
# Lives on GPU as fp64 so per-micro-batch updates run as fused kernels with
# no host sync; the only host sync happens once at ``consume`` time after a
# single 2-element all-reduce. ``_seqlen_stats_active`` flips to ``True`` the
# first time an update lands this iteration and is the gate that decides
# whether ``consume_*`` issues a collective at all -- unpacked BSHD runs
# never call ``update_*`` so the flag stays ``False`` and no collective fires.
_seqlen_stats_in_iteration: Optional[torch.Tensor] = None
_seqlen_stats_active: bool = False

# Only report memory for first 3 checkpoint saves.
num_checkpoints_memory_reported = 0
MAX_NUM_CHECKPOINTS_MEMORY_REPORTED = 3


def set_startup_timestamps(program_start=None, main_entry=None):
    """Set startup timestamps from the entry script.

    Call this after imports but before calling pretrain() to register
    the program start time and main entry time.

    Args:
        program_start: Timestamp captured at very start of program, before any imports.
        main_entry: Timestamp captured right after entering __main__ block.
    """
    global _TRAIN_START_TIME, _STARTUP_TIMESTAMPS
    if program_start is not None:
        _TRAIN_START_TIME = program_start
        _STARTUP_TIMESTAMPS['program_start'] = program_start
    if main_entry is not None:
        _STARTUP_TIMESTAMPS['main_entry'] = main_entry


def destroy_global_state():
    destroy_global_vars()
    destroy_num_microbatches_calculator()
    destroy_global_memory_buffer()
    SymmetricMemoryManager.destroy()
    destroy_model_parallel()
    destroy_rerun_state_machine()


def print_datetime(string, override_timestamp=None):
    """Note that this call will sync across all ranks. Use override_timestamp if provided;
       otherwise use current timestamp."""
    torch.distributed.barrier()
    if override_timestamp is None:
        time_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
    else:
        time_str = datetime.fromtimestamp(override_timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')
    print_rank_0(f'[{string}] datetime: {time_str} ')


def update_seqlen_stats_from_cu_seqlens(cu_seqlens):
    """Add ``sum(L_i)`` and ``sum(L_i ** 2)`` from one micro-batch's REAL ``cu_seqlens``.

    Args:
        cu_seqlens: 1-D ``int32`` tensor of cumulative REAL (unpadded) sequence
            lengths (``[0, L_1, L_1 + L_2, ...]``). Pass the unpadded
            ``cu_seqlens`` rather than ``cu_seqlens_padded`` so the FLOPs
            metric reports useful work only, not work on CP-alignment or
            end-of-sequence padding tokens.

    Every rank in the same data-parallel group sees the same ``cu_seqlens`` (it is
    broadcast across TP/CP/PP). The per-micro-batch reduction stays on device --
    no ``.item()`` -- so this is a fused kernel launch with no host sync. The
    ``_seqlen_stats_active`` flag is set so that ``consume_*`` knows to issue
    the all-reduce; BSHD callers that never invoke this function leave the
    flag at ``False`` and pay zero collective cost.
    """
    global _seqlen_stats_in_iteration, _seqlen_stats_active
    if cu_seqlens is None or cu_seqlens.numel() < 2:
        return
    # Pin the accumulator to the current CUDA device when available so the
    # eventual all-reduce can use NCCL even if a caller passed a CPU tensor
    # (e.g. unit tests). Production always supplies a CUDA tensor.
    if _seqlen_stats_in_iteration is None:
        device = (
            torch.device(f'cuda:{torch.cuda.current_device()}')
            if torch.cuda.is_available()
            else cu_seqlens.device
        )
        _seqlen_stats_in_iteration = torch.zeros(2, dtype=torch.float64, device=device)
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(
        device=_seqlen_stats_in_iteration.device, dtype=torch.float64
    )
    _seqlen_stats_in_iteration[0] += seqlens.sum()
    _seqlen_stats_in_iteration[1] += (seqlens * seqlens).sum()
    _seqlen_stats_active = True


def consume_seqlen_stats_in_iteration() -> Tuple[Optional[float], Optional[float]]:
    """Read, reset and globally reduce the per-iteration packed-sequence stats.

    Returns:
        ``(total_real_tokens, seqlen_squared_sum)`` summed across the whole
        global batch (all DP ranks combined) for packed (THD) iterations.
        Both are ``None`` if no update happened this iteration -- the BSHD
        path -- so the caller forwards them straight to
        ``num_floating_point_operations`` and takes its closed-form
        ``batch_size * seq_length`` / ``batch_size * seq_length ** 2`` defaults
        without paying for a collective.

        ``sum(L_i)`` and ``sum(L_i ** 2)`` are mathematically independent (you
        cannot derive one from the other), so both must be tracked. Computing
        them in tandem costs essentially nothing: the per-micro-batch updates
        fuse onto one device tensor and consume issues a single 2-element
        all-reduce.

    Sync cost: exactly ONE all-reduce of a 2-element ``float64`` tensor and ONE
    host sync (``tolist()``). Skipped entirely when the flag is ``False``.

    OELLM PATCH -- THE DEDUP FACTOR, DERIVED RATHER THAN GUESSED.

    ``update_seqlen_stats_from_cu_seqlens`` runs inside ``forward_step``, i.e. once per
    (model chunk, micro-batch) on EVERY rank, and each call adds the whole micro-batch's
    ``cu_seqlens`` -- so per rank per iteration the accumulator holds ``vpp * M`` micro-batch
    contributions where the truth for that rank's data-parallel replica is ``M``.

    Which axes replicate the value, and why:
      TP   every tensor-parallel rank receives the same cu_seqlens over the TP broadcast.
      PP   every pipeline stage receives it over the packed-doc-attention scatter (before
           that, by reading the dataloader itself -- either way, replicated).
      CP   the context-parallel split leaves cu_seqlens UNTOUCHED (it is in METADATA_KEYS,
           core/utils.py), so each CP rank reports the FULL pack, not its shard.
      VPP  not a rank axis at all -- it multiplies the CALL COUNT per rank instead. It lands
           in the same product for a different reason, which is exactly why it was missed.
      DP   the one axis that must NOT be divided out: different replicas hold different
           documents and their sum IS the global batch.

    So the world all-reduce yields ``TP * CP * PP * VPP * global_truth``.

    The VPP term was absent upstream. MEASURED, jobs 1516064 / 1516065 (16 nodes, TP4 x PP4,
    VPP=2): the packed arm reported 717.5 TFLOP/s/GPU against the unpacked control's 366.7 --
    a factor 1.96 -- while tokens/s/GPU, computed from the closed form rather than from here,
    agreed to 0.3%. At production's VPP=4 it would have reported ~4x. Metrics only; nothing
    about training depends on it. But it is the number a throughput comparison gets read off.
    """
    global _seqlen_stats_in_iteration, _seqlen_stats_active
    if not _seqlen_stats_active:
        # BSHD path: never allocated the tensor; tell the caller to use the
        # closed-form defaults.
        return None, None
    t = _seqlen_stats_in_iteration
    if torch.distributed.is_initialized() and mpu.model_parallel_is_initialized():
        torch.distributed.all_reduce(t)
        tp_size = max(mpu.get_tensor_model_parallel_world_size(), 1)
        cp_size = max(mpu.get_context_parallel_world_size(), 1)
        pp_size = max(mpu.get_pipeline_model_parallel_world_size(), 1)
        # OELLM PATCH: VPP too -- see the docstring for why it belongs in this product even
        # though it is not a rank axis. `or 1` because the accessor returns None, not 1, when
        # virtual pipelining is off.
        vpp_size = max(mpu.get_virtual_pipeline_model_parallel_world_size() or 1, 1)
        dedup = tp_size * cp_size * pp_size * vpp_size
    else:
        # No model-parallel state -> treat as a single rank, no reduction.
        # This is the standalone unit-test path; production always initializes mpu.
        dedup = 1
    # Single host sync drains both stats at once.
    total_real_tokens, seqlen_squared_sum = t.tolist()
    # Reset for the next iteration. Keep the tensor allocated so subsequent
    # iterations reuse it without reallocating.
    t.zero_()
    _seqlen_stats_active = False
    return total_real_tokens / dedup, seqlen_squared_sum / dedup


_SEQLEN_STATS_MISMATCH_WARNED = False


def check_seqlen_stats_token_count(total_real_tokens, batch_size, args):
    """OELLM PATCH: cross-check the packed token count against the closed form, once.

    ``total_real_tokens`` is an INDEPENDENT count of the same quantity ``batch_size *
    seq_length`` already gives: GPTDataset's inter-document masking folds any shortfall into
    the last document, so ``cu_seqlens[-1]`` is exactly ``seq_length`` for every sample, at
    every CP size, and boundary snapping preserves the total. The two must therefore agree
    EXACTLY, and if they do not, the dedup factor is wrong.

    This exists because the VPP overcount shipped silently: the only symptom was a TFLOP/s
    number that looked plausible in isolation, and it took an A/B against an unpacked control
    to notice. This check would have fired at iteration 1 of a single run.

    A WARNING, not an assert -- it is a metrics defect, and killing a 512-node job over a
    reporting error would be the worse failure. Fires once per process.

    Skipped for SFT, whose dataset legitimately pads: there ``sum(L_i)`` counts real tokens
    only and is SUPPOSED to come in under ``batch_size * seq_length``.
    """
    global _SEQLEN_STATS_MISMATCH_WARNED
    if total_real_tokens is None or _SEQLEN_STATS_MISMATCH_WARNED:
        return
    if getattr(args, 'sft', False):
        return
    expected = batch_size * args.seq_length
    # Exact equality in spirit; a relative tolerance only to absorb float64 accumulation of
    # ~10^9-magnitude integers, which cannot reach 1e-9 relative by rounding alone.
    if abs(total_real_tokens - expected) > 1e-9 * expected:
        _SEQLEN_STATS_MISMATCH_WARNED = True
        warn_rank_0(
            f'packed-sequence FLOPs accounting is inconsistent: cu_seqlens summed to '
            f'{total_real_tokens:.0f} real tokens for a global batch that contains '
            f'{expected} (= global_batch_size {batch_size} x seq_length {args.seq_length}). '
            f'Ratio {total_real_tokens / expected:.3f}. The reported TFLOP/s is wrong by that '
            f'factor; tokens/s/GPU is unaffected. Most likely the dedup factor in '
            f'consume_seqlen_stats_in_iteration() is missing a parallelism axis -- it must be '
            f'TP x CP x PP x VPP.',
            getattr(args, 'rank', None),
        )


def reset_seqlen_stats():
    """OELLM PATCH: drop any accumulated packed-sequence stats without consuming them.

    ``evaluate()`` drives the same ``forward_step``, so it accumulates into the same buffer --
    but only the TRAINING loop calls ``consume_seqlen_stats_in_iteration``. Without this, the
    validation microbatches land in the next training iteration's FLOPs number, and that
    iteration alone reports inflated throughput. Rare (eval_interval is large) and metrics-only,
    which is exactly why it would never have been tracked down from a log.
    """
    global _seqlen_stats_active
    if _seqlen_stats_in_iteration is not None:
        _seqlen_stats_in_iteration.zero_()
    _seqlen_stats_active = False


def num_floating_point_operations(
    args,
    batch_size,
    seqlen_squared_sum_in_batch=None,
    total_real_tokens_in_batch=None,
):
    """Compute the number of floating-point operations for one global batch.

    Args:
        args: Megatron args (provides hidden size, num layers, seq length, ...).
        batch_size: Global batch size (samples per iteration). Only used to
            compute the default token counts for the BSHD path -- with THD
            both ``total_real_tokens_in_batch`` and ``seqlen_squared_sum_in_batch``
            are passed in explicitly and ``batch_size`` is irrelevant.
        seqlen_squared_sum_in_batch: ``sum_i(L_i ** 2)`` across all REAL
            (unpadded) sub-sequences in the global batch. Drives the
            core-attention L^2 FLOPs. For BSHD this equals
            ``batch_size * args.seq_length ** 2`` (the default when ``None``).
            For THD it is the actual ragged sum and is strictly less than the
            BSHD value, reflecting per-chunk causal masking AND the fact that
            padding tokens do not contribute to attention scores.
        total_real_tokens_in_batch: ``sum_i(L_i)``, the TOTAL REAL (unpadded)
            token count across the global batch. Drives all token-linear FLOPs
            (QKV+output projections, MLP, MoE, MTP norms/projs, logits). For
            BSHD this equals ``batch_size * args.seq_length`` (the default when
            ``None``). For THD it equals the real token count -- strictly less
            than ``batch_size * args.seq_length`` whenever the dataloader added
            CP-alignment padding or end-of-sequence padding, so neither kind of
            padding shows up in the reported FLOPs.
    """
    # Defaults: BSHD layout assumption (full causal mask, every sample length =
    # seq_length, no padding). For BSHD ``total_real_tokens = batch * s`` and
    # ``seqlen_squared_sum = batch * s^2`` recover the original closed-form.
    if seqlen_squared_sum_in_batch is None:
        seqlen_squared_sum_in_batch = batch_size * args.seq_length * args.seq_length
    if total_real_tokens_in_batch is None:
        total_real_tokens_in_batch = batch_size * args.seq_length

    def mlp_layer_flops(total_tokens, hidden_size, expansion=4.0, swiglu=False):
        """Calculate FLOPs for an MLP layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        return 4 * expansion * scale_factor * total_tokens * hidden_size**2

    def moe_layer_flops(total_tokens, hidden_size, moe_ffn_hidden_size,
                        shared_expert_ffn_hidden_size, num_experts_routed_to,
                        moe_latent_size=None, swiglu=False):
        """Calculate FLOPs for an MoE layer."""
        scale_factor = 3.0 / 2.0 if swiglu else 1.0
        if moe_latent_size is None:
            routed_flops = (4 * total_tokens * hidden_size *
                            moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
        else:
            # Routed experts run on moe_latent_size.
            routed_flops = (4 * total_tokens * moe_latent_size *
                            moe_ffn_hidden_size * num_experts_routed_to * scale_factor)
            # Up proj and down proj.
            routed_flops += (4 * total_tokens * hidden_size * moe_latent_size)
        shared_flops = 4 * total_tokens * hidden_size * shared_expert_ffn_hidden_size * scale_factor
        return routed_flops + shared_flops

    def attn_layer_flops(
        total_tokens, seqlen_squared_sum, hidden_size, num_heads, gqa=True,
        gqa_groups=8, kv_channels=None,
    ):
        """Calculate FLOPs for an attention layer.

        Two parts:
          - Token-linear (QKV + output projections): scales with ``total_tokens``
            (= ``sum_i(L_i)``). Padding tokens are excluded by passing the real
            (unpadded) token count.
          - Core attention (``QK^T`` and ``softmax(QK^T) V``): scales with
            ``seqlen_squared_sum`` (= ``sum_i(L_i ** 2)``).
        """
        p = (kv_channels * num_heads / hidden_size) if kv_channels else 1
        g = gqa_groups if gqa else num_heads
        # 4 * total_tokens * h * p * (h + h*(g/n)): QKV + output projections (fwd*3, with FMA*2).
        # 2 * sum(L^2) * h * p: core attention (causal mask -> /2 cancels with FMA *2).
        return (
            4 * total_tokens * hidden_size * p
            * (hidden_size + hidden_size * (g / num_heads))
            + 2 * seqlen_squared_sum * hidden_size * p
        )

    def mamba_layer_flops(total_tokens, hidden_size, state_dim=16,
                          head_dim=64, num_groups=1, num_heads=128):
        """Calculate FLOPs for a Mamba layer."""
        # Note (rwaleffe): flops estimate for scan should be updated based on new SSD kernels,
        # but small percent of overall layer flops
        d_in = 2 * hidden_size
        if num_heads:
            nheads = num_heads
        else:
            nheads = d_in // head_dim
        return (
            (
                2
                * total_tokens
                * hidden_size
                * (2 * d_in + 2 * num_groups * state_dim + nheads)
            )  # in_proj
            + (7 * total_tokens * d_in * state_dim)  # scan
            + (2 * total_tokens * d_in * hidden_size)  # out_proj
        )

    def gdn_layer_flops(total_tokens, hidden_size,
                        qk_head_dim=128, v_head_dim=128,
                        num_qk_heads=16, num_v_heads=32,
                        conv_kernel_dim=4):
        """Calculate FLOPs for a Gated Delta Net (GDN) layer."""
        qk_dim = qk_head_dim * num_qk_heads
        v_dim = v_head_dim * num_v_heads
        return (
            2 * total_tokens * (
                # in_proj: hidden_size -> (2*qk_dim + 2*v_dim + 2*num_v_heads)
                hidden_size * (2 * qk_dim + 2 * v_dim + 2 * num_v_heads)
                # conv1d
                + conv_kernel_dim * (2 * qk_dim + v_dim)
                # gated delta rule: KK^T, VK^T, S(a(I-bKK^T)), and SQ
                + num_v_heads * (v_head_dim ** 2) * 4
                # out_proj: v_dim -> hidden_size
                + hidden_size * v_dim
            )
        )

    def linear_mixer_fmas_per_token(variant=None):
        """Multiply-adds per token of ONE linear-mixer layer (forward only).

        The mixer is `args.experimental_attention_variant`: placed by
        `linear_attention_freq` in a GPT model, or by the `L` symbol of
        `hybrid_layer_pattern` in a hybrid model. Callers apply the FMA and
        forward/backward factors. ``variant`` overrides it (the hybrid `T` symbol: "triadic").
        """
        variant = variant or args.experimental_attention_variant
        if variant == "gated_delta_net":
            # Calculate the FLOPs for the gated delta net attention.
            qk_head_dim = args.linear_key_head_dim
            v_head_dim = args.linear_value_head_dim
            num_qk_heads = args.linear_num_key_heads
            num_v_heads = args.linear_num_value_heads
            qk_dim = qk_head_dim * num_qk_heads
            v_dim = v_head_dim * num_v_heads
            return (
                (
                    ## in proj
                    args.hidden_size
                    * (2 * qk_dim + 2 * v_dim + 2 * num_v_heads)
                    ## conv1d
                    + args.linear_conv_kernel_dim
                    * (2 * qk_dim + v_dim)
                    ## gated delta rule
                    + num_v_heads
                    * (v_head_dim ** 2)
                    * 4  # KK^T, VK^T, S(a(I-bKK^T)), and SQ
                    ## out proj
                    + args.hidden_size
                    * v_dim
                )
            )
        elif variant in ("kda", "signed_kda", "panini"):
            # FLOPs for the FLA hybrids (megatron/core/ssm/fla_hybrid.py).
            # Same delta-rule skeleton as gated_delta_net, but the layer owns
            # its projections, and counts what it builds:
            #   q, k, v                hidden x qk_dim (x2), hidden x v_dim
            #   decay gate f_proj      low rank: hidden -> v_head_dim -> qk_dim
            #   output gate g_proj     low rank (kda always; signed_kda/panini
            #                          with output_gate "lowrank") or
            #                          hidden x v_dim ("linear")
            #   value gate fv_proj     panini unless v_gate "none": low rank
            #                          hidden -> v_head_dim -> v_dim
            #   o_proj                 v_dim x hidden
            # plus the short conv and the four delta-rule matmuls. b_proj
            # (hidden x heads) is negligible and omitted.
            qk_head_dim = args.linear_key_head_dim
            num_heads = args.linear_num_key_heads
            qk_dim = qk_head_dim * num_heads
            v_dim = int(qk_dim * args.linear_fla_expand_v)
            v_head_dim = v_dim // num_heads

            def _low_rank(out_dim):
                return args.hidden_size * v_head_dim + v_head_dim * out_dim

            if variant == "kda" or args.linear_fla_output_gate == "lowrank":
                output_gate = _low_rank(v_dim)
            else:
                output_gate = args.hidden_size * v_dim
            value_gate = (
                _low_rank(v_dim)
                if variant == "panini" and args.linear_fla_v_gate != "none"
                else 0
            )
            return (
                (
                    ## q, k, v projections
                    args.hidden_size * (2 * qk_dim + v_dim)
                    ## short conv over q, k, v
                    + args.linear_conv_kernel_dim * (2 * qk_dim + v_dim)
                    ## decay gate, output gate, value gate (panini)
                    + _low_rank(qk_dim)
                    + output_gate
                    + value_gate
                    ## delta rule
                    + num_heads * (v_head_dim**2) * 4
                    ## out proj
                    + args.hidden_size * v_dim
                )
            )
        elif variant == "kronlstm":
            # fla.layers.kronlstm (megatron/core/ssm/fla_hybrid.py): q, k, v; the low-rank
            # forget gate (hidden -> v_head_dim -> qk_dim); the dense output gate (hidden x v_dim);
            # the per-head erase and target gates; the short conv; o_proj. The chunkwise
            # Kronecker delta rule costs KDA's four state matmuls plus the value Gram (C/2 per
            # token at chunk 64), which is folded in as a fifth.
            head_dim = args.linear_key_head_dim
            num_heads = args.linear_num_key_heads
            qk_dim = head_dim * num_heads
            v_dim = int(qk_dim * args.linear_fla_expand_v)
            v_head_dim = v_dim // num_heads
            return (
                args.hidden_size * (2 * qk_dim + v_dim)
                + args.linear_conv_kernel_dim * (2 * qk_dim + v_dim)
                + args.hidden_size * v_head_dim + v_head_dim * qk_dim
                + args.hidden_size * v_dim
                + args.hidden_size * 2 * num_heads
                + num_heads * head_dim * v_head_dim * 5
                + args.hidden_size * v_dim
            )
        elif variant == "power":
            # megatron/core/ssm/power_retention.py: q, k, v, gate and out projections plus
            # the chunked power-retention core, whose state is binom(d+deg-1, deg) x (d+1)
            # per head; the expanded-feature matmuls dominate (~4 per token and state entry).
            from math import comb

            head_dim = args.linear_key_head_dim
            num_heads = args.linear_num_key_heads
            dim = head_dim * num_heads
            state = comb(head_dim + args.linear_power_deg - 1, args.linear_power_deg) * (head_dim + 1)
            return (
                args.hidden_size * (4 * dim + num_heads)
                + num_heads * state * 4
            )
        elif variant == "triadic":
            # megatron/core/ssm/triadic.py: KDA's skeleton with a second key / query
            # (hidden x heads*E each, plus the slice-gate projection) and a delta rule
            # over a (E*D) x D state, i.e. E times KDA's recurrence.
            head_dim = args.linear_key_head_dim
            num_heads = args.linear_num_key_heads
            e = args.linear_triadic_e
            dim = head_dim * num_heads
            low_rank = args.hidden_size * head_dim + head_dim * dim
            return (
                args.hidden_size * 3 * dim                       # q, k, v
                + args.linear_conv_kernel_dim * (3 * dim + 2 * num_heads * e)
                + args.hidden_size * 3 * num_heads * e           # k2, q2, slice gate
                + (low_rank if args.linear_triadic_base != "gdn" else 0)  # channel gate
                + low_rank                                       # output gate
                + num_heads * e * head_dim * head_dim * 4        # delta rule, E slices
                + args.hidden_size * dim                         # out proj
            )
        elif variant == "mlstm":
            # Calculate the FLOPs for the mLSTM attention variant.
            qk_head_dim = args.linear_key_head_dim
            v_head_dim = args.linear_value_head_dim
            num_heads = args.linear_num_value_heads
            # Grouped-query mode: q/k are projected (and convolved) at the
            # key heads only; the cell runs on all value heads after the
            # repeat_interleave, so it is priced at num_heads below.
            qk_dim = qk_head_dim * args.linear_num_key_heads
            v_dim = v_head_dim * num_heads
            return (
                (
                    ## in proj (q, k, v, output gate, i/f gates)
                    args.hidden_size
                    * (2 * qk_dim + 2 * v_dim + 2 * num_heads)
                    ## optional short depthwise causal conv over q,k,v
                    + (
                        args.linear_conv_kernel_dim * (2 * qk_dim + v_dim)
                        if getattr(args, "mlstm_conv1d", False)
                        else 0
                    )
                    ## chunkwise mLSTM cell: inter-chunk state update (k v^T)
                    ## and state readout (q^T C), plus the causal intra-chunk
                    ## attention term at chunk size L (~L/2 per token).
                    + num_heads
                    * (
                        2 * qk_head_dim * v_head_dim
                        + args.mlstm_chunk_size * (qk_head_dim + v_head_dim) // 2
                    )
                    ## out proj
                    + args.hidden_size
                    * v_dim
                )
            )
        elif variant == "complex_kda":
            # Approximate FLOPs for the Complex-KDA mixer. Like the Mamba
            # branch below, this only affects the reported
            # architecture-aware TFLOP/s, not training.
            #
            # GEOMETRY IS DERIVED, not read from `linear_*_head_dim` /
            # `linear_num_*_heads`. Complex KDA has one head width and
            # takes its head count from the model, exactly as
            # `megatron/core/ssm/complex_kda.py` does -- reading the
            # GatedDeltaNet fields here would silently price the model at
            # their defaults for any run that does not set them.
            head_dim = (
                args.linear_key_head_dim
                or args.kv_channels
                or (args.hidden_size // args.num_attention_heads)
            )
            ckda_heads = args.hidden_size // head_dim
            qk_dim = v_dim = ckda_heads * head_dim
            # The output gate is the one structural difference between the
            # arms of this family, so it is priced rather than assumed.
            out_gate = (
                args.hidden_size * head_dim + head_dim * v_dim
                if args.linear_output_gate == "lowrank"
                else args.hidden_size * v_dim
            )
            return (
                (
                    ## in proj (q, k, v)
                    args.hidden_size * (2 * qk_dim + v_dim)
                    ## channel-wise decay gate, factored through one head
                    + args.hidden_size * head_dim + head_dim * qk_dim
                    ## beta, one scalar per head
                    + args.hidden_size * ckda_heads
                    ## output gate
                    + out_gate
                    ## short depthwise causal conv over q, k, v
                    + args.linear_conv_kernel_dim * (2 * qk_dim + v_dim)
                    ## delta rule: KK^T, VK^T, S(a(I-bKK^T)) and SQ
                    + ckda_heads * (head_dim ** 2) * 4
                    ## out proj
                    + args.hidden_size * v_dim
                )
            )
        elif variant == "mamba":
            # Approximate FLOPs for the Mamba2 (SSD) mixer. Only affects the
            # reported architecture-aware TFLOP/s (throughput logging), not
            # training; compare Tok/s/GPU across architectures.
            headdim = args.mamba_head_dim
            d_state = args.mamba_state_dim
            ngroups = args.mamba_num_groups
            if args.mamba_num_heads is not None:
                nheads = args.mamba_num_heads
                d_inner = nheads * headdim
            else:
                d_inner = 2 * args.hidden_size  # expand=2 default
                nheads = d_inner // headdim
            d_conv = 4  # MambaMixer default causal-conv width
            return (
                (
                    ## in proj (z, x, B, C, dt)
                    args.hidden_size
                    * (2 * d_inner + 2 * ngroups * d_state + nheads)
                    ## conv1d over x, B, C channels
                    + d_conv * (d_inner + 2 * ngroups * d_state)
                    ## SSD scan: chunk state update (B x^T) and readout (C h)
                    + nheads * headdim * d_state * 4
                    ## out proj
                    + args.hidden_size * d_inner
                )
            )
        else:
            raise ValueError(
                "Invalid experimental_attention_variant: "
                f"{variant}"
            )

    def short_conv_layer_flops(total_tokens, hidden_size, kernel_size=3):
        """Calculate FLOPs for a gated short convolution (LFM2) layer."""
        return 2 * total_tokens * (
            # in_proj: hidden_size -> B, C, x
            hidden_size * 3 * hidden_size
            # depthwise causal conv over B * x
            + kernel_size * hidden_size
            # out_proj
            + hidden_size * hidden_size
        )

    def engram_layer_flops(total_tokens, hidden_size, mem_dim, kernel_size=4):
        """Calculate FLOPs for an Engram (`N`) layer.

        The table lookup is a gather, not arithmetic, so the (possibly huge) table adds
        no FLOPs: only the key/value projections of the memory vector, the gate and the
        depthwise conv count.
        """
        return 2 * total_tokens * (
            # key and value projections: mem_dim -> hidden_size
            2 * mem_dim * hidden_size
            # gate: dot product of the normed hidden state and key
            + hidden_size
            # depthwise causal conv
            + kernel_size * hidden_size
        )

    def pkm_layer_flops(total_tokens, hidden_size, heads, num_keys, key_dim, topk,
                        value_dim, gated):
        """Calculate FLOPs for a product-key memory (`P`) layer.

        Query projection, the two half-key score matmuls (2 * num_keys keys of key_dim / 2
        per head), the weighted sum of heads * topk value rows, the gate and the output
        projection. The value table itself is a gather.
        """
        return 2 * total_tokens * (
            hidden_size * heads * key_dim
            + heads * num_keys * key_dim
            + heads * topk * value_dim
            + (hidden_size * value_dim if gated else 0)
            + value_dim * hidden_size
        )

    def hybrid_flops(total_tokens, seqlen_squared_sum, hidden_size,
                     num_attn_layers, num_mamba_layers, num_mlp_layers, num_moe_layers,
                     num_gdn_layers=0, num_linear_layers=0, num_triadic_layers=0,
                     num_short_conv_layers=0,
                     short_conv_kernel_size=3, num_engram_layers=0, engram_mem_dim=0,
                     engram_conv_kernel_size=4, num_pkm_layers=0, pkm_args=None,
                     mamba_state_dim=128, mamba_head_dim=64,
                     mamba_num_groups=8, mamba_num_heads=128,
                     num_attn_heads=32, gqa=True,
                     gqa_groups=8, kv_channels=None,
                     mlp_expansion=4.0, swiglu=False,
                     moe_latent_size=None,
                     moe_ffn_hidden_size=2048, shared_expert_ffn_hidden_size=2048, num_experts_routed_to=1,
                     gdn_qk_head_dim=128, gdn_v_head_dim=128,
                     gdn_num_qk_heads=16, gdn_num_v_heads=32,
                     gdn_conv_kernel_dim=4,
                     vocab_size=256000, mtp_num_layers=0,
                     num_swa_layers=0, swa_window=None, num_ple_layers=0, ple_dim=0):
        """Calculate total FLOPs for the hybrid model."""
        # Sliding-window layers: the projections as attention, the score / value part
        # over at most `swa_window` keys per query.
        swa_squared_sum = seqlen_squared_sum
        if swa_window:
            swa_squared_sum = min(seqlen_squared_sum, total_tokens * swa_window)
        flops_fwd = (
                num_attn_layers * attn_layer_flops(total_tokens, seqlen_squared_sum,
                                                   hidden_size, num_attn_heads, gqa,
                                                   gqa_groups, kv_channels) +
                num_swa_layers * attn_layer_flops(total_tokens, swa_squared_sum,
                                                  hidden_size, num_attn_heads, gqa,
                                                  gqa_groups, kv_channels) +
                num_mlp_layers * mlp_layer_flops(total_tokens, hidden_size,
                                                 mlp_expansion, swiglu) +
                num_mamba_layers * mamba_layer_flops(total_tokens, hidden_size,
                                                     mamba_state_dim, mamba_head_dim,
                                                     mamba_num_groups, mamba_num_heads) +
                num_moe_layers * moe_layer_flops(total_tokens, hidden_size, moe_ffn_hidden_size,
                                                 shared_expert_ffn_hidden_size, num_experts_routed_to,
                                                 moe_latent_size, swiglu) +
                num_gdn_layers * gdn_layer_flops(total_tokens, hidden_size,
                                                  gdn_qk_head_dim, gdn_v_head_dim,
                                                  gdn_num_qk_heads, gdn_num_v_heads,
                                                  gdn_conv_kernel_dim) +
                num_short_conv_layers * short_conv_layer_flops(total_tokens, hidden_size,
                                                               short_conv_kernel_size) +
                num_engram_layers * engram_layer_flops(total_tokens, hidden_size, engram_mem_dim,
                                                       engram_conv_kernel_size) +
                (num_pkm_layers * pkm_layer_flops(total_tokens, hidden_size, **pkm_args)
                 if num_pkm_layers else 0) +
                # `L` layers: the same per-variant count the GPT path uses.
                (num_linear_layers * 2 * total_tokens * linear_mixer_fmas_per_token()
                 if num_linear_layers else 0) +
                # `T` layers: the triadic mixer.
                (num_triadic_layers * 2 * total_tokens * linear_mixer_fmas_per_token("triadic")
                 if num_triadic_layers else 0) +
                (2 * total_tokens * hidden_size * vocab_size * (1 + mtp_num_layers)) +  # logits
                # Per-layer embeddings: gate and output projections (hidden x dim each).
                num_ple_layers * 2 * total_tokens * 2 * hidden_size * ple_dim
        )
        return flops_fwd * 3

    def transformer_flops():
        """Calculate FLOPs for a standard Transformer model."""
        # TODO(helenn/dnarayanan): Refactor this to reuse the helper methods.
        # Group Query Attention.
        if not args.group_query_attention:
            args.num_query_groups = args.num_attention_heads
        # MoE.
        if args.num_experts is None:
            # Every Transformer MLP is dense.
            num_dense_layers = args.num_layers
            num_moe_layers = 0
            num_experts_routed_to = 0
            last_layer_is_moe = 0
        else:
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(args.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % args.moe_layer_freq == 0) else 0 for i in range(args.num_layers)
                ]
            elif isinstance(args.moe_layer_freq, list):
                moe_layer_pattern = args.moe_layer_freq
            else:
                raise RuntimeError("Illegal --moe-layer-freq argument provided!")
            assert len(moe_layer_pattern) == args.num_layers, (
                f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
                f"expected {args.num_layers}, "
                f"current moe layer pattern: {args.moe_layer_freq}"
            )
            num_moe_layers = sum(moe_layer_pattern)  # Number of 1s in `moe_layer_pattern`.
            num_dense_layers = args.num_layers - num_moe_layers
            num_experts_routed_to = args.moe_router_topk
            last_layer_is_moe = moe_layer_pattern[-1]

        if args.mtp_num_layers is not None:
            mtp_num_layers = args.mtp_num_layers
            num_moe_layers += last_layer_is_moe * mtp_num_layers
            num_dense_layers += (1 - last_layer_is_moe) * mtp_num_layers
            num_layers = args.num_layers + mtp_num_layers
        else:
            mtp_num_layers = 0
            num_layers = args.num_layers

        moe_ffn_hidden_size = (
            args.moe_ffn_hidden_size
            if args.moe_ffn_hidden_size is not None
            else args.ffn_hidden_size
        )
        moe_latent_size = args.moe_latent_size
        shared_expert_ffn_hidden_size = (
            0
            if args.moe_shared_expert_intermediate_size is None
            else args.moe_shared_expert_intermediate_size
        )

        # - 3x: Each GEMM in the model needs to be performed 3 times (forward pass,
        #       backward wgrad [weight gradient], backward dgrad [data gradient]).
        forward_backward_expansion_factor = 3
        # - 2x: A GEMM of a m*n tensor with a n*k tensor requires 2mnk floating-point operations.
        fma_expansion_factor = 2
        # - 3x (SwiGLU enabled): h->2*ffn_h GEMM and ffn_h->h GEMM are stacked.
        # - 2x (SwiGLU disabled): h->ffn_h GEMM and ffn_h->h GEMM are stacked.
        ffn_expansion_factor = 3 if args.swiglu else 2

        # self_attn is split into a token-linear part (projections, multiplied by
        # ``batch_size * args.seq_length`` like all other token-linear work) and a
        # core-attention part (``QK^T`` and ``softmax(QK^T) V``) whose compute scales
        # with ``sum_i(L_i ** 2)`` instead of ``batch * seq^2``. With unpacked BSHD the
        # two are equal, so the BSHD result is unchanged. With THD/packed sequences
        # ``seqlen_squared_sum_in_batch`` is strictly smaller, reflecting the per-chunk
        # causal mask of packed attention.
        if args.multi_latent_attention:
            assert not args.group_query_attention
            '''
            Basic arithmetic
            let B is batch size, s is seq_len, h is embedding dim,
            for one self_attnetion block (prenorm is not included)
            qkv projection:  6Bsh^2
            attn:            2Bs^2h
            attn over value: 2Bs^2h
            oproj:           2Bsh^2

            references
            https://arxiv.org/abs/2305.10403
            https://arxiv.org/abs/2205.05198
            '''
            ## MLA
            if args.q_lora_rank is None:
                q_term = (
                    args.hidden_size
                    * args.num_attention_heads
                    * (args.qk_head_dim + args.qk_pos_emb_head_dim)
                )
            else:
                q_term = args.q_lora_rank * (
                    args.hidden_size
                    + args.num_attention_heads * (args.qk_head_dim + args.qk_pos_emb_head_dim)
                    + 1
                )
            # Token-linear part of MLA self-attention (lora projs, kv proj, RoPE, output proj).
            standard_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    ## q lora + rope + q norm
                    q_term
                    ## kv lora + rope + kv norm
                    + args.kv_lora_rank
                    * (
                        args.hidden_size
                        + args.num_attention_heads * (args.qk_head_dim + args.v_head_dim)
                        + 1
                    )
                    + args.hidden_size * args.qk_pos_emb_head_dim
                    ## o proj
                    + (args.num_attention_heads * args.v_head_dim) * args.hidden_size
                )
            )
            # Core-attention (L^2) part: ``QK^T`` and ``(softmax(QK^T)) V``. The
            # ``/2`` accounts for the causal mask and the ``*2`` cancels it via FMA.
            standard_self_attn_core_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    args.num_attention_heads
                    * (args.qk_head_dim + args.qk_pos_emb_head_dim)
                    / 2
                    + args.num_attention_heads * args.v_head_dim / 2
                )
            )

        else:
            ## MHA or GQA
            query_projection_size = args.kv_channels * args.num_attention_heads
            key_projection_size = args.kv_channels * args.num_query_groups
            value_projection_size = args.kv_channels * args.num_query_groups
            gate_projection_size = query_projection_size if args.attention_output_gate else 0
            # Token-linear part of self-attention (QKV projection + output projection).
            standard_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * (
                    ## qkv proj
                    args.hidden_size
                    * (
                        query_projection_size
                        + key_projection_size
                        + value_projection_size
                        + gate_projection_size
                    )
                    ## out proj
                    + query_projection_size
                    * args.hidden_size
                )
            )
            # Core-attention (L^2) part: ``QK^T`` and ``(softmax(QK^T)) V``.
            standard_self_attn_core_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * query_projection_size
                / 2  # causal mask (only half of the mask is non-zero)
                * 2  # QK^T and (QK^T)V
            )

        if is_linear_attention_variant(args.experimental_attention_variant):
            # Calculate number of dense and MoE Transformer MLPs.
            if isinstance(args.linear_attention_freq, int):
                linear_attention_pattern = [
                    # [1,1,...,1,0,1,1,...,1,0,...]
                    0 if ((i + 1) % args.linear_attention_freq == 0)
                    else 1 for i in range(num_layers)
                ]
            elif isinstance(args.linear_attention_freq, list):
                linear_attention_pattern = args.linear_attention_freq
                assert len(linear_attention_pattern) == num_layers, (
                    f"Invalid length of linear_attention_pattern: {len(linear_attention_pattern)}, "
                    f"expected {num_layers}, "
                    f"current linear attention pattern: {args.linear_attention_freq}"
                )
            elif args.linear_attention_freq is None:
                # This should be caught by config validation, but raise here as a safety check
                raise ValueError(
                    f"Linear attention type {args.experimental_attention_variant} is specified "
                    "but linear_attention_freq is None. "
                    "Please set linear_attention_freq to specify the LA/SDPA layer pattern."
                )
            else:
                raise ValueError(
                    f"Invalid linear_attention_freq: {type(args.linear_attention_freq)},"
                    f" {args.linear_attention_freq}"
                )
            num_linear_attention_layers = sum(linear_attention_pattern)
            num_standard_attention_layers = num_layers - num_linear_attention_layers

            linear_self_attn_term = (
                forward_backward_expansion_factor
                * fma_expansion_factor
                * linear_mixer_fmas_per_token()
            )
        else:
            num_linear_attention_layers = 0
            linear_self_attn_term = 0
            num_standard_attention_layers = num_layers

        # Token-linear self-attention work (projections + linear-attention variants).
        # Linear attention has no L^2 term, so it stays entirely token-linear.
        self_attn_term = (
            linear_self_attn_term * num_linear_attention_layers
            + standard_self_attn_term * num_standard_attention_layers
        )
        # Core attention (L^2) FLOPs per standard-attention layer.
        self_attn_core_term = standard_self_attn_core_term * num_standard_attention_layers

        # Token-linear FLOPs scale with the real (unpadded) token count.
        # For BSHD this falls back to ``batch_size * seq_length`` (no padding).
        total_floating_point_operations = (
            total_real_tokens_in_batch
            * (
                # MLP
                forward_backward_expansion_factor
                * fma_expansion_factor
                * args.hidden_size
                * (
                    # dense layer (deepseek v2, v3 style)
                    (args.ffn_hidden_size * ffn_expansion_factor)
                    * num_dense_layers
                    # routed experts
                    + (
                        (moe_ffn_hidden_size * num_experts_routed_to * ffn_expansion_factor)
                        if moe_latent_size is None
                        else (
                            (
                                moe_ffn_hidden_size
                                * num_experts_routed_to
                                * ffn_expansion_factor
                                * moe_latent_size
                                / args.hidden_size
                            )  # Routed experts run on moe_latent_size.
                            + 2 * moe_latent_size  # Up proj and down proj.
                        )
                    )
                    * num_moe_layers
                    # Shared Experts.
                    + (shared_expert_ffn_hidden_size * ffn_expansion_factor)
                    * num_moe_layers
                )
                # Self Attention (token-linear part).
                + self_attn_term
                # MTP norms and proj
                + forward_backward_expansion_factor
                * fma_expansion_factor
                * mtp_num_layers
                * (
                    # MTP eh norm + final nrom
                    3 * args.hidden_size
                    # MTH eh proj
                    + 2 * args.hidden_size * args.hidden_size
                )
                # Logit.
                + forward_backward_expansion_factor
                * fma_expansion_factor
                * args.hidden_size
                * args.padded_vocab_size
                * (mtp_num_layers + 1)  # MTP + final logit
            )
            # Self Attention (core L^2 part). For BSHD the default
            # ``seqlen_squared_sum_in_batch = batch_size * seq_length^2`` recovers the
            # original ``batch * seq^2 * Q_proj`` term; for THD this uses the actual
            # ragged ``sum(L_i^2)`` and so undercounts the BSHD figure correctly.
            + seqlen_squared_sum_in_batch * self_attn_core_term
        )
        return total_floating_point_operations

    # Main entrypoint for FLOPs calculation.
    if is_hybrid_model(args):
        # Calculate the number of each type of layer.
        from operator import itemgetter

        from megatron.core.models.hybrid.hybrid_layer_allocation import (
            Symbols, get_hybrid_layer_counts)
        (num_mamba_layers, num_gdn_layers, num_linear_layers, num_short_conv_layers,
         num_engram_layers, num_pkm_layers, num_attn_layers, num_swa_layers, num_mlp_layers,
         num_moe_layers) = itemgetter(
            Symbols.MAMBA, Symbols.GDN, Symbols.LINEAR, Symbols.SHORT_CONV, Symbols.ENGRAM,
            Symbols.PRODUCT_KEY_MEMORY, Symbols.ATTENTION, Symbols.SWA_ATTENTION, Symbols.MLP,
            Symbols.MOE
        )(get_hybrid_layer_counts(args.hybrid_layer_pattern))

        mtp_num_layers = args.mtp_num_layers
        if mtp_num_layers is None:
            mtp_num_layers = 0
        # Compute hybrid model FLOPs.
        return hybrid_flops(
            total_tokens=total_real_tokens_in_batch,
            seqlen_squared_sum=seqlen_squared_sum_in_batch,
            hidden_size=args.hidden_size,
            num_attn_layers=num_attn_layers,
            num_mamba_layers=num_mamba_layers,
            num_mlp_layers=num_mlp_layers,
            num_moe_layers=num_moe_layers,
            num_gdn_layers=num_gdn_layers,
            num_linear_layers=num_linear_layers,
            num_triadic_layers=get_hybrid_layer_counts(args.hybrid_layer_pattern)[Symbols.TRIADIC],
            num_short_conv_layers=num_short_conv_layers,
            short_conv_kernel_size=args.short_conv_kernel_size,
            num_engram_layers=num_engram_layers,
            engram_mem_dim=args.engram_embed_dim * (
                len(args.engram_ngram_orders) * args.engram_num_heads
                + len(getattr(args, "engram_aux_ngram_orders", None) or [])
                * (getattr(args, "engram_aux_num_heads", 0) or args.engram_num_heads)
            ),
            engram_conv_kernel_size=args.engram_conv_kernel_size,
            num_pkm_layers=num_pkm_layers,
            num_swa_layers=num_swa_layers,
            swa_window=(args.window_size[0] + 1) if args.window_size else None,
            ple_dim=getattr(args, "per_layer_embedding_dim", 0),
            num_ple_layers=(
                (num_mlp_layers + num_moe_layers
                 if getattr(args, "per_layer_embedding_layers", "mlp") == "mlp"
                 else len(args.hybrid_layer_pattern.split('/')[0].replace('|', '')))
                if getattr(args, "per_layer_embedding_dim", 0) else 0
            ),
            pkm_args=dict(
                heads=args.pkm_heads,
                num_keys=args.pkm_num_keys,
                key_dim=args.pkm_key_dim,
                topk=args.pkm_topk,
                value_dim=args.pkm_value_dim or args.hidden_size,
                gated=args.pkm_gated,
            ),
            mamba_state_dim=args.mamba_state_dim,
            mamba_head_dim=args.mamba_head_dim,
            mamba_num_groups=args.mamba_num_groups,
            mamba_num_heads=args.mamba_num_heads,
            num_attn_heads=args.num_attention_heads,
            gqa=args.group_query_attention,
            gqa_groups=args.num_query_groups,
            kv_channels=args.kv_channels,
            mlp_expansion=args.ffn_hidden_size / args.hidden_size,
            swiglu=args.swiglu,
            moe_latent_size=args.moe_latent_size,
            moe_ffn_hidden_size=(args.moe_ffn_hidden_size if args.moe_ffn_hidden_size is not None
                                 else args.ffn_hidden_size),
            shared_expert_ffn_hidden_size=(0 if args.moe_shared_expert_intermediate_size is None
                                           else args.moe_shared_expert_intermediate_size),
            num_experts_routed_to=args.moe_router_topk,
            gdn_qk_head_dim=args.linear_key_head_dim or 128,
            gdn_v_head_dim=args.linear_value_head_dim or 128,
            gdn_num_qk_heads=args.linear_num_key_heads or 16,
            gdn_num_v_heads=args.linear_num_value_heads or 32,
            gdn_conv_kernel_dim=args.linear_conv_kernel_dim or 4,
            vocab_size=args.padded_vocab_size,
            mtp_num_layers=mtp_num_layers,
        )
    else:
        # Compute standard Transformer model FLOPs.
        return transformer_flops()


def get_start_time_from_progress_log():
    """
    Gets start time of earliest job with same world size. Also returns the number
    of floating-point operations completed in last saved checkpoint.
    """
    args = get_args()
    assert args.save is not None
    progress_log_filename = os.path.join(args.save, "progress.txt")

    # start_time is time when job with same world size started.
    # start_num_floating_point_operations is the number of floating-point operations
    # completed when this job started.
    # latest_num_floating_point_operations is the number of floating-point operations
    # completed in most recent saved checkpoint.
    start_time = None
    start_num_floating_point_operations = None
    latest_num_floating_point_operations = 0
    latest_num_floating_point_operations_uncommitted = None

    def _get_field(string, type):
        return type(string.split(': ')[1])

    with maybe_msc.open(progress_log_filename, 'r') as f:
        for line in f:
            line = line.strip()
            line_tokens = line.split('\t')
            world_size_in_line = _get_field(line_tokens[2], int)
            if line_tokens[3] == "Saved checkpoint":
                latest_num_floating_point_operations = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saving async checkpoint":
                # Checkpoint hasn't committed yet, so store for now in a different variable.
                latest_num_floating_point_operations_uncommitted = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saved async checkpoint":
                # Checkpoint has committed, so can update latest_num_floating_point_operations to
                # value from latest 'Saving async checkpoint' message.
                # Note: latest_num_floating_point_operations_uncommitted can be None if
                # save_checkpoint was called directly (without save_checkpoint_and_time),
                # which writes "Saved async checkpoint" but not "Saving async checkpoint".
                if latest_num_floating_point_operations_uncommitted is not None:
                    latest_num_floating_point_operations = latest_num_floating_point_operations_uncommitted
                    latest_num_floating_point_operations_uncommitted = None
            if world_size_in_line != args.world_size:
                # Re-start search if we see a different world size.
                start_time = None
                start_num_floating_point_operations = None
                continue
            if line_tokens[3] == "Starting job":
                if start_time is None:
                    start_time = line_tokens[0]
                    start_num_floating_point_operations = latest_num_floating_point_operations
    assert (
        start_time is not None and start_num_floating_point_operations is not None
    ), "Should have seen at least one 'Starting job' entry with same world_size"
    print_rank_0(f"megatron.training.get_start_time_from_progress_log: "
                 f"{start_time=}, {start_num_floating_point_operations=}")
    return datetime.strptime(start_time, '%Y-%m-%d %H:%M:%S'), start_num_floating_point_operations


def preprocess_common_state_dict(common_state_dict):
    import copy

    # Convert args key of type namespace to dictionary
    preprocessed_common_state_dict = copy.deepcopy(common_state_dict)
    preprocessed_common_state_dict['args'] = vars(preprocessed_common_state_dict['args'])
    # Remove rank and local rank from state dict if it exists, since they are expected to be different
    preprocessed_common_state_dict['args'].pop('local_rank', None)
    preprocessed_common_state_dict['args'].pop('rank', None)
    if (
        preprocessed_common_state_dict['args']['use_distributed_optimizer']
        and "optimizer" in preprocessed_common_state_dict
    ):
        def reorder_inner_param_groups(optimizer_state_dict):
            # When distributed optimizer loading, source param groups will be reordered,
            # so we reorder the param groups here to prevent warning.

            # Pop empty param_state.
            if "param_state" in optimizer_state_dict and not optimizer_state_dict["param_state"]:
                optimizer_state_dict.pop("param_state")

            # Reorder param groups.
            if "optimizer" not in optimizer_state_dict:
                return
            inner_optimizer = optimizer_state_dict["optimizer"]
            if "param_groups" not in inner_optimizer:
                return
            param_groups = inner_optimizer["param_groups"]
            # Treat missing and explicit None identifier values as equivalent.
            # Wrap each component so None never compares directly with floats or strings.
            def key_fn(pg):
                return [
                    (value is not None, value)
                    for value in (pg.get(key) for key in param_group_identifier_keys)
                ]
            param_groups.sort(key=key_fn)
            inner_optimizer["param_groups"] = param_groups

        optimizer_state_dict = preprocessed_common_state_dict['optimizer']
        if "optimizer" in optimizer_state_dict:
            # Only 1 optimizer in chained optimizer.
            reorder_inner_param_groups(optimizer_state_dict)
        else:
            # Multiple optimizers in chained optimizer.
            for i in range(len(optimizer_state_dict)):
                if i in optimizer_state_dict.keys():
                    reorder_inner_param_groups(optimizer_state_dict[i])

    return preprocessed_common_state_dict


def pretrain(
    cfg_container: PretrainConfigContainer,
    train_valid_test_dataset_provider,
    model_type,
    forward_step_func,
    model_provider=None,
    process_non_loss_data_func=None,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    non_loss_data_func=None,
    store=None,
    inprocess_call_wrapper: Optional[Any] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
    skip_model_parallel_init=False,
):
    """Main training program.

    This function will run the followings in the order provided:
        1) initialize Megatron.
        2) setup model, optimizer and lr schedule using the model_provider.
        3) call train_val_test_data_provider to get train/val/test datasets.
        4) train the model using the forward_step_func.

    Args:
        train_valid_test_dataset_provider: a function that takes the size of
            train/valid/test dataset and returns `train, valid, test` datasets.
        model_provider: a function that returns a vanilla version of the
            model. By vanilla we mean a simple model on cpu with no fp16 or ddp.
        model_type: an enum that specifies the type of model being trained.
        forward_step_func: a function that takes a `data iterator` and `model`,
            and returns a `loss` scalar with a dictionary with key:values being
            the info we would like to monitor during training, for example
            `lm-loss: value`. We also require that this function add
            `batch generator` to the timers class.
        process_non_loss_data_func: a function to post process outputs of the
            network. It can be used for dumping output tensors (e.g images) to
            tensorboard. It takes `collected data`(list of tensors),
            `current iteration index` and `tensorboard writer` as arguments.
        extra_args_provider: a function that takes a parser and adds arguments
            to it. It is used for programs to add their own arguments.
        args_defaults: a dictionary from argument-name to argument-value. It
            to set already parse arguments.
        get_embedding_ranks: a function that takes a list of ranks for a pipeline
            group and returns those ranks that should have word embeddings.
            For most models, these are the first and last pipeline stages.
            If None, defaults to returning the first and last pipeline stages.
        get_position_embedding_ranks: a function that takes a list of ranks for
            a pipeline group and returns those ranks that should have position
            embeddings. For most models, this is only the first pipeline stage.
            If None, defaults to returning only the first pipeline stage.
        non_loss_data_func (callable): A custom function to call during evaluation.
            It can run e.g. benchmarks.
        store: an optional instance of torch.distributed.Store, to be used by
            torch.distributed.init_process_group
        inprocess_call_wrapper: an optional instance of inprocess.CallWrapper,
            it is automatically injected when in-process restart is in use
    """
    # Capture timestamp right at top of pretrain, before initialize_megatron
    global _STARTUP_TIMESTAMPS
    _STARTUP_TIMESTAMPS['pretrain_entry'] = time.time()

    if inprocess_call_wrapper is not None:
        iteration = inprocess_call_wrapper.iteration
        store = torch.distributed.PrefixStore(str(iteration), store)

    timestamp_after_inprocess_setup = time.time()

    # Early fault tolerance setup - must be done before initialize_megatron
    # to enable monitoring of the initialization process
    ft_integration.setup()
    timestamp_after_in_job_setup = time.time()

    # Multimodal MiMo seeds each module's RNG in its builder; a plain collection seeds stock here.
    skip_random_seed = isinstance(pg_collection, MultiModuleProcessGroupCollection)

    # Initalize and get arguments, timers, and Tensorboard writer.
    initialize_megatron(
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        store=store,
        skip_model_parallel_init=skip_model_parallel_init,
        skip_random_seed=skip_random_seed,
        seed_pp_group=getattr(pg_collection, "pp", None),
        seed_dp_group=getattr(pg_collection, "dp", None),
        seed_tp_group=getattr(pg_collection, "tp", None),
        seed_ep_group=getattr(pg_collection, "ep", None),
        seed_etp_group=getattr(pg_collection, "expt_tp", None),
    )

    timestamp_after_initialize_megatron = time.time()

    args = get_args()
    timers = get_timers()

    # Opt-in TE tensor inspection (--te-debug-config). Must precede model
    # construction: TE reads the inspect state when its modules are built.
    init_te_debug(args)

    if args.fine_grained_activation_offloading:
        from megatron.core.pipeline_parallel.utils import \
            set_ideal_affinity_for_current_gpu
        set_ideal_affinity_for_current_gpu()


    if cfg_container.logger.log_progress:
        append_to_progress_log(args.save, "Starting job")

    set_jit_fusion_options(tp_size=args.tensor_model_parallel_size)

    timestamp_after_set_jit_fusion_options = time.time()

    # Adjust the startup time so it reflects the global minimum.
    # This will be closer to what scheduler will see (outside of
    # image ... launches).
    program_start = _STARTUP_TIMESTAMPS.get('program_start')
    main_entry = _STARTUP_TIMESTAMPS.get('main_entry')
    pretrain_entry = _STARTUP_TIMESTAMPS.get('pretrain_entry')

    # Initialize program_start_global with a fallback value in case set_startup_timestamps() wasn't called
    program_start_global = _TRAIN_START_TIME
    if _STARTUP_TIMESTAMPS['program_start'] is not None:
        program_start_global = torch.tensor([_STARTUP_TIMESTAMPS['program_start']], dtype=torch.double, device='cuda')
        torch.distributed.all_reduce(program_start_global, op=torch.distributed.ReduceOp.MIN)
        program_start_global = program_start_global.item()
    set_startup_timestamps(program_start=program_start_global)

    global _LEGACY_TRAIN_START_TIME
    start_time_tensor = torch.tensor([_LEGACY_TRAIN_START_TIME], dtype=torch.double, device='cuda')
    torch.distributed.all_reduce(start_time_tensor, op=torch.distributed.ReduceOp.MIN)
    _LEGACY_TRAIN_START_TIME = start_time_tensor.item()

    # Capture megatron init end time (matches original time.time() placement)
    megatron_init_end = time.time()

    app_metrics = {}
    app_metrics['app_start_time'] = round(program_start_global * 1000.0)
    app_metrics['app_model_init_start_time'] = round(program_start_global * 1000.0)

    # Print basic megatron init time (using global min start)
    # NOTE(asolergi-nv): This is not entirely accurate, but we keep it for backwards compatibility.
    print_rank_0(
        'time to initialize megatron (seconds): {:.3f}'.format(megatron_init_end - _LEGACY_TRAIN_START_TIME)
    )

    # Note, not entirely accurate as rank 0 might not be the first or last to hit these timestamps
    print_datetime('after in-process setup and before initialize_megatron', timestamp_after_inprocess_setup)
    print_datetime('after in-job setup and before initialize_megatron', timestamp_after_in_job_setup)

    if program_start is not None and main_entry is not None and pretrain_entry is not None:
        # Inject startup deltas into timers
        startup_timers = {
            'startup-program-entry-spread': program_start - program_start_global, # Local program start timestamp vs the global earliest program start timestamp
            'startup-library-setup': main_entry - program_start, # Local library imports
            'startup-program-setup': pretrain_entry - main_entry, # Local __main__ entry to pretrain entry
            'startup-in-process-setup': timestamp_after_inprocess_setup - pretrain_entry, # Local in-process setup
            'startup-in-job-setup': timestamp_after_in_job_setup - timestamp_after_inprocess_setup, # Local in-job setup
            'startup-initialize-megatron': timestamp_after_initialize_megatron - timestamp_after_in_job_setup, # Local initialize megatron
            'startup-set-jit-fusion-options': timestamp_after_set_jit_fusion_options - timestamp_after_initialize_megatron, # Local set JIT fusion options
            'all-reduce-start-timestamps-tensor': megatron_init_end - timestamp_after_set_jit_fusion_options, # 2x All-reduce, first collective call
            'startup-megatron-init-local': megatron_init_end - pretrain_entry, # Local megatron init
            'startup-megatron-init-global': megatron_init_end - program_start_global, # Local megatron init vs the global earliest program start timestamp
        }
        for name, delta in startup_timers.items():
            timers(name, log_level=0).set_elapsed(delta)
        _print_timers(timers, list(startup_timers.keys()), barrier=True)

        # Print rank 0's absolute timestamps
        startup_timestamps = {
            'before library-setup': program_start,
            'after library-setup': main_entry,
            'before megatron-init': pretrain_entry,
        }
        for name, ts in startup_timestamps.items():
            ts_str = datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M:%S.%f')
            print_rank_0(f'[{name}] datetime: {ts_str}')

    print_datetime('after megatron is initialized')
    app_metrics['app_model_init_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track E2E metrics on pretrain start
    one_logger_utils.on_pretrain_start()

    # Context used for persisting some state between checkpoint saves.
    if cfg_container.checkpoint.non_persistent_ckpt_type == 'local':
        try:
            from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import \
                LocalCheckpointManager
            from nvidia_resiliency_ext.checkpointing.local.replication.group_utils import (
                GroupWrapper, parse_group_sequence)
            from nvidia_resiliency_ext.checkpointing.local.replication.strategies import \
                CliqueReplicationStrategy
        except ModuleNotFoundError:
            raise RuntimeError(
                "The 'nvidia_resiliency_ext' module is required for local "
                "checkpointing but was not found. Please ensure it is installed."
            )

        if cfg_container.checkpoint.replication:
            repl_strategy = CliqueReplicationStrategy.from_replication_params(
                cfg_container.checkpoint.replication_jump, cfg_container.checkpoint.replication_factor
            )
        else:
            repl_strategy = None

        checkpointing_context = {
            'local_checkpoint_manager': LocalCheckpointManager(
                cfg_container.checkpoint.non_persistent_local_ckpt_dir, repl_strategy=repl_strategy
            )
        }
    else:
        checkpointing_context = {}

    # Model, optimizer, and learning rate.
    timers('model-and-optimizer-setup', log_level=0).start(barrier=True)
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
        model_type,
        model_provider_func=model_provider,
        checkpointing_context=checkpointing_context,
        cfg_container=cfg_container,
        # TODO (@maanug): temporary until initialize.py builds a pgcollection as bridge does.
        pg_collection=(
            pg_collection
            if pg_collection is not None
            else ProcessGroupCollection.use_mpu_process_groups()
        ),
    )

    timers('model-and-optimizer-setup').stop()
    print_datetime('after model, optimizer, and learning rate ' 'scheduler are built')
    model_cfg = get_model_config(model[0])

    # Per-layer diagnostics: builds the parameter->slot maps and installs the
    # activation hooks. Constructing it is free when --diagnostics-interval is 0,
    # and setup() returns immediately in that case.
    setup_diagnostics(args).setup(model, optimizer)
    # TE inspect: name the modules (global layer numbers) and align its step
    # counter with the resumed iteration. No-op without --te-debug-config.
    attach_te_debug(model, getattr(args, "iteration", 0) or 0)

    # Build a separate inference model for RL if requested.
    inference_model = None
    if args.perform_rl_step:
        # RL inference doesn't support CP; when training uses CP>1, always build a
        # separate CP=1 inference model (CP ranks become extra DP replicas, dp*=cp).
        force_cp1_inference_model = args.context_parallel_size > 1
        if (
            args.rl_inference_tensor_model_parallel_size is not None
            or args.rl_inference_pipeline_model_parallel_size is not None
            or args.rl_inference_expert_model_parallel_size is not None
            or args.rl_inference_expert_tensor_model_parallel_size is not None
            or force_cp1_inference_model
        ):
            from megatron.core.inference.shards import \
                build_inference_pg_collection

            print_rank_0(
                "Building separate RL inference model with custom parallelism: "
                f"TP={args.rl_inference_tensor_model_parallel_size}, "
                f"PP={args.rl_inference_pipeline_model_parallel_size}, "
                f"CP={1 if force_cp1_inference_model else None}, "
                f"EP={args.rl_inference_expert_model_parallel_size}, "
                f"ExptTP={args.rl_inference_expert_tensor_model_parallel_size}"
            )
            inference_pg_collection = build_inference_pg_collection(
                args.world_size,
                tp_size=args.rl_inference_tensor_model_parallel_size,
                pp_size=args.rl_inference_pipeline_model_parallel_size,
                cp_size=1 if force_cp1_inference_model else None,
                ep_size=args.rl_inference_expert_model_parallel_size,
                expt_tp_size=args.rl_inference_expert_tensor_model_parallel_size,
                use_tp_pp_dp_mapping=args.use_tp_pp_dp_mapping,
            )

            # Build an isolated inference config so training config remains unchanged
            inference_config = copy.deepcopy(model_cfg)
            if args.rl_inference_tensor_model_parallel_size is not None:
                inference_config.tensor_model_parallel_size = args.rl_inference_tensor_model_parallel_size
            if args.rl_inference_pipeline_model_parallel_size is not None:
                inference_config.pipeline_model_parallel_size = (
                    args.rl_inference_pipeline_model_parallel_size
                )
            if force_cp1_inference_model:
                inference_config.context_parallel_size = 1
            if args.rl_inference_expert_model_parallel_size is not None:
                inference_config.expert_model_parallel_size = (
                    args.rl_inference_expert_model_parallel_size
                )
            if args.rl_inference_expert_tensor_model_parallel_size is not None:
                inference_config.expert_tensor_parallel_size = (
                    args.rl_inference_expert_tensor_model_parallel_size
                )

            # Optionally allocate the RL inference model weights from a unified virtual memory (UVM)
            # mempool so we can prefetch weights to CPU when idle while keeping CUDA-graph-safe pointers.
            # Alternatively, use torch_memory_saver to offload the weights to CPU when idle.
            uvm_mempool = None
            uvm_level = args.rl_inference_model_unified_memory_level
            if uvm_level and uvm_level > 0:
                uvm_mempool = create_unified_mempool()

            # Determine which context manager to use for model allocation
            # Use torch_memory_saver if offloading is requested but UVM is not enabled
            use_torch_saver_for_inference_model = (
                args.rl_offload_inference_model_weights_when_idle
                and uvm_level == 0
                and HAVE_TORCH_MEMORY_SAVER
            )
            if use_torch_saver_for_inference_model:
                # Use torch_memory_saver for offloading - allocate within a tagged region
                model_alloc_ctx = torch_memory_saver.region(
                    tag="rl_inference_model", enable_cpu_backup=True
                )
            elif uvm_mempool is not None:
                model_alloc_ctx = torch.cuda.use_mem_pool(uvm_mempool)
            else:
                model_alloc_ctx = nullcontext()

            with model_alloc_ctx:
                inference_model = get_model(
                    model_provider,
                    model_type,
                    wrap_with_ddp=False,
                    pg_collection=inference_pg_collection,
                    config=inference_config,
                )
            inference_model[0].eval()

        # Validate: offloading flag requires a separate inference model
        if args.rl_offload_inference_model_weights_when_idle and inference_model is None:
            raise ValueError(
                "--rl-offload-inference-model-weights-when-idle requires a separate inference model. "
                "This flag is only useful when doing refit since the weights are shared with the training model."
            )

    # Data stuff.
    app_metrics['app_build_dataiters_start_time'] = one_logger_utils.get_timestamp_in_ms()
    timers('train/valid/test-data-iterators-setup', log_level=0).start(barrier=True)
    if args.virtual_pipeline_model_parallel_size is not None:
        train_data_iterator = []
        valid_data_iterator = []
        test_data_iterator = []
        for vp_stage in range(len(model)):
            dataset_provider_parameters = inspect.signature(train_valid_test_dataset_provider).parameters
            assert "vp_stage" in dataset_provider_parameters, \
                "vp_stage must be a kwarg in train_valid_test_dataset_provider when using virtual pipeline parallelism"
            vp_stage_train_valid_test_dataset_provider = \
                functools.partial(train_valid_test_dataset_provider, vp_stage=vp_stage)
            if getattr(train_valid_test_dataset_provider, 'is_distributed', False):
                vp_stage_train_valid_test_dataset_provider.is_distributed = True
            iterators = build_train_valid_test_data_iterators(
                vp_stage_train_valid_test_dataset_provider
            )
            train_data_iterator.append(iterators[0])
            valid_data_iterator.append(iterators[1])
            test_data_iterator.append(iterators[2])
    else:
        train_data_iterator, valid_data_iterator, test_data_iterator = (
            build_train_valid_test_data_iterators(train_valid_test_dataset_provider)
        )
    timers('train/valid/test-data-iterators-setup').stop()
    print_datetime('after dataloaders are built')
    app_metrics['app_build_dataiters_finish_time'] = one_logger_utils.get_timestamp_in_ms()

    # Track if training is enabled. Can only be done once args.do_train is assigned after dataloader is built.
    one_logger_utils.track_config_flags(
        args.train_iters,
        cfg_container.validation.skip_train,
        args.do_train,
        args.do_valid,
        args.do_test,
        args.dataloader_type,
    )

    # Print setup timing.
    print_rank_0('done with setup ...')
    _print_timers(
        timers, ['model-and-optimizer-setup', 'train/valid/test-data-iterators-setup'], barrier=True
    )

    one_logger = get_one_logger()
    one_logger and one_logger.log_metrics(app_metrics)

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        # Add job name to the wandb config to make it easier to run more singleton dependency jobs.
        wandb_writer.config.update({'slurm_job_name': os.getenv("SLURM_JOB_NAME", "N/A")})

    # Initialize RL profiler if enabled
    if args.rl_profile:
        # Determine output directory: use rl_profile_dir, or save/profiles, or ./profiles
        profile_dir = getattr(args, 'rl_profile_dir', None)
        if profile_dir is None:
            if args.save:
                profile_dir = os.path.join(args.save, 'profiles')
            else:
                profile_dir = './profiles'

        # Generate run ID from job name or timestamp
        run_id = os.getenv("SLURM_JOB_ID", None)
        if run_id is None:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        initialize_rl_profiler(
            output_dir=profile_dir,
            run_id=run_id,
            enabled=True,
            log_to_wandb=(wandb_writer is not None),
            log_to_tensorboard=(get_tensorboard_writer() is not None),
        )
        print_rank_0(f'[RLProfiler] Profiling enabled, output: {profile_dir}')

    if not cfg_container.validation.skip_train or args.perform_rl_step:
        if cfg_container.validation.skip_train:
            print_rank_0('RL inference-only mode (--skip-train --perform-rl-step) ...')
        else:
            print_rank_0('training ...')

        iteration = 0
        args.curr_iteration = iteration
        if args.do_train and (args.train_iters or 0) > 0:
            iteration, num_floating_point_operations_so_far = train(
                forward_step_func,
                model,
                optimizer,
                opt_param_scheduler,
                train_data_iterator,
                valid_data_iterator,
                process_non_loss_data_func,
                model_cfg,
                checkpointing_context,
                non_loss_data_func,
                inference_model,
                p2p_communicator=p2p_communicator,
                pg_collection=pg_collection,
            )

        print_datetime('after training is done')

        if not cfg_container.validation.skip_train and cfg_container.checkpoint.save and iteration != 0 and iteration % cfg_container.checkpoint.save_interval != 0:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator
            )

        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    else:
        print_rank_0('skipping training (--skip-train is on) ...')

        iteration = args.iteration

    if args.do_valid:
        prefix = f'iteration {iteration} on validation set'
        if args.perform_rl_step:
            rl_eval_model = model
            rl_training_model = None
            if inference_model is not None:
                inf_core = unwrap_model(inference_model[0])
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                rl_utils._maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
                swap_model_weights(model, inference_model, args.refit_method)
                rl_eval_model = inference_model
                rl_training_model = model
            rl_utils.evaluate_and_print_results_rl(
                valid_data_iterator,
                rl_eval_model,
                optimizer,
                iteration,
                write_to_tensorboard=not cfg_container.validation.skip_train,
                training_model=rl_training_model,
            )
        else:
            evaluate_and_print_results(
                prefix, forward_step_func,
                valid_data_iterator, model,
                iteration, process_non_loss_data_func, model_cfg,
                verbose=True, write_to_tensorboard=not cfg_container.validation.skip_train,
                non_loss_data_func=non_loss_data_func,
                pg_collection=pg_collection, p2p_communicator=p2p_communicator
            )

    if args.do_test:
        prefix = f'iteration {iteration} on test set'
        evaluate_and_print_results(
            prefix,
            forward_step_func,
            test_data_iterator,
            model,
            iteration,
            process_non_loss_data_func,
            model_cfg,
            verbose=True,
            write_to_tensorboard=not cfg_container.validation.skip_train,
            non_loss_data_func=non_loss_data_func,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
        )

    wandb_writer = get_wandb_writer()
    if wandb_writer:
        wandb_writer.finish()

    ft_integration.on_checkpointing_start()
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    one_logger and one_logger.log_metrics(
        {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
    )

    if args.perform_rl_step:
        rl_utils.rl_inference_interface_shutdown()

    ft_integration.shutdown()
    one_logger_utils.finish()


def update_train_iters(args):

    # For iteration-based training, we don't need to do anything
    if args.train_iters:
        return

    if args.step_batch_size_schedule is not None:
        # Sample based training with step batch size schedule.
        iterations = 0
        consumed_samples = 0
        while consumed_samples < args.train_samples:
            update_num_microbatches(consumed_samples, consistency_check=False)
            consumed_samples += get_current_global_batch_size()
            iterations += 1
        # Reset
        update_num_microbatches(0, consistency_check=False)
        args.train_iters = iterations
    else:
        # Constant batch size with sample-based training.
        args.train_iters = args.train_samples // args.global_batch_size

    print_rank_0(f'setting training iterations to {args.train_iters}')


def resolve_ddp_bucket_size(ddp_config, dp_cp_group, overlap_grad_reduce, num_parameters):
    """Resolve the absolute DDP grad-bucket size.

    With ``num_buckets`` set: ``num_parameters // num_buckets``; else if no explicit
    ``bucket_size``: ``max(40_000_000, 1_000_000 * dp_cp_size)``; if ``overlap_grad_reduce``
    is False: ``None`` (overrides the above).
    """
    if ddp_config.num_buckets is not None:
        bucket_size = num_parameters // ddp_config.num_buckets
    elif ddp_config.bucket_size is None:
        bucket_size = max(40000000, 1000000 * get_pg_size(dp_cp_group))
    else:
        bucket_size = ddp_config.bucket_size
    if not overlap_grad_reduce:
        bucket_size = None
    return bucket_size


def wrap_model_chunks_with_ddp(
    model_chunks,
    config,
    ddp_config,
    *,
    use_layer_wise_distributed_optimizer=False,
    use_layer_wise_param_layout=True,
    DP=DDP,
    pg_collection=None,
    bucket_sizes=None,
    disable_bucketing_per_chunk=None,
):
    """Wrap each model chunk in DDP, pre-computing per-chunk param layouts as needed.

    Centralises the DDP-wrapping wiring shared between :func:`get_model` and
    unit tests.

    For ``use_layer_wise_distributed_optimizer=True`` and ``use_layer_wise_param_layout=True``:
    forces ``ddp_config.use_distributed_optimizer=True`` (mutated in place; needed
    for reduce-scatter), and computes per-chunk shard-aligned layouts via
    :meth:`LayerWiseDistributedOptimizer.compute_full_param_layout`. With
    ``use_layer_wise_param_layout=False``, no layout is supplied and LayerWise falls back
    to its legacy ``allgather_params`` sync path.

    For non-layerwise with ``ddp_config.use_distributed_optimizer=True``:
    computes per-chunk byte-level layouts via
    :meth:`DistributedOptimizer.compute_full_param_layout`.

    Otherwise: no layouts are computed.

    Layouts are only computed when ``DP is DDP`` (i.e. the standard
    ``DistributedDataParallel``); FSDP variants don't accept
    ``full_param_layout``.

    Args:
        model_chunks: List of model chunks to wrap (un-DDP-wrapped).
        config: :class:`TransformerConfig`.
        ddp_config: :class:`DistributedDataParallelConfig`. Mutated in place when
            ``use_layer_wise_distributed_optimizer=True`` and ``use_layer_wise_param_layout=True``.
        use_layer_wise_distributed_optimizer: Whether the layerwise wiring runs.
        use_layer_wise_param_layout: When ``use_layer_wise_distributed_optimizer=True``,
            controls whether to compute and supply a shard-aligned param layout
            to DDP. ``False`` keeps LayerWise on its legacy sync path.
        DP: The DDP class to construct (``DistributedDataParallel`` or an FSDP
            variant).
        pg_collection: Optional :class:`ProcessGroupCollection`. When provided,
            forwarded to both standard DDP and FSDP variants, and used to source
            DP world sizes for layout computation.
        bucket_sizes: Optional per-chunk bucket size override; defaults to
            ``[ddp_config.bucket_size] * len(model_chunks)``.
        disable_bucketing_per_chunk: Optional per-chunk disable_bucketing flag;
            defaults to ``[False] * len(model_chunks)``.

    Returns:
        List of DDP-wrapped chunks.
    """
    n = len(model_chunks)
    if bucket_sizes is None:
        bucket_sizes = [ddp_config.bucket_size] * n
    if disable_bucketing_per_chunk is None:
        disable_bucketing_per_chunk = [False] * n

    # Compute per-chunk layouts (DDP only).
    per_chunk_layouts = [None] * n
    if DP is DDP:
        if use_layer_wise_distributed_optimizer and use_layer_wise_param_layout:
            ddp_config.use_distributed_optimizer = True
            compute_layout = LayerWiseDistributedOptimizer.compute_full_param_layout
            # Tag params so DDP buffer grouping routes LayerWise-managed matrices
            # (Muon's Newton-Schulz domain) to a shard-aligned buffer and routes
            # everything else (embeddings, biases, layernorm) to a separate
            # DistOpt-style buffer.
            tag_params_for_buffer_routing(model_chunks)
        elif not use_layer_wise_distributed_optimizer and ddp_config.use_distributed_optimizer:
            compute_layout = DistributedOptimizer.compute_full_param_layout
        else:
            compute_layout = None
        if compute_layout is not None:
            layout_pgs = (
                pg_collection
                if pg_collection is not None
                else ProcessGroupCollection.use_mpu_process_groups()
            )
            assert layout_pgs.dp_cp is not None, (
                "wrap_model_chunks_with_ddp requires a dp_cp process group to size "
                "the distributed-optimizer parameter layout"
            )
            # The distributed optimizer shards each bucket over the intra-instance group, which
            # is what DDP hands to the buffer as its data_parallel_group. Size the layout by that
            # same group, otherwise the layout reports more shards than the reduce-scatter uses
            # and the trailing shards of every bucket end up owned by no rank. intra_dp_cp is
            # the full dp_cp when num_distributed_optimizer_instances is 1, so this only differs
            # when there are several instances.
            intra_dp_cp_group = getattr(layout_pgs, "intra_dp_cp", None)
            intra_expt_dp_group = getattr(layout_pgs, "intra_expt_dp", None)
            data_parallel_world_size = get_pg_size(
                intra_dp_cp_group if intra_dp_cp_group is not None else layout_pgs.dp_cp
            )
            expert_data_parallel_world_size = get_pg_size(
                intra_expt_dp_group
                if intra_expt_dp_group is not None
                else getattr(layout_pgs, "expt_dp", None)
            )
            for i, (chunk, bucket_size) in enumerate(zip(model_chunks, bucket_sizes)):
                all_params = [p for p in chunk.parameters() if p.requires_grad]
                per_chunk_layouts[i] = compute_layout(
                    all_params,
                    bucket_size,
                    data_parallel_world_size,
                    ddp_config,
                    expert_data_parallel_world_size=expert_data_parallel_world_size,
                )

    # Wrap each chunk.
    wrapped = []
    for chunk, layout, disable_bucketing in zip(
        model_chunks, per_chunk_layouts, disable_bucketing_per_chunk
    ):
        chunk_kwargs = {}
        # TorchFSDP takes process_group, not pg_collection.
        if pg_collection is not None and not (HAVE_FSDP2 and DP is torch_FSDP):
            chunk_kwargs["pg_collection"] = pg_collection
        if layout is not None:
            chunk_kwargs["full_param_layout"] = layout
        wrapped.append(
            DP(
                config=config,
                ddp_config=ddp_config,
                module=chunk,
                disable_bucketing=disable_bucketing,
                **chunk_kwargs,
            )
        )
    return wrapped


def _maybe_create_all_gather_groups(args, pg_collection) -> None:
    """--create-all-gather-group: separate communicators for the parameter all-gathers (AG/RS
    overlap), set on ``pg_collection`` once. Called from setup_model_and_optimizer, which feeds both
    model build paths (get_model and the config-container builder, which pretraining uses): the
    groups used to be created only inside get_model and only for pg_collection=None, so the flag
    did nothing in pretraining and every Megatron-FSDP parameter all-gather queued behind the
    gradient reduce-scatters on the same communicator."""
    if not args.create_all_gather_group or getattr(pg_collection, "dp_cp_ag", None) is not None:
        return
    timeout = timedelta(minutes=args.distributed_timeout_minutes) if args.distributed_timeout_minutes else None
    dp_cp_ag, expt_dp_ag = create_all_gather_groups(
        for_expert_parallelism=(args.expert_model_parallel_size > 1),
        timeout=timeout,
    )
    # An all-gather's output layout is its group's rank order: the AG communicators must
    # list exactly the ranks of the groups they stand in for, in the same order.
    for ag, ref in ((dp_cp_ag, getattr(pg_collection, "dp_cp", None)),
                    (expt_dp_ag, getattr(pg_collection, "expt_dp", None))):
        if ag is not None and ref is not None:
            ag_ranks = torch.distributed.get_process_group_ranks(ag)
            ref_ranks = torch.distributed.get_process_group_ranks(ref)
            assert ag_ranks == ref_ranks, (
                f"all-gather group ranks {ag_ranks} != data-parallel group ranks {ref_ranks}"
            )
    pg_collection.dp_cp_ag = dp_cp_ag
    pg_collection.expt_dp_ag = expt_dp_ag

    print_rank_0("> created all-gather process groups for AG/RS overlap")
    if expt_dp_ag is not None:
        print_rank_0(">   including expert parallelism AG group")


def get_model(model_provider_func, model_type=ModelType.encoder_or_decoder, wrap_with_ddp=True, config=None, pg_collection=None):
    """Build the model."""
    args = get_args()
    args.model_type = model_type
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()

    _maybe_create_all_gather_groups(args, pg_collection)

    if has_nvidia_modelopt:
        maybe_enable_modelopt(args)

    # Build model.
    def build_model():
        if (
            get_pg_size(pg_collection.pp) > 1
            and args.virtual_pipeline_model_parallel_size is not None
        ):
            model = []
            vp_size = args.virtual_pipeline_model_parallel_size
            for i in range(vp_size):
                # Set pre_process and post_process only after virtual rank is set.
                pre_process = is_pp_first_stage(pg_collection.pp) and is_vp_first_stage(
                    vp_stage=i, vp_size=vp_size
                )
                post_process = is_pp_last_stage(pg_collection.pp) and is_vp_last_stage(
                    vp_stage=i, vp_size=vp_size
                )
                this_model = model_provider_func(
                    pre_process=pre_process,
                    post_process=post_process,
                    vp_stage=i,
                    config=config,
                    pg_collection=pg_collection,
                )
                this_model.model_type = model_type
                this_model.vp_stage = i
                model.append(this_model)
        else:
            pre_process = is_pp_first_stage(pg_collection.pp)
            post_process = is_pp_last_stage(pg_collection.pp)
            model = model_provider_func(
                pre_process=pre_process,
                post_process=post_process,
                config=config,
                pg_collection=pg_collection,
            )
            model.model_type = model_type
        return model


    if args.init_model_with_meta_device:
        with torch.device('meta'):
            model = build_model()
    else:
        model = build_model()

    if not isinstance(model, list):
        model = [model]

    # For rare operations like post-training logits saving
    if args.freeze_all_layers:
        for model_module in model:
            model_module.requires_grad_(False)
            # Additionally freeze expert biases of routers
            for module in model_module.modules():
                if hasattr(module, "frozen_expert_bias"):
                    module.frozen_expert_bias = True

    # Set tensor model parallel attributes if not set.
    # Only parameters that are already tensor model parallel have these
    # attributes set for them. We should make sure the default attributes
    # are set for all params so the optimizer can use them.
    for model_module in model:
        for param in model_module.parameters():
            tensor_parallel.set_defaults_if_not_set_tensor_model_parallel_attributes(param)

    # Print number of parameters.
    num_parameters = sum(
        [sum([p.nelement() for p in model_module.parameters()]) for model_module in model]
    )
    if get_pg_rank(pg_collection.dp) == 0 and get_pg_rank(pg_collection.cp) == 0:
        print(
            ' > number of parameters on (tensor, gtp_weight_remat, pipeline) '
            'model parallel rank ({}, {}, {}): {}'.format(
                get_pg_rank(pg_collection.tp),
                get_pg_rank(pg_collection.gtp_remat),
                get_pg_rank(pg_collection.pp),
                num_parameters,
            ),
            flush=True,
        )

    # GPU allocation.
    # For FSDP2, we don't allocate GPU memory here. We allocate GPU memory
    # in the fully_shard function of FSDP2 instead.
    if (
        not (args.use_torch_fsdp2 and args.use_cpu_initialization)
        and not args.init_model_with_meta_device
    ):
        for model_module in model:
            model_module.cuda(torch.cuda.current_device())

    # Fp16 conversion.
    if args.fp16 or args.bf16:
        config = get_model_config(model[0])
        model = [Float16Module(config, model_module) for model_module in model]

    # Materialize tensors on meta device (GPU allocation) if not using FSDP2 and not using Megatron FSDP.
    if args.init_model_with_meta_device and not args.use_torch_fsdp2 and not args.use_megatron_fsdp:
        model = [to_empty_if_meta_device(model_module, device=torch.device("cuda")) for model_module in model]

    # Before TE2.x: The model_module.bfloat16()/model_module.half() above will call the inplace
    #               copy of TE's Float8Tensor, which will write an unwanted value (amax calculated
    #               from the current fp8 param) to its amax_history. The below function will correct
    #               the amax_history back.
    # After TE2.x: Below function is an empty function and does nothing.
    correct_amax_history_if_needed(model)

    if wrap_with_ddp:
        if args.use_torch_fsdp2:
            assert HAVE_FSDP2, "Torch FSDP2 requires torch>=2.4.0"
            DP = torch_FSDP
        elif args.use_megatron_fsdp:
            DP = megatron_FSDP
        else:
            DP = DDP

        config = get_model_config(model[0])

        ddp_config = get_megatron_ddp_config(args)
        if not getattr(args, "use_torch_fsdp2", False):
            # In the Megatron FSDP and DDP use path, we need to initialize the bucket size.
            ddp_config.bucket_size = resolve_ddp_bucket_size(
                ddp_config,
                pg_collection.dp_cp,
                ddp_config.overlap_grad_reduce,
                num_parameters,
            )

        # Compute per-chunk bucket sizes / disable_bucketing flags. Bucketing is
        # disabled for non-first chunks, when overlap_param_gather_with_optimizer_step
        # is on, or for non-zero pipeline-parallel ranks.
        pp_rank = get_pg_rank(pg_collection.pp)
        per_chunk_disable_bucketing = [
            (chunk_idx > 0) or args.overlap_param_gather_with_optimizer_step
            for chunk_idx in range(len(model))
        ]
        per_chunk_bucket_sizes = [
            None if (disable or pp_rank > 0) else ddp_config.bucket_size
            for disable in per_chunk_disable_bucketing
        ]

        if config.cuda_graph_impl == "full_iteration":
            # DDP initialization must use the full-iteration capture stream so its retained
            # AccumulateGrad nodes do not reference a different, non-capturing stream.
            ddp_stream = get_shared_capture_stream()
        else:
            # Preserve a dedicated initialization stream for all other implementations.
            ddp_stream = torch.cuda.Stream()
        ddp_stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(ddp_stream):
            model = wrap_model_chunks_with_ddp(
                model,
                config,
                ddp_config,
                use_layer_wise_distributed_optimizer=getattr(
                    args, 'use_layer_wise_distributed_optimizer', False
                ),
                use_layer_wise_param_layout=getattr(
                    args, 'use_layer_wise_param_layout', True
                ),
                DP=DP,
                pg_collection=pg_collection if args.use_megatron_fsdp else None,
                bucket_sizes=per_chunk_bucket_sizes,
                disable_bucketing_per_chunk=per_chunk_disable_bucketing,
            )
        # Ensure initialization-stream work completes before touching params on the default stream.
        torch.cuda.current_stream().wait_stream(ddp_stream)

        # Broadcast params from data parallel src rank to other data parallel ranks.
        if args.data_parallel_random_init:
            for model_module in model:
                model_module.broadcast_params()

    return model


def get_optimizer_param_scheduler(optimizer):
    """Build the learning rate scheduler."""
    args = get_args()

    # Iteration-based training.
    if args.train_iters:
        if args.lr_decay_iters is None:
            args.lr_decay_iters = args.train_iters
        lr_decay_steps = args.lr_decay_iters * args.global_batch_size
        wd_incr_steps = args.train_iters * args.global_batch_size
        wsd_decay_steps = None
        if args.lr_wsd_decay_iters is not None:
            wsd_decay_steps = args.lr_wsd_decay_iters * args.global_batch_size
        if args.lr_warmup_fraction is not None:
            lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
        else:
            lr_warmup_steps = args.lr_warmup_iters * args.global_batch_size
    # Sample-based training.
    elif args.train_samples:
        # We need to set training iters for later use. Technically
        # we need to adjust the training samples too (due to last
        # batch being incomplete) but we leave it as is for now.
        update_train_iters(args)
        if args.lr_decay_samples is None:
            args.lr_decay_samples = args.train_samples
        lr_decay_steps = args.lr_decay_samples
        wd_incr_steps = args.train_samples
        wsd_decay_steps = args.lr_wsd_decay_samples
        if args.lr_warmup_fraction is not None:
            lr_warmup_steps = args.lr_warmup_fraction * lr_decay_steps
        else:
            lr_warmup_steps = args.lr_warmup_samples
    else:
        raise Exception('either train-iters or train-samples should be provided.')

    angular_schedule = None
    if args.optimizer == 'angular_muown_simplified':
        if args.angular_muown_c is None:
            raise ValueError("angular_muown_simplified requires --angular-muown-c")
        if (
            args.rampup_batch_size is not None
            or args.step_batch_size_schedule is not None
            or args.decrease_batch_size_if_needed
        ):
            raise ValueError(
                "angular_muown_simplified requires a fixed global batch without automatic reduction"
            )
        angular_schedule = dict(
            c=args.angular_muown_c,
            global_batch_size=args.global_batch_size,
            warmup_samples=lr_warmup_steps,
            total_samples=lr_decay_steps,
            cooldown_fraction=getattr(args, "angular_muown_cooldown_fraction", 0.2),
            cooldown_end_ratio=getattr(args, "angular_muown_cooldown_end_ratio", 0.05),
        )

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.lr_warmup_init,
        max_lr=args.lr,
        min_lr=args.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.lr_decay_style,
        start_wd=args.start_weight_decay,
        end_wd=args.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=args.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=args.override_opt_param_scheduler,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.lr_wsd_decay_style,
        angular_muown_schedule=angular_schedule,
    )

    return opt_param_scheduler


def get_megatron_optimizer_config(args: Any) -> OptimizerConfig:
    """Return a Megatron optimizer config object from Megatron's arguments."""

    kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    # None (the CLI default): the selected optimizer's own default
    for name in ('angular_muown_scale_mode', 'angular_muown_extra_scale_factor'):
        if kwargs.get(name, 0) is None:
            kwargs.pop(name)
    if args.optimizer == 'angular_muown_simplified':
        kwargs.setdefault('angular_muown_scale_mode', 'shape_scaling')
    config = OptimizerConfig(**kwargs)

    # Construct the appropriate config_overrides object. This default handles many cases, but
    #  can be added to as needed by the user, or replaced entirely with a custom override.
    config_overrides = get_standard_config_overrides(config=config)

    return config, config_overrides

def get_megatron_ddp_config(args: argparse.Namespace) -> DistributedDataParallelConfig:
    """Return an MCore DDPConfig from the argparse arguments."""

    if getattr(args, "use_torch_fsdp2", False):
        reshard_after_forward = getattr(args, "torch_fsdp2_reshard_after_forward", True)
        return TorchFullyShardedDataParallelConfig(reshard_after_forward=reshard_after_forward)
    else:
        kwargs = {}
        for f in dataclasses.fields(DistributedDataParallelConfig):
            if hasattr(args, f.name):
                kwargs[f.name] = getattr(args, f.name)
        kwargs["grad_reduce_in_fp32"] = args.accumulate_allreduce_grads_in_fp32
        kwargs["check_for_nan_in_grad"] = args.check_for_nan_in_loss_and_grad
        kwargs["check_for_large_grads"] = args.check_for_large_grads
        kwargs["num_buckets"] = args.ddp_num_buckets
        kwargs["bucket_size"] = args.ddp_bucket_size
        kwargs["pad_buckets_for_high_nccl_busbw"] = args.ddp_pad_buckets_for_high_nccl_busbw
        kwargs["reduce_scatter_with_fp32_accumulation"] = args.ddp_reduce_scatter_with_fp32_accumulation
        kwargs["param_name_patterns_for_fp32_local_accumulation"] = \
            tuple(args.ddp_param_name_patterns_for_fp32_local_accumulation)
        kwargs["average_in_collective"] = args.ddp_average_in_collective
        # Megatron-FSDP arguments.
        kwargs["megatron_fsdp_main_params_dtype"] = args.megatron_fsdp_main_params_dtype
        kwargs["megatron_fsdp_main_grads_dtype"] = args.megatron_fsdp_main_grads_dtype
        kwargs["megatron_fsdp_grad_comm_dtype"] = args.megatron_fsdp_grad_comm_dtype
        kwargs["megatron_fsdp_grad_comm_dtype_experts_only"] = (
            args.megatron_fsdp_grad_comm_dtype_experts_only
        )
        kwargs["megatron_fsdp_use_decoupled_grad"] = args.use_precision_aware_optimizer
        if args.use_megatron_fsdp and args.cuda_graph_impl != "none":
            # Run Megatron-FSDP in CUDA graph-safe mode. Avoids some graph-unsafe host-side
            # operations (such as pointer dereferencing) that can break CUDA graph replay.
            kwargs["megatron_fsdp_cuda_graph_mode"] = True
            if args.cuda_graph_impl == "full_iteration":
                # When using full-iteration CUDA graphs, Megatron-FSDP should not AG parameters
                # during start_param_sync(), which is called during the DistOpt.step(). This
                # causes an error when we wait() on a CUDA kernel launched in a stream beyond
                # the scope of the full-iter / FWD-BWD CUDA graph capture.
                kwargs["fsdp_all_gather_in_start_param_sync"] = False

        return DistributedDataParallelConfig(**kwargs)


def reapply_adam_hyperparams_after_load(optimizer):
    """Diagnostics branch (oellm/v0.19-jitsev1-diag): make Adam betas/eps follow the
    arguments after a resume, and print what is in effect.

    ``DistributedOptimizer.load_state_dict`` / ``torch.optim.Optimizer.load_state_dict``
    replace every param_group entry with the checkpoint's, including ``betas`` and
    ``eps``. Megatron re-applies only ``lr`` and ``weight_decay`` afterwards (through
    ``OptimizerParamScheduler.step`` every iteration), so a resume with
    ``--adam-beta1`` / ``--adam-beta2`` / ``--adam-eps`` different from the
    checkpoint's would silently keep the checkpoint's values (Adam/FusedAdam read
    ``group['betas']`` and ``group['eps']`` at every step). This re-applies the
    argument values to every param group and prints, on rank 0, every group's
    lr / weight_decay / betas / eps, so the job log proves which values are used.
    """
    args = get_args()
    if optimizer is None or getattr(optimizer, 'is_stub_optimizer', False):
        return
    param_groups = optimizer.param_groups
    if not param_groups:
        print_rank_0('> adam hyperparameters after checkpoint load: no param groups on this rank')
        return

    def _num(v):
        return float(v) if isinstance(v, torch.Tensor) else v

    changed = []
    if args.optimizer == 'adam':
        wanted_betas = (args.adam_beta1, args.adam_beta2)
        for idx, group in enumerate(param_groups):
            if 'betas' in group and tuple(group['betas']) != wanted_betas:
                changed.append(f"group {idx}: betas {tuple(group['betas'])} -> {wanted_betas}")
                group['betas'] = wanted_betas
            if 'eps' in group and group['eps'] != args.adam_eps:
                changed.append(f"group {idx}: eps {group['eps']} -> {args.adam_eps}")
                group['eps'] = args.adam_eps
    for idx, group in enumerate(param_groups):
        print_rank_0(
            f"> adam hyperparameters after checkpoint load: param_group {idx}: "
            f"n_params={len(group.get('params', []))} lr={_num(group.get('lr'))} "
            f"max_lr={group.get('max_lr')} min_lr={group.get('min_lr')} "
            f"weight_decay={_num(group.get('weight_decay'))} wd_mult={group.get('wd_mult')} "
            f"betas={group.get('betas')} eps={group.get('eps')}"
        )
    if changed:
        print_rank_0(
            '> adam hyperparameters re-applied from the arguments, checkpoint values '
            'overridden: ' + '; '.join(changed)
        )
    else:
        print_rank_0(
            '> adam hyperparameters: checkpoint values equal the arguments '
            f"(betas=({args.adam_beta1}, {args.adam_beta2}), eps={args.adam_eps}); "
            'nothing re-applied'
        )


def diag_swap_from_checkpoint(model, optimizer, args, dp_cp_group=None):
    """Checkpoint surgery for probes (--diag-swap-checkpoint DIR --diag-swap-keys SEL[,SEL...]).

    After the normal checkpoint load, reload selected model tensors from DIR (a torch_dist
    iter_XXXXXXX directory, or a root holding latest_checkpointed_iteration.txt). A selector is a
    regex on the CHECKPOINT key, optionally followed by @LO-HI restricting the global layer index.
    The transformer layers share layer-agnostic checkpoint keys (decoder.layers.mlp.linear_fc1.weight)
    with the layer index as the first sharding axis (ShardedTensor.global_offset[0]), so
    "^decoder[.]layers[.]@56-63" selects layers 56-63 and "^output_layer[.]weight" the output layer.
    Selectors without a range match tensors without a layer axis too; selectors with a range only
    tensors with one. The selections of all model chunks go into ONE collective load with the
    coverage validation off (a partial layer range is a partial coverage by design). Every swapped
    tensor is logged with its norm before, after and of the difference (a self swap gives 0), and
    the optimizer's master params are refreshed so an lr-0 step cannot write the old values back.
    """
    import re

    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.mapping import ShardedTensor
    from megatron.training.checkpointing import \
        _build_sharded_state_dict_metadata

    ckpt_dir = args.diag_swap_checkpoint
    tracker = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    if os.path.isfile(tracker):
        with open(tracker) as fh:
            ckpt_dir = os.path.join(ckpt_dir, f"iter_{int(fh.read().strip()):07d}")
    assert os.path.isfile(os.path.join(ckpt_dir, ".metadata")), f"no torch_dist checkpoint at {ckpt_dir}"
    selectors = []
    for sel in args.diag_swap_keys.split(","):
        if not sel:
            continue
        if "@" in sel:
            pat, rng = sel.rsplit("@", 1)
            lo, hi = (int(x) for x in rng.split("-"))
            selectors.append((re.compile(pat), (lo, hi)))
        else:
            selectors.append((re.compile(sel), None))
    if dp_cp_group is None:
        dp_cp_group = mpu.get_data_parallel_group(with_context_parallel=True)
    metadata = _build_sharded_state_dict_metadata(args, dp_cp_group=dp_cp_group)
    report = mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_data_parallel_rank() == 0
    stage = mpu.get_pipeline_model_parallel_rank()
    local_layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    chunks = unwrap_model(model)
    nested, subs, befores = {}, [], []
    for ci, chunk in enumerate(chunks):
        ssd = chunk.sharded_state_dict(metadata=metadata)
        # global layer index of every local layer: from any ShardedTensor of that layer whose
        # first sharding axis is the layer axis
        layer_of_local = {}
        for k, v in ssd.items():
            m = local_layer_re.search(k)
            if m and isinstance(v, ShardedTensor) and getattr(v, "prepend_axis_num", 0) >= 1:
                layer_of_local.setdefault(int(m.group(1)), int(v.global_offset[0]))
        sub = {}
        for k, v in ssd.items():
            key = getattr(v, "key", None)
            if key is None or "_extra_state" in key or not torch.is_tensor(getattr(v, "data", None)):
                continue
            m = local_layer_re.search(k)
            layer = layer_of_local.get(int(m.group(1))) if m else None
            for pat, rng in selectors:
                if not pat.search(key):
                    continue
                if rng is None or (layer is not None and rng[0] <= layer <= rng[1]):
                    sub[k] = v
                    break
        nested[f"model{ci}"] = sub
        subs.append(sub)
        befores.append({k: v.data.detach().float().clone() for k, v in sub.items()})
    loaded = dist_checkpointing.load(nested, ckpt_dir, validate_access_integrity=False)
    n_local = 0
    for ci, chunk in enumerate(chunks):
        if subs[ci]:
            chunk.load_state_dict(loaded[f"model{ci}"], strict=False)
        for k, v in subs[ci].items():
            new, old = v.data.detach().float(), befores[ci][k]
            n_local += 1
            if report:
                extra = f" layer {int(v.global_offset[0])}" if isinstance(v, ShardedTensor) and getattr(v, "prepend_axis_num", 0) >= 1 else ""
                print(
                    f"> diag swap [pp{stage} chunk{ci}] {v.key}{extra} ({k}): |before| {old.norm().item():.6g} "
                    f"|after| {new.norm().item():.6g} |after-before| {(new - old).norm().item():.6g}",
                    flush=True,
                )
    del befores
    count = torch.tensor([n_local], dtype=torch.long, device=torch.cuda.current_device())
    torch.distributed.all_reduce(count)
    if torch.distributed.get_rank() == 0:
        print(f"> diag swap: {count.item()} tensor shards reloaded from {ckpt_dir} "
              f"(selectors: {args.diag_swap_keys})", flush=True)
    assert count.item() > 0, "diag swap matched no tensor; check --diag-swap-keys"
    if optimizer is not None:
        optimizer.reload_model_params()
        if torch.distributed.get_rank() == 0:
            print("> diag swap: optimizer master params refreshed from the swapped model params", flush=True)


def setup_model_and_optimizer(
    model_type,
    model_provider_func=None,
    checkpointing_context=None,
    *,
    cfg_container: PretrainConfigContainer | None = None,
    pg_collection: ProcessGroupCollection | MultiModuleProcessGroupCollection | None = None,
):
    """Setup model and optimizer."""
    args = get_args()
    timers = get_timers()
    one_logger = get_one_logger()

    # Typically, --skip-train is the only thing needed to disable the optimizer.
    has_normal_optimizer = not args.skip_train
    # Even with --skip-train, RL still creates an optimizer unless --no-load-optim is set.
    has_rl_optimizer = args.perform_rl_step and not args.no_load_optim
    skip_optimizer = not (has_normal_optimizer or has_rl_optimizer)
    # Megatron-FSDP keeps its wrapper without an optimizer (--skip-train evaluation): the model's
    # parameters live in the FSDP buffers, and an fsdp_dtensor checkpoint loads into the wrapped
    # module only ("HybridModel has no attribute `module`" otherwise)
    wrap_with_ddp = not skip_optimizer or getattr(args, "use_megatron_fsdp", False)

    if has_nvidia_modelopt:
        maybe_enable_modelopt(args)

    if pg_collection is not None and not isinstance(pg_collection, MultiModuleProcessGroupCollection):
        _maybe_create_all_gather_groups(args, pg_collection)

    def _build_model_wrapper(wrap_with_ddp: bool):
        if cfg_container is not None and getattr(cfg_container, "model", None) is not None:
            from megatron.training.utils import start_memory_history_recording

            start_memory_history_recording(cfg_container.profiling)

            cfg = cfg_container
            model_config = cfg.model
            builder_cls = model_config.get_builder_cls()
            builder = builder_cls(model_config)
            return builder.build_distributed_models(
                pg_collection=pg_collection,
                ddp_config=cfg.ddp,
                overlap_param_gather_with_optimizer_step=cfg.optimizer.overlap_param_gather_with_optimizer_step,
                use_megatron_fsdp=cfg.dist.use_megatron_fsdp,
                use_torch_fsdp2=cfg.dist.use_torch_fsdp2,
                wrap_with_ddp=wrap_with_ddp,
                data_parallel_random_init=cfg.rng.data_parallel_random_init,
            )
        else:
            assert model_provider_func is not None, "Must provide a model config via config_container or a model_provider_func."
            return get_model(model_provider_func, model_type, wrap_with_ddp=wrap_with_ddp, pg_collection=pg_collection)

    # Configure GTP weight-remat padding/loss reduction before model construction (pad
    # alignment governs how dim-0 shards are built). Placed here (not in get_model) so it
    # also covers the config-container builder path, which does not call get_model.
    if is_gtp_remat_active(args):
        from megatron.core.tensor_parallel.gtp_api import \
            configure_gtp_remat_from_recipe

        configure_gtp_remat_from_recipe(
            fp4=getattr(args, 'fp4', None) is not None,
            fp8_recipe=getattr(args, 'fp8_recipe', None),
            fp8=getattr(args, 'fp8', None) is not None,
            calculate_per_token_loss=getattr(args, 'calculate_per_token_loss', False),
        )

    model = _build_model_wrapper(wrap_with_ddp)
    unwrapped_model = unwrap_model(model)

    # Classify each GTP param's prefetch chain after model build + DDP wrap, before the
    # first forward. Placed here (not in get_model) so it also covers the config-container
    # builder path.
    if is_gtp_remat_active(args):
        from megatron.core.tensor_parallel.gtp_api import \
            classify_gtp_remat_chains

        classify_gtp_remat_chains(
            model,
            cuda_graph_modules=getattr(args, 'cuda_graph_modules', None),
            moe_shared_expert_overlap=getattr(args, 'moe_shared_expert_overlap', False),
            cuda_graph_impl=getattr(args, 'cuda_graph_impl', 'none'),
        )

    if args.logits_save_dir is not None:
        from megatron.training.distillation import LogitsSaverHooks

        logits_saver = LogitsSaverHooks(
            save_dir=args.logits_save_dir,
            k=args.logits_save_top_k,
            p=args.logits_save_top_p,
            min_k=args.logits_save_top_p_min_k,
            save_dtype=args.logits_save_dtype,
        )
        logits_saver.attach_hooks(unwrapped_model[-1])

    if args.logits_load_dir is not None:
        from megatron.training.distillation import StudentLogitsCapture

        student_logits_capture = StudentLogitsCapture()
        student_logits_capture.attach_hooks(unwrapped_model[-1])

    one_logger and one_logger.log_metrics({"app_build_optimzer_start_time": one_logger_utils.get_timestamp_in_ms()})
    if skip_optimizer:
        optimizer, opt_param_scheduler = None, None
        # In RL inference-only mode, train_iters must still be set despite having no optimizer.
        if args.perform_rl_step:
            update_train_iters(args)
    else:
        config, config_overrides = get_megatron_optimizer_config(args)
        config.timers = timers
        if getattr(args, "use_mup", False):
            model_config_source = (
                unwrapped_model[0] if isinstance(unwrapped_model, list) else unwrapped_model
            )
            model_config = get_model_config(model_config_source)
            mup_overrides = get_mup_config_overrides(
                config=config,
                mup_width_mult=model_config.mup_width_mult,
                optimizer_type=config.optimizer,
            )
            if mup_overrides:
                config_overrides = {**(config_overrides or {}), **mup_overrides}

        if getattr(args, "ngpt", False):
            # nGPT scalers (LERP alphas / per-channel scalers) carry all the
            # magnitude information once the weight matrices are normalized, so
            # they get their own lr and weight-decay treatment.
            ngpt_overrides = get_ngpt_config_overrides(config)
            if ngpt_overrides:
                config_overrides = {**(config_overrides or {}), **ngpt_overrides}

        optimizer = get_megatron_optimizer(
            config,
            model,
            config_overrides=config_overrides,
            use_gloo_process_groups=args.use_gloo_process_groups,
            dump_param_to_param_group_map=args.dump_param_to_param_group_map,
        )
        if "dp" in (
            getattr(args, "engram_table_parallel", "tp"),
            getattr(args, "pkm_table_parallel", "tp"),
        ):
            # Engram tables sharded over the whole stage are not DDP parameters; their
            # optimizer joins the chain before the scheduler collects param groups.
            from megatron.core.optimizer.engram_optimizer import attach_engram_table_optimizer

            optimizer = attach_engram_table_optimizer(optimizer, model, config)
        opt_param_scheduler = get_optimizer_param_scheduler(optimizer)

    one_logger and one_logger.log_metrics({"app_build_optimzer_finish_time": one_logger_utils.get_timestamp_in_ms()})

    if args.moe_use_upcycling:
        torch.distributed.barrier()
        assert not checkpoint_exists(args.save), (
            "The upcycling destination directory already exists. "
            "Please check if --moe-use-upcycling is mistakenly enabled. "
            "Upcycling should only be set for the first run when converting the dense model. "
            "All subsequent runs should remove this flag. "
        )
        # before changing moe related global args, save them in local variables
        num_experts = args.num_experts
        expert_model_parallel_size = args.expert_model_parallel_size
        moe_ffn_hidden_size = args.ffn_hidden_size

        # set dense model related args in to global args before getting dense model
        args.num_experts = None
        args.expert_model_parallel_size = 1
        args.ffn_hidden_size = moe_ffn_hidden_size * args.moe_upcycling_granularity

        # get dense model
        dense_model_for_upcycling = _build_model_wrapper(wrap_with_ddp=True)

        # recover moe upcycling related args in global args before executing upcycling
        args.num_experts = num_experts
        args.expert_model_parallel_size = expert_model_parallel_size
        args.ffn_hidden_size = moe_ffn_hidden_size

        # execute upcycling
        _, args.num_floating_point_operations_so_far = upcycling_utils.load_and_upcycle_model(
            load_checkpoint,
            unwrapped_model,
            dense_model_for_upcycling,
            load_kwargs={
                'model': dense_model_for_upcycling,
                'optimizer': None,
                'opt_param_scheduler': None,
            },
        )
        args.iteration = 1
        save_checkpoint(
            args.iteration, model, None, None, args.num_floating_point_operations_so_far
        )
        torch.distributed.barrier()
        del dense_model_for_upcycling
        if (args.fp16 or args.bf16) and optimizer is not None:
            optimizer.reload_model_params()
        print_rank_0(f'Upcycled checkpoint saved to {args.save}')

    if (
        getattr(args, "branch_resume_from_save", False)
        and args.save
        and args.load != args.save
        and checkpoint_exists(args.save)
    ):
        # a branch arm (--load another run's checkpoint, pinned by --ckpt-step and the data position) that
        # already saved: resume its own run -- the pins belong to the branch point only
        print_rank_0(
            f"> branch resume: {args.save} has a checkpoint; loading it instead of {args.load} "
            f"(ckpt_step {args.ckpt_step} and diag_consumed_train_samples "
            f"{getattr(args, 'diag_consumed_train_samples', None)} dropped)"
        )
        args.load, args.ckpt_step, args.diag_consumed_train_samples = args.save, None, None

    if (
        args.load is not None or args.pretrained_checkpoint is not None
    ) and not args.moe_use_upcycling:
        one_logger and one_logger.log_metrics(
            {'load_checkpoint_start_time': one_logger_utils.get_timestamp_in_ms()}
        )
        timers('load-checkpoint', log_level=0).start(barrier=True)

        ckpt_pgc = getattr(unwrapped_model[0], "pg_collection", None)
        if getattr(args, 'weight_avg_shape', None):  # OELLM: the accumulator exists before the load
            from megatron.training.weight_averaging import init_weight_averager

            init_weight_averager(args, model)
        args.iteration, args.num_floating_point_operations_so_far = load_checkpoint(
            model,
            optimizer,
            opt_param_scheduler,
            checkpointing_context=checkpointing_context,
            skip_load_to_model_and_opt=HAVE_FSDP2
            and getattr(args, "use_torch_fsdp2", False)
            and args.ckpt_format == "torch_dist",
            tp_group=ckpt_pgc.tp if ckpt_pgc is not None else None,
            pp_group=ckpt_pgc.pp if ckpt_pgc is not None else None,
            # Replica_id must match the save path (see save_checkpoint_and_time): use the
            # gtp_remat-inclusive group, not replicate dp_cp, or gtp_remat peers collide.
            dp_cp_group=getattr(ckpt_pgc, "dp_cp_gtp_remat", None),
            dp_group=ckpt_pgc.dp if ckpt_pgc is not None else None,
            expt_dp_group=ckpt_pgc.expt_dp if ckpt_pgc is not None else None,
            rng_state_key_prefix=getattr(unwrapped_model[0], "rng_state_key_prefix", ""),
        )
        from megatron.training.quant_eval import maybe_quantize_for_eval

        maybe_quantize_for_eval(model)
        from megatron.training.router_trace import maybe_trace_routers

        maybe_trace_routers(model)
        from megatron.training.downstream_eval import maybe_run_downstream_eval

        maybe_run_downstream_eval(model)
        timers('load-checkpoint').stop(barrier=True)
        timers.log(['load-checkpoint'])
        one_logger and one_logger.log_metrics(
            {
                'load_checkpoint_finish_time': one_logger_utils.get_timestamp_in_ms(),
                'load_checkpoint_time': timers('load-checkpoint').active_time(),
            }
        )
        # Diagnostics branch: betas/eps come back from the checkpoint's param_groups;
        # re-apply the arguments and log every group's hyperparameters (see the helper).
        reapply_adam_hyperparams_after_load(optimizer)
        if getattr(args, "diag_swap_checkpoint", None):
            diag_swap_from_checkpoint(
                model, optimizer, args, dp_cp_group=getattr(ckpt_pgc, "dp_cp_gtp_remat", None)
            )
    else:
        args.iteration = 0
        args.num_floating_point_operations_so_far = 0

    # [ModelOpt]: Load the teacher checkpoint for ModelOpt distillation if applicable.
    # Import locally to prevent circular import: megatron.post_training.checkpointing
    # imports `get_args` from megatron.training at module scope.
    if has_nvidia_modelopt:
        from megatron.post_training.checkpointing import \
            load_kd_teacher_checkpoint

        load_kd_teacher_checkpoint(model)

    # Validate that the world size can accommodate the current batch size.
    # This catches the case where GPUs were scaled up mid-training but the
    # current position in the batch size schedule yields a batch size that
    # is too small for the number of data-parallel replicas.
    num_microbatches = get_num_microbatches()
    current_global_batch_size = get_current_global_batch_size()
    data_parallel_size = (
        mpu.get_data_parallel_world_size()
        if mpu.model_parallel_is_initialized()
        else args.data_parallel_size
    )
    assert num_microbatches is not None and num_microbatches >= 1, (
        f'current global batch size ({current_global_batch_size}) is too small for '
        f'micro_batch_size ({args.micro_batch_size}) * data_parallel_size ({data_parallel_size}) = '
        f'{args.micro_batch_size * data_parallel_size}. The world size cannot accommodate the '
        f'batch size. This can happen when resuming with more GPUs than the current batch size '
        f'schedule entry supports.'
    )

    # get model without FP16 and/or DDP wrappers
    if (
        args.iteration == 0
        and len(unwrapped_model) == 1
        and hasattr(unwrapped_model[0], 'init_state_dict_from_bert')
    ):
        print_rank_0("Initializing ICT from pretrained BERT model")
        unwrapped_model[0].init_state_dict_from_bert()
        if args.fp16:
            optimizer.reload_model_params()

    # Convert checkpoint format.
    if args.ckpt_convert_format is not None:
        load_ckpt_format = args.ckpt_format
        args.ckpt_format = args.ckpt_convert_format
        args.save = os.path.join(args.ckpt_convert_save, args.ckpt_convert_format)
        update_use_dist_ckpt(args)

        save_checkpoint(
            args.iteration,
            model,
            optimizer,
            opt_param_scheduler,
            args.num_floating_point_operations_so_far,
            preprocess_common_state_dict_fn=preprocess_common_state_dict,
        )

        print_rank_0("> converted checkpoint: %s -> %s." % (load_ckpt_format, args.ckpt_format))
        torch.distributed.barrier()
        exit()

    # --qat-format: INT4 / llama.cpp weight fake quantization in the Megatron-FSDP gathers (QAT)
    from megatron.core.quantization import int4_fake_quant

    qat = int4_fake_quant.configure(args)
    int4_fake_quant.set_iteration(args.iteration)
    if qat.enabled:
        print_rank_0(f"> QAT: {qat.fmt} fake quantization of {qat.targets} from iteration {qat.start_iter}"
                     f" (q6_k tensors: {qat.q6k_tensors}, n_ffn_down {qat.n_ffn_down})")
    return model, optimizer, opt_param_scheduler


def dummy_train_step(data_iterator):
    """Single dummy training step."""
    args = get_args()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    has_cu_seqlens = getattr(args, 'sft', False) or getattr(args, 'dataloader_inter_document_masking', False)
    is_hybrid_cp = args.hybrid_context_parallel

    BATCH_KEYS = [
        "tokens", "labels", "loss_mask", "position_ids", "attention_mask",
        "cu_seqlens", "cu_seqlens_padded", "max_seqlen", "local_cp_size",
        "hybrid_cp_group",
    ]

    num_microbatches = get_num_microbatches()
    rerun_state_machine = get_rerun_state_machine()
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        for _ in range(num_microbatches):
            # Re-use methods used in get_batch() from pretrain_{gpt, mamba}.py.
            batch = {}
            if tp_rank == 0:
                batch = next(data_iterator)
                for key in BATCH_KEYS:
                    batch[key] = batch[key].cuda(non_blocking=True) if key in batch and batch[key] is not None else None
            batch = get_batch_on_this_tp_rank(
                batch,
                broadcast_src_rank=mpu.get_tensor_model_parallel_src_rank(),
                broadcast_group=mpu.get_tensor_model_parallel_group(),
                has_cu_seqlens=has_cu_seqlens,
                is_hybrid_cp=is_hybrid_cp,
                create_attention_mask_in_dataloader=args.create_attention_mask_in_dataloader,
                cp_size=args.context_parallel_size,
                tp_rank=tp_rank,
                micro_batch_size=args.micro_batch_size,
                seq_length=args.seq_length,
                mtp_on_this_rank=False,
                pipeline_model_parallel_size=args.pipeline_model_parallel_size,
                is_pipeline_first_stage=mpu.is_pipeline_first_stage(),
                is_pipeline_last_stage=mpu.is_pipeline_last_stage(),
            )
            batch = get_batch_on_this_cp_rank(
                batch,
                is_hybrid_cp=is_hybrid_cp,
                cp_group=get_context_parallel_group(),
                hybrid_cp_group_func=get_hybrid_data_context_parallel_groups,
            )


def maybe_prefetch_cu_seqlens(args, data_iterator, num_microbatches):
    """OELLM PATCH: publish cu_seqlens to every pipeline stage BEFORE a schedule runs.

    The stages that read the dataloader publish what it handed them, and one broadcast over
    the model-parallel group serves the rest for the whole iteration. It has to happen here
    rather than in get_batch: a collective inside forward_step deadlocks against the p2p
    activation chain (measured, job 1494386). See megatron/training/packed_doc_attention.py.

    Every call site that drives forward_backward_func must call this first, otherwise
    get_batch pops an empty stash -- which is why evaluate() calls it too.
    """
    if not packed_doc_attention.is_scattered(args):
        return
    hook = packed_doc_attention.prefetch_hook()
    assert hook is not None, (
        'packed_doc_attention needs the training script to register a prefetch hook '
        '(pretrain_gpt.py does this at import).'
    )
    packed_doc_attention.reset()
    is_chunked = isinstance(data_iterator, list)
    iterators = data_iterator if is_chunked else [data_iterator]
    # ONLY CHUNK 0 PUBLISHES. cu_seqlens depends on the microbatch, not the chunk -- every
    # virtual stage sees microbatch m on the same tokens -- so one publication serves them
    # all, and chunk 0 is the only one that can do it: the model-parallel source rank is
    # pipeline rank 0, which is the FIRST STAGE for chunk 0 and for no other chunk, so it
    # only reads data there. Letting the others publish is what produced an empty cu_seqlens
    # and killed 1865 ranks in a TE assert at 512 nodes (job 1497767).
    for vp_stage, chunk_iterator in enumerate(iterators):
        hook(chunk_iterator, vp_stage if is_chunked else None, num_microbatches, vp_stage == 0)
    for vp_stage in range(1, len(iterators)):
        packed_doc_attention.share_metadata_from(vp_stage, 0)


def get_pipeline_tensor_shapes(args, micro_batch_size=None):
    """OELLM PATCH: (seq_length, micro_batch_size) as the pipeline p2p buffers must see them.

    Packed (thd) attention folds the micro-batch into ONE packed sequence -- [b, s] becomes
    [1, b*s] in core.utils.flatten_batch_for_packed_sequences -- so that TE's thd kernels get
    the batch dimension of 1 they require; mcore reaches the [t, h, d] they want via
    query.squeeze(1) (transformer/attention.py:1469). The pipeline p2p buffers are sized from
    these two numbers alone (schedules.py:1157 for the interleaved schedule, get_tensor_shapes
    at :2116 for 1F1B), so they have to be folded the same way.

    UPSTREAM DOES NOT DO THIS, and it is why inter-document masking dies at PP>1. The element
    count still matches, so nothing errors at the p2p boundary -- but a middle stage receives
    a [b*s, 1, h] activation into an [s, b, h] buffer, its query comes out 4-D, and
    query.squeeze(1) is then a no-op because dim 1 is b, not 1. The 4-D tensor reaches the
    thd rope kernel and it dies:

        transformer_engine/pytorch/attention/rope.py:142 in forward
        RuntimeError: expected 3D tensor

    measured on rank 31 (pipeline stage 1 of 4) at 16 nodes, job 1511160. At micro_batch_size
    1 the fold is the identity, which is why PP>1 with mbs=1 does not show it.

    Applies to SFT too, not just --dataloader-inter-document-masking: the fold happens
    whenever cu_seqlens is present, so both need the same p2p shape.

    The cp and sequence-parallel divisions are NOT applied here -- the schedule already does
    both to whatever it is given (schedules.py:1159-1161, :2111-2114).
    """
    micro_batch_size = args.micro_batch_size if micro_batch_size is None else micro_batch_size
    has_cu_seqlens = getattr(args, 'sft', False) or getattr(
        args, 'dataloader_inter_document_masking', False
    )
    if has_cu_seqlens:
        return args.seq_length * micro_batch_size, 1
    return args.seq_length, micro_batch_size


def _params_norm_and_zeros_step(args, iteration):
    """Whether --log-params-norm / --log-num-zeros-in-grad are computed for the step that is
    logged as `iteration` (see --log-params-norm-and-zeros-interval)."""
    interval = getattr(args, 'log_params_norm_and_zeros_interval', None)
    return not interval or iteration is None or iteration % interval == 0


def _set_count_zeros(optimizer, enabled):
    """Switch the optimizers' zero counting for the next step() (each reads its config)."""
    seen = set()
    for opt in [optimizer] + list(getattr(optimizer, 'chained_optimizers', [])):
        config = getattr(opt, 'config', None)
        if config is not None and id(config) not in seen:
            seen.add(id(config))
            config.log_num_zeros_in_grad = enabled


def _maybe_start_mem_trace(iteration):
    """MEM_TRACE_DIR / MEM_TRACE_RANKS (comma list, default 0) / MEM_TRACE_ITER (default 2):
    record the allocator history over that iteration's forward-backward on those ranks (any
    pipeline stage, unlike --record-memory-history) and dump a snapshot after it."""
    out = os.environ.get("MEM_TRACE_DIR")
    if not out or iteration != int(os.environ.get("MEM_TRACE_ITER", "2")):
        return None
    rank = torch.distributed.get_rank()
    if rank not in {int(r) for r in os.environ.get("MEM_TRACE_RANKS", "0").split(",")}:
        return None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.memory._record_memory_history(
        True, trace_alloc_max_entries=2_000_000, trace_alloc_record_context=True
    )
    path = os.path.join(out, f"mem_rank{rank}_iter{iteration}.pickle")

    def _oom(device, alloc, device_alloc, device_free):
        # an OOM inside the traced forward-backward: dump what was live there
        os.makedirs(out, exist_ok=True)
        torch.cuda.memory._dump_snapshot(path.replace(".pickle", "_oom.pickle"))

    torch._C._cuda_attach_out_of_memory_observer(_oom)
    return path


def _dump_mem_trace(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.cuda.memory._dump_snapshot(path)
    torch.cuda.memory._record_memory_history(None)
    print(f"[mem_trace] {path}: peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)


def _debug_host_tensors(tag):
    """MEGATRON_DEBUG_HOST_TENSORS=1: rank 0's largest live CPU tensors (grouped by shape, dtype and
    pinned or not) and the pinned host allocator's statistics -- what holds the host memory."""
    if torch.distributed.get_rank() != 0:
        return
    import gc
    from collections import defaultdict

    groups, seen = defaultdict(lambda: [0, 0]), set()
    import numpy

    for obj in gc.get_objects():
        try:
            if isinstance(obj, numpy.ndarray):
                base = obj
                while isinstance(base.base, numpy.ndarray):
                    base = base.base
                if id(base) in seen or isinstance(base.base, (memoryview, numpy.memmap)) \
                        or isinstance(base, numpy.memmap) or base.nbytes < (1 << 20):
                    continue
                seen.add(id(base))
                key = (tuple(base.shape), f"numpy.{base.dtype}", False)
                groups[key][0] += 1
                groups[key][1] += base.nbytes
                continue
            if not isinstance(obj, torch.Tensor) or obj.device.type != "cpu":
                continue
            storage = obj.untyped_storage()
            if storage.data_ptr() in seen or storage.nbytes() == 0:
                continue
            seen.add(storage.data_ptr())
            key = (tuple(obj.shape), str(obj.dtype), bool(obj.is_pinned()))
            groups[key][0] += 1
            groups[key][1] += storage.nbytes()
        except Exception:
            continue
    total = sum(v[1] for v in groups.values())
    print(f"[host-tensors {tag}] {len(seen)} CPU storages / numpy arrays, {total / 2**30:.1f} GB",
          flush=True)
    for (shape, dtype, pinned), (n, nbytes) in sorted(groups.items(), key=lambda kv: -kv[1][1])[:15]:
        print(f"[host-tensors {tag}]   {nbytes / 2**30:8.2f} GB  x{n}  {shape} {dtype}"
              f"{' pinned' if pinned else ''}", flush=True)
    import tracemalloc

    if tracemalloc.is_tracing():  # PYTHONTRACEMALLOC=1: the Python-side allocation sites (numpy too)
        top = tracemalloc.take_snapshot().statistics("lineno")[:15]
        for stat in top:
            frame = stat.traceback[0]
            print(f"[host-tensors {tag}] traced {stat.size / 2**30:7.2f} GB x{stat.count} "
                  f"{frame.filename.split('Megatron-LM/')[-1]}:{frame.lineno}", flush=True)
    try:
        stats = torch.cuda.host_memory_stats()
        print(f"[host-tensors {tag}] pinned allocator: "
              + ", ".join(f"{k}={v / 2**30:.1f}GB" for k, v in stats.items()
                          if "bytes" in k and "current" in k), flush=True)
    except Exception as exc:
        print(f"[host-tensors {tag}] no pinned allocator stats: {exc}", flush=True)


_ROUTER_BUFFERS: dict = {}


def _snapshot_router_buffers(model):
    """Copies of the router state finalize_model_grads updates once per step inside the
    forward-backward loop (expert bias, quantile-balancing beta, routed-residual bias), so a
    --rerun-mode retry_transient rerun does not route with, and update again from, the bias the
    failed pass already moved. The tensor list is found once per model."""
    key = id(model[0])
    if key not in _ROUTER_BUFFERS:
        tensors = []
        for model_chunk in model:
            for module in model_chunk.modules():
                for attr in ("expert_bias", "qb_beta", "route_bias"):
                    value = getattr(module, attr, None)
                    if torch.is_tensor(value):
                        tensors.append(value)
        _ROUTER_BUFFERS[key] = tensors
    tensors = _ROUTER_BUFFERS[key]
    return tensors, [t.detach().clone() for t in tensors]


def _restore_router_buffers(router_snapshot):
    tensors, copies = router_snapshot
    with torch.no_grad():
        for tensor, copy in zip(tensors, copies):
            tensor.copy_(copy)


def _restore_for_rerun(router_snapshot, diagnostics, iteration):
    """Before an in-place rerun of a step: router biases back to their values at the step's start,
    and the per-step logging accumulators cleared (the failed pass would be counted twice and
    carry its NaNs into the logged means)."""
    _restore_router_buffers(router_snapshot)
    get_moe_metrics_tracker().clear()
    from megatron.core.transformer.moe import moe_utils

    moe_utils.clear_expert_utilization_tracker()
    moe_utils.clear_router_stats_tracker()
    moe_utils.clear_expert_viability_tracker()
    OutputZLossLoggingHelper.clean_loss_in_tracker()
    arch_metrics.clear()
    if diagnostics is not None and iteration is not None:
        diagnostics.begin_step(iteration)
    from megatron.core.ssm import engram_sharded

    engram_sharded.PENDING_STEP_LOOKUPS.clear()


def _report_nonfinite_grads(model, iteration):
    """The optimizer skipped a step for a NaN / inf grad norm: name the parameters whose (local shard of the)
    gradient is non-finite on this rank -- the layer the bad gradient came through (nan_watch only fires on a
    non-finite loss; a finite loss with a NaN gradient left no trace)."""
    bad = []
    for chunk in model:
        for name, p in chunk.named_parameters():
            g = _local_grad(p)
            if g is None:
                continue
            if g.numel() and not bool(torch.isfinite(g).all()):
                bad.append((name, int((~torch.isfinite(g)).sum()), g.numel()))
    rank = torch.distributed.get_rank()
    if bad:
        print(f"[rank{rank}] iteration {iteration}: non-finite grad norm, {len(bad)} parameter(s) with non-finite "
              f"local gradients (name, non-finite, numel): {bad[:40]}", flush=True)
    elif rank == 0:
        print(f"[rank0] iteration {iteration}: non-finite grad norm; no non-finite local gradient on rank 0",
              flush=True)


def _local_grad(p):
    g = getattr(p, "decoupled_grad", None)
    if g is None:
        g = p.grad if p.grad is not None else getattr(p, "main_grad", None)
    if g is not None and hasattr(g, "_local_tensor"):
        g = g._local_tensor
    return g


def _report_large_grads(model, iteration, grad_norm, top=20):
    """--report-grads-above: the parameters with the largest gradient norms on a spike step (squared local-shard
    norms summed over all ranks: expert parameters of the same local name on different EP ranks add up, which
    still names the layer)."""
    names, sq = [], []
    for chunk in model:
        for name, p in chunk.named_parameters():
            g = _local_grad(p)
            names.append(name)
            sq.append(g.float().pow(2).sum() if g is not None and g.numel() else torch.zeros((), device="cuda"))
    sq = torch.stack(sq)
    torch.distributed.all_reduce(sq)
    if torch.distributed.get_rank() == 0:
        norms = sq.sqrt().tolist()
        order = sorted(range(len(names)), key=lambda i: -norms[i])[:top]
        print(f"[rank0] iteration {iteration}: grad norm {grad_norm:.4g} > --report-grads-above; largest: "
              + ", ".join(f"{names[i]} {norms[i]:.4g}" for i in order), flush=True)


def train_step(forward_step_func, data_iterator, model, optimizer, opt_param_scheduler, config, forward_backward_func, iteration=None, pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None, p2p_communicator: Optional[P2PCommunicator] = None):
    """Single training step.

    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior. Reductions source per-rank groups from the model.
    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    """
    args = get_args()
    timers = get_timers()

    if config.tweo_loss_coeff != 0:
        from megatron.core.transformer.tweo import (TWEOState, coefficient,
                                                    validate)

        validate(config)
        if iteration is None:
            raise ValueError("TWEO requires the absolute training iteration")
        tweo_coefficient = coefficient(
            config.tweo_loss_coeff, iteration, config.tweo_start_step, config.tweo_warmup_steps
        )
        for chunk in model:
            get_model_config(chunk)._tweo_current_coeff = tweo_coefficient

    # Arms the activation hooks for this iteration (and clears their buffers).
    # Must happen before the forward pass; a no-op unless --diagnostics-interval.
    diagnostics = get_diagnostics()
    if diagnostics is not None and iteration is not None:
        diagnostics.begin_step(iteration)

    rerun_state_machine = get_rerun_state_machine()
    save_params_in_this_iteration = (args.save_params_interval is not None and
                                     (iteration + 1) % args.save_params_interval == 0)
    save_activations_in_this_iteration = (args.save_activations_interval is not None and
                                          (iteration + 1) % args.save_activations_interval == 0)
    save_tpe_in_this_iteration = (args.save_tokens_per_expert_interval is not None and
                                  (iteration + 1) % args.save_tokens_per_expert_interval == 0)
    save_wgrads_in_this_iteration = (args.save_wgrads_interval is not None and
                                     (iteration + 1) % args.save_wgrads_interval == 0)
    save_dgrads_in_this_iteration = (args.save_dgrads_interval is not None and
                                     (iteration + 1) % args.save_dgrads_interval == 0)
    # --rerun-mode retry_transient: finalize_model_grads (inside the forward-backward) updates the
    # router biases from the step's routing; a rerun must start from the values before the failed pass
    retry_transient = rerun_state_machine.get_mode() == RerunMode.RETRY_TRANSIENT
    router_snapshot = None
    rerun_pass = 0
    while rerun_state_machine.should_run_forward_backward(data_iterator):
        if retry_transient:
            if rerun_pass == 0:
                router_snapshot = _snapshot_router_buffers(model)
            else:
                _restore_for_rerun(router_snapshot, diagnostics, iteration)
            rerun_pass += 1
        if config.tweo_loss_coeff != 0:
            interval = config.tweo_diagnostics_interval
            TWEOState.reset(collect=interval > 0 and (iteration + 1) % interval == 0)
        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
            # If saving main_grads in this iteration, then all-reduce instead of reduce-scatter.
            model_chunk.force_all_reduce = save_wgrads_in_this_iteration
        optimizer.zero_grad()

        if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
            # Distillation shape-adjust reads parallel_state; only for modelopt-enabled runs.
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=args.seq_length,
                micro_batch_size=args.micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
            )
        else:
            adjust_tensor_shapes_fn = None

        # For the mxfp8_param with reuse_grad_buf_for_mxfp8_param_ag and dp_ag_overlap,
        # we need to call the _copy_main_params_to_param_buffer() after the grad buffer
        # is zeroed by zero_grad_buffer() because param and grad buffer are shared.
        #
        # However, we should skip this on the first iteration when forward_pre_hook is disabled,
        # because:
        # 1. The first iteration's params are already in param.data (from init or checkpoint).
        # 2. Without forward_pre_hook, finish_param_sync() won't be called to zero the grad buffer,
        #    so the main grads will be polluted by the main params.
        #
        # Exception: when a full-iteration CUDA graph has been captured, the all-gather
        # and subsequent param_data zero are baked into the graph and replay
        # unconditionally. We must populate param_data so the replayed AG gathers
        # correct weights, even when forward pre-hooks are disabled.
        if args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather:
            # Check if forward_pre_hook is enabled by checking if hooks are registered.
            forward_pre_hook_enabled = len(model[0].remove_forward_pre_hook_handles) > 0
            full_cg_captured = FullCudaGraphWrapper.cuda_graph.get("training") is not None
            if forward_pre_hook_enabled or full_cg_captured:
                for optim_instance in optimizer.chained_optimizers:
                    if isinstance(optim_instance, DistributedOptimizer):
                        optim_instance._copy_main_params_to_param_buffer()

        # Forward pass.
        if save_activations_in_this_iteration:
            enable_activation_logging(model, args.save)
        if save_tpe_in_this_iteration:
            enable_tokens_per_expert_logging(model, args.save)
        if save_dgrads_in_this_iteration:
            enable_dgrad_logging(model, args.save)
        # OELLM PATCH: cu_seqlens for the whole iteration, published before the schedule
        # starts. Must precede forward_backward_func -- a collective inside it deadlocks.
        maybe_prefetch_cu_seqlens(args, data_iterator, get_num_microbatches())
        if os.environ.get("MEGATRON_DEBUG_BATCH_HASH") == "1":
            # the step's micro-batches (token sums and position-weighted sums), every rank
            for key, batches in sorted(packed_doc_attention._BATCH_STASH.items(), key=str):
                sums = []
                for b in batches or []:
                    t = b["tokens"].long().reshape(-1) if b is not None else None
                    w = torch.arange(1, t.numel() + 1, device=t.device) if t is not None else None
                    sums.append("-" if t is None else f"{int(t.sum())}/{int((t * w).sum())}")
                print(f"[batch-hash rank{torch.distributed.get_rank()} it {iteration + 1} {key}] "
                      + " ".join(sums), flush=True)
        if os.environ.get("ENGRAM_STEP_LOOKUP") == "1" and packed_doc_attention.is_scattered(args):
            # one Engram row exchange per step and layer (megatron/core/ssm/engram_sharded.py)
            from megatron.core.ssm.engram import prefetch_engram_step_lookups

            prefetch_engram_step_lookups(model, packed_doc_attention)
        pipeline_seq_length, pipeline_micro_batch_size = get_pipeline_tensor_shapes(args)
        _mem_trace = _maybe_start_mem_trace(iteration)
        from megatron.core import mem_breakdown

        if iteration is not None and iteration < mem_breakdown.STEPS:
            mem_breakdown.report(f"iteration {iteration} start")
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=data_iterator,
            model=model,
            num_microbatches=get_num_microbatches(),
            seq_length=pipeline_seq_length,
            micro_batch_size=pipeline_micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
            forward_only=False,
            adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
            force_all_reduce=save_wgrads_in_this_iteration,
            p2p_communicator=p2p_communicator,
            pg_collection=pg_collection,
        )
        if _mem_trace is not None:
            _dump_mem_trace(_mem_trace)
        if iteration is not None and iteration < mem_breakdown.STEPS:
            mem_breakdown.report(f"iteration {iteration} after forward-backward")
        # EMPTY_CACHE_FIRST_STEPS=N: release the allocator cache after the forward-backward of the
        # first N steps only -- NCCL allocates its buffers of the optimizer step / grad norm
        # collectives then, outside PyTorch's cache (OOM "Cuda failure 2" in ncclCuMemAlloc at a
        # high memory use); later steps reuse them and keep the cache (no per-step cost)
        if iteration is not None and iteration - args.iteration < int(
            os.environ.get("EMPTY_CACHE_FIRST_STEPS", "0")
        ) and iteration >= args.iteration:
            torch.cuda.empty_cache()
        if save_activations_in_this_iteration:
            save_activations(iteration + 1)
            disable_activation_logging()
        if save_tpe_in_this_iteration:
            save_tokens_per_expert(iteration + 1)
            disable_tokens_per_expert_logging()
        if save_dgrads_in_this_iteration:
            save_dgrads(iteration + 1)
            disable_dgrad_logging()

        # Advance the router tracer step if active.
        tracer = get_moe_router_tracer()
        if tracer is not None:
            tracer.advance_step(iteration)

        # Reset force_all_reduce field.
        for model_chunk in model:
            model_chunk.force_all_reduce = False

    def _save_state_dict(attr_name, label):
        # Collect state_dict of the given attribute for each parameter.
        state_dict = defaultdict(dict)
        for model_chunk_id, model_chunk in enumerate(model):
            model_chunk_name = f"model_chunk{model_chunk_id}"
            unwrapped_model_chunk = unwrap_model(model_chunk)
            for param_name, param in unwrapped_model_chunk.named_parameters():
                if getattr(param, attr_name, None) is not None:
                    tensor_on_cpu = getattr(param, attr_name).cpu()
                    state_dict[model_chunk_name][param_name] = tensor_on_cpu

        # iteration is 0-indexed, move to 1-indexed for checkpoint name and logging.
        save_grads(args.save, state_dict, iteration + 1, label)

    # Checkpoint wgrads with parameter names.
    if save_wgrads_in_this_iteration:
        _save_state_dict(attr_name="main_grad", label="wgrads")

    should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
    if should_exit:
        return {}, True, should_checkpoint, should_exit, exit_code, None, None, 0

    # Empty unused memory.
    if args.empty_unused_memory_level >= 1:
        torch.cuda.empty_cache()

    # Vision gradients.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.cancel_gradients_last_layer(args.curr_iteration)

    # Per-layer diagnostics. Deliberately BEFORE optimizer.step(): the clip
    # scales the gradients in place, and the quantity worth recording is the
    # gradient the optimizer was handed, not the one it kept.
    if diagnostics is not None and iteration is not None:
        diagnostics.finish_activation_pass()
        diagnostics.collect(iteration)

    if (
        args.num_experts is not None
        and args.moe_expert_viability_metrics
        and iteration is not None
        and iteration % args.log_interval == 0
    ):
        capture_expert_viability_parameter_stats(model)

    # Update parameters.

    timers('optimizer', log_level=1).start(barrier=args.barrier_with_L1_time)
    # This step is logged as iteration + 1 (the loop increments after train_step).
    count_zeros = args.log_num_zeros_in_grad and _params_norm_and_zeros_step(
        args, None if iteration is None else iteration + 1
    )
    if args.log_num_zeros_in_grad and getattr(args, 'log_params_norm_and_zeros_interval', None):
        _set_count_zeros(optimizer, count_zeros)
    # MEGATRON_DEBUG_OPT_STATE_STEPS=5,6: the per-parameter dump (checkpointing.
    # _debug_optimizer_state) before and after these steps' optimizer update
    _debug_steps = os.environ.get("MEGATRON_DEBUG_OPT_STATE_STEPS", "")
    _debug_step = iteration is not None and str(iteration + 1) in _debug_steps.split(",")
    if _debug_step:
        from megatron.training.checkpointing import _debug_optimizer_state

        _debug_optimizer_state(optimizer, f"before step {iteration + 1}", model)
    if retry_transient and rerun_state_machine.consume_skip_step():
        # the step's failure repeated in the in-place rerun (--rerun-skip-reproducible-max): no
        # update. The rerun's finalize_model_grads moved the router biases again: put them back.
        # Its gradients are zeroed at the next step's start.
        _restore_router_buffers(router_snapshot)
        from megatron.core.ssm import engram_sharded

        engram_sharded.PENDING_STEP_LOOKUPS.clear()
        update_successful, grad_norm, num_zeros_in_grad = False, None, None
    else:
        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
    if grad_norm is not None and not math.isfinite(float(grad_norm)):
        _report_nonfinite_grads(model, iteration + 1)
    if (grad_norm is not None and args.report_grads_above is not None
            and math.isfinite(float(grad_norm)) and float(grad_norm) > args.report_grads_above):
        _report_large_grads(model, iteration + 1, float(grad_norm))
    if os.environ.get("MEGATRON_DEBUG_HOST_TENSORS") == "1" and iteration == args.iteration:
        _debug_host_tensors(f"after the first step ({iteration + 1})")
    if _debug_step:
        _debug_optimizer_state(optimizer, f"after step {iteration + 1}", model)

    # get max attention logit for logging and run clip_qk()
    # Part of MuonClip Optimizer step
    log_max_attention_logit = 0
    if args.qk_clip or args.log_max_attention_logit:
        log_max_attention_logit = clip_qk(model, log_max_only=not args.qk_clip)

    timers('optimizer').stop()

    # Checkpoint params with parameter names.
    if save_params_in_this_iteration:
        _save_state_dict(attr_name="data", label="params")

    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    pg_collection = get_attr_wrapped_model(model[0], "pg_collection")
    if pg_collection is None:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    for _required in ("mp", "pp", "dp_cp"):
        assert getattr(pg_collection, _required, None) is not None, (
            f"model pg_collection used by train_step must define {_required}"
        )
    mp_group = pg_collection.mp
    # gtp_remat-inclusive: the reported global per-token loss must cover gtp_remat peers' distinct
    # tokens (replicate dp_cp would report a 1/gtp_remat subsample -> per-step noisy). Display-only.
    dp_cp_group = getattr(pg_collection, 'dp_cp_gtp_remat', None) or pg_collection.dp_cp
    is_last_stage = is_pp_last_stage(pg_collection.pp)
    # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
    # so we must gather across mp ranks
    update_successful = logical_and_across_model_parallel_group(update_successful, group=mp_group)
    # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
    # so we must gather across mp ranks
    grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, group=mp_group)
    # Every step, not just diagnostic ones: a clipping STREAK is only visible if
    # every step is counted. Reads the already-reduced scalar, adds no collective.
    if diagnostics is not None:
        diagnostics.observe_clip(grad_norm, getattr(optimizer, 'last_clip_norms', None))
    if count_zeros:
        num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(
            num_zeros_in_grad, group=mp_group
        )
    elif args.log_num_zeros_in_grad:
        num_zeros_in_grad = None  # a step skipped by --log-params-norm-and-zeros-interval

    # Vision momentum.
    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        unwrapped_model = unwrap_model(model[0])
        unwrapped_model.update_momentum(args.curr_iteration)

    # Update learning rate.
    if update_successful:
        # data_parallel_size excludes the GTP-remat axis (it's folded into total_model_size at
        # arguments.py:446); each gtp-remat peer consumes a distinct microbatch, so multiply it
        # back in for the sample count.
        increment = (
            get_num_microbatches()
            * args.micro_batch_size
            * args.data_parallel_size
            * args.gtp_weight_remat_size
        )
        opt_param_scheduler.step(increment=increment)
        skipped_iter = 0
    else:
        skipped_iter = 1

    # Empty unused memory.
    if args.empty_unused_memory_level >= 2:
        torch.cuda.empty_cache()

    tweo_metrics = {}
    if config.tweo_loss_coeff != 0 and TWEOState.collect:
        from megatron.core.transformer.tweo import TWEOState

        values = torch.zeros(
            (config.num_layers, 2), dtype=torch.float64, device=torch.cuda.current_device()
        )
        for layer, record in TWEOState.moments.items():
            values[layer - 1] = record
        torch.distributed.all_reduce(values)
        raw = (values[:, 0] / values[:, 1].clamp_min(1)).mean()
        tweo_metrics = {"tweo raw loss": raw, "tweo loss": raw * tweo_coefficient,
                        "tweo coefficient": raw.new_tensor(tweo_coefficient)}

    if is_last_stage and losses_reduced:
        # Average loss across microbatches.
        # Last stage may have no loss (e.g. MIMO encoder-grid ranks).
        loss_reduced = {}
        loss_reduced.update(tweo_metrics)
        for key in losses_reduced[0].keys():
            val = [x[key].view(-1) for x in losses_reduced]
            if val[0].numel() == 2:
                # there is one dict per microbatch. in new reporting, we average
                # over the total number of tokens across the global batch.
                val = torch.vstack(val).sum(dim=0)
                torch.distributed.all_reduce(val, group=dp_cp_group)
                loss_reduced[key] = val[0] / val[1]
            elif val[0].numel() == 1:
                # legacy behavior, we average over the number of microbatches
                val = torch.cat(val).mean()
                loss_reduced[key] = val
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")
        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        )
    return {}, skipped_iter, should_checkpoint, should_exit, exit_code, grad_norm, num_zeros_in_grad, log_max_attention_logit


def training_log(
    loss_dict,
    total_loss_dict,
    learning_rate: float | None,
    iteration,
    loss_scale,
    report_memory_flag,
    skipped_iter,
    grad_norm,
    params_norm,
    num_zeros_in_grad,
    max_attention_logit,
    pg_collection=None,
    is_first_iteration=False,
    seqlen_squared_sum_in_batch: float | None = None,
    total_real_tokens_in_batch: float | None = None,
):
    """Log training information such as losses, timing, ...."""
    args = get_args()
    timers = get_timers()
    writer = get_tensorboard_writer()
    wandb_writer = get_wandb_writer()
    one_logger = get_one_logger()
    energy_monitor = get_energy_monitor()

    # On first iteration, log stats but don't reset accumulators so normal interval stats remain accurate.
    should_reset = not is_first_iteration

    # Advanced, skipped, and Nan iterations.
    advanced_iters_key = 'advanced iterations'
    skipped_iters_key = 'skipped iterations'
    nan_iters_key = 'nan iterations'
    # Advanced iterations.
    if not skipped_iter:
        total_loss_dict[advanced_iters_key] = total_loss_dict.get(advanced_iters_key, 0) + 1
    else:
        if advanced_iters_key not in total_loss_dict:
            total_loss_dict[advanced_iters_key] = 0
    # Skipped iterations.
    total_loss_dict[skipped_iters_key] = total_loss_dict.get(skipped_iters_key, 0) + skipped_iter
    # Update losses and set nan iterations
    got_nan = False
    for key in loss_dict:
        if not skipped_iter:
            total_loss_dict[key] = (
                total_loss_dict.get(key, torch.tensor([0.0], dtype=torch.float, device='cuda'))
                + loss_dict[key]
            )
        else:
            value = loss_dict[key].float().sum().item()
            is_nan = value == float('inf') or value == -float('inf') or value != value
            got_nan = got_nan or is_nan
    total_loss_dict[nan_iters_key] = total_loss_dict.get(nan_iters_key, 0) + int(got_nan)

    # Logging.
    timers_to_log = []
    if args.timing_log_level >= 1:
        timers_to_log.extend([
            'forward-backward',
            'layernorm-grads-all-reduce',
            'embedding-grads-all-reduce',
            'all-grads-sync',
            'params-all-gather',
            'optimizer-copy-to-main-grad',
            'optimizer-unscale-and-check-inf',
            'optimizer-clip-main-grad',
            'optimizer-count-zeros',
            'optimizer-inner-step',
            'optimizer-copy-main-to-model-params',
            'optimizer',
        ])
    if args.timing_log_level >= 2:
        timers_to_log.extend([
            'batch-generator',
            'forward-compute',
            'backward-compute',
            'forward-recv',
            'forward-send',
            'backward-recv',
            'backward-send',
            'forward-send-forward-recv',
            'forward-send-backward-recv',
            'backward-send-forward-recv',
            'backward-send-backward-recv',
            'forward-backward-send-forward-backward-recv',
        ])
    # Add timers from RL loop if needed.
    if args.perform_rl_step:
        timers_to_log.extend(RL_LOGGABLE_TIMER_NAMES)

    # Calculate batch size. data_parallel_size excludes the GTP-remat axis (it's folded into
    # total_model_size at arguments.py:446); each gtp-remat peer consumes a distinct microbatch,
    # so multiply it back in for the global sample count.
    batch_size = (
        args.micro_batch_size
        * args.data_parallel_size
        * args.gtp_weight_remat_size
        * get_num_microbatches()
    )

    # Track app tag & app tag ID
    one_logger_utils.track_app_tag(batch_size, args.world_size, args.seq_length)

    total_iterations = total_loss_dict[advanced_iters_key] + total_loss_dict[skipped_iters_key]

    # learning rate will be None on ranks without trainable params, so we must gather across mp ranks
    _lr_mp_group = pg_collection.mp if pg_collection is not None else None
    learning_rate: float | None = reduce_max_stat_across_model_parallel_group(
        learning_rate, group=_lr_mp_group
    )
    if learning_rate is None and args.freeze_all_layers:
        learning_rate = 0.0
    # Per-layer diagnostics. Called on EVERY rank so the clip accumulators reset
    # in lockstep; the writers only exist on the last rank, so everywhere else
    # emit() collects its numbers and drops them. The data itself was produced by
    # collectives in train_step, so every rank already holds it.
    diagnostics = get_diagnostics()
    if diagnostics is not None and (iteration % args.tensorboard_log_interval == 0):
        diagnostics.emit(iteration, writer, wandb_writer)

    # Tensorboard values.
    if writer and (iteration % args.tensorboard_log_interval == 0):
        if wandb_writer:
            wandb_writer.log({'samples vs steps': args.consumed_train_samples}, iteration)
        if learning_rate is not None:
            writer.add_scalar('learning-rate', learning_rate, iteration)
            writer.add_scalar('learning-rate vs samples', learning_rate, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'learning-rate': learning_rate}, iteration)
        if args.skipped_train_samples > 0:
            writer.add_scalar('skipped-train-samples', args.skipped_train_samples, iteration)
            if wandb_writer:
                wandb_writer.log({'skipped-train-samples': args.skipped_train_samples}, iteration)
        writer.add_scalar('batch-size', batch_size, iteration)
        writer.add_scalar('batch-size vs samples', batch_size, args.consumed_train_samples)
        if wandb_writer:
            wandb_writer.log({'batch-size': batch_size}, iteration)
        # Log bins for packed mode
        if has_rl_utils and args.rl_use_sequence_packing:
            packing_metrics = rl_utils.get_sequence_packing_tensorboard_metrics(args)
            for metric_name, metric_value in packing_metrics.items():
                writer.add_scalar(metric_name, metric_value, iteration)
            if wandb_writer and packing_metrics:
                wandb_writer.log(packing_metrics, iteration)
        for key in loss_dict:
            writer.add_scalar(key, loss_dict[key], iteration)
            writer.add_scalar(key + ' vs samples', loss_dict[key], args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({key: loss_dict[key]}, iteration)
        if args.log_loss_scale_to_tensorboard:
            writer.add_scalar('loss-scale', loss_scale, iteration)
            writer.add_scalar('loss-scale vs samples', loss_scale, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'loss-scale': loss_scale}, iteration)
        if args.log_world_size_to_tensorboard:
            writer.add_scalar('world-size', args.world_size, iteration)
            writer.add_scalar('world-size vs samples', args.world_size, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'world-size': args.world_size}, iteration)
        if grad_norm is not None:
            writer.add_scalar('grad-norm', grad_norm, iteration)
            writer.add_scalar('grad-norm vs samples', grad_norm, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'grad-norm': grad_norm}, iteration)
        if num_zeros_in_grad is not None:
            writer.add_scalar('num-zeros', num_zeros_in_grad, iteration)
            writer.add_scalar(
                'num-zeros vs samples', num_zeros_in_grad, args.consumed_train_samples
            )
            if wandb_writer:
                wandb_writer.log({'num-zeros': num_zeros_in_grad}, iteration)
        if params_norm is not None:
            writer.add_scalar('params-norm', params_norm, iteration)
            writer.add_scalar('params-norm vs samples', params_norm, args.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({'params-norm': params_norm}, iteration)
        if args.perform_rl_step:
            grpo_collection_iteration = iteration // (args.grpo_iterations * ( ( args.grpo_samples_per_iteration )// args.global_batch_size ))
            writer.add_scalar('grpo_collection_iteration', grpo_collection_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({'grpo_collection_iteration': grpo_collection_iteration}, iteration)
        if args.log_memory_to_tensorboard:
            mem_stats = torch.cuda.memory_stats()
            writer.add_scalar(
                "mem-reserved-bytes", mem_stats["reserved_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-allocated-bytes", mem_stats["allocated_bytes.all.current"], iteration
            )
            writer.add_scalar(
                "mem-max-allocated-bytes", mem_stats["allocated_bytes.all.peak"], iteration
            )
            writer.add_scalar("mem-allocated-count", mem_stats["allocation.all.current"], iteration)
            if wandb_writer:
                wandb_writer.log({
                    "mem-reserved-bytes": mem_stats["reserved_bytes.all.current"],
                    "mem-allocated-bytes": mem_stats["allocated_bytes.all.current"],
                    "mem-max-allocated-bytes": mem_stats["allocated_bytes.all.peak"],
                    "mem-allocated-count": mem_stats["allocation.all.current"],
                }, iteration)
        if args.log_max_attention_logit:
            writer.add_scalar('max_attention_logit', max_attention_logit, iteration)
            if wandb_writer:
                wandb_writer.log({'max_attention_logit': max_attention_logit}, iteration)
    # Architecture diagnostics (gates, residual streams, memories); a collective, so
    # every rank takes part.
    if args.arch_metrics_interval and iteration % args.arch_metrics_interval == 0:
        arch_log_string = arch_metrics.report(
            iteration, writer, wandb_writer, per_layer=args.moe_per_layer_logging
        )
        if arch_log_string:
            print_rank_last(f" arch metrics at iteration {iteration}: {arch_log_string}")
    # Log MoE metrics.
    moe_log_string = ""
    if args.num_experts is not None:
        moe_loss_scale = 1 / get_num_microbatches()
        track_names = []
        if "aux_loss" in args.moe_router_load_balancing_type:
            track_names.append("load_balancing_loss")
        if "seq_aux_loss" in args.moe_router_load_balancing_type or getattr(
            args, "moe_log_seq_aux_loss", False
        ):
            track_names.append("seq_load_balancing_loss")
        if "global_aux_loss" in args.moe_router_load_balancing_type:
            track_names.append("global_load_balancing_loss")
        if args.moe_z_loss_coeff is not None:
            track_names.append("z_loss")
        if getattr(args, "moe_router_log_stay_rate", False):
            track_names.append("stay_rate")

        if is_hybrid_model(args):
            from operator import itemgetter

            from megatron.core.ssm.mamba_hybrid_layer_allocation import (
                Symbols, get_hybrid_layer_counts)
            layers = itemgetter(Symbols.MOE)(get_hybrid_layer_counts(args.hybrid_layer_pattern))
        else:
            layers = args.num_layers

        moe_log_string = get_moe_metrics_tracker().report(
            loss_scale=moe_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            per_layer_logging=args.moe_per_layer_logging,
            force_initialize=True,
            track_names=track_names,
            num_layers=layers,
            moe_layer_freq=args.moe_layer_freq,
            mtp_num_layers=args.mtp_num_layers,
            pg_collection=pg_collection,
            total_loss_dict=total_loss_dict,
        )
        report_moe_health_metrics(
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
            per_layer_logging=args.moe_per_layer_logging,
            expert_viability_metrics=args.moe_expert_viability_metrics,
            pg_collection=pg_collection,
        )

    # Log the output (LM head) z-loss. It is kept out of the reported cross-entropy loss on
    # purpose (it is a pure gradient regularizer), so it needs its own metric here.
    if args.output_z_loss_coeff is not None:
        output_z_loss_scale = 1 / get_num_microbatches()
        OutputZLossLoggingHelper.track_metrics(
            output_z_loss_scale, iteration, writer, wandb_writer, total_loss_dict
        )

    # Log the sparse-attention selector's indexer KL (page indexer / CSA2).
    if getattr(args, "page_sparse_indexer_loss_coeff", 0.0):
        from megatron.core.transformer.experimental_attention_variant.page_sparse_attention import (
            IndexerLossLoggingHelper,
        )

        IndexerLossLoggingHelper.track_metrics(iteration, writer, wandb_writer, total_loss_dict)

    # Log MTP metrics.
    if args.mtp_num_layers is not None:
        mtp_loss_scale = 1 / get_num_microbatches()
        MTPLossLoggingHelper.track_mtp_metrics(
            mtp_loss_scale, iteration, writer, wandb_writer, total_loss_dict
        )

    # Track sparse attention indexer loss.
    if args.dsa_indexer_loss_coeff is not None and args.dsa_indexer_loss_coeff > 0:
        indexer_loss_scale = 1 / get_num_microbatches()
        DSAIndexerLossLoggingHelper.track_indexer_metrics(
            loss_scale=indexer_loss_scale,
            iteration=iteration,
            writer=writer,
            wandb_writer=wandb_writer,
            total_loss_dict=total_loss_dict,
        )

    # Dump memory snapshot and print metrics to stdout.
    if iteration % args.log_interval == 0 or is_first_iteration:
        if args.record_memory_history and (is_last_rank() or torch.distributed.get_backend() == 'fake'):
            snapshot = torch.cuda.memory._snapshot()
            from pickle import dump

            with open(args.memory_snapshot_path, 'wb') as f:
                dump(snapshot, f)

        elapsed_time = timers('interval-time').elapsed(barrier=True, reset=should_reset)
        elapsed_time_per_iteration = elapsed_time / total_iterations

        throughput = num_floating_point_operations(
            args,
            batch_size,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
        ) / (elapsed_time_per_iteration * 10**12 * args.world_size)

        one_logger_utils.track_e2e_metrics(args.log_throughput, throughput)

        # Tokens/s/GPU is the throughput measure we compare across backends. Unlike
        # TFLOP/s it needs no FLOPs model, so it stays comparable between Megatron,
        # Titan and Automodel, whose FLOPs accounting differs. Divided by world_size
        # to match how `throughput` above is normalised.
        tokens_per_second_per_gpu = (batch_size * args.seq_length) / (
            elapsed_time_per_iteration * args.world_size
        )

        # We log to stdout after the first iteration (controlled by `is_first_iteration`)
        # to document initialization overhead. Log statistics to TensorBoard and
        # WandB according to the regular schedule.
        if args.log_timers_to_tensorboard and not is_first_iteration:
            if writer:
                writer.add_scalar('iteration-time', elapsed_time_per_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({'iteration-time': elapsed_time_per_iteration}, iteration)
        log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')}]"
        log_string += ' iteration {:8d}/{:8d} |'.format(iteration, args.train_iters)
        log_string += ' consumed samples: {:12d} |'.format(args.consumed_train_samples)
        if has_rl_utils and args.rl_use_sequence_packing:
            log_string += rl_utils.get_sequence_packing_log_info(args)
        if args.skipped_train_samples > 0:
            log_string += ' skipped samples: {:12d} |'.format(args.skipped_train_samples)
        log_string += ' elapsed time per iteration (ms): {:.1f} |'.format(
            elapsed_time_per_iteration * 1000.0
        )
        free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
        mem_usages = 1 - free_gpu_memory / total_gpu_memory
        log_string += " mem usages: {:.4f} |".format(mem_usages)
        if args.log_throughput:
            log_string += f' throughput per GPU (TFLOP/s/GPU): {throughput:.1f} |'
            log_string += (
                f' Tokens per second per GPU (Tok/s/GPU): {tokens_per_second_per_gpu:.1f} |'
            )
            if args.log_timers_to_tensorboard:
                if writer:
                    writer.add_scalar('TFLOPS', throughput, iteration)
                    writer.add_scalar(
                        'Tokens per second per GPU', tokens_per_second_per_gpu, iteration
                    )
                if wandb_writer:
                    wandb_writer.log({'TFLOPS': throughput}, iteration)
                    wandb_writer.log(
                        {'Tokens per second per GPU': tokens_per_second_per_gpu}, iteration
                    )
        if args.log_energy:
            energy = (energy_monitor.lap() / total_iterations) / args.world_size
            power = energy / elapsed_time_per_iteration
            log_string += f' energy per GPU (J/iter/GPU): {energy:.1f} |'
            log_string += f' power per GPU (W/GPU): {power:.1f} |'
            if writer:
                writer.add_scalar('iter-energy/gpu', energy, iteration)
                writer.add_scalar('power/gpu', power, iteration)
            if wandb_writer:
                wandb_writer.log({'iter-energy/gpu': energy}, iteration)
                wandb_writer.log({'power/gpu': power}, iteration)
        # Decoupled_learning_rate should be not None only on first and last pipeline stage.
        if learning_rate is not None:
            log_string += f' learning rate: {learning_rate:.6E} |'
        if getattr(args, 'log_lr_groups', False):  # OELLM: every param group's lr and bounds
            from megatron.training.weight_averaging import lr_groups_log_string

            log_string += lr_groups_log_string()
        # AngularMuown's adaptive direction multiplier (radius / hyper schedules), if any
        try:
            from megatron.core.optimizer.emerging_optimizers import ANGULAR_MUOWN_KAPPA
        except ImportError:  # pragma: no cover
            ANGULAR_MUOWN_KAPPA = {}
        if "kappa" in ANGULAR_MUOWN_KAPPA:
            log_string += f' angular kappa: {ANGULAR_MUOWN_KAPPA["kappa"]:.4E} |'
            if "hyper_corr" in ANGULAR_MUOWN_KAPPA:
                log_string += f' angular hyper corr: {ANGULAR_MUOWN_KAPPA["hyper_corr"]:+.3E} |'
            if writer:
                writer.add_scalar('angular-muown-kappa', ANGULAR_MUOWN_KAPPA["kappa"], iteration)
        log_string += f' global batch size: {batch_size:5d} |'
        for key in total_loss_dict:
            if key not in [advanced_iters_key, skipped_iters_key, nan_iters_key]:
                avg = total_loss_dict[key].item() / float(
                    max(1, total_loss_dict[advanced_iters_key])
                )
                if avg >= 0.0:
                    log_string += ' {}: {:.6E} |'.format(key, avg)
                if should_reset:
                    total_loss_dict[key] = torch.tensor([0.0], dtype=torch.float, device='cuda')
        if args.num_experts is not None and moe_log_string:
            log_string += moe_log_string
        log_string += f' loss scale: {loss_scale:.1f} |'
        if grad_norm is not None:
            log_string += f' grad norm: {grad_norm:.3f} |'
        if num_zeros_in_grad is not None:
            log_string += f' num zeros: {num_zeros_in_grad} |'
        if params_norm is not None:
            log_string += f' params norm: {params_norm:.3f} |'
        log_string += ' number of skipped iterations: {:3d} |'.format(
            total_loss_dict[skipped_iters_key]
        )
        log_string += ' number of nan iterations: {:3d} |'.format(total_loss_dict[nan_iters_key])

        # RL token throughput metrics.
        if args.perform_rl_step:
            log_string += rl_utils.log_rl_throughput_metrics(
                args, batch_size, elapsed_time_per_iteration, iteration, wandb_writer,
            )

        if should_reset:
            total_loss_dict[advanced_iters_key] = 0
            total_loss_dict[skipped_iters_key] = 0
            total_loss_dict[nan_iters_key] = 0
        print_rank_last(log_string)
        reported_memory_in_this_iteration = False
        if report_memory_flag:
            # Report memory after optimizer state has been initialized.
            if torch.distributed.get_rank() == 0:
                num_microbatches = get_num_microbatches()
                report_theoretical_memory(args, num_microbatches=num_microbatches, verbose=True)
            report_memory(
                f'(after {iteration} iterations)',
                process_group=pg_collection.dp if pg_collection is not None else None,
            )
            reported_memory_in_this_iteration = True
            loaded_iteration = max(get_loaded_iteration() or 0, 0)
            if iteration > (loaded_iteration + 1):
                # Make sure the memory after the second iteration is reported to include optimizer state memory.
                report_memory_flag = False
        if args.log_memory_interval is not None and iteration % args.log_memory_interval == 0 and \
            not reported_memory_in_this_iteration:
            report_memory(
                f'(after {iteration} iterations)',
                process_group=pg_collection.dp if pg_collection is not None else None,
            )
        # Log RL profiling data if enabled (must be before timers.log which resets timers).
        # Token throughput metrics are read from RLRuntimeState automatically.
        if args.rl_profile:
            log_iteration_profile(
                iteration=iteration,
                timers=timers,
                elapsed_time_ms=elapsed_time_per_iteration * 1000.0,
                throughput_tflops=throughput if args.log_throughput else None,
                global_batch_size=batch_size,
                wandb_writer=wandb_writer,
                tb_writer=writer,
            )

        # Write timers to wandb, don't reset the counts.
        if args.log_timers_to_tensorboard:
            timers.write(timers_to_log, writer, iteration, normalizer=args.log_interval, reset=False)
            timers.write(timers_to_log, wandb_writer, iteration, normalizer=args.log_interval, reset=False)
        # Log timers to stdout
        timers.log(timers_to_log, normalizer=args.log_interval, reset=should_reset)

    return report_memory_flag


def compute_throughputs_and_append_to_progress_log(iteration, num_floating_point_operations_so_far):
    args = get_args()
    if args.save is None:
        return

    # Compute job throughput.
    # args.num_floating_point_operations_so_far keeps track of floating-point operations
    # completed at the start of job.
    global _TRAIN_START_TIME
    job_throughput = (
        num_floating_point_operations_so_far - args.num_floating_point_operations_so_far
    ) / ((time.time() - _TRAIN_START_TIME) * 10**12 * args.world_size)

    # Compute cumulative throughput since jobs of this world size were launched.
    # `get_start_time_from_progress_log` returns start time and number of floating-point
    # operations of first job of this world size.
    start_time, start_num_floating_point_operations = get_start_time_from_progress_log()
    elapsed_time = (datetime.now() - start_time).total_seconds()
    cumulative_throughput = (
        num_floating_point_operations_so_far - start_num_floating_point_operations
    ) / (elapsed_time * 10**12 * args.world_size)

    tokens_so_far = args.consumed_train_samples * args.seq_length
    saved_ckpt_prefix = 'Saving async checkpoint' if args.async_save else 'Saved checkpoint'
    append_to_progress_log(
        args.save,
        f"{saved_ckpt_prefix}\tIteration: {iteration}\t"
        f"Job throughput: {job_throughput:.1f} TFLOP/s/GPU\t"
        f"Cumulative throughput: {cumulative_throughput:.1f} TFLOP/s/GPU\t"
        f"Floating-point operations: {num_floating_point_operations_so_far:.2e}\t"
        f"Tokens (in billions): {tokens_so_far / 10**9:.2f}"
    )


def _assert_param_gather_overlap_model(model_chunk):
    """Assert that a model chunk implements the parameter-gather overlap lifecycle."""
    # MimoModel is a composite wrapper rather than a DDP instance, but delegates this
    # interface to its active inner DDP modules.
    required_methods = (
        'enable_forward_pre_hook',
        'disable_forward_pre_hook',
        'start_param_sync',
    )
    missing_methods = [
        method_name
        for method_name in required_methods
        if not callable(getattr(model_chunk, method_name, None))
    ]
    assert not missing_methods, (
        f'{type(model_chunk).__name__} does not support parameter-gather overlap; '
        f'missing callable methods: {", ".join(missing_methods)}'
    )


def enable_forward_pre_hook(model_chunks):
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks, optimizer=None, param_sync=True):
    if param_sync and optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def force_param_sync(model_chunks, optimizer=None) -> None:
    if optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model_chunks:
        _assert_param_gather_overlap_model(model_chunk)
        model_chunk.start_param_sync(force_sync=True)


def save_checkpoint_and_time(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    num_floating_point_operations_so_far,
    checkpointing_context,
    non_persistent_ckpt=False,
    train_data_iterator=None,
):
    args = get_args()
    timers = get_timers()
    energy_monitor = get_energy_monitor()

    # Synchronize forward pre-hook state before checkpoint save to avoid race conditions
    if should_disable_forward_pre_hook(args):
        force_param_sync(model, optimizer=optimizer)

    # Stop timer to get accurate train interval time and exclude checkpointing duration
    timers('interval-time').stop()
    energy_monitor.pause()

    # Log E2E metrics before save-checkpoint
    one_logger_utils.track_e2e_metrics()
    # Free overlap param-gather buffers and release cached GPU memory so
    # that the async checkpoint worker process has enough GPU headroom for
    # D2H tensor transfers.
    for model_chunk in model:
        if hasattr(model_chunk, 'free_overlap_buffers'):
            model_chunk.free_overlap_buffers()
    torch.cuda.empty_cache()

    # timer.log() reports the min & max time. We do not need a barrier here.
    timer_key = 'save-checkpoint-non-persistent' if non_persistent_ckpt else 'save-checkpoint'
    timers(timer_key, log_level=0).start(barrier=False)

    # Resolve checkpoint groups from this rank's module PGC; None for stock runs
    # falls back to the mpu groups inside save_checkpoint (byte-identical).
    ckpt_pgc = getattr(unwrap_model(model)[0], "pg_collection", None)
    tp_group = getattr(ckpt_pgc, "tp", None) if ckpt_pgc is not None else None
    pp_group = getattr(ckpt_pgc, "pp", None) if ckpt_pgc is not None else None
    dp_group = getattr(ckpt_pgc, "dp", None) if ckpt_pgc is not None else None
    # Replica_id needs the gtp_remat-inclusive group (dp_cp_gtp_remat), not replicate dp_cp.
    dp_cp_group = getattr(ckpt_pgc, "dp_cp_gtp_remat", None) if ckpt_pgc is not None else None
    expt_dp_group = getattr(ckpt_pgc, "expt_dp", None) if ckpt_pgc is not None else None
    # Per-grid rng key namespace set by a multi-grid model; '' for stock single-grid.
    rng_state_key_prefix = getattr(unwrap_model(model)[0], "rng_state_key_prefix", "")

    global num_checkpoints_memory_reported, MAX_NUM_CHECKPOINTS_MEMORY_REPORTED
    should_report_memory = num_checkpoints_memory_reported < MAX_NUM_CHECKPOINTS_MEMORY_REPORTED

    if should_report_memory:
        # Track memory before checkpoint save.
        report_memory(f"(before save_checkpoint for iteration {iteration})", process_group=dp_group)

    # Save checkpoint.
    save_checkpoint(
        iteration,
        model,
        optimizer,
        opt_param_scheduler,
        num_floating_point_operations_so_far,
        checkpointing_context,
        non_persistent_ckpt=non_persistent_ckpt,
        train_data_iterator=train_data_iterator,
        preprocess_common_state_dict_fn=preprocess_common_state_dict,
        tp_group=tp_group,
        pp_group=pp_group,
        dp_cp_group=dp_cp_group,
        dp_group=dp_group,
        expt_dp_group=expt_dp_group,
        rng_state_key_prefix=rng_state_key_prefix,
    )
    if args.perform_rl_step and has_rl_utils and not non_persistent_ckpt:
        # RL sampler / NGU carry-over / deadline state next to the checkpoint (megatron/rl/rl_state.py)
        rl_utils.save_rl_state(iteration)

    # Stop timer and compute time elapsed to save checkpoint. Stop timer before timers.log() call as it resets the timer.
    # Since timer.log() reports the min & max time, we do not need a barrier here.
    timers(timer_key).stop(barrier=False)
    save_checkpoint_duration = timers(timer_key).elapsed(reset=False)

    if should_report_memory:
        # Track memory after checkpoint save.
        report_memory(f"(after save_checkpoint for iteration {iteration})", process_group=dp_group)
    num_checkpoints_memory_reported += 1

    if args.fp8:
        # Run garbage collection after checkpoint saving to free memory from
        # dequantized bf16 tensors that were temporarily created during fp8
        # model checkpoint saving.
        gc.collect()

    timers.log([timer_key])

    # Log E2E metrics after save-checkpoint
    one_logger_utils.track_e2e_metrics()

    one_logger_utils.on_save_checkpoint_end(save_checkpoint_duration, iteration, args.async_save)

    if args.log_progress and not non_persistent_ckpt:
        compute_throughputs_and_append_to_progress_log(
            iteration, num_floating_point_operations_so_far
        )

    # Recover timing
    energy_monitor.resume()
    timers('interval-time', log_level=0).start(barrier=True)


def _run_gpu_sniff_test(tag):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.training.gpu_sniff_test import run_gpu_sniff_test

    pg_collection = ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['ep', 'dp', 'tp'],
    )
    print_datetime(f'running GPU sniff test ({tag})')
    timers = get_timers()
    timers('gpu-sniff-test', log_level=0).start(barrier=True)
    run_gpu_sniff_test(tag, pg_collection=pg_collection)
    timers('gpu-sniff-test').stop(barrier=True)
    timers.log(['gpu-sniff-test'])
    print_datetime(f'finished GPU sniff test ({tag})')


def post_training_step_callbacks(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    prof,
    num_floating_point_operations_since_last_log_event,
    nsys_nvtx_context = None,
):
    """Run all post-training-step functions (e.g., FT heartbeats, GC)."""
    args = get_args()

    # Bring CPU and GPU back in sync if on right iteration.
    if args.train_sync_interval and iteration % args.train_sync_interval == 0:
        torch.cuda.synchronize()

    # Straggler detector.
    if iteration % args.log_interval == 0 and args.log_straggler:
        # Use FLOPs accumulated since last log event and then reset the counter
        stimer.report(num_floating_point_operations_since_last_log_event, args.log_interval)
        num_floating_point_operations_since_last_log_event = 0.0

    # Check weight hash across DP replicas.
    if (
        args.check_weight_hash_across_dp_replicas_interval is not None
        and iteration % args.check_weight_hash_across_dp_replicas_interval == 0
    ):
        if should_disable_forward_pre_hook(args):
            disable_forward_pre_hook(model, optimizer=optimizer)
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")
        if should_disable_forward_pre_hook(args):
            enable_forward_pre_hook(model)

    # Autoresume.
    if args.adlr_autoresume and (iteration % args.adlr_autoresume_interval == 0):
        check_adlr_autoresume_termination(iteration, model, optimizer, opt_param_scheduler)

    # Profiling.
    if (
        args.profile
        and iteration == args.profile_step_end
        and (len(args.profile_ranks) == 0 or
             torch.distributed.get_rank() in args.profile_ranks)
    ):
        # Disable NVTX range when profiling ends.
        if args.nvtx_ranges:
            configure_nvtx_profiling(False)
        if args.use_pytorch_profiler:
            assert prof is not None
            prof.stop()
            if prof.execution_trace_observer is not None:
                prof.execution_trace_observer.unregister_callback()
        else:
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
            if nsys_nvtx_context is not None:
                nsys_nvtx_context.__exit__(None, None, None)

    # GPU sniff test.
    if (
        args.gpu_sniff_test_interval is not None
        and iteration % args.gpu_sniff_test_interval == 0
    ):
        _run_gpu_sniff_test(f'iteration {iteration:7d}')

    # Manual garbage collection.
    if args.manual_gc:
        if args.manual_gc_interval != 0 and iteration % args.manual_gc_interval == 0:
            gc.collect()

    # Return updated FLOPs accumulator so caller can persist the reset
    return num_floating_point_operations_since_last_log_event


def checkpoint_and_decide_exit(
    model,
    optimizer,
    opt_param_scheduler,
    iteration,
    num_floating_point_operations_so_far,
    checkpointing_context,
    train_data_iterator,
):
    """Save checkpoint and decide whether to exit based on arguments (e.g., if
    --exit-duration-in-mins is set). Actual exit happens in main training loop
    based on the return value of this function."""
    args = get_args()
    timers = get_timers()

    # Exit based on signal handler.
    saved_checkpoint = False
    if args.exit_signal_handler:
        signal_handler = get_signal_handler()
        if any(signal_handler.signals_received()):
            if args.save:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                )
            print_datetime('exiting program after receiving SIGTERM.')

            return True

    # Regular save (persistent and non-persistent), plus any explicitly
    # requested extra iterations (--save-extra-steps).
    if (
        args.save
        and args.save_interval
        and (iteration % args.save_interval == 0 or iteration in args.save_extra_steps)
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator=train_data_iterator,
        )
        saved_checkpoint = True

    elif (
        args.save
        and args.non_persistent_save_interval
        and iteration % args.non_persistent_save_interval == 0
    ):
        save_checkpoint_and_time(
            iteration,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpointing_context,
            non_persistent_ckpt=True,
            train_data_iterator=train_data_iterator,
        )
        saved_checkpoint = True

    # Exit based on duration.
    if args.exit_duration_in_mins:
        train_time = (time.time() - _TRAIN_START_TIME) / 60.0
        done_cuda = torch.tensor(
            [train_time > args.exit_duration_in_mins], dtype=torch.int, device='cuda'
        )
        torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
        done = done_cuda.item()
        if done:
            if args.save and not saved_checkpoint:
                save_checkpoint_and_time(
                    iteration,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpointing_context,
                    train_data_iterator=train_data_iterator,
                )
            print_datetime(f'exiting program after {train_time} minutes')

            return True

    # Exit based on iterations. --packing-plan-path: at the end of the planned steps (a run past its
    # plans would silently fall back to the regular samples).
    plan_end = getattr(args, 'packing_plan_end_iteration', None)
    if (
        args.exit_interval
        and iteration % args.exit_interval == 0
    ) or phase_transition_reached(args, iteration) or (plan_end is not None and iteration >= plan_end):
        if args.save and not saved_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )
        print_datetime(f'exiting program at iteration {iteration}')

        return True

    return False


def train(
    forward_step_func,
    model,
    optimizer,
    opt_param_scheduler,
    train_data_iterator,
    valid_data_iterator,
    process_non_loss_data_func,
    config,
    checkpointing_context,
    non_loss_data_func,
    inference_model=None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection | MultiModuleProcessGroupCollection] = None,
):
    """Training function: run train_step desired number of times, run validation, checkpoint.

    p2p_communicator: optional communicator forwarded to the schedule for cross-grid P2P; None
        preserves the default behavior.
    pg_collection: optional carrier forwarded to the schedule for the cross-grid case; None
        preserves the default behavior.
    """
    args = get_args()
    timers = get_timers()
    if getattr(args, 'log_lr_groups', False):  # OELLM: the optimizer whose param groups training_log prints
        from megatron.training.weight_averaging import set_lr_log_optimizer

        set_lr_log_optimizer(optimizer)
    fault_injector_kwargs = {}
    for f in dataclasses.fields(FaultInjectorConfig):
        if hasattr(args, f.name):
            fault_injector_kwargs[f.name] = getattr(args, f.name)
    fault_injector_config = FaultInjectorConfig(**fault_injector_kwargs)

    _maybe_raise_workload_exception = None
    if (
        fault_injector_config.fault_injector_ranks is not None
        or fault_injector_config.fault_injector_num_ranks is not None
    ):
        from megatron.core.fault_injector import \
            maybe_raise_workload_exception as _maybe_raise_workload_exception
        from megatron.core.fault_injector import (
            setup_fault_injection, should_setup_fault_injection_at_iteration,
            should_setup_fault_injection_at_start)

        if should_setup_fault_injection_at_start(fault_injector_config):
            setup_fault_injection(fault_injector_config)

    if args.perform_rl_step:
        assert has_rl_utils, "RL cannot run without the megatron.rl package"

    # Additional variable initialization for RL training
    if args.perform_rl_step:
        if not args.grpo_kl_beta:
            # no KL term: no reference weights (each collection would otherwise swap the whole
            # state dict through host memory and run one more forward over every rollout)
            print_rank_0("> RL with --grpo-kl-beta 0: no reference model.")
            ref_state_dict = None
        elif args.skip_train:
            # In inference-only mode, use current weights as reference.
            print_rank_0("> RL inference-only: using current weights as reference.")
            ref_state_dict = {
                k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()
            }
        else:
            print_rank_0("> Loading pretrained checkpoint for reference weights in RL training...")
            load, finetune, no_load_optim = args.load, args.finetune, args.no_load_optim
            args.no_load_optim = True

            # Load pretrained checkpoint
            args.load = None
            args.finetune = True
            load_checkpoint(
                    model,
                    None,  # Don't load optimizer state
                    None,  # Don't load scheduler state
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=HAVE_FSDP2
                    and getattr(args, "use_torch_fsdp2", False)
                    and args.ckpt_format == "torch_dist",
                )
            ref_state_dict = {k: (v.cpu() if v is not None else v) for k, v in model[0].state_dict().items()}

            # Reload RL training checkpoint weights
            args.load = load
            args.finetune = finetune
            print_rank_0("> Reloading RL training checkpoint...")
            load_checkpoint(
                    model,
                    None,
                    None,
                    checkpointing_context=checkpointing_context,
                    skip_load_to_model_and_opt=HAVE_FSDP2
                    and getattr(args, "use_torch_fsdp2", False)
                    and args.ckpt_format == "torch_dist",
                )

            args.no_load_optim = no_load_optim

    lang_pgc = (
        pg_collection.get_language_model_collection()
        if isinstance(pg_collection, MultiModuleProcessGroupCollection)
        and pg_collection.has_language_model()
        else None
    )

    def _dp_world_size():
        # Full DP x gtp_remat degree (num_microbatches spans the full data-distribution axis).
        gtp_remat = args.gtp_weight_remat_size
        if lang_pgc is not None:
            return lang_pgc.dp.size() * gtp_remat
        if mpu.model_parallel_is_initialized():
            return mpu.get_data_parallel_world_size()
        # args.data_parallel_size is the language (llm) dp on all ranks (set in validate_args) and
        # excludes gtp_remat, so scale by gtp_remat to span the full data-distribution axis.
        return args.data_parallel_size * gtp_remat

    # IMPORTANT FIX: For RL training, reinitialize the microbatch calculator with the correct configuration
    if args.perform_rl_step:
        print_rank_0("> Reinitializing microbatch calculator for GRPO training...")
        from megatron.core.num_microbatches_calculator import (
            destroy_num_microbatches_calculator,
            init_num_microbatches_calculator)

        # First destroy the existing calculator
        destroy_num_microbatches_calculator()
        # Then initialize with the correct perform_rl_step=True context
        init_num_microbatches_calculator(
            rank=args.rank,
            global_batch_size=args.global_batch_size,
            micro_batch_size=args.micro_batch_size,
            data_parallel_size=_dp_world_size(),
            decrease_batch_size_if_needed=args.decrease_batch_size_if_needed,
            step_batch_size_schedule=args.step_batch_size_schedule,
            seq_length=args.seq_length,
        )
        print_rank_0(f"> GRPO training: num_microbatches set to {get_num_microbatches()}")

    energy_monitor = get_energy_monitor()
    one_logger = get_one_logger()

    if args.hybrid_context_parallel:
        train_data_iterator = iter(HybridCPDataLoaderWrapper(train_data_iterator, config))

    if args.run_workload_inspector_server:
        try:
            import threading

            from workload_inspector.utils.webserver import run_server

            threading.Thread(
                target=run_server, daemon=True, args=(torch.distributed.get_rank(),)
            ).start()
        except ModuleNotFoundError:
            print_rank_0("workload inspector module not found.")

    # Write args to tensorboard
    write_args_to_tensorboard()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    model_pg_collection = get_attr_wrapped_model(model[0], "pg_collection")

    # Tracking loss.
    total_loss_dict = {}

    # Iterations.
    iteration = args.iteration
    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != iteration:
        print_rank_0(f"Overwriting rerun_state_machine.current_iteration from "
                     f"{rerun_state_machine.current_iteration} to {iteration}...")
        rerun_state_machine.current_iteration = iteration

    # Track E2E metrics at the start of training.
    one_logger_utils.on_train_start(
        iteration=iteration,
        consumed_train_samples=args.consumed_train_samples,
        train_samples=args.train_samples,
        seq_length=args.seq_length,
        train_iters=args.train_iters,
        save=args.save,
        async_save=args.async_save,
        log_throughput=args.log_throughput,
        num_floating_point_operations_so_far=args.num_floating_point_operations_so_far,
    )

    num_floating_point_operations_so_far = args.num_floating_point_operations_so_far

    # Setup some training config params.
    config.grad_scale_func = optimizer.scale_loss if optimizer is not None else None
    config.timers = timers
    if isinstance(model[0], (megatron_FSDP, DDP)) and args.overlap_grad_reduce:
        assert config.no_sync_func is None, (
            'When overlap_grad_reduce is True, config.no_sync_func must be None; '
            'a custom no_sync_func is not supported when overlapping grad-reduce'
        )
        config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
        if len(model) == 1:
            config.no_sync_func = config.no_sync_func[0]
        if args.align_grad_reduce:
            config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
            if len(model) == 1:
                config.grad_sync_func = config.grad_sync_func[0]
    if args.overlap_param_gather and args.align_param_gather:
        config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
        if len(model) == 1:
            config.param_sync_func = config.param_sync_func[0]
    # Preserve a builder-installed finalize hook; only default it when unset.
    if config.finalize_model_grads_func is None:
        config.finalize_model_grads_func = finalize_model_grads

    if args.log_energy:
        energy_monitor.setup()
        energy_monitor.resume()

    timers('interval-time', log_level=0).start(barrier=True)
    print_datetime('before the start of training step')

    # GPU sniff test at start of training.
    if args.gpu_sniff_test_interval is not None:
        _run_gpu_sniff_test('before training')

    # Initialize router trace if requested.  The tracer attaches forward hooks
    # to all TopKRouter modules and writes one JSONL record per (iteration,
    # layer).  advance_step() is called at the end of each train_step().
    if getattr(args, 'moe_routing_trace_path', None):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        max_steps = getattr(args, 'moe_routing_trace_max_training_iters', None) or args.train_iters
        init_moe_router_tracer(
            output_dir=args.moe_routing_trace_path,
            max_steps=max_steps,
            rank=rank,
            training_mode=True,
            capture_hidden_states=getattr(args, 'moe_routing_trace_capture_hidden_states', False),
            capture_logits=getattr(args, 'moe_routing_trace_capture_logits', False),
            dump_router_weights=getattr(args, 'moe_routing_trace_dump_weights', False),
        )
        get_moe_router_tracer().register_hooks(model)

    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0
    is_first_iteration = True

    if args.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            args.manual_gc_interval >= 0
        ), 'Manual garbage collection interval should be larger than or equal to 0'
        gc.disable()
        gc.collect()

    # Singleton initialization of straggler detector.
    if args.log_straggler:
        global stimer
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = args.straggler_minmax_count
        stimer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not args.disable_straggler_on_startup,
            port=args.straggler_ctrlr_port,
        )
    num_floating_point_operations_since_last_log_event = 0.0

    num_microbatches = get_num_microbatches()
    eval_duration = 0.0
    eval_iterations = 0
    # Wrap forward_backward_func for Full iteration CUDA graph
    forward_backward_func = get_forward_backward_func(
        schedule_pg_collection=pg_collection
    )
    if args.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if args.moe_expert_rank_capacity_factor is not None:
        copy_main_params = args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config,
            copy_main_params,
            model,
            optimizer,
            forward_backward_func,
        )
    if args.optimizer_cuda_graph:
        optimizer.step = OptimizerCudaGraphWrapper(
            optimizer.step,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )

    def get_e2e_base_metrics():
        """Get base metrics values for one-logger to calculate E2E tracking metrics."""
        num_floating_point_operations_since_current_train_start = (
            num_floating_point_operations_so_far - args.num_floating_point_operations_so_far
        )
        return {
            'iteration': iteration,
            'train_duration': timers('interval-time').active_time(),
            'eval_duration': eval_duration,
            'eval_iterations': eval_iterations,
            'total_flops_since_current_train_start': num_floating_point_operations_since_current_train_start,
            'num_floating_point_operations_so_far': num_floating_point_operations_so_far,
            'consumed_train_samples': args.consumed_train_samples,
            'world_size': args.world_size,
            'seq_length': args.seq_length,
        }

    # Cache into one-logger for callback.
    if one_logger:
        with one_logger.get_context_manager():
            one_logger.store_set('get_e2e_base_metrics', get_e2e_base_metrics)

    prof = None
    nsys_nvtx_context = None # reference to context for nsys profiling, so it can be cleaned up
    if (
        args.profile
        and (len(args.profile_ranks) == 0 or
             torch.distributed.get_rank() in args.profile_ranks)
        and args.use_pytorch_profiler
    ):
        if args.pytorch_profiler_collect_chakra:
            et_dir = Path(f"{args.tensorboard_dir}/../chakra")
            et_dir.mkdir(parents=True, exist_ok=True)
            et = torch.profiler.ExecutionTraceObserver().register_callback(f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz")
        else:
            et = None
        def trace_handler(p):
            profile_dir = Path(f"{args.tensorboard_dir}/../torch_profile")
            profile_dir.mkdir(parents=True, exist_ok=True)
            p.export_chrome_trace(f"{profile_dir}/rank-{torch.distributed.get_rank()}.json.gz")
        prof = torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=max(args.profile_step_start - 1, 0),
                warmup=1 if args.profile_step_start > 0 else 0,
                active=args.profile_step_end - args.profile_step_start,
                repeat=1,
            ),
            on_trace_ready=trace_handler,
            record_shapes=args.pytorch_profiler_collect_shapes,
            with_stack=args.pytorch_profiler_collect_callstack,
            execution_trace_observer=et,
        )
        prof.start()

    start_iteration = iteration
    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False
    # Also, check weight hash across DP replicas to be very pedantic.
    if args.check_weight_hash_across_dp_replicas_interval is not None:
        assert check_param_hashes_across_dp_replicas(
            model, cross_check=True
        ), "Parameter hashes not matching across DP replicas"
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {iteration} iterations...")

    # Initialize CUDA Graphs helper.
    if args.cuda_graph_impl == "transformer_engine":
        cuda_graph_helper = TECudaGraphHelper(
            model=model,
            config=config,
            seq_length=args.seq_length,
            micro_batch_size=args.micro_batch_size,
            optimizers=[optimizer],
        )

    # A run restarted from the checkpoint its exit interval saved is already done: the exit check
    # only runs after a step, so it would otherwise train on to train_iters (a scheduler retry of a
    # job that failed after its final save resumed at 4800 with exit_interval 4800 and ran to 7629).
    if args.exit_interval and iteration > 0 and iteration % args.exit_interval == 0:
        print_rank_0(f'resumed at iteration {iteration}, a multiple of --exit-interval '
                     f'{args.exit_interval}: nothing to train')
        print_datetime(f'exiting program at iteration {iteration}')
        should_exit = True

    # Run training iterations till done.
    buffered_rollouts = None
    while iteration < args.train_iters and not should_exit:
        if (args.profile
            and (len(args.profile_ranks) == 0 or
                 torch.distributed.get_rank() in args.profile_ranks)):
            # Enable NVTX range when profiling starts and nvtx_ranges is set.
            if iteration == args.profile_step_start and args.nvtx_ranges:
                configure_nvtx_profiling(True)
            if args.use_pytorch_profiler:
                prof.step()
            elif iteration == args.profile_step_start:
                torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
                nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(record_shapes=args.record_shapes)
                nsys_nvtx_context.__enter__()

        ft_integration.on_checkpointing_start()
        maybe_finalize_async_save(blocking=False)
        ft_integration.on_checkpointing_end(is_async_finalization=True)
        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if args.distributed_timeout_seconds_after_init is not None and iteration == start_iteration+1:
            # TODO: some dynamic timeout setting is required
            # based on the iteration time considering interval-based steps (e.g. eval, checkpoint)
            # e.g. timeout for normal iterations vs timeout for iterations with checkpoint
            # this timeout is triggered when there's no collective communication
            # for the duration of timeout
            update_pg_timeout(timedelta(seconds=args.distributed_timeout_seconds_after_init))
        # Update number of microbatches first without consistency check to decide if a
        # checkpoint should be saved. If the number of microbatches is different
        # from the previous iteration, save a checkpoint. Then run consistency check
        # to make sure training configuration is still valid.
        # Standard microbatch update (sequence packing overrides this in rl_utils.py)
        update_num_microbatches(args.consumed_train_samples, consistency_check=False, verbose=True)
        # Skip automatic checkpoint on microbatch changes when sequence packing is active
        # as it intentionally reconfigures microbatches
        if get_num_microbatches() != num_microbatches and iteration != 0:
            if args.rl_use_sequence_packing:
                print_rank_0(
                    f"[Sequence Packing] Skipping automatic checkpoint at iteration {iteration} "
                    f"(microbatch change: {num_microbatches} -> {get_num_microbatches()})"
                )
            else:
                assert get_num_microbatches() > num_microbatches, (
                    f"Number of microbatches should not decrease; "
                    f"going from {num_microbatches} to {get_num_microbatches()}"
                )
                if args.save is not None:
                    save_checkpoint_and_time(
                        iteration,
                        model,
                        optimizer,
                        opt_param_scheduler,
                        num_floating_point_operations_so_far,
                        checkpointing_context,
                        train_data_iterator=train_data_iterator,
                    )
        num_microbatches = get_num_microbatches()
        update_num_microbatches(args.consumed_train_samples, consistency_check=True, verbose=True)

        # Capture CUDA Graphs.
        if (
            args.cuda_graph_impl == "transformer_engine"
            and not cuda_graph_helper.capture_finished()
            and iteration - start_iteration == args.cuda_graph_warmup_steps
        ):
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model, param_sync=False)
            cuda_graph_helper.create_cudagraphs()
            if args.cuda_graph_warmup_steps > 0 and should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                cuda_graph_helper.cuda_graph_set_manual_hooks()

        # Completely skip iteration if needed.
        if (iteration + 1) in args.iterations_to_skip:
            # Dummy train_step to fast forward train_data_iterator.
            dummy_train_step(train_data_iterator)
            if iteration == start_iteration:
                start_iteration = iteration + 1
            iteration += 1
            batch_size = (
                _dp_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            args.consumed_train_samples += batch_size
            args.skipped_train_samples += batch_size
            continue

        args.curr_iteration = iteration
        from megatron.core.quantization import int4_fake_quant

        int4_fake_quant.set_iteration(iteration)  # --qat-start-iter gate
        # For GRPO, we keep the data for a few epochs. DeepSeekMath paper calls this number $\mu$.
        # It is similar to a PPO epoch.

        if args.perform_rl_step:
            if optimizer is None:
                # Release stale CUDA cached memory before inference.
                torch.cuda.empty_cache()
            with torch.no_grad():
                train_data_iterator = rl_utils.get_grpo_data_iterator(
                    model, inference_model, optimizer, iteration, ref_state_dict,
                    grpo_iterations=args.grpo_iterations,
                    grpo_prompts_per_step=args.grpo_prompts_per_step,
                    grpo_group_size=args.grpo_group_size,
                    global_batch_size=args.global_batch_size,
                    sequence_packing=args.rl_use_sequence_packing,
                    buffered_rollouts=buffered_rollouts,
                    is_correction=args.rl_inference_logprobs_is_correction,
                    optimizer_is_on_cpu=args.rl_offload_optimizer_during_inference,
                )
                # Buffered rollouts are used as a state container for setups when
                # we use previously-generated data for an update.
                buffered_rollouts = train_data_iterator

        if args.skip_train:
            # RL inference-only mode: skip gradient updates, just collect rollouts.
            loss_dict = {}
            skipped_iter = 0
            should_checkpoint = False
            should_exit = False
            exit_code = 0
            grad_norm = 0.0
            num_zeros_in_grad = 0
            max_attention_logit = None
        else:
            ft_integration.on_training_step_start()
            # Architecture diagnostics are recorded on the steps training_log reports; under
            # CUDA graphs on every step (graph mode: a replayed graph runs no Python, so the
            # graphed layers accumulate into static buffers, reported as interval means).
            graphed = getattr(args, "cuda_graph_impl", "none") != "none"
            arch_metrics.set_graph_mode(bool(args.arch_metrics_interval) and graphed)
            arch_metrics.set_active(
                bool(args.arch_metrics_interval)
                and (graphed or (iteration + 1) % args.arch_metrics_interval == 0)
            )
            (
                loss_dict,
                skipped_iter,
                should_checkpoint,
                should_exit,
                exit_code,
                grad_norm,
                num_zeros_in_grad,
                max_attention_logit,
            ) = train_step(
                forward_step_func, train_data_iterator, model, optimizer, opt_param_scheduler, config, forward_backward_func, iteration=iteration,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )
            arch_metrics.set_active(False)
            # TE inspect: reduce and flush the per-step feature buffers.
            te_debug_step()
            ft_integration.on_training_step_end()
            if _maybe_raise_workload_exception is not None and iteration != start_iteration:
                _maybe_raise_workload_exception()
            # Fault delay timing can start at the end of iteration N. Self-firing faults
            # (signals, GIL, GPU) may then manifest in iteration N or N+1 depending on the
            # configured delay; workload-exception faults manifest on a later poll.
            if _maybe_raise_workload_exception is not None and should_setup_fault_injection_at_iteration(
                fault_injector_config, iteration
            ):
                setup_fault_injection(fault_injector_config)
        if should_checkpoint:
            save_checkpoint_and_time(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpointing_context,
                train_data_iterator=train_data_iterator,
            )
        if should_exit:
            break

        # Enable forward pre-hooks after first set of forward and backward passes.
        # When running in fp16, skip all NaN iterations until steady-state loss scaling value
        # is reached.
        if iteration == start_iteration:
            if skipped_iter:
                # Only enable forward pre-hook after a training step has successfully run. Relevant
                # for fp16 codepath where first XX iterations are skipped until steady-state loss
                # scale value is reached.
                start_iteration = iteration + 1
            else:
                # Enable forward pre-hook after training step has successfully run. All subsequent
                # forward passes will use the forward pre-hook / `param_sync_func` in
                # `forward_backward_func`.
                if should_disable_forward_pre_hook(args):
                    enable_forward_pre_hook(model)
                    config.param_sync_func = param_sync_func
                    pre_hook_enabled = True
                    # Set the manual hooks here since it's not set right after the capturing.
                    if (
                        args.cuda_graph_impl == "transformer_engine"
                        and args.cuda_graph_warmup_steps == 0
                    ):
                        assert (
                            cuda_graph_helper.capture_finished()
                        ), "CUDA Graph capture should have been finished."
                        cuda_graph_helper.cuda_graph_set_manual_hooks()

        iteration += 1
        if getattr(args, 'weight_avg_shape', None):  # OELLM online weight averaging (weight_averaging.py)
            from megatron.training.weight_averaging import get_weight_averager

            get_weight_averager().maybe_update(iteration)

        # If requested, manually register FSDP communication buffers after a short warmup.
        if (
            getattr(args, "fsdp_manual_registration", False)
            and getattr(args, "nccl_ub", False)
            and getattr(args, "use_megatron_fsdp", False)
            and iteration ==  start_iteration + 1
        ):
            for model_chunk in model:
                if isinstance(model_chunk, megatron_FSDP) and getattr(
                    model_chunk.ddp_config, "fsdp_manual_registration", False
                ):
                    param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                    if param_and_grad_buffer is not None:
                        param_and_grad_buffer.manual_buffer_registration()

        if args.perform_rl_step and args.rl_use_sequence_packing:
            iteration_sequences = rl_utils.get_iteration_sequence_count(args)
            # Track bins separately for packed mode
            bin_count = (
                _dp_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            args.consumed_train_bins += bin_count
        else:
            batch_size = (
                _dp_world_size() * args.micro_batch_size * get_num_microbatches()
            )
            iteration_sequences = batch_size

        # Update consumed samples (always means sequences now)
        args.consumed_train_samples += iteration_sequences

        # Use iteration_sequences as batch_size for floating point operations
        batch_size = iteration_sequences

        num_skipped_samples_in_batch = (
            get_current_global_batch_size() - get_current_running_global_batch_size()
        )
        if args.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        args.skipped_train_samples += num_skipped_samples_in_batch
        # Drain the per-iteration packed-sequence stats so the FLOPs computation
        # reflects THD per-chunk causal attention AND excludes padding tokens
        # from token-linear work. Returns ``(None, None)`` for unpacked BSHD
        # runs (no collective issued), letting ``num_floating_point_operations``
        # fall back to its closed-form defaults.
        total_real_tokens_in_batch, seqlen_squared_sum_in_batch = (
            consume_seqlen_stats_in_iteration()
        )
        # OELLM PATCH: an independent count of the same tokens, so a wrong dedup factor
        # surfaces at iteration 1 instead of needing an A/B against an unpacked control.
        check_seqlen_stats_token_count(total_real_tokens_in_batch, batch_size, args)
        num_floating_point_operations_in_batch = num_floating_point_operations(
            args,
            batch_size,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
        )
        num_floating_point_operations_so_far += num_floating_point_operations_in_batch
        num_floating_point_operations_since_last_log_event += num_floating_point_operations_in_batch

        # Logging.
        if optimizer is not None and not optimizer.is_stub_optimizer:
            loss_scale = optimizer.get_loss_scale().item()
        else:
            loss_scale = 1.0
        params_norm = None

        if args.log_params_norm and _params_norm_and_zeros_step(args, iteration):
            params_norm = calc_params_l2_norm(model)
        if optimizer is not None:
            learning_rate = get_canonical_lr_for_logging(optimizer.param_groups)
        else:
            learning_rate = None
        report_memory_flag = training_log(
            loss_dict,
            total_loss_dict,
            learning_rate,
            iteration,
            loss_scale,
            report_memory_flag,
            skipped_iter,
            grad_norm,
            params_norm,
            num_zeros_in_grad,
            max_attention_logit,
            pg_collection=model_pg_collection,
            is_first_iteration=is_first_iteration,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
        )
        is_first_iteration = False

        # Evaluation.
        if args.eval_interval and iteration % args.eval_interval == 0 and args.do_valid \
                and (args.start_eval_at_iter is None or iteration >= args.start_eval_at_iter):
            if args.log_energy:
                energy_monitor.pause()
            timers('interval-time').stop()
            if should_disable_forward_pre_hook(args):
                disable_forward_pre_hook(model, optimizer=optimizer)
                pre_hook_enabled = False
            if args.manual_gc and args.manual_gc_eval:
                # Collect all objects.
                gc.collect()
            prefix = f'iteration {iteration}'
            timers('eval-time', log_level=0).start(barrier=True)
            if args.perform_rl_step:
                rl_eval_model = model
                rl_training_model = None
                # If separate inference and training models, swap training weights
                # back to the inference model for RL evaluation.
                if inference_model is not None:
                    inf_core = unwrap_model(inference_model[0])
                    rl_utils._maybe_prefetch_separate_inference_model_weights(
                        inf_core, to_cpu=False
                    )
                    swap_model_weights(model, inference_model, args.refit_method)
                    rl_eval_model = inference_model
                    rl_training_model = model
                rl_utils.evaluate_and_print_results_rl(
                    valid_data_iterator,
                    rl_eval_model,
                    optimizer,
                    iteration,
                    write_to_tensorboard=True,
                    training_model=rl_training_model,
                )
            else:
                evaluate_and_print_results(prefix, forward_step_func,
                                       valid_data_iterator, model,
                                       iteration, process_non_loss_data_func,
                                       config, verbose=False, write_to_tensorboard=True,
                                       non_loss_data_func=non_loss_data_func,
                                       pg_collection=pg_collection,
                                       p2p_communicator=p2p_communicator)

            eval_duration += timers('eval-time').elapsed()
            eval_iterations += sum(args.eval_iters) if isinstance(args.eval_iters, list) else args.eval_iters
            timers('eval-time').stop()
            one_logger_utils.track_e2e_metrics()

            if args.manual_gc and args.manual_gc_eval:
                # Collect only the objects created and used in evaluation.
                gc.collect(generation=0)
            # Return evaluation's host memory before training (and a checkpoint save, which follows
            # an evaluation at a common interval) needs it: a full collection, then glibc's freed
            # heap back to the OS. MEGATRON_MALLOC_TRIM=0 skips it.
            if os.environ.get("MEGATRON_MALLOC_TRIM", "1") == "1":
                gc.collect()
                _malloc_trim(f"after the evaluation at iteration {iteration}")
            if should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers('interval-time', log_level=0).start(barrier=True)
            if args.log_energy:
                energy_monitor.resume()
            if args.num_experts is not None:
                get_moe_metrics_tracker().clear()

        # Miscellaneous post-training-step functions (e.g., FT heartbeats, GC).
        # Some of these only happen at specific iterations. Capture updated FLOPs accumulator
        # (it is reset inside the callback after logging).
        num_floating_point_operations_since_last_log_event = post_training_step_callbacks(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            prof,
            num_floating_point_operations_since_last_log_event,
            nsys_nvtx_context,
        )

        # Checkpoint and decide whether to exit.
        should_exit = checkpoint_and_decide_exit(
            model,
            optimizer,
            opt_param_scheduler,
            iteration,
            num_floating_point_operations_so_far,
            checkpointing_context,
            train_data_iterator,
        )
        if should_exit:
            break

    # Early-exit paths (exit-duration / exit-interval / signal handler) sys.exit()
    # below before the normal-path logging, so record the train-loop finish time here.
    if should_exit:
        one_logger and one_logger.log_metrics(
            {'app_train_loop_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )

    # Destroy CUDA Graphs.
    if args.cuda_graph_impl == "transformer_engine" and cuda_graph_helper.graphs_created():
        cuda_graph_helper.delete_cuda_graphs()

    # Call OptimizerCudaGraph destructor to destroy optimizer CUDA graph
    if args.optimizer_cuda_graph:
        del optimizer.step

    one_logger_utils.track_e2e_metrics()

    # Flush TensorBoard, WandB writers and one-logger.
    writer = get_tensorboard_writer()
    if writer:
        writer.flush()

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model, optimizer=optimizer)

    ft_integration.on_checkpointing_start()
    # This will finalize all unfinalized async request and terminate
    # a persistent async worker if persistent ckpt worker is enabled
    maybe_finalize_async_save(blocking=True, terminate=True)
    ft_integration.on_checkpointing_end(is_async_finalization=True)

    if args.log_energy:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1e6:.3f} MJ")
        energy_monitor.shutdown()

    # Shutdown RL profiler and export summary
    if args.rl_profile:
        shutdown_rl_profiler()

    # If any exit conditions (signal handler, duration, iterations) have been reached, exit.
    if should_exit:
        # Deregister NCCL user-buffer memory pools before exit.
        # Without this, ProcessGroupNCCL's destructor calls abort() which uses
        # ncclCommDeregister on handles created by ncclCommWindowRegister,
        # causing "NCCL WARN Deregister: Could not find handle" and a crash.
        torch.distributed.barrier()
        for model_module in model:
            if isinstance(model_module, DDP):
                for buf in model_module.buffers + model_module.expert_parallel_buffers:
                    if getattr(buf, 'nccl_mem_pool', None) is not None:
                        nccl_allocator.deregister_mem_pool(buf.nccl_mem_pool, buf.data_parallel_group)
        one_logger and one_logger.log_metrics(
            {'app_finish_time': one_logger_utils.get_timestamp_in_ms()}
        )
        wandb_writer = get_wandb_writer()
        if wandb_writer:
            wandb_writer.finish()
        ft_integration.shutdown()
        one_logger_utils.finish()
        if args.perform_rl_step:
            rl_utils.rl_inference_interface_shutdown()
        sys.exit(exit_code)

    return iteration, num_floating_point_operations_so_far


def evaluate(*args_, **kwargs_):
    """Evaluation, at --valid-seq-length when it is set: args.seq_length is the evaluation's sequence length
    while it runs (batch shapes, pipeline tensors, packed-document metadata read it), then restored."""
    args = get_args()
    valid_seq_length = getattr(args, '_eval_set_seq_length', None) or getattr(args, 'valid_seq_length', None)
    if not valid_seq_length or valid_seq_length == args.seq_length:
        return _evaluate(*args_, **kwargs_)
    train_seq_length = args.seq_length
    args.seq_length = valid_seq_length
    try:
        return _evaluate(*args_, **kwargs_)
    finally:
        args.seq_length = train_seq_length


def _evaluate(
    forward_step_func,
    data_iterator,
    model,
    process_non_loss_data_func,
    config,
    verbose=False,
    non_loss_data_func=None,
    eval_iters=None,
    pg_collection=None,
    p2p_communicator=None,
):
    """Evaluation."""
    args = get_args()
    timers = get_timers()

    timers('evaluate', log_level=0).start(barrier=True)

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    # Disable result validation during evaluation
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    total_loss_dict = {}

    # make validation batch size independent from training batch size
    eval_batch_size = args.eval_global_batch_size
    eval_micro_batch_size = args.eval_micro_batch_size
    # data_parallel_size excludes the GTP-remat axis (it's folded into total_model_size at
    # arguments.py:446); each gtp-remat peer consumes a distinct microbatch, so include it in the
    # global sample breadth we divide out to recover the microbatch count.
    eval_num_microbatches = eval_batch_size // (
        eval_micro_batch_size * args.data_parallel_size * args.gtp_weight_remat_size
    )
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    # Reductions source per-rank groups from the model (encoder rank -> encoder groups).
    eval_pgc = get_attr_wrapped_model(model[0], "pg_collection")
    if eval_pgc is None:
        eval_pgc = ProcessGroupCollection.use_mpu_process_groups()
    if args.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )
    # Wrap forward_backward_func for overflow handling with moe_expert_rank_capacity_factor
    if args.moe_expert_rank_capacity_factor is not None:
        copy_main_params = args.reuse_grad_buf_for_mxfp8_param_ag and args.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            config,
            copy_main_params,
            model,
            None,
            forward_backward_func,
        )

    if has_nvidia_modelopt and getattr(args, "modelopt_enabled", False):
        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
            model,
            seq_length=args.seq_length,
            micro_batch_size=eval_micro_batch_size,
            decoder_seq_length=args.decoder_seq_length,
        )
    else:
        adjust_tensor_shapes_fn = None

    if eval_iters is None:
        eval_iters = args.eval_iters

    with torch.no_grad():
        iteration = 0
        if verbose:
            print_rank_0(f'Evaluating on {eval_iters * eval_batch_size} samples')
        while iteration < eval_iters:
            iteration += 1
            if verbose:
                print_rank_0(f'Evaluating iter {iteration}/{eval_iters}')

            # Don't care about timing during evaluation
            config.timers = None
            ft_integration.on_eval_step_start()
            # OELLM PATCH: same prefetch as train_step -- without it get_batch pops an empty
            # stash on the first validation microbatch.
            maybe_prefetch_cu_seqlens(args, data_iterator, eval_num_microbatches)
            eval_pipeline_seq_length, eval_pipeline_mbs = get_pipeline_tensor_shapes(
                args, eval_micro_batch_size
            )
            loss_dicts = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=eval_pipeline_seq_length,
                micro_batch_size=eval_pipeline_mbs,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )
            ft_integration.on_eval_step_end()
            config.timers = get_timers()

            # Empty unused memory
            if args.empty_unused_memory_level >= 1:
                torch.cuda.empty_cache()

            if is_pp_last_stage(eval_pgc.pp) and loss_dicts:
                # Reduce across processes.
                for key in loss_dicts[0].keys():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = torch.tensor([0.0, 0.0], dtype=torch.float, device='cuda')
                    val = [x[key].view(-1) for x in loss_dicts]

                    if val[0].numel() == 2:
                        if args.sft:
                            # normalize over micro batch instead of global
                            val = torch.vstack(val)
                            val = val[:, 0] / val[:, 1].clamp(min=1)
                            val = val.mean()
                            torch.distributed.all_reduce(val, group=eval_pgc.dp_cp)
                            val /= torch.distributed.get_world_size(group=eval_pgc.dp_cp)
                            total_loss_dict[key][0] += val
                            total_loss_dict[key][1] += 1
                        else :
                            val = torch.vstack(val).sum(dim=0)
                            torch.distributed.all_reduce(val, group=eval_pgc.dp_cp)
                            total_loss_dict[key] += val
                    elif val[0].numel() == 1:
                        val = torch.cat(val).sum()
                        total_loss_dict[key][0] += val
                        total_loss_dict[key][1] += len(loss_dicts)
                    else:
                        raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")

            args.consumed_valid_samples += eval_batch_size

            if args.exit_duration_in_mins:
                train_time = (time.time() - _TRAIN_START_TIME) / 60.0
                done_cuda = torch.tensor(
                    [train_time > args.exit_duration_in_mins], dtype=torch.int, device='cuda'
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    rerun_state_machine.set_mode(rerun_mode)
                    print_rank_0('Exiting during evaluation, timelimit reached')
                    return None, None, True

            # OELLM PATCH: validation drives the same forward_step, so it accumulates into
            # the packed-sequence stats -- but only the training loop consumes them. Drop
            # them here, or the next training iteration reports its FLOPs with the
            # validation microbatches folded in. Per eval STEP rather than once at the end,
            # so a mid-loop `return` leaves at most one step's worth behind; the only such
            # return is the timelimit exit, which stops training anyway.
            reset_seqlen_stats()

        collected_non_loss_data = None
        if non_loss_data_func is not None:
            collected_non_loss_data = non_loss_data_func(model)
        elif process_non_loss_data_func is not None and is_last_rank():
            # OELLM PATCH: this drives the schedule too, so it needs its own prefetch and the
            # same folded p2p shapes.
            maybe_prefetch_cu_seqlens(args, data_iterator, eval_num_microbatches)
            nld_seq_length, nld_micro_batch_size = get_pipeline_tensor_shapes(
                args, eval_micro_batch_size
            )
            collected_non_loss_data = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=nld_seq_length,
                micro_batch_size=nld_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                collect_non_loss_data=True,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    for key in total_loss_dict:
        numerator, denominator = total_loss_dict[key]
        total_loss_dict[key] = numerator / denominator

    timers('evaluate').stop()
    timers.log(['evaluate'])

    rerun_state_machine.set_mode(rerun_mode)

    return total_loss_dict, collected_non_loss_data, False


def evaluate_and_print_results(
    prefix,
    forward_step_func,
    data_iterator,
    model,
    iteration,
    process_non_loss_data_func,
    config,
    verbose=False,
    write_to_tensorboard=True,
    non_loss_data_func=None,
    pg_collection=None,
    p2p_communicator=None,
):
    """Helper function to evaluate and dump results on screen."""
    args = get_args()
    # Host-RAM release before validation (--gc-before-val): the eval forward allocates on top of the
    # training footprint. AFTER args = get_args(): using args before that assignment made it a local
    # referenced before assignment, which killed the run at its first validation (pjob .2502,
    # UnboundLocalError, rc=143, 2026-11-25).
    if getattr(args, 'gc_before_val', False):
        print_rank_0(host_gc.gc_and_trim('before_val'))

    if write_to_tensorboard:
        writer = get_tensorboard_writer()
    else:
        writer = None

    wandb_writer = get_wandb_writer()

    data_iterators = data_iterator if args.multiple_validation_sets else [data_iterator]

    if not args.multiple_validation_sets:
        eval_iters = [args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.full_validation:
        assert len(eval_iters) == len(data_iterators)

        # with full validation we need to distribute eval_iters to all ranks
        if mpu.get_tensor_model_parallel_rank() == 0:
            # the list form: args.eval_iters is a bare int with a single validation set, whose
            # 0-d tensor came back from .tolist() as an int and failed at eval_iters[0] below
            eval_iters = torch.tensor(eval_iters, dtype=torch.long, device='cuda')
        else:
            eval_iters = torch.tensor([0] * len(eval_iters), dtype=torch.long, device='cuda')
        torch.distributed.broadcast(eval_iters, 0)
        eval_iters = eval_iters.tolist()
        args.eval_iters = eval_iters[0] if not args.multiple_validation_sets else eval_iters
    elif not args.multiple_validation_sets:
        eval_iters = [args.eval_iters]
    else:
        eval_iters = args.eval_iters

    if args.validation_set_names:
        assert args.multiple_validation_sets, \
            "--validation-set-names requires --multiple-validation-sets"
        assert len(args.validation_set_names) == len(data_iterators), \
            f"Number of --validation-set-names ({len(args.validation_set_names)}) must match " \
            f"the number of validation datasets ({len(data_iterators)})"

    for index, (iterator, iterations) in enumerate(zip(data_iterators, eval_iters)):
        suffix = ""
        if args.multiple_validation_sets:
            if args.validation_set_names:
                suffix = f"-{args.validation_set_names[index]}"
            else:
                suffix = f"-{index}"
        # --fixed-valid-seq-lengths: this set's sequence length (evaluate() runs at it)
        lengths = getattr(args, 'fixed_valid_seq_lengths', None)
        args._eval_set_seq_length = lengths[index] if lengths else None
        total_loss_dict, collected_non_loss_data, timelimit = evaluate(
            forward_step_func,
            iterator,
            model,
            process_non_loss_data_func,
            config,
            verbose,
            non_loss_data_func,
            eval_iters=iterations,
            pg_collection=pg_collection,
            p2p_communicator=p2p_communicator,
        )
        # Timelimit hit during evaluation
        if timelimit:
            _release_valid_iterator(iterator)
            return
        if args.moe_masked_layer_validation:
            run_masked_layer_validation(
                forward_step_func,
                iterator,
                model,
                config,
                iteration,
                writer=writer,
                wandb_writer=wandb_writer,
                pg_collection=pg_collection,
                p2p_communicator=p2p_communicator,
            )
        # full validation: this set's loader workers exit now (one set's pool alive at a time)
        _release_valid_iterator(iterator)
        string = f' validation{suffix} loss at {prefix} | '
        for key in total_loss_dict:
            string += '{} value: {:.6E} | '.format(key, total_loss_dict[key].item())
            ppl = math.exp(min(20, total_loss_dict[key].item()))
            string += '{} PPL: {:.6E} | '.format(key, ppl)
            if writer:
                writer.add_scalar('{} validation{}'.format(key, suffix), total_loss_dict[key].item(), iteration)
                writer.add_scalar(
                    '{} validation{} vs samples'.format(key, suffix),
                    total_loss_dict[key].item(),
                    args.consumed_train_samples,
                )
                if args.log_validation_ppl_to_tensorboard:
                    writer.add_scalar('{} validation{} ppl'.format(key, suffix), ppl, iteration)
                    writer.add_scalar(
                        '{} validation{} ppl vs samples'.format(key, suffix), ppl, args.consumed_train_samples
                    )
            # Log validation metrics to W&B independently of the tensorboard
            # writer: eval-only (skip_train) runs pass write_to_tensorboard=False
            # -> writer=None, so nesting this under `if writer:` dropped all W&B
            # val logging for eval-only jobs. Also record PPL.
            if wandb_writer and is_last_rank():
                wandb_writer.log(
                    {'{} validation{}'.format(key, suffix): total_loss_dict[key].item(),
                     '{} validation{} ppl'.format(key, suffix): ppl}, iteration
                )

        if process_non_loss_data_func is not None and writer and is_last_rank():
            process_non_loss_data_func(collected_non_loss_data, iteration, writer)

        length = len(string) + 1
        print_rank_last('-' * length)
        print_rank_last(string)
        print_rank_last('-' * length)


class _FullValidationIterator:
    """Full validation (--full-validation): every evaluation pass reads its set from the start, and
    release() shuts the loader's workers down after the pass. Persistent workers otherwise stay alive
    from the first validation on -- a pool per fixed validation set (7) on top of the training
    loader's, per rank -- and held ~120 GB more host memory per node; the checkpoint save that
    followed the step-6000 validation then took down a 256-node run (2026-11-04, v4_2ph: the
    rendezvous store on rank 0's node stopped answering; a save without the validation passed).
    MEGATRON_VALID_RELEASE_WORKERS=0: the previous cyclic iterator (persistent workers)."""

    def __init__(self, dataloader):
        self.dataloader = dataloader
        self._it = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._it is None:
            self._it = iter(self.dataloader)
        try:
            return next(self._it)
        except StopIteration:
            # a rank with fewer samples than the longest (eval_iters is the max over DP ranks) wraps
            self._it = iter(self.dataloader)
            try:
                return next(self._it)
            except StopIteration:
                raise RuntimeError("full validation: the validation dataloader produced no data")

    def release(self):
        """Shut the loader's workers down (the next pass starts the set and its workers anew)."""
        it, self._it = self._it, None
        if it is None:
            return
        shutdown = getattr(it, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()
        if getattr(self.dataloader, "_iterator", None) is it:
            # persistent workers: the DataLoader caches its iterator; a fresh one starts new workers
            self.dataloader._iterator = None


def _release_valid_iterator(iterator):
    """release() a full-validation iterator (also under its RerunDataIterator wrapper)."""
    inner = getattr(iterator, "iterable", iterator)
    release = getattr(inner, "release", None)
    if release is not None:
        release()


def cyclic_iter(iterable):
    while True:
        iterator = iter(iterable)
        count = 0
        for x in iterator:
            count += 1
            yield x
        if count == 0:
            # No data was yielded, the iterable is empty
            raise RuntimeError(
                "cyclic_iter: iterable produced no data. "
                "This may indicate the validation dataloader is empty or eval_iters is incorrectly set. "
                "Check that your validation dataset has data and that the dataloader is properly configured."
            )


def phase_location_iteration(args, consumed_samples=None):
    """The iteration that locates the current phase (--phase-transition-iterations): this run's
    iteration, or -- with --phase-start-iteration -- the REFERENCE run's iteration at this run's data
    position, phase start + (consumed samples - --phase-start-consumed-samples) // reference global batch
    size. A run at another global batch size than the reference run's (small-batch arms from a main-run
    checkpoint) counts iterations at another rate, so its own iteration would cross the reference run's
    next phase boundary (exit, the next phase's dataset) long before its data does."""
    start = getattr(args, 'phase_start_iteration', None)
    if start is None:
        return args.iteration
    consumed = args.consumed_train_samples if consumed_samples is None else consumed_samples
    ref_gbs = getattr(args, 'data_sampler_reference_global_batch_size', None) or args.global_batch_size
    return start + (consumed - args.phase_start_consumed_samples) // ref_gbs


def phase_transition_reached(args, iteration):
    """Whether the step that ended at ``iteration`` reached a phase transition (exit + save): this
    run's iteration is one of --phase-transition-iterations, or -- with --phase-start-iteration -- the
    data position reached the reference run's next phase boundary (a whole reference step)."""
    if not args.phase_transition_iterations:
        return False
    start = getattr(args, 'phase_start_iteration', None)
    if start is None:
        return iteration in args.phase_transition_iterations
    ref_gbs = getattr(args, 'data_sampler_reference_global_batch_size', None) or args.global_batch_size
    pos = args.consumed_train_samples - args.phase_start_consumed_samples
    ref_it = start + pos // ref_gbs
    return pos % ref_gbs == 0 and ref_it > start and ref_it in args.phase_transition_iterations


def _phase_iteration_bounds(args):
    """(first, end) iteration of the phase the run lies in (--phase-transition-iterations; located by
    phase_location_iteration)."""
    it = phase_location_iteration(args)
    bounds = [0, *args.phase_transition_iterations, args.train_iters]
    first = max(t for t in bounds[:-1] if t <= it)
    end = min(t for t in bounds[1:] if t > it) if it < args.train_iters else args.train_iters
    return first, end


def _phase_eval_points(args, first, end):
    """Evaluations a variable-batch phase [first, end) runs: one per eval_interval multiple in
    (first, end], plus the one at the phase's exit, from start_eval_at_iter on."""
    start = max(first, args.start_eval_at_iter or 0)
    if start >= end:
        return 0
    return end // args.eval_interval - start // args.eval_interval + 1


def get_train_valid_test_num_samples():
    """Train/valid/test num samples."""

    args = get_args()

    # Number of train/valid/test samples.
    # --data-sampler-reference-global-batch-size: the training dataset is the reference run's (its index,
    # cache entry and sample order), sized at the reference batch -- a smaller actual batch reads a slice
    # of it (data_samplers.MegatronPretrainingReferenceLayoutSampler)
    data_batch = getattr(args, 'data_sampler_reference_global_batch_size', None) or args.global_batch_size
    if args.train_samples:
        train_samples = args.train_samples
    else:
        train_samples = args.train_iters * data_batch
    if args.full_validation:
        eval_samples = None
    else:
        if args.skip_train:
            eval_iters = args.eval_iters
        elif args.phase_transition_iterations and getattr(args, 'phase_transition_variable_batch', False):
            # every phase has its own stage data and global batch size: size the validation index for
            # this phase's evaluations, not the whole run's at this phase's batch size (at constant
            # tokens per step that is ~80B tokens of validation in every phase -- a 4k phase's
            # 0.2 % split repeated over many epochs, an index build of hours)
            assert args.train_iters is not None
            eval_iters = _phase_eval_points(args, *_phase_iteration_bounds(args)) * args.eval_iters
        else:
            assert args.train_iters is not None
            total_eval_points = args.train_iters // args.eval_interval + 1
            if args.start_eval_at_iter is not None:
                skipped_eval_points = args.start_eval_at_iter // args.eval_interval
                total_eval_points = max(0, total_eval_points - skipped_eval_points)
            eval_iters = total_eval_points * args.eval_iters
        eval_samples = eval_iters * getattr(args, 'eval_global_batch_size', args.global_batch_size)
    test_samples = args.eval_iters * getattr(args, 'eval_global_batch_size', args.global_batch_size)

    # Get train_samples in current phase.
    if args.phase_transition_iterations:
        # train_samples (not args.train_samples): None for iteration-based training (--train-iters)
        phase_transition_samples = [0] + [t * data_batch for t in args.phase_transition_iterations] + [train_samples]
        # the phase of the data position (--phase-start-iteration), not of this run's iteration counter
        current_sample = phase_location_iteration(args) * data_batch
        last_transition_sample = max(s for s in phase_transition_samples if s <= current_sample)
        next_transition_sample = min(s for s in phase_transition_samples if s > current_sample)
        train_samples_in_current_phase = next_transition_sample - last_transition_sample
    else:
        train_samples_in_current_phase = train_samples

    return (train_samples_in_current_phase, eval_samples, test_samples)


def build_train_valid_test_datasets(build_train_valid_test_datasets_provider, train_valid_test_num_samples=None):
    """Build pretraining datasets."""
    if train_valid_test_num_samples is None:
        train_valid_test_num_samples = get_train_valid_test_num_samples()
    print_rank_0(' > datasets target sizes (minimum size):')
    print_rank_0('    train:      {}'.format(train_valid_test_num_samples[0]))
    print_rank_0('    validation: {}'.format(train_valid_test_num_samples[1]))
    print_rank_0('    test:       {}'.format(train_valid_test_num_samples[2]))
    return build_train_valid_test_datasets_provider(train_valid_test_num_samples)


def consumed_train_samples_in_phase(args):
    """The training data position (samples) inside the current phase (--phase-transition-iterations):
    (iteration - phase start) x global batch size, or -- with --phase-start-consumed-samples -- the
    checkpoint's consumed samples minus the phase's start, which stays right across a change of the
    global batch size inside the phase (small-batch arms from a main-run checkpoint, and back)."""
    if not args.phase_transition_iterations:
        return args.consumed_train_samples
    phase_start = getattr(args, 'phase_start_consumed_samples', None)
    if phase_start is not None:
        assert args.consumed_train_samples >= phase_start, (
            f'--phase-start-consumed-samples {phase_start} is above the consumed samples '
            f'{args.consumed_train_samples}'
        )
    location = phase_location_iteration(args)
    last_transition = max(
        iteration for iteration in (0, *args.phase_transition_iterations) if iteration <= location
    )
    by_iteration = (args.iteration - last_transition) * args.global_batch_size
    if phase_start is None:
        return by_iteration
    by_samples = args.consumed_train_samples - phase_start
    print_rank_0(
        f'> phase data position from consumed samples: {args.consumed_train_samples} - '
        f'{phase_start} = {by_samples} (iteration-based: {by_iteration})'
    )
    start_it = getattr(args, 'phase_start_iteration', None)
    if start_it is not None:
        print_rank_0(
            f'> phase located by the data position: reference iteration {location} '
            f'(this run: {args.iteration}), phase start {start_it}'
        )
        assert last_transition == start_it, (
            f'the data position (reference iteration {location}) is past the phase that starts at '
            f'--phase-start-iteration {start_it}: a new phase needs its own --phase-start-* values'
        )
    assert args.iteration <= last_transition or by_samples > 0, (
        'the checkpoint is inside the phase but consumed no sample of it: wrong '
        '--phase-start-consumed-samples?'
    )
    return by_samples


def build_train_valid_test_data_loaders(build_train_valid_test_datasets_provider):
    """Build pretraining data loaders."""

    args = get_args()

    # Diagnostics-only override (--diag-consumed-train-samples): run the loaded
    # weights on the batches of a different position of the data stream.
    if getattr(args, "diag_consumed_train_samples", None) is not None:
        print_rank_0(
            f"> DIAGNOSTICS: positioning the train dataloader at consumed_train_samples="
            f"{args.diag_consumed_train_samples} instead of the checkpoint's "
            f"{args.consumed_train_samples}"
        )
        args.consumed_train_samples = int(args.diag_consumed_train_samples)

    (train_dataloader, valid_dataloaders, test_dataloader) = (None, None, None)
    data_times = [0.0, 0.0]  # datasets, data loaders (MEGATRON_DEBUG_INIT_TIMING)

    print_rank_0('> building train, validation, and test datasets ...')

    # Backward compatibility, assume fixed batch size.
    if args.iteration > 0 and args.consumed_train_samples == 0:
        assert (
            args.train_samples is None
        ), 'Only backward compatiblity support for iteration-based training'

        args.consumed_train_samples = args.iteration * args.global_batch_size
    if args.iteration > 0 and args.consumed_valid_samples == 0:
        if args.train_samples is None:
            effective_start = args.start_eval_at_iter if args.start_eval_at_iter is not None else 0
            skipped_intervals = effective_start // args.eval_interval
            args.consumed_valid_samples = (
                max(0, args.iteration // args.eval_interval - skipped_intervals)
                * args.eval_iters
                * getattr(args, 'eval_global_batch_size', args.global_batch_size)
            )

    # Variable-batch phases: the validation dataset is this phase's (see
    # get_train_valid_test_num_samples), so its loader starts at the phase's own evaluations.
    consumed_valid_samples = args.consumed_valid_samples
    if args.phase_transition_iterations and getattr(args, 'phase_transition_variable_batch', False):
        first, _ = _phase_iteration_bounds(args)
        done = _phase_eval_points(args, first, args.iteration) - 1 if args.iteration > first else 0
        consumed_valid_samples = (
            max(0, done) * args.eval_iters
            * getattr(args, 'eval_global_batch_size', args.global_batch_size)
        )

    # Get consumed train samples in this phase.
    consumed_train_samples_in_current_phase = consumed_train_samples_in_phase(args)

    # Rely on distributed-aware core datasets, temporary
    is_distributed = getattr(build_train_valid_test_datasets_provider, "is_distributed", False)

    # Construct the data pipeline
    if is_distributed or mpu.get_tensor_model_parallel_rank() == 0:

        # Build datasets and dataloders.
        if args.perform_rl_step:
            # we don't need to build any dataloaders for RL training
            train_dataloader = None
            valid_dataloaders = None
            test_dataloader = None
            do_train = (args.train_iters or 0) > 0
            do_valid = (args.full_validation or args.eval_iters > 0)
            do_test = (args.full_validation or args.eval_iters > 0)

        else:
            # Build datasets.
            t_data = time.time()
            train_ds, valid_ds, test_ds = build_train_valid_test_datasets(build_train_valid_test_datasets_provider)
            data_times[0] = time.time() - t_data
            t_data = time.time()
            valid_ds = [valid_ds] if not isinstance(valid_ds, list) else valid_ds
            if args.skip_train:
                train_dataloader = None
            else:
                train_dataloader = build_pretraining_data_loader(train_ds, consumed_train_samples_in_current_phase)
            valid_dataloaders = []
            for valid_d in valid_ds:
                if args.skip_train or args.full_validation:
                    valid_dataloaders.append(build_pretraining_data_loader(valid_d, 0))
                else:
                    if args.multiple_validation_sets:
                        # TODO(bnorick): for multiple validation sets without full validation, args.consumed_valid_samples is not
                        # correct and needs to be calculated/set per validation set
                        raise NotImplementedError("--multiple-validation-sets currently requires --full-validation")
                    valid_dataloaders.append(build_pretraining_data_loader(valid_d, consumed_valid_samples))
            if not args.multiple_validation_sets:
                assert len(valid_dataloaders) == 1
            test_dataloader = build_pretraining_data_loader(test_ds, 0)
            do_train = train_dataloader is not None and (args.skip_train or args.train_iters > 0)
            do_valid = valid_dataloaders is not None and (args.full_validation or args.eval_iters > 0)
            do_test = test_dataloader is not None and (args.full_validation or args.eval_iters > 0)
            data_times[1] = time.time() - t_data

        flags = torch.tensor(
            [int(do_train), int(do_valid), int(do_test)], dtype=torch.long, device='cuda'
        )
    else:
        flags = torch.tensor([0, 0, 0], dtype=torch.long, device='cuda')

    if os.environ.get("MEGATRON_DEBUG_INIT_TIMING", "0") == "1":
        # every rank reaches this point (the broadcast below is collective as well)
        t = torch.tensor(data_times, dtype=torch.float64, device='cuda')
        t_min, t_max = t.clone(), t.clone()
        torch.distributed.all_reduce(t_min, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(t_max, op=torch.distributed.ReduceOp.MAX)
        for i, tag in enumerate(("datasets", "data loaders")):
            print_rank_0(f"[init-timing] {tag}: min {t_min[i].item():.1f} s, max {t_max[i].item():.1f} s")

    torch.distributed.broadcast(flags, 0)

    args.do_train = getattr(args, "do_train", False) or flags[0].item()
    args.do_valid = getattr(args, "do_valid", False) or flags[1].item()
    args.do_test = getattr(args, "do_test", False) or flags[2].item()
    return train_dataloader, valid_dataloaders, test_dataloader


def _print_timers(timers, names, barrier=False):
    """timers.log on stdout: it reports through logger.info, which the runs do not show, so the
    startup and setup phases (min / max across ranks) were invisible. Same collective as
    timers.log (every rank calls it); rank 0 prints."""
    string = timers.get_all_timers_string(names, barrier=barrier)
    if string is not None:
        print_rank_0(string)


def _malloc_trim(tag):
    """glibc malloc_trim(0): hand freed heap memory back to the OS; logs rank 0's RSS around it."""
    import ctypes

    def rss_gb():
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
        except OSError:
            return float("nan")

    before = rss_gb()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        return
    print_rank_0(f"malloc_trim ({tag}): rank 0 RSS {before:.1f} -> {rss_gb():.1f} GB")


def build_train_valid_test_data_iterators(build_train_valid_test_datasets_provider):
    """Build pretraining data iterators."""

    args = get_args()

    # Build loaders.
    train_dataloader, valid_dataloaders, test_dataloader = build_train_valid_test_data_loaders(
        build_train_valid_test_datasets_provider
    )
    # Return the host memory freed during setup (dataset index builds, model init) to the OS before
    # the data-loader workers fork: glibc keeps it, every worker shares the bloated image, and with
    # RECOMPUTE_OFFLOAD's pinned blocks and a save on top the nodes ran out (2026-10-25, ~49 GB per
    # rank). MEGATRON_MALLOC_TRIM=0 skips it.
    if os.environ.get("MEGATRON_MALLOC_TRIM", "1") == "1":
        _malloc_trim("before the data-loader workers fork")
    if os.environ.get("MEGATRON_DEBUG_HOST_TENSORS") == "1":
        _debug_host_tensors("after the data setup")

    # Build iterators.
    dl_type = args.dataloader_type
    assert dl_type in ['single', 'cyclic', 'external']

    def _get_iterator(dataloader_type, dataloader):
        """Return dataset iterator."""
        if dataloader_type == "single":
            return RerunDataIterator(iter(dataloader))
        elif dataloader_type == "cyclic":
            return RerunDataIterator(iter(cyclic_iter(dataloader)))
        elif dataloader_type == "external":
            # External dataloader is passed through. User is expected to define how to iterate.
            if isinstance(dataloader, list):
                return [RerunDataIterator(d) for d in dataloader]
            else:
                return RerunDataIterator(dataloader)
        else:
            raise RuntimeError("unexpected dataloader type")

    if train_dataloader is not None:
        train_data_iterator = _get_iterator(dl_type, train_dataloader)
    else:
        train_data_iterator = None

    if valid_dataloaders is not None:
        # when using full validation, we need to override eval iters with the
        # MAX length across DP ranks so all ranks run the same number of steps
        if args.full_validation:
            if args.multiple_validation_sets:
                if valid_dataloaders[0] is None:
                    args.eval_iters = [None] * len(valid_dataloaders)
                else:
                    local_eval_iters = [len(dl) for dl in valid_dataloaders]
                    eval_iters_tensor = torch.tensor(local_eval_iters, dtype=torch.long, device='cuda')
                    torch.distributed.all_reduce(
                        eval_iters_tensor,
                        op=torch.distributed.ReduceOp.MAX,
                        group=mpu.get_data_parallel_group(with_context_parallel=True),
                    )
                    args.eval_iters = eval_iters_tensor.tolist()
            else:
                local_eval_iters = len(valid_dataloaders[0])
                eval_iters_tensor = torch.tensor([local_eval_iters], dtype=torch.long, device='cuda')
                torch.distributed.all_reduce(
                    eval_iters_tensor,
                    op=torch.distributed.ReduceOp.MAX,
                    group=mpu.get_data_parallel_group(with_context_parallel=True),
                )
                args.eval_iters = eval_iters_tensor.item()

        def _valid_iterator(dl):
            if not args.full_validation:
                return _get_iterator(dl_type, dl)
            if os.environ.get("MEGATRON_VALID_RELEASE_WORKERS", "1") == "1":
                return RerunDataIterator(_FullValidationIterator(dl))
            return _get_iterator("cyclic", dl)

        if args.multiple_validation_sets:
            if valid_dataloaders[0] is None:
                valid_data_iterators = [None] * len(valid_dataloaders)
            else:
                valid_data_iterators = [_valid_iterator(dl) for dl in valid_dataloaders]
        elif valid_dataloaders[0] is not None:
            valid_data_iterators = _valid_iterator(valid_dataloaders[0])
        else:
            valid_data_iterators = None
    else:
        valid_data_iterators = None

    if test_dataloader is not None:
        test_data_iterator = _get_iterator(dl_type, test_dataloader)
    else:
        test_data_iterator = None

    return train_data_iterator, valid_data_iterators, test_data_iterator


def should_disable_forward_pre_hook(args):
    """Block forward pre-hook for certain configurations."""
    # Typically, --skip-train is the only thing needed to disable the optimizer.
    has_normal_optimizer = not args.skip_train
    # Even with --skip-train, RL still creates an optimizer unless --no-load-optim is set.
    has_rl_optimizer = args.perform_rl_step and not args.no_load_optim
    # The forward pre-hooks are part of the distributed optimizer's overlapped param-gather;
    # so in order to disable them, we must check that the optimizer actually exists.
    has_optimizer = has_normal_optimizer or has_rl_optimizer
    return (
        not args.use_megatron_fsdp
        and has_optimizer
        and (
            args.use_distributed_optimizer
            or getattr(args, 'use_layer_wise_distributed_optimizer', False)
        )
        and args.overlap_param_gather
    )

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import copy
import gc

# Keep this to make the env registered.
import itertools
import json
import logging
import math
import os
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from wandb import wandb_run

from megatron.core import mpu
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.inference.contexts.dynamic_context import HAVE_TORCH_MEMORY_SAVER
from megatron.core.inference.unified_memory import (
    advise_managed_module_parameters_preferred_location,
    prefetch_managed_module_parameters,
)
from megatron.core.inference.utils import device_memory_summary, set_decode_expert_padding
from megatron.core.models.common.language_module.language_module import LanguageModule
from megatron.core.num_microbatches_calculator import reconfigure_num_microbatches_calculator
from megatron.core.optimizer import MegatronOptimizer
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.pipeline_parallel.utils import get_pp_last_rank, is_pp_last_stage
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.resharding.refit import swap_model_weights
from megatron.core.tokenizers import MegatronTokenizer
from megatron.core.tokenizers.text.libraries.huggingface_tokenizer import HuggingFaceTokenizer
from megatron.core.transformer.cuda_graphs import _CudagraphGlobalRecord
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.utils import toggle_cuda_graphs, transition_moe_cudagraphs
from megatron.core.utils import (
    get_asyncio_loop,
    get_attr_wrapped_model,
    get_pg_rank,
    get_pg_size,
    log_single_rank,
    unwrap_model,
)
from megatron.rl.advantages import (
    LengthShapingConfig,
    compute_advantages,
    make_loss_normalizer,
    shape_group,
)
from megatron.rl.agent.adaptive_sampling import AdaptiveSamplingConfig, scalar_reward
from megatron.rl.agent.api import (
    EvaluationRequest,
    EvaluationResponse,
    GroupedRolloutRequest,
    GroupedRollouts,
    RewardEvaluationResult,
    Rollout,
    RolloutGroup,
    TokenRollout,
)
from megatron.rl.agent.weighted_multi_task import WeightedMultiTask
from megatron.rl.inference.megatron import MegatronLocal
from megatron.rl.logging import LOG_DIR as lang_rl_log_dir
from megatron.rl.logging import log as lang_rl_log
from megatron.rl.rollout_granularity import get_rl_parallel_generation_tasks
from megatron.rl.sequence_packing_utils import (
    compute_packed_inference_logprobs_stats,
    get_default_packed_seq_params,
    get_microbatch_dataloader,
    get_packing_actual_tokens,
    get_packing_avg_seq_length,
    get_packing_compute_tokens,
    get_packing_efficiency,
    get_sequence_packing_log_info,
    get_sequence_packing_tensorboard_metrics,
    load_packed_data_by_index,
    pack_all_trajectories,
    pack_inference_logprobs,
    update_microbatch_calculator,
)
from megatron.rl.server.inference.inference_interface_server import InferenceInterfaceServer
from megatron.rl.settings import rl_setting
from megatron.training.global_vars import (
    get_args,
    get_tensorboard_writer,
    get_tokenizer,
    get_wandb_writer,
)
from megatron.training.utils import get_ltor_masks_and_position_ids, get_nvtx_range, print_rank_0

if HAVE_TORCH_MEMORY_SAVER:
    from torch_memory_saver import torch_memory_saver

logger = logging.getLogger(__name__)

# Global variable to store packing context for forward_step
_GLOBAL_PACKING_CONTEXT = None


# Track whether the inference model is currently paused (offloaded to CPU).
# Model starts on GPU after creation and is used immediately, so starts as False.
_INFERENCE_MODEL_IS_PAUSED = False


def _torch_saver_swap_inference_model(*, to_cpu: bool) -> None:
    """Swap RL inference model weights between CPU and GPU using torch_memory_saver.

    Uses torch_memory_saver.pause()/resume() to transfer inference model weights
    that were allocated within a torch_memory_saver.region() context.

    Args:
        to_cpu: If True, move weights to CPU (pause). If False, restore weights to GPU (resume).
    """
    global _INFERENCE_MODEL_IS_PAUSED

    if not HAVE_TORCH_MEMORY_SAVER:
        raise RuntimeError(
            "torch_memory_saver is required for inference model offloading when not using UVM. "
            "Please install it: pip install torch_memory_saver "
            "(see https://github.com/fzyzcjy/torch_memory_saver)"
        )

    tag = "rl_inference_model"
    if to_cpu:
        if not _INFERENCE_MODEL_IS_PAUSED:
            print_rank_0(f"torch_memory_saver: pausing {tag}, before: {device_memory_summary()}")
            torch_memory_saver.pause(tag)
            _INFERENCE_MODEL_IS_PAUSED = True
            print_rank_0(f"torch_memory_saver: paused  {tag}, after:  {device_memory_summary()}")
    else:
        if _INFERENCE_MODEL_IS_PAUSED:
            print_rank_0(f"torch_memory_saver: resuming {tag}, before: {device_memory_summary()}")
            torch_memory_saver.resume(tag)
            _INFERENCE_MODEL_IS_PAUSED = False
            print_rank_0(f"torch_memory_saver: resumed  {tag}, after:  {device_memory_summary()}")


def _maybe_prefetch_separate_inference_model_weights(model_core, *, to_cpu: bool) -> None:
    """Prefetch RL *separate inference model* weights to CPU/GPU.

    Supports two modes:
    1. UVM-based offloading (when --rl-inference-model-unified-memory-level=1)
    2. torch_memory_saver-based offloading (when offloading is enabled but UVM is not)

    Gated by user args; this assumes the separate inference model was allocated
    with UVM or torch_memory_saver when enabled.
    """
    args = get_args()
    if not args.rl_offload_inference_model_weights_when_idle:
        return

    # Check for torch_memory_saver path (when offloading is enabled but UVM is not)
    if args.rl_inference_model_unified_memory_level != 1:
        _torch_saver_swap_inference_model(to_cpu=to_cpu)
        return

    # UVM-based path (when UVM level is 1)
    device = -1 if to_cpu else int(torch.cuda.current_device())
    # Note: include_buffers=False because buffers created with explicit device= in register_buffer()
    # are not allocated via the UVM mempool and will fail UVM operations. Only parameters are UVM-allocated.
    advise_managed_module_parameters_preferred_location(model_core, device=device, include_buffers=False)
    nbytes = prefetch_managed_module_parameters(model_core, device=device, include_buffers=False)
    # Ensure pages are resident before we enter CUDA-graph capture / inference, or before training continues.
    torch.cuda.synchronize()

    if to_cpu:
        print_rank_0(f"[Rank 0] offloaded {nbytes / 1024**2:.2f} MB of separate RL inference model weights to CPU (other ranks may vary)")
    else:
        print_rank_0(f"[Rank 0] prefetched {nbytes / 1024**2:.2f} MB of separate RL inference model weights to GPU (other ranks may vary)")


def verify_model_weights_swap(
    train_model: LanguageModule,
    inference_model: LanguageModule,
    seq_len: int = 8,
    batch_size: int = 2,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Verify that the inference model produces the same forward pass outputs
    as the training model after the weights have been swapped.

    This function should be called after swap_model_weights to ensure the weight
    transfer was successful. It runs a forward pass on both models and asserts
    the outputs match.  This is meant for debugging purposes only.

    Args:
        train_model: The training model (source of weights).
        inference_model: The inference model (target of weights).
        seq_len: Sequence length for test input.
        batch_size: Batch size for test input.
        atol: Absolute tolerance for comparing outputs.
        rtol: Relative tolerance for comparing outputs.

    Raises:
        AssertionError: If forward pass outputs do not match within tolerance.
    """
    args = get_args()

    # Unwrap models to get the core module
    train_lm = train_model[0] if isinstance(train_model, (list, tuple)) else train_model
    inf_lm = inference_model[0] if isinstance(inference_model, (list, tuple)) else inference_model

    train_core = unwrap_model(train_lm)
    inf_core = unwrap_model(inf_lm)

    actual_vocab_size = getattr(args, 'padded_vocab_size', 128256)
    actual_seq_len = min(seq_len, getattr(args, 'seq_length', seq_len))
    device = torch.device(f"cuda:{torch.cuda.current_device()}")

    # Generate deterministic test input - same across ALL ranks
    torch.manual_seed(1234)
    test_tokens = torch.randint(
        low=0, high=actual_vocab_size, size=(batch_size, actual_seq_len),
        device=device, dtype=torch.long
    )
    test_position_ids = (
        torch.arange(actual_seq_len, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    test_attention_mask = torch.ones(
        (batch_size, 1, actual_seq_len, actual_seq_len), device=device, dtype=torch.bool
    )

    # Save and restore training state
    train_was_training = train_core.training
    inf_was_training = inf_core.training

    train_core.eval()
    inf_core.eval()

    try:
        with torch.no_grad():
            train_output = train_lm(
                test_tokens, test_position_ids, test_attention_mask,
                runtime_gather_output=True
            )

            inf_output = inf_lm(
                test_tokens, test_position_ids, test_attention_mask,
                runtime_gather_output=True
            )

        # Only check on ranks that have output (last PP stage)
        if train_output is not None and inf_output is not None:
            assert train_output.shape == inf_output.shape, (
                f"Output shape mismatch: train={train_output.shape}, infer={inf_output.shape}"
            )

            max_diff = (train_output - inf_output).abs().max().item()
            assert torch.allclose(train_output, inf_output, atol=atol, rtol=rtol), (
                f"Forward pass outputs do not match: max_diff={max_diff:.6e}, atol={atol}, rtol={rtol}"
            )

    finally:
        # Restore training state
        if train_was_training:
            train_core.train()
        if inf_was_training:
            inf_core.train()



@dataclass(slots=True)
class RolloutStats:
    rewards: list[list[float]] # inner list is for a group
    env_ids: list[str] # same length as len(rewards)
    turn_lens: list[list[int]] # tokens newly added by each turn, grouped.
    traj_lens: list[list[int]] # the final sequence is the full trajectory.
    num_turns: None | list[list[int]] # num_turns per traj
    advantages: None | list[list[float]]
    min_piold_to_inf_prob: None | float
    max_piold_to_inf_prob: None | float
    mean_piold_to_inf_prob: None | float
    min_inf_train_prob_abs_diff: None | float
    max_inf_train_prob_abs_diff: None | float
    mean_inf_train_prob_abs_diff: None | float
    min_inf_prob: None | float
    max_inf_prob: None | float
    mean_inf_prob: None | float
    policy_epoch: list[list[int]]
    kv_cache_epoch: list[list[int]]
    completed_epochs: list[list[int]]
    num_evictions: list[list[int]]
    # length-aware shaping / adaptive sampling (rl_algorithms.md); None when not computed
    raw_rewards: None | list[list[float]] = None
    response_lens: None | list[list[int]] = None
    truncated: None | list[list[bool]] = None
    overlong: None | list[list[float]] = None
    length_bonus: None | list[list[float]] = None
    group_meta: None | list[dict] = None
    is_truncated_fraction: None | float = None
    replay_stats: None | dict = None
    num_sft_samples: int = 0
    mean_abs_logprob_diff: None | float = None


@dataclass
class GroupAlgoConfig:
    """How group rewards become advantages (advantages.py): mode, std normalization, shaping."""

    advantage_mode: str = "group_mean"
    std_norm: bool = True
    positive_ratio: float = 0.0
    seed: int = 0
    shaping: LengthShapingConfig = field(default_factory=LengthShapingConfig)
    shaping_by_env: dict = field(default_factory=dict)

    def shaping_for(self, env_id: str) -> LengthShapingConfig:
        return self.shaping_by_env.get(env_id, self.shaping)


def get_group_algo_config(args) -> GroupAlgoConfig:
    """GroupAlgoConfig from the --grpo-* / --rl-overlong-* / --rl-length-* flags plus the env
    config's per-entry ``reward_shaping`` overrides (keyed by the entry's env_id)."""
    g = lambda name, default: getattr(args, name, default)  # noqa: E731
    shaping = LengthShapingConfig(
        overlong_buffer=g('rl_overlong_buffer', 0) or 0,
        overlong_penalty=g('rl_overlong_penalty', 1.0),
        overlong_max_tokens=g('rl_overlong_max_tokens', None),
        overlong_filter=bool(g('rl_overlong_filter', False)),
        length_penalty_coef=g('rl_length_penalty_coef', 0.0) or 0.0,
        length_target_coef=g('rl_length_target_coef', 0.0) or 0.0,
        length_target=g('rl_length_target', None),
        success_threshold=g('grpo_ngu_success_threshold', 1.0),
    )
    by_env = {}
    env_config = g('langrl_env_config', None)
    if env_config and os.path.exists(env_config):
        with open(env_config) as f:
            entries = yaml.safe_load(f) or []
        for entry in entries:
            overrides = entry.get('reward_shaping') if isinstance(entry, dict) else None
            if not overrides:
                continue
            env_id = entry.get('env_id') or (entry.get('agent_args') or {}).get('env_id')
            if not env_id:
                raise ValueError(
                    f"{env_config}: an entry with reward_shaping needs agent_args.env_id: {entry}")
            by_env[env_id] = shaping.merged(overrides)
    return GroupAlgoConfig(
        advantage_mode=g('grpo_advantage_mode', 'group_mean'),
        std_norm=bool(g('grpo_adv_std_norm', True)),
        positive_ratio=g('grpo_positive_ratio_filter', 0.0) or 0.0,
        seed=(g('seed', 0) or 0) + int(g('curr_iteration', 0) or 0),
        shaping=shaping,
        shaping_by_env=by_env,
    )


def get_adaptive_sampling_config(args) -> AdaptiveSamplingConfig | None:
    """Adaptive collection settings (agent/adaptive_sampling.py) or None for the plain pipeline."""
    g = lambda name, default: getattr(args, name, default)  # noqa: E731
    cfg = AdaptiveSamplingConfig(
        filter_same_reward=bool(g('grpo_filter_groups_with_same_reward', False)),
        ngu_p=g('grpo_ngu_p', 0.0) or 0.0,
        ngu_max_samples=g('grpo_ngu_max_samples', None),
        ngu_success_threshold=g('grpo_ngu_success_threshold', 1.0),
        ngu_rounds_per_collection=g('grpo_ngu_rounds_per_collection', 0) or 0,
        ngu_staleness=g('grpo_ngu_staleness', 1),
        max_draws_per_group=g('grpo_dynamic_sampling_max_draws', 4),
        seed=g('seed', 0) or 0,
        deadline_frac=g('rl_collection_deadline_frac', 0.0) or 0.0,
        deadline_carry=bool(g('rl_deadline_carry', False)),
        deadline_max_staleness=g('rl_deadline_max_staleness', 1),
        tldr=bool(g('rl_tldr', False)),
        tldr_success_cap=g('rl_tldr_success_cap', 0.5),
        tldr_insight_tokens=g('rl_tldr_insight_tokens', 4096),
        tldr_sft_weight=g('rl_tldr_sft_weight', 0.5),
    )
    return cfg if cfg.enabled else None


# Runtime state container for RL-specific data that shouldn't be checkpointed
class RLRuntimeState:
    """Container for runtime state that is not checkpointed, tracking state between rollout collections"""

    def __init__(self):
        self.packing_context = None
        # per-collection constants of --grpo-loss-aggregation (advantages.LossNormalizer)
        self.loss_normalizer = None
        self.last_collection_iteration = 0
        self.sequences_this_iteration_on_rank = 0
        self.latest_batch_num_sequences = 0
        # Derived throughput metrics (set by log_rl_throughput_metrics, read by RLProfiler).
        # Per-GPU variants are available via methods that divide by world_size.
        self.world_size = None
        # batch_size * seq_length / time: nominal throughput based on batch configuration
        self.tokens_per_sec = None
        # Total tokens in packed bins across all DP ranks / time: what the GPU actually processes.
        self.compute_tokens_per_sec = None
        # Real non-padding tokens across all DP ranks / time: true useful throughput.
        self.actual_tokens_per_sec = None
        # Fraction of bin capacity filled with real tokens (actual / total capacity)
        self.packing_efficiency = None

    def reset_iteration_counters(self, iteration):
        """Reset per-iteration counters."""
        self.sequences_this_iteration_on_rank = 0
        self.last_collection_iteration = iteration
        self.tokens_per_sec = None
        self.compute_tokens_per_sec = None
        self.actual_tokens_per_sec = None
        self.packing_efficiency = None

    def increment_sequences(self, count):
        """Increment the sequence counter."""
        self.sequences_this_iteration_on_rank += count
        self.latest_batch_num_sequences = count


# Global runtime state instance
_rl_runtime_state = RLRuntimeState()


def get_rl_runtime_state():
    """Get the global RL runtime state."""
    return _rl_runtime_state


def log_rl_throughput_metrics(args, batch_size, elapsed_time_per_iteration, iteration, wandb_writer):
    """Compute, log, and store RL token throughput metrics.

    Returns a string fragment to append to the training log line.
    Also logs metrics to wandb and stores them on RLRuntimeState for
    downstream consumers (e.g. RLProfiler).
    """
    log_string = ''
    tokens_per_sec = None
    tokens_per_sec_per_gpu = None
    compute_tokens_per_sec = None
    compute_tokens_per_sec_per_gpu = None
    actual_tokens_per_sec = None
    actual_tokens_per_sec_per_gpu = None
    packing_efficiency = None

    if args.seq_length > 0:
        tokens_per_iteration = batch_size * args.seq_length
        tokens_per_sec = tokens_per_iteration / elapsed_time_per_iteration
        tokens_per_sec_per_gpu = tokens_per_sec / args.world_size

        # For sequence packing, break down into compute vs actual tokens
        if args.rl_use_sequence_packing:
            runtime_state = get_rl_runtime_state()
            if runtime_state.packing_context is not None:
                dp_world_size = mpu.get_data_parallel_world_size()

                compute_tokens = get_packing_compute_tokens(runtime_state.packing_context)
                all_ranks_compute_tokens = compute_tokens * dp_world_size
                compute_tokens_per_sec = all_ranks_compute_tokens / elapsed_time_per_iteration
                compute_tokens_per_sec_per_gpu = compute_tokens_per_sec / args.world_size

                actual_tokens = get_packing_actual_tokens(runtime_state.packing_context)
                all_ranks_actual_tokens = actual_tokens * dp_world_size
                actual_tokens_per_sec = all_ranks_actual_tokens / elapsed_time_per_iteration
                actual_tokens_per_sec_per_gpu = actual_tokens_per_sec / args.world_size

                packing_efficiency = get_packing_efficiency(runtime_state.packing_context)

        # Add tokens/sec to log string
        log_string += f' toks/s: {tokens_per_sec:.0f} |'
        log_string += f' toks/s/gpu: {tokens_per_sec_per_gpu:.0f} |'
        if compute_tokens_per_sec is not None:
            log_string += f' compute_toks/s: {compute_tokens_per_sec:.0f} |'
            log_string += f' compute_toks/s/gpu: {compute_tokens_per_sec_per_gpu:.0f} |'
        if actual_tokens_per_sec is not None:
            log_string += f' actual_toks/s: {actual_tokens_per_sec:.0f} |'
            log_string += f' actual_toks/s/gpu: {actual_tokens_per_sec_per_gpu:.0f} |'
            log_string += f' packing_eff: {packing_efficiency:.1%} |'

    # Log throughput metrics to wandb
    if wandb_writer is not None:
        if tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/tokens_per_sec': tokens_per_sec,
                'throughput/tokens_per_sec_per_gpu': tokens_per_sec_per_gpu,
            }, iteration)
        if compute_tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/compute_tokens_per_sec': compute_tokens_per_sec,
                'throughput/compute_tokens_per_sec_per_gpu': compute_tokens_per_sec_per_gpu,
            }, iteration)
        if actual_tokens_per_sec is not None:
            wandb_writer.log({
                'throughput/actual_tokens_per_sec': actual_tokens_per_sec,
                'throughput/actual_tokens_per_sec_per_gpu': actual_tokens_per_sec_per_gpu,
                'throughput/packing_efficiency': packing_efficiency,
            }, iteration)

    # Store derived throughput metrics on RLRuntimeState so that
    # downstream consumers (e.g. RLProfiler) can read them.
    # Per-GPU values are derived via methods on RLRuntimeState.
    runtime_state = get_rl_runtime_state()
    runtime_state.world_size = args.world_size
    runtime_state.tokens_per_sec = tokens_per_sec
    runtime_state.compute_tokens_per_sec = compute_tokens_per_sec
    runtime_state.actual_tokens_per_sec = actual_tokens_per_sec
    runtime_state.packing_efficiency = packing_efficiency

    # Log average sequence length. With packing this shows real sequence
    # lengths; without packing it equals seq_length as a baseline.
    packing_ctx = runtime_state.packing_context
    if args.rl_use_sequence_packing and packing_ctx is not None:
        avg_seq_length = get_packing_avg_seq_length(packing_ctx)
        log_string += f' avg_seq_len: {avg_seq_length:.1f} |'
        if wandb_writer is not None:
            wandb_writer.log({'throughput/avg_seq_length': avg_seq_length}, iteration)
    elif args.log_throughput:
        log_string += f' avg_seq_len: {args.seq_length} |'

    return log_string


def update_inference_logprobs_group_stats(
    old_logprobs: torch.Tensor,
    inference_logprobs: torch.Tensor,
    mask: torch.Tensor,
    group_stats: Any,
) -> None:
    """Update group statistics with inference/train logprobs comparison metrics.

    This is the common statistics computation used by both packed and unpacked cases.

    Args:
        old_logprobs: Old logprobs tensor (train side)
        inference_logprobs: Inference logprobs tensor (aligned to match old_logprobs shape)
        mask: Boolean mask indicating valid positions for statistics
        group_stats: Statistics object to update with computed metrics
    """
    n_elems = mask.sum()
    if n_elems > 0:
        ratios = (old_logprobs - inference_logprobs).exp()[mask]
        abs_diffs = (old_logprobs.exp() - inference_logprobs.exp()).abs()[mask]

        group_stats.min_piold_to_inf_prob = ratios.min().item()
        group_stats.max_piold_to_inf_prob = ratios.max().item()
        group_stats.mean_piold_to_inf_prob = (ratios.sum() / n_elems).item()
        group_stats.min_inf_train_prob_abs_diff = abs_diffs.min().item()
        group_stats.max_inf_train_prob_abs_diff = abs_diffs.max().item()
        group_stats.mean_inf_train_prob_abs_diff = (abs_diffs.sum() / n_elems).item()
        group_stats.mean_abs_logprob_diff = (
            (old_logprobs - inference_logprobs).abs()[mask].sum() / n_elems).item()

        # pi_old / pi_inference is the (fixed) IS weight of the update: share clipped by
        # --rl-importance-sampling-truncation-coef
        try:
            coef = get_args().rl_importance_sampling_truncation_coef
        except Exception:  # unit tests without global args
            coef = None
        if coef:
            group_stats.is_truncated_fraction = (ratios > coef).float().mean().item()

        inf_probs = inference_logprobs.exp()[mask]
        group_stats.min_inf_prob = inf_probs.min().item()
        group_stats.max_inf_prob = inf_probs.max().item()
        group_stats.mean_inf_prob = inf_probs.mean().item()


def align_unpacked_inference_logprobs(
    inference_logprobs: List[torch.Tensor],
    old_logprobs_for_data: torch.Tensor,
    generation_masks: torch.Tensor,
    group_stats: Any,
) -> torch.Tensor:
    """Align inference logprobs with old_logprobs for unpacked sequences and compute statistics.

    Args:
        inference_logprobs: List of inference logprobs tensors for each sequence
        old_logprobs_for_data: Template tensor with correct shape for alignment
        generation_masks: Tensor indicating which tokens were generated
        group_stats: Statistics object to update with computed metrics

    Returns:
        Aligned inference logprobs tensor
    """
    # Get first occurrence of a generation token
    # In get_logprobs() we chop off the first token -> the generation mask is shifted by one
    gen_masks_for_alignment = generation_masks
    first_gen_tok = gen_masks_for_alignment.int().argmax(dim=1) - 1

    # Align inference logprobs with old_logprobs
    # Note: We use old_logprobs_for_data as template since it has correct shape
    padded_inference_logprobs = old_logprobs_for_data.clone()

    # We need to align old_logprobs and inference logprobs as the latter are only for generations
    for i, inf_logprobs in enumerate(inference_logprobs):
        if not gen_masks_for_alignment[i].any():
            # No generation tokens; nothing to align.
            continue
        first_gen_idx = int(first_gen_tok[i])
        # We subtract -1 here because we append eod token on the train side, and we do not
        # get it from the inference. For the eod token, we reuse old_logprobs value.
        end_idx = min(first_gen_idx + len(inf_logprobs), padded_inference_logprobs.shape[1])
        actual_len = end_idx - first_gen_idx
        if actual_len > 0:
            padded_inference_logprobs[i, first_gen_idx:end_idx] = inf_logprobs[:actual_len]

    # Create truncated mask for statistics
    if old_logprobs_for_data.shape[1] + 1 < gen_masks_for_alignment.shape[1]:
        gen_masks_for_alignment = gen_masks_for_alignment[:, : old_logprobs_for_data.shape[1] + 1]

    truncated_mask = gen_masks_for_alignment[:, 1:].bool()

    # Final safety check
    if truncated_mask.shape != old_logprobs_for_data.shape:
        if truncated_mask.shape[1] > old_logprobs_for_data.shape[1]:
            truncated_mask = truncated_mask[:, : old_logprobs_for_data.shape[1]]
        elif truncated_mask.shape[1] < old_logprobs_for_data.shape[1]:
            pad_size = old_logprobs_for_data.shape[1] - truncated_mask.shape[1]
            truncated_mask = torch.nn.functional.pad(truncated_mask, (0, pad_size), value=False)

    # Sanity check: Two probability values cannot be more than 1.0 apart
    abs_diffs = (old_logprobs_for_data.exp() - padded_inference_logprobs.exp()).abs()[truncated_mask]
    assert all(abs_diffs <= 1.0)

    # Update group statistics using common helper
    update_inference_logprobs_group_stats(
        old_logprobs=old_logprobs_for_data,
        inference_logprobs=padded_inference_logprobs,
        mask=truncated_mask,
        group_stats=group_stats,
    )

    return padded_inference_logprobs


def get_agent(args, parallel_generation_tasks: int | None = None):
    """Get an agent based on environment configuration.

    If args.langrl_env_config is provided, uses weighted environment selection.
    Otherwise falls back to legacy single environment selection.
    """
    with open(args.langrl_env_config, 'r') as f:
        config = yaml.safe_load(f)

    return WeightedMultiTask.from_config(
        config,
        parallel_generation_tasks=parallel_generation_tasks,
    )


_INFERENCE_INTERFACE = None


def get_inference_interface(args, loop, model):
    global _INFERENCE_INTERFACE
    if _INFERENCE_INTERFACE is None and args.rl_inference_backend == 'vllm':
        from megatron.rl.inference.vllm_remote import VLLMRemote
        from megatron.rl.vllm.weight_sync import parse_endpoints

        _INFERENCE_INTERFACE = loop.run_until_complete(
            VLLMRemote.launch(
                endpoints=[u for u, _ in parse_endpoints(args.rl_vllm_endpoints)],
                tokenizer_path=args.rl_vllm_tokenizer or args.tokenizer_model,
                model_name=args.rl_vllm_model_name,
                enable_thinking=args.rl_vllm_enable_thinking,
                add_bos=not args.rl_skip_bos_token,
                max_concurrency=args.rl_vllm_max_concurrency,
                request_timeout=args.rl_vllm_request_timeout,
                max_total_tokens=args.seq_length,
                segment_tokens=getattr(args, 'rl_generation_segment_tokens', 0) or 0,
                abort_after_tokens=getattr(args, 'rl_abort_after_tokens', 0) or 0,
                abort_trailing_tokens=getattr(args, 'rl_abort_trailing_tokens', 0) or 0,
                abort_markers=list(getattr(args, 'rl_abort_markers', None) or ["</think>", "\\boxed"]),
                # one DP engine per GPU worker of a server (vllm_server.sh: DP x EP, TP 1); the
                # endpoint entries' worker counts (a server with fewer engines than the header's
                # X-data-parallel-rank answers 400); mixed counts: the smallest
                dp_ranks=int(rl_setting('rl_vllm_dp_ranks', args) or min(
                    w for _, w in parse_endpoints(args.rl_vllm_endpoints,
                                                  getattr(args, 'rl_vllm_workers_per_server', 1) or 1))),
                affinity=bool(rl_setting('rl_vllm_prefix_affinity', args)),
                mode_flag=bool(rl_setting('rl_vllm_mode_flag', args)),
            )
        )
    if _INFERENCE_INTERFACE is None:
        _INFERENCE_INTERFACE = loop.run_until_complete(
            MegatronLocal.launch(
                model[0],
                host='0.0.0.0',
                port=8294,
                verbose=args.inference_text_gen_server_logging)
        )
    return _INFERENCE_INTERFACE


_ROLLOUT_GENERATOR = None
_ROLLOUT_AGENT = None
# full async RL (megatron/rl/async_rollouts.py): the producer and the RL-state snapshot of the
# last batch the trainer took (what a checkpoint saves)
_ASYNC_PRODUCER = None
_ASYNC_TAKEN_SNAPSHOT = None
_ASYNC_BATCH_STATS = None
# per-collection extras for the "RL collection" line (server pool, async staleness / timing)
_RL_EXTRA_METRICS: dict = {}


def async_max_ahead() -> int:
    """--rl-async-max-ahead (env OELLM_RL_ASYNC_MAX_AHEAD) > 0: full async RL with at most that
    many batches in flight."""
    return int(rl_setting('rl_async_max_ahead') or 0)


def maybe_restore_rl_state(args, agent) -> None:
    """After a (non-finetune) checkpoint load: restore the agents' sampler / NGU / deadline
    state saved with that checkpoint (megatron/rl/rl_state.py)."""
    from megatron.rl import rl_state

    iteration = int(getattr(args, 'iteration', 0) or 0)
    if not getattr(args, 'load', None) or iteration <= 0 or getattr(args, 'finetune', False):
        return
    path = rl_state.state_path(args.load, iteration)
    if not os.path.exists(path):
        log_single_rank(logger, logging.WARNING,
                        f"no RL state at {path}: the rollout agent starts fresh (sampler from its seed, "
                        f"no NGU carry-over)")
        return
    with open(path, 'rb') as f:
        blob = f.read()
    state = rl_state.restore(agent, blob)
    log_single_rank(logger, logging.INFO,
                    f"RL state restored from {path}: digest {rl_state.digest(state)} "
                    f"({rl_state.summary(state)})")


def save_rl_state(iteration: int) -> None:
    """Rank 0, after Megatron saved iteration ``iteration``: the RL state next to it."""
    from megatron.rl import rl_state

    args = get_args()
    if torch.distributed.get_rank() != 0 or not args.save or _ROLLOUT_AGENT is None:
        return
    blob = _ASYNC_TAKEN_SNAPSHOT if _ASYNC_PRODUCER is not None else rl_state.dumps(_ROLLOUT_AGENT)
    if blob is None:
        return
    path = rl_state.state_path(args.save, iteration)
    rl_state.write(path, blob)
    logger.info(f"RL state saved to {path}: digest {rl_state.digest(blob)} ({rl_state.summary(blob)})")


def _log_rl_state_digest(iteration: int) -> None:
    """--rl-state-digest (env OELLM_RL_STATE_DIGEST=1; resume tests): the RL state digest before
    each collection."""
    if not rl_setting('rl_state_digest') or _ROLLOUT_AGENT is None:
        return
    from megatron.rl import rl_state

    blob = _ASYNC_TAKEN_SNAPSHOT if _ASYNC_PRODUCER is not None else rl_state.dumps(_ROLLOUT_AGENT)
    if blob is not None:
        logger.info(f"RL state digest {iteration}: {rl_state.digest(blob)} ({rl_state.summary(blob)})")


def _async_rollouts(args, inference_interface, n_prompts, samples_per_group):
    """Rank 0, full async RL: the next batch of the producer (started on the first call)."""
    global _ASYNC_PRODUCER, _ASYNC_TAKEN_SNAPSHOT, _ASYNC_BATCH_STATS
    from megatron.rl import rl_state
    from megatron.rl.async_rollouts import AsyncRolloutProducer

    if _ASYNC_PRODUCER is None:
        def collect(loop):
            gen = get_rollout_generator(args, inference_interface, n_prompts, samples_per_group)
            groups = [loop.run_until_complete(anext(gen)) for _ in range(n_prompts)]
            while True:
                try:
                    loop.run_until_complete(anext(gen))
                    raise AssertionError("Unexpected group left in generator.")
                except StopAsyncIteration:
                    break
            return groups

        _ASYNC_PRODUCER = AsyncRolloutProducer(
            collect=collect, snapshot=lambda: rl_state.dumps(_ROLLOUT_AGENT),
            stats=lambda: copy.deepcopy(collect_adaptive_stats()),
            epoch=lambda: inference_interface._epoch, max_ahead=async_max_ahead())
    batch = _ASYNC_PRODUCER.take()
    _ASYNC_TAKEN_SNAPSHOT, _ASYNC_BATCH_STATS = batch.snapshot, batch.stats
    epochs = [e for g in batch.groups for r in g for turn in (r.policy_epoch or []) for _, e in turn]
    it = args.curr_iteration
    _RL_EXTRA_METRICS.update({
        'async_batch': batch.index, 'async_wait_s': _ASYNC_PRODUCER.wait_seconds,
        'async_gen_s': batch.gen_seconds,
        'async_staleness_max': it - min(epochs) if epochs else 0,
        'async_staleness_mean': float(it - np.mean(epochs)) if epochs else 0.0,
        'async_overlap_s': max(0.0, batch.gen_seconds - _ASYNC_PRODUCER.wait_seconds),
    })
    return batch.groups


def get_rollout_generator(args, inference_interface, n_prompts, samples_per_group):
    global _ROLLOUT_GENERATOR, _ROLLOUT_AGENT
    if not (streaming := args.rl_partial_rollouts) or _ROLLOUT_GENERATOR is None:
        parallel_generation_tasks = get_rl_parallel_generation_tasks(args)
        # One agent for the whole run: a fresh agent per collection would restart every task
        # sampler from its seed (the same prompts every collection) and lose NGU's carried-over
        # prompts (agent._ngu_pending).
        agent = _ROLLOUT_AGENT
        if agent is None:
            agent = get_agent(args, parallel_generation_tasks=parallel_generation_tasks)
            maybe_restore_rl_state(args, agent)
        request = GroupedRolloutRequest(
            num_groups=n_prompts,
            streaming=streaming,
            rollouts_per_group=samples_per_group,
            inference_interface=inference_interface,
            generation_args={
                'temperature': args.rl_default_temperature,
                'max_tokens': args.inference_max_seq_length,
                'top_p': args.rl_default_top_p,
                'top_k': args.rl_default_top_k,
            },
            filter_groups_with_same_reward=args.grpo_filter_groups_with_same_reward,
            submission_granularity=args.rl_submission_granularity,
            consumption_granularity=args.rl_consumption_granularity,
            adaptive=None if streaming else get_adaptive_sampling_config(args),
        )
        # Keep the agent handle so metric logging can read the live rollout
        # pipelines (see _collect_rollout_pipeline_metrics).
        _ROLLOUT_AGENT = agent
        _ROLLOUT_GENERATOR = agent.get_grouped_rollouts(request)
    return _ROLLOUT_GENERATOR


def get_environment_rollouts(
    model: LanguageModule, inference_model: LanguageModule, optimizer: MegatronOptimizer, n_prompts: int, samples_per_group: int
):
    """Sample environment rollouts from an LLM.

    Args:
        model: Model to sample from.
        inference_model: Inference model to use for inference.
        n_prompts: Number of prompts to sample for across *all* data parallel workers.
        samples_per_group: Amount of trajectories per prompt.

    Returns:
        GroupedRollouts object which is a nested list with each element being a list of rollouts of a group.
    """
    args = get_args()
    nvtx_range = get_nvtx_range()

    if args.rl_offload_optimizer_during_inference:
        with nvtx_range("rl/offload-optimizer-before-inference", time=True):
            if not args.rl_training_cuda_graphs:
                with nvtx_range("rl/offload/grad-buffers", time=True):
                    model[0].offload_grad_buffers()
            else:
                logger.warning(
                    "Gradient buffers will not be offloaded when training cudagraphs are enabled!")
            with nvtx_range("rl/offload/optimizer-state", time=True):
                optimizer.offload_to_cpu()

    # If we have separate training and inference models we to refit weights from the training model to the inference model.
    has_separate_inference_model = inference_model is not None
    if has_separate_inference_model:
        # If the separate inference model weights were prefetched to CPU while idle, bring them
        # back to GPU before refit/copy and before any CUDA-graph'd inference.
        with nvtx_range("rl/prefetch-weights-to-gpu", time=True):
            inf_core = unwrap_model(inference_model[0])
            _maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
        swap_model_weights(model, inference_model, args.refit_method)
        if args.rl_verify_model_weights_swap:
            verify_model_weights_swap(
                train_model=model,
                inference_model=inference_model,
                atol=.1,
                rtol=5e-4,
            )
    else:
        inference_model = model

    inference_pg_collection = get_attr_wrapped_model(inference_model[0], "pg_collection")
    pg_size = get_pg_size(inference_pg_collection.ep)
    assert (n_prompts % pg_size == 0), f"{n_prompts=} must be divisible by {pg_size=}"

    with nvtx_range("rl/rollout-collection", time=True):
        loop = get_asyncio_loop()
        with megatron_rl_inference_mode(
            inference_model,
            optimizer,
            args.cuda_graph_impl,
            False, # offload optimizer during rollout collection is handled above
            training_model=model if has_separate_inference_model else None,
        ) as inference_interface:

            with nvtx_range("rl/inference-setup", time=True):
                # Asyncronously run inference and rollout collection (full async RL: the
                # producer thread builds its own generators)
                rollout_generator = None if async_max_ahead() > 0 else get_rollout_generator(
                    args, inference_interface, n_prompts, samples_per_group
                )

            # NOTE(jbarker): we need to double check this when using PP>1
            rank = torch.distributed.get_rank()
            with nvtx_range("rl/collect-rollouts", time=True):
                if rank == 0:
                    log_single_rank(
                        logger,
                        logging.INFO,
                        f"Collecting rollouts, Iteration {args.curr_iteration}...",
                    )
                    _log_rl_state_digest(args.curr_iteration)
                    if async_max_ahead() > 0 and args.rl_inference_backend == 'vllm':
                        rollouts = _async_rollouts(args, inference_interface, n_prompts,
                                                   samples_per_group)
                    else:
                        rollouts = [
                            loop.run_until_complete(anext(rollout_generator))
                            for _ in range(n_prompts)
                        ]
                    if hasattr(inference_interface, 'infra_stats'):
                        _RL_EXTRA_METRICS.update(
                            {f'vllm_{k}': v for k, v in inference_interface.infra_stats().items()})
                    # In deterministic mode, sort rollouts by problem_id for consistent ordering
                    # regardless of completion order due to system timing jitter.
                    if torch.are_deterministic_algorithms_enabled():
                        rollouts.sort(key=lambda group: group[0].problem_id if group and group[0].problem_id else "")
                    if not args.rl_partial_rollouts and async_max_ahead() == 0:
                        while True:
                            try:
                                loop.run_until_complete(anext(rollout_generator))
                                assert False, "Unexpected group left in generator."
                            except StopAsyncIteration:
                                break
                else:
                    # Just set up space to collect the rollouts
                    rollouts = [[None for _ in range(samples_per_group)] for _ in range(n_prompts)]

        with nvtx_range("rl/sync-rollouts", time=True):
            # Wait for Rollouts to be collected
            # TODO(jbarker): double check why this isn't causing rank 0 memory allocations
            torch.distributed.broadcast_object_list(rollouts, src=0)
        logger.debug(f"Got rollouts on rank {rank}")

    if lang_rl_log_dir and rank == get_pg_rank(inference_pg_collection.tp):
        with open(
            lang_rl_log_dir
            + f'/rollouts_rank{rank}_iteration{args.curr_iteration}_'
            + f'{Path(args.langrl_env_config).stem}.json',
            'w',
        ) as f:
            json.dump([[r.model_dump(exclude={'routed_experts'}) for r in group]
                       for group in rollouts], f)

    return rollouts


def selective_log_softmax(logits, index):
    """Taken from: https://github.com/huggingface/trl/blob/26d86757a7c7e24e397ea44f57ecce6031dfac01/trl/trainer/utils.py#L1659.

    A memory-efficient implementation of the common `log_softmax -> gather` operation.

    This function is equivalent to the following naive implementation:
    ```python
    logps = torch.gather(logits.log_softmax(-1), dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
    ```

    Args:
        logits (`torch.Tensor`):
            Logits tensor of shape `(..., num_classes)`.
        index (`torch.Tensor`):
            Index tensor of shape `(...)`, specifying the positions to gather from the log-softmax output.

    Returns:
        `torch.Tensor`:
            Gathered log probabilities with the same shape as `index`.
    """
    use_bik_logsoftmax = is_batch_invariant_mode_enabled()
    if logits.dtype in [torch.float32, torch.float64] and not use_bik_logsoftmax:
        selected_logits = torch.gather(logits, dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        # loop to reduce peak mem consumption
        logsumexp_values = torch.stack([torch.logsumexp(lg, dim=-1) for lg in logits])
        per_token_logps = (
            selected_logits - logsumexp_values
        )  # log_softmax(x_i) = x_i - logsumexp(x)
    else:
        # logsumexp approach is unstable with bfloat16, fall back to slightly less efficent approach
        per_token_logps = []
        for row_logits, row_labels in zip(logits, index):  # loop to reduce peak mem consumption
            row_logps = torch.nn.functional.log_softmax(row_logits, dim=-1)
            row_per_token_logps = row_logps.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(
                -1
            )
            per_token_logps.append(row_per_token_logps)
        per_token_logps = torch.stack(per_token_logps)
    return per_token_logps


def get_logprobs(model, tokens, position_ids, no_grad=False, sequence_packing=False, packed_seq_params=None):
    """Get sequence logprobs from their token ids.

    Args:
        model: model to predict with.
        tokens: inputs for which we want to get logprobs.
        position_ids: position ids that come with tokens.
        attention_mask: attention mask that comes with tokens.
        no_grad: whether to run in no_grad mode.
        packed_seq_params: Optional PackedSeqParams for sequence packing with TE.
            When provided with qkv_format='thd', the input tokens are sliced to
            remove padding before the forward pass, and outputs are padded back.
        packed_seq_len: Optional length of the packed sequence (excluding padding).
            Required when packed_seq_params is provided to avoid CPU-GPU synchronization.

    Returns:
        Logprobs of input sequences.

    """

    args = get_args()
    # Ensure packed_seq_params is always provided for CUDA graph signature consistency.
    # When sequence_packing is enabled, construct from packing config (max_sequences_per_bin).
    # When sequence_packing is disabled, construct a single-sequence default so the CUDA
    # graph signature matches the training forward_step in train_rl.py.
    # This is necessary because reference logprobs steps will reuse the training forward graph.
    if packed_seq_params is None:
        if sequence_packing:
            packed_seq_params = get_default_packed_seq_params(
                seq_length=tokens.shape[1],
                max_sequences_per_bin=args.rl_sequence_packing_max_sequences_per_bin,
                device=tokens.device,
            )
        else:
            cu_seqlens = torch.tensor([0, tokens.shape[1]], dtype=torch.int32, device=tokens.device)
            packed_seq_params = PackedSeqParams(
                qkv_format='thd',
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=tokens.shape[1],
                max_seqlen_kv=tokens.shape[1],
                total_tokens=tokens.shape[1],
            )

    nvtx_range = get_nvtx_range()

    with nvtx_range("rl/get-logprobs", time=True):
        with nvtx_range("rl/forward-pass", time=True):
            # TODO(vitalyk): use fp16/bf16 as a function argument. Do not use args.

            attention_mask_for_forward = None

            # This is a hack to fix megatron's behaviour when flash-decode affects the training code flow.
            flash_decode = model.config.flash_decode
            model.config.flash_decode = False
            fp32_output = not (args.fp16 or args.bf16)
            fused = getattr(args, 'rl_fused_logprobs', False)
            with torch.no_grad() if no_grad else nullcontext():
                if fused:
                    # logprob = -CE of the next token through the Liger fused head: no
                    # [batch, sequence, vocab] logits (a 262k vocabulary at 16k tokens is ~17 GB
                    # in fp32). Labels follow Megatron's shift (labels[t] = tokens[t + 1]); the
                    # last position has no next token and is dropped below.
                    labels = torch.cat([tokens[:, 1:], tokens[:, -1:]], dim=1)
                    logits_or_hidden_states = model(
                        tokens,
                        position_ids,
                        attention_mask_for_forward,
                        labels=labels,
                        packed_seq_params=packed_seq_params,
                    )
                else:
                    logits_or_hidden_states = model(
                        tokens,
                        position_ids,
                        attention_mask_for_forward,
                        packed_seq_params=packed_seq_params,
                        runtime_gather_output=True,
                        fp32_output=fp32_output,
                    )
            model.config.flash_decode = flash_decode

        pg_collection = get_attr_wrapped_model(model, "pg_collection")
        pp_group = pg_collection.pp

        if not is_pp_last_stage(pp_group):
            return logits_or_hidden_states
        elif fused:
            # the per-token CE in the dtype the logits path returns (compute_logprobs_batch checks it)
            out_dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
            return (-logits_or_hidden_states[:, :-1]).to(out_dtype)
        else:
            logits = logits_or_hidden_states
            with nvtx_range("rl/log-softmax", time=True):
                # We do not need logprobs for the n+1 token.
                logprobs = selective_log_softmax(logits[:, :-1, :], tokens[:, 1:])
            return logprobs


def calculate_grpo_advantages(rewards: list[list[float]], num_turns: list[list[int]]) -> np.ndarray:
    """Calculate GRPO advantages from rewards/num_turns.

    For multiturn rollouts, the logic is a bit more involved.
    # For training, we'll be turning each turn into a trajectory with the same reward
    # within a trajectory, e.g. if [[a,b],[c,d,e]] trajectory has reward 1.0, we will
    # get [a,b] with 1.0 and [c,d,e] with 1.0 when doing updates.
    """

    rewards = np.array(rewards)

    num_turns = np.array(num_turns)
    # Each outer dimension of num_turns is a group. Sum of those gives total num_turns per group.
    # Let's use this to calculate advantage.
    # mean/std should be repeated based on group lens
    group_turns = num_turns.sum(axis=-1)
    reward_means = rewards.mean(axis=1, keepdims=True).repeat(group_turns)
    reward_stds = rewards.std(axis=1, keepdims=True).repeat(group_turns)

    # rewards are originally [g, group_size]
    # Making an assumption that all groups are of the same size!
    # @vitalyk: this will go away when we start sending env-based sample reqs.
    rewards = rewards.flatten().repeat(num_turns.flatten())

    return ((rewards - reward_means) / (1e-4 + reward_stds)).tolist()


def replay_rows_per_turn(rollout_turns) -> list:
    """Routing-replay rows (int32 [n, 2 + k]: position, layer, experts) per trainable turn, in
    the order of ``rollout_turns`` (None for PAD units / turns without data)."""
    out = []
    for rollout, turn_idx in rollout_turns:
        rows = getattr(rollout, 'routed_experts', None) if rollout is not None else None
        out.append(rows[turn_idx] if rows is not None and turn_idx < len(rows) else None)
    return out


def build_replay_targets(segments, num_tokens: int, layer_offset: int = 1,
                         device=None) -> dict | None:
    """Forced expert ids per Megatron layer_number for one packed bin / row.

    ``segments``: (start in the bin, sequence length, rows) per sequence, rows as from
    ``replay_rows_per_turn``; an engine layer index l maps to layer_number ``l + layer_offset``
    (the HF export keeps one layer per hybrid-pattern symbol, Megatron counts them from 1).
    Returns ``{layer_number: LongTensor[num_tokens, k]}`` with -1 where nothing is forced."""
    per_layer = {}
    for start, length, rows in segments:
        if rows is None or len(rows) == 0:
            continue
        rows = np.asarray(rows)
        rows = rows[rows[:, 0] < length]
        for layer in np.unique(rows[:, 1]):
            sel = rows[rows[:, 1] == layer]
            t = per_layer.get(int(layer))
            if t is None:
                t = per_layer[int(layer)] = np.full((num_tokens, sel.shape[1] - 2), -1, np.int64)
            t[start + sel[:, 0]] = sel[:, 2:]
    if not per_layer:
        return None
    return {l + layer_offset: torch.from_numpy(t).to(device) for l, t in per_layer.items()}


def set_routing_replay_for_bin(bin_idx: int, packing_context) -> None:
    """Before a packed bin's forward pass: force the rollout engine's choices (rl_routing_replay)."""
    from megatron.core.transformer.moe import rl_routing_replay

    args = get_args()
    rows = getattr(get_rl_runtime_state(), 'replay_rows', None)
    if getattr(args, 'rl_routing_replay', 'off') == 'off' or rows is None:
        rl_routing_replay.clear()
        return
    info = packing_context.packing_info
    segs = [
        (int(start), int(info.seq_lengths[i]), rows[i] if i < len(rows) else None)
        for start, i in zip(info.seq_starts[bin_idx], info.bin_seq_indices[bin_idx])
    ]
    targets = build_replay_targets(
        segs, packing_context.packed_trajs.shape[1], args.rl_routing_replay_layer_offset,
        device=torch.cuda.current_device() if torch.cuda.is_available() else None,
    )
    rl_routing_replay.set_targets(targets, tau=args.rl_routing_replay_tau)


def split_sft_rollouts(rollouts) -> tuple[list, list]:
    """Groups without their SFT-only rollouts (``sft_weight``, RLTL;DR insight samples) and the
    list of those rollouts."""
    out, sft = [], []
    for group in rollouts:
        keep = [r for r in group if not getattr(r, 'sft_weight', 0)]
        sft += [r for r in group if getattr(r, 'sft_weight', 0)]
        if len(keep) == len(group):
            out.append(group)
        elif keep:
            out.append(group.model_copy(update={'rollouts': keep})
                       if isinstance(group, RolloutGroup) else keep)
    return out, sft


def sft_token_weights(bin_idx: int, packing_context, loss_mask: torch.Tensor):
    """Per-token SFT weights of a packed bin (RLTL;DR insight samples), None if it has none.
    ``loss_mask``: the bin's [1, bin - 1] mask in the logprob frame."""
    weights = getattr(get_rl_runtime_state(), 'sft_weights', None)
    if not weights:
        return None
    info = packing_context.packing_info
    w = torch.zeros_like(loss_mask, dtype=torch.float32)
    any_sft = False
    for start, i in zip(info.seq_starts[bin_idx], info.bin_seq_indices[bin_idx]):
        if i < len(weights) and weights[i] > 0:
            end = min(int(start) + int(info.seq_lengths[i]) - 1, w.shape[1])
            w[0, int(start):end] = weights[i]
            any_sft = True
    return (w * loss_mask.float()) if any_sft else None


def drop_infra_error_rollouts(rollouts: GroupedRollouts) -> tuple[list, int]:
    """Remove rollouts flagged ``infra_error`` (e.g. a lost sandbox server) from their groups
    instead of training on their meaningless 0 reward; groups left empty disappear."""
    out, dropped = [], 0
    for group in rollouts:
        keep = [r for r in group if not getattr(r, 'infra_error', None)]
        dropped += len(group) - len(keep)
        if not keep:  # e.g. a slot that only carried deadline-cut completions forward
            continue
        if len(keep) == len(group):
            out.append(group)
        elif keep:
            out.append(group.model_copy(update={'rollouts': keep})
                       if isinstance(group, RolloutGroup) else keep)
    if not out:
        raise RuntimeError(f"all {dropped} rollouts of the collection had infrastructure errors")
    return out, dropped


def rollout_length_info(rollout, eod: int | None, seq_len: int) -> tuple[int, bool, int]:
    """(generated tokens, truncated, generation budget) of a rollout.

    Generated tokens are summed over turns (TokenRollout generation masks; the eod vllm_remote
    appends counts). Truncated: the agent's ``rollout.truncated`` if set, else the final turn does
    not end in eod. Budget: seq_len minus the first turn's prompt -- DAPO's L_max for single-turn
    rollouts (vllm_remote generates up to exactly that).
    """
    if not isinstance(rollout, TokenRollout):
        return 0, False, seq_len
    masks = rollout.generation_mask
    if masks is None:
        length = sum(len(t) for t in rollout.trajectory)
        prompt = 0
    else:
        length = int(sum(sum(1 for m in mask if m) for mask in masks))
        first = masks[0]
        prompt = next((i for i, m in enumerate(first) if m), len(first))
    truncated = getattr(rollout, 'truncated', None)
    if truncated is None:
        last = rollout.trajectory[-1]
        truncated = bool(last) and eod is not None and last[-1] != eod
    return length, bool(truncated), max(seq_len - prompt, 1)


def compute_group_stats(
    rollouts: GroupedRollouts, tokenizer: MegatronTokenizer, seq_len: int,
    algo: GroupAlgoConfig | None = None,
) -> RolloutStats:
    """Add group-based rollout stats for logging.

    Args:
        rollouts: Rollouts to generate the stats for. Each inner list is a group (as in GRPO group), i.e. all rollouts are for the same prompt.
            Groups may differ in size (adaptive sampling / NGU).
        tokenizer: Tokenizer to tokenize the rollouts in case they are raw strings.
        seq_len: Maximum sequence length.
        algo: advantage mode, std normalization and length shaping (default: GRPO group mean
            with std normalization, no shaping).

    Returns:
       RolloutStats object containing all the stats.
    """
    algo = algo or GroupAlgoConfig()
    # TODO (rkirby) Maybe do some of this after the tensor building
    group_reward_means = []
    group_reward_stds = []
    turn_lens = []
    traj_lens = []
    rewards = []
    env_ids = []
    group_reward_ids = []
    num_turns = [] # num_turns per traj
    all_policy_epoch = []
    all_kv_cache_epoch = []
    all_completed_epochs = []
    all_num_evictions = []
    raw_rewards, response_lens, all_truncated, overlong, length_bonus = [], [], [], [], []
    zero_mask, group_meta = [], []
    for group in rollouts:
        group_rewards = []
        group_lengths = []
        group_truncated = []
        group_budgets = []
        group_targets = []
        group_traj_lengths = []
        group_turn_lengths = []
        group_num_turns = []
        group_policy_epoch = []
        group_kv_epoch = []
        group_completed_epochs = []
        group_num_evictions = []
        for rollout in group:
            if isinstance(rollout, TokenRollout):
                for turn_traj in rollout.trajectory:
                    detokenized_traj = tokenizer.detokenize(turn_traj)
                    lang_rl_log(
                        f"Rollout: [{rollout.env_id}] [{rollout.reward} : {len(turn_traj)} tokens] {detokenized_traj}"
                    )
                    # A turn must never exceed the model's context window.
                    assert len(turn_traj) <= seq_len, (
                        f"Rollout too long: {len(turn_traj)} > {seq_len} "
                        f"(last token {turn_traj[-1]})\n{detokenized_traj}"
                    )
                    # A single-turn completion can only end in eod or be truncated at seq_len.
                    # Multi-turn agents can additionally end a turn on a tool-call boundary.
                    if len(rollout.trajectory) == 1 and not getattr(rollout, 'truncated', False):
                        assert len(turn_traj) == seq_len or turn_traj[-1] == tokenizer.eod, (
                            f"Single-turn rollout under seq_length must end in eod: "
                            f"len={len(turn_traj)} last={turn_traj[-1]}\n{detokenized_traj}"
                        )
            else:
                lang_rl_log(
                    f"Rollout: [{rollout.env_id}] [{rollout.reward} : {len(rollout.trajectory)} turns] {rollout.trajectory}"
                )
            group_num_turns.append(len(rollout.trajectory))
            group_rewards.append(scalar_reward(rollout.reward))
            length, truncated, budget = rollout_length_info(rollout, tokenizer.eod, seq_len)
            group_lengths.append(length)
            group_truncated.append(truncated)
            group_budgets.append(budget)
            group_targets.append(getattr(rollout, 'length_budget', None))
            # Multi-turn TokenRollout turns re-encode the full prior conversation.
            # Report the incremental tokens each turn adds (env observation + generation);
            # these sum to the final conversation length.
            # Single-turn and raw (string) rollouts can use the plain per-turn length.
            if isinstance(rollout, TokenRollout) and len(rollout.trajectory) > 1:
                cumulative = [len(t) for t in rollout.trajectory]
                roll_turn_lens = [cumulative[0]] + [
                    cumulative[i] - cumulative[i - 1] for i in range(1, len(cumulative))
                ]
            else:
                roll_turn_lens = [len(t) for t in rollout.trajectory]
            group_turn_lengths.extend(roll_turn_lens)
            group_traj_lengths.append(sum(roll_turn_lens))
            assert rollout.policy_epoch, "Rollout has no policy_epoch data"
            assert rollout.kv_cache_epoch, "Rollout has no kv_cache_epoch data"
            group_policy_epoch.append([epoch for turn in rollout.policy_epoch for _, epoch in turn])
            group_kv_epoch.append([epoch for turn in rollout.kv_cache_epoch for _, epoch in turn])
            group_completed_epochs.extend(turn[-1][1] for turn in rollout.policy_epoch)
            group_num_evictions.append(sum(rollout.num_evictions))
        all_policy_epoch.append(group_policy_epoch)
        all_kv_cache_epoch.append(group_kv_epoch)
        all_completed_epochs.append(group_completed_epochs)
        all_num_evictions.append(group_num_evictions)
        traj_lens.append(group_traj_lengths)
        turn_lens.append(group_turn_lengths)
        env_ids.append(group[0].env_id) # All rollouts in a group share the env_id by design.
        shaping = algo.shaping_for(group[0].env_id)
        if not shaping.multi_turn and any(n > 1 for n in group_num_turns):
            shaping = shaping.without_length_terms()
        shaped = shape_group(group_rewards, group_lengths, group_truncated, group_budgets,
                             shaping, targets=group_targets)
        rewards.append(shaped.rewards)
        raw_rewards.append(shaped.raw_rewards)
        response_lens.append(group_lengths)
        all_truncated.append(group_truncated)
        overlong.append(shaped.overlong)
        length_bonus.append(shaped.length_bonus)
        zero_mask.append(shaped.zero_advantage)
        group_meta.append({
            k: getattr(group, k, None)
            for k in ('ngu_baseline_sum', 'ngu_baseline_count', 'ngu_samples', 'ngu_rounds',
                      'ngu_num_stale', 'ngu_num_evicted', 'ngu_collections', 'ngu_outcome')
        })
        # https://arxiv.org/abs/2504.21233 reports that lens variance hurts.
        # Let's track this.
        num_turns.append(group_num_turns)

    stats = RolloutStats(
        traj_lens=traj_lens,
        turn_lens=turn_lens,
        rewards=rewards,
        # --------
        # Everything above is per-group, i.e. it is a list of lists,
        # with the inner list being the group data.
        env_ids=env_ids,
        num_turns=num_turns,
        advantages=compute_advantages(
            rewards, num_turns, mode=algo.advantage_mode, std_norm=algo.std_norm,
            extras=[(m['ngu_baseline_sum'] or 0.0, m['ngu_baseline_count'] or 0)
                    for m in group_meta],
            zero_mask=zero_mask,
            positive_ratio=algo.positive_ratio,
            seed=algo.seed,
        ),
        min_piold_to_inf_prob=None,
        max_piold_to_inf_prob=None,
        mean_piold_to_inf_prob=None,
        min_inf_train_prob_abs_diff=None,
        max_inf_train_prob_abs_diff=None,
        mean_inf_train_prob_abs_diff=None,
        min_inf_prob=None,
        max_inf_prob=None,
        mean_inf_prob=None,
        policy_epoch=all_policy_epoch,
        kv_cache_epoch=all_kv_cache_epoch,
        completed_epochs=all_completed_epochs,
        num_evictions=all_num_evictions,
        raw_rewards=raw_rewards,
        response_lens=response_lens,
        truncated=all_truncated,
        overlong=overlong,
        length_bonus=length_bonus,
        group_meta=group_meta,
    )
    return stats



def prep_wandb_metrics(
        wandb_writer: wandb_run.Run,
        traj_lens: List[List[int]],
        turn_lens: List[List[int]],
        rewards: List[List[float]],
        num_turns: List[List[int]],
        advantages: List[float],
        policy_epoch: List[List[List[int]]],
        kv_cache_epoch: List[List[List[int]]],
        completed_epochs: List[List[int]],
        num_evictions: List[List[int]],
        current_iteration: int,
        example_group: list[TokenRollout | Rollout] | None = None,
        tokenizer: MegatronTokenizer | None = None,
    ):

    """Make a wandb-parseable dictionary of metrics for logging.

    Args:
        wandb_writer: Wandb run to log to.
        traj_lens: Grouped list of trajectory lengths.
        turn_lens: Grouped list of turn lengths.
        rewards: Grouped list of rewards.
        num_turns: Grouped list of number of turns in the trajectories.
        advantages: Flattened list of advantages.
        policy_epoch: Grouped list of per-token policy epoch stamps.
        kv_cache_epoch: Grouped list of per-token KV cache epoch stamps.
        completed_epochs: Grouped list of per-turn max policy epoch stamps.
        num_evictions: Grouped list of per-rollout number of evictions.
        current_iteration: Current training iteration.
        example_group: A list of rollouts of one group to log examples of trajectories.
        tokenizer: Tokenizer to untokenize trajectories for logging.
    """

    group_table = wandb_writer.Table(
        columns=['group_means', 'group_stds'],
        data=[[np.mean(g), np.std(g)] for g in rewards],
    )

    # Per-rollout staleness (oldest token)
    rollout_policy_staleness = [current_iteration - r[0] for g in policy_epoch for r in g]
    rollout_kv_staleness = [current_iteration - r[0] for g in kv_cache_epoch for r in g]
    # Per-rollout staleness (newest token)
    rollout_policy_last_token_staleness = [current_iteration - r[-1] for g in policy_epoch for r in g]
    rollout_kv_last_token_staleness = [current_iteration - r[-1] for g in kv_cache_epoch for r in g]
    # Per-token staleness
    per_token_policy_staleness = [current_iteration - e for g in policy_epoch for r in g for e in r]
    per_token_kv_staleness = [current_iteration - e for g in kv_cache_epoch for r in g for e in r]

    metrics = {
            'group_means_hist': wandb_writer.plot.histogram(
                group_table, 'group_means', 'Group Means'
            ),
            'group_stds_hist': wandb_writer.plot.histogram(
                group_table, 'group_stds', 'Group STDs'
            ),
            'rewards_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['reward'], data=[[r] for g in rewards for r in g]
                ),
                'reward', 'All Rewards'
            ),
            'advantages_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(
                    columns=['advantages'], data=[[x] for x in advantages]
                ),
                'advantages', 'Advantages'
            ),
            'rollout_table': wandb_writer.Table(
                columns=[
                    'reward', 'traj_length', 'num_evictions',
                    'policy_staleness', 'kv_staleness',
                    'policy_last_token_staleness', 'kv_last_token_staleness',
                ],
                data=list(zip(
                    [r for g in rewards for r in g],
                    [l for g in traj_lens for l in g],
                    [e for g in num_evictions for e in g],
                    rollout_policy_staleness,
                    rollout_kv_staleness,
                    rollout_policy_last_token_staleness,
                    rollout_kv_last_token_staleness,
                )),
            ),
            # NOTE: This table can get very large (one row per token across all rollouts).
            'per_token_table': wandb_writer.Table(
                columns=['policy_staleness', 'kv_staleness'],
                data=list(zip(per_token_policy_staleness, per_token_kv_staleness)),
            ),
            'mean_turn_length': np.mean([np.mean(g) for g in turn_lens]),
            'mean_turn_length_std': np.mean([np.std(g) for g in turn_lens]),
            'max_turn_length': max([max(g) for g in turn_lens]),
            'min_turn_length': min([min(g) for g in turn_lens]),
            'mean_traj_length': np.mean([np.mean(g) for g in traj_lens]),
            'mean_traj_length_std': np.mean([np.std(g) for g in traj_lens]),
            'max_traj_length': max([max(g) for g in traj_lens]),
            'min_traj_length': min([min(g) for g in traj_lens]),
            'mean_num_turns': np.mean([np.mean(g) for g in num_turns]),
            'max_num_turns': max([max(g) for g in num_turns]),
            'min_num_turns': min([min(g) for g in num_turns]),
            'mean_reward': np.mean([np.mean(g) for g in rewards]),
            'mean_advantage': np.mean(advantages),
            'nonzero_groups_ratio': np.count_nonzero(advantages)
            / len(advantages),
            'mean_policy_staleness': np.mean(rollout_policy_staleness),
            'max_policy_staleness': max(rollout_policy_staleness),
            'min_policy_staleness': min(rollout_policy_staleness),
            'mean_kv_cache_staleness': np.mean(rollout_kv_staleness),
            'max_kv_cache_staleness': max(rollout_kv_staleness),
            'min_kv_cache_staleness': min(rollout_kv_staleness),
            'mean_policy_last_token_staleness': np.mean(rollout_policy_last_token_staleness),
            'max_policy_last_token_staleness': max(rollout_policy_last_token_staleness),
            'min_policy_last_token_staleness': min(rollout_policy_last_token_staleness),
            'mean_kv_cache_last_token_staleness': np.mean(rollout_kv_last_token_staleness),
            'max_kv_cache_last_token_staleness': max(rollout_kv_last_token_staleness),
            'min_kv_cache_last_token_staleness': min(rollout_kv_last_token_staleness),
            'total_eviction_count': sum([sum(g) for g in num_evictions]),
            'max_num_evictions': max([max(g) for g in num_evictions]),
            'mean_completion_gap': np.mean([current_iteration - s for g in completed_epochs for s in g]),
            'per_token_policy_staleness_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(columns=['staleness'], data=[[s] for s in per_token_policy_staleness]),
                'staleness', 'Per-Token Policy Staleness'
            ),
            'per_token_kv_staleness_hist': wandb_writer.plot.histogram(
                wandb_writer.Table(columns=['staleness'], data=[[s] for s in per_token_kv_staleness]),
                'staleness', 'Per-Token KV Cache Staleness'
            ),
    }
    if example_group:
        if tokenizer is None:
            raise ValueError("If you provide an example group to log, you need to provide a tokenizer too.")
        # Each turn in a trajectory is a cumulative sequence (prompt + all turns so far), so
        # one row per rollout: the final turn already contains the whole conversation.
        metrics['rollouts'] = wandb_writer.Table(
            columns=['Trajectories', 'Tokens', 'Rewards'],
            rows=[
                [
                    tokenizer.detokenize(r.trajectory[-1])
                    if isinstance(r, TokenRollout)
                    else r.trajectory[-1],
                    r.trajectory,
                    r.reward,
                ]
                for r in example_group if r.trajectory
            ],
        )
    return metrics


def _sub_agents():
    if _ROLLOUT_AGENT is None:
        return []
    if isinstance(_ROLLOUT_AGENT, WeightedMultiTask):
        return list(_ROLLOUT_AGENT.agents)
    return [_ROLLOUT_AGENT]


def adaptive_sampling_metrics(stats_by_env: dict[str, dict]) -> dict:
    """Scalars from the agents' last adaptive collection (agent/adaptive_sampling.py stats)."""
    metrics = {}
    total = defaultdict(float)
    samples_per_prompt = []
    for env_id, st in stats_by_env.items():
        finished = st['accepted'] + st['easy'] + st['given_up'] + st['fallback'] + st['pending_dropped']
        for key in ('prompts_drawn', 'prompts_resumed', 'rounds', 'samples', 'easy', 'given_up',
                    'carried', 'pending_dropped', 'accepted', 'accepted_first_round',
                    'fallback', 'evicted', 'slots', 'infra_errors', 'deadline_cut',
                    'deadline_resumed', 'deadline_dropped', 'groups_emitted',
                    'tldr_conditioned', 'tldr_solved',
                    'tldr_insights', 'tldr_insight_failures', 'tldr_sft_samples'):
            total[key] += st.get(key, 0)
        total['finished'] += finished
        samples_per_prompt.extend(st['samples_per_prompt'])
        if finished:
            metrics[f'{env_id}_ngu_give_up_rate'] = st['given_up'] / finished
            metrics[f'{env_id}_ngu_easy_rate'] = st['easy'] / finished
    if not total:
        return metrics
    finished = max(total['finished'], 1)
    metrics.update({
        'ngu_prompts_drawn': total['prompts_drawn'],
        'ngu_prompts_resumed': total['prompts_resumed'],
        'ngu_samples_generated': total['samples'],
        'ngu_samples_per_slot': total['samples'] / max(total['slots'], 1),
        'ngu_give_up_rate': total['given_up'] / finished,
        'ngu_easy_rate': total['easy'] / finished,
        'ngu_carried': total['carried'],
        'ngu_pending_dropped': total['pending_dropped'],
        'ngu_accept_rate': total['accepted'] / finished,
        'ngu_accepted_first_round_frac': total['accepted_first_round'] / max(total['accepted'], 1),
        'ngu_fallback_groups': total['fallback'],
        'ngu_evicted_samples': total['evicted'],
        'infra_error_samples': total['infra_errors'],
        'deadline_cut_samples': total['deadline_cut'],
        'deadline_resumed_samples': total['deadline_resumed'],
        'deadline_dropped_samples': total['deadline_dropped'],
        'groups_admitted': total['groups_emitted'],
        'tldr_conditioned_attempts': total['tldr_conditioned'],
        'tldr_solved_attempts': total['tldr_solved'],
        'tldr_insights': total['tldr_insights'],
        'tldr_insight_failures': total['tldr_insight_failures'],
        'tldr_sft_samples': total['tldr_sft_samples'],
    })
    if samples_per_prompt:
        metrics['ngu_mean_samples_per_prompt'] = float(np.mean(samples_per_prompt))
        metrics['ngu_max_samples_per_prompt'] = float(np.max(samples_per_prompt))
    return metrics


_MIX_GUARD = None
_MIX_GUARD_LAST: dict = {}  # the last collection's mix metrics, also sent with the training metrics


def group_mix_guard_metrics(stats_by_env: dict[str, dict]) -> dict:
    """Per-environment share of the admitted groups (this collection and a window) vs the
    WeightedMultiTask target mix; warns when a deadline run's mix drifts (megatron/rl/mix_guard.py).
    Called once per collection."""
    global _MIX_GUARD, _MIX_GUARD_LAST
    from megatron.rl.mix_guard import MixGuard, group_mix_metrics, target_mix
    from megatron.rl.settings import rl_setting

    if not stats_by_env:
        return {}
    if _MIX_GUARD is None:
        _MIX_GUARD = MixGuard(tol=rl_setting('rl_mix_guard_tol'),
                              window=rl_setting('rl_mix_guard_window'))
    target = target_mix(_ROLLOUT_AGENT)
    metrics = group_mix_metrics(stats_by_env, target)
    metrics.update(_MIX_GUARD.update(stats_by_env, target))
    _MIX_GUARD_LAST = dict(metrics)
    return metrics


def collect_adaptive_stats() -> dict[str, dict]:
    """The rank-0 agents' adaptive-sampling stats of the last collection, keyed by env_id
    (full async RL: those of the batch the trainer took, not of the one being generated)."""
    if _ASYNC_PRODUCER is not None and _ASYNC_BATCH_STATS is not None \
            and threading.current_thread() is threading.main_thread():
        return _ASYNC_BATCH_STATS
    out = {}
    for i, agent in enumerate(_sub_agents()):
        st = getattr(agent, 'adaptive_stats', None)
        if st:
            out[getattr(agent, 'env_id', None) or f'agent_{i}'] = st
    return out


def group_algo_metrics(group_stats: RolloutStats) -> dict:
    """Scalars on length shaping, group sizes and NGU staleness of one collection."""
    m = {}
    if group_stats.is_truncated_fraction is not None:
        m['is_weight_truncated_fraction'] = group_stats.is_truncated_fraction
    for key in ('mean_abs_logprob_diff', 'mean_inf_train_prob_abs_diff', 'max_inf_train_prob_abs_diff'):
        if getattr(group_stats, key, None) is not None:
            m[key] = getattr(group_stats, key)
    rs = group_stats.replay_stats
    if rs and rs.get('routed'):
        m['replay_forced_fraction'] = rs.get('forced', 0.0) / rs['routed']
        forced = max(rs.get('forced', 0.0), 1.0)
        m['replay_flip_rate'] = rs.get('flips', 0.0) / forced
        m['replay_flip_above_tau_rate'] = rs.get('flips_above_tau', 0.0) / forced
        for k in ('flip_margin_p50', 'flip_margin_p99', 'flip_margin_max'):
            if k in rs:
                m[f'replay_{k}'] = rs[k]
    for k, v in (rs or {}).items():
        if k.startswith('noreplay_'):
            m[k] = v
    sizes = [len(g) for g in group_stats.rewards]
    m['mean_group_size'] = float(np.mean(sizes))
    m['max_group_size'] = int(max(sizes))
    m['min_group_size'] = int(min(sizes))
    if group_stats.raw_rewards is not None:
        flat = lambda xs: [x for g in xs for x in g]  # noqa: E731
        m['mean_raw_reward'] = float(np.mean(flat(group_stats.raw_rewards)))
        m['mean_shaped_reward'] = float(np.mean(flat(group_stats.rewards)))
        m['mean_response_length'] = float(np.mean(flat(group_stats.response_lens)))
        m['truncated_fraction'] = float(np.mean(flat(group_stats.truncated)))
        m['mean_overlong_reward'] = float(np.mean(flat(group_stats.overlong)))
        m['mean_length_bonus'] = float(np.mean(flat(group_stats.length_bonus)))
    meta = group_stats.group_meta or []
    if any(g.get('ngu_outcome') for g in meta):
        n = sum(sizes)
        m['ngu_stale_sample_fraction'] = sum(g.get('ngu_num_stale') or 0 for g in meta) / max(n, 1)
        m['ngu_fallback_group_fraction'] = (
            sum(g.get('ngu_outcome') == 'fallback' for g in meta) / max(len(meta), 1))
        accepted = [g for g in meta if g.get('ngu_outcome') == 'accept']
        if accepted:
            rounds = [g['ngu_rounds'] for g in accepted]
            m['ngu_mean_accept_rounds'] = float(np.mean(rounds))
            m['ngu_max_accept_rounds'] = int(max(rounds))
            for k in (1, 2, 4):
                m[f'ngu_solved_within_{k}_rounds'] = float(np.mean([r <= k for r in rounds]))
            m['ngu_mean_collections_per_prompt'] = float(
                np.mean([g.get('ngu_collections') or 1 for g in accepted]))
    return m


def _collect_rollout_pipeline_metrics() -> dict:
    """Snapshot per-pipeline instrumentation into wandb-loggable scalars.

    Walks the live rollout agent (set by get_rollout_generator) and, for each
    sub-agent with an active _RolloutPipeline, reads queue sizes, gate state,
    per-stage dwell times, and rate counters. Accumulators are reset after
    reading; point-in-time values (queue sizes, gate held) are re-read next
    call. Keys follow the existing f"{env_id}_{metric}" convention.
    """
    if _ROLLOUT_AGENT is None:
        return {}
    sub_agents = (
        _ROLLOUT_AGENT.agents
        if isinstance(_ROLLOUT_AGENT, WeightedMultiTask)
        else [_ROLLOUT_AGENT]
    )
    metrics: dict = {}
    for sub_agent in sub_agents:
        pipeline = getattr(sub_agent, "_active_pipeline", None)
        if pipeline is None:
            continue
        env_id = getattr(sub_agent, "env_id", "") or "rollout"
        gate = pipeline.gate
        metrics.update({
            # Queue sizes and gate held are point-in-time reads.
            f"{env_id}_pipeline_infer_queue_size": pipeline.infer_queue.qsize(),
            f"{env_id}_pipeline_assemble_queue_size": pipeline.assemble_queue.qsize(),
            f"{env_id}_pipeline_output_queue_size": pipeline.output_queue.qsize(),
            f"{env_id}_pipeline_assemble_pending_groups": len(pipeline._assemble_pending),
            f"{env_id}_pipeline_consume_pending_groups": len(pipeline._consume_pending),
            f"{env_id}_pipeline_gate_capacity": gate.capacity,
            f"{env_id}_pipeline_gate_held": gate.held,
            f"{env_id}_pipeline_gate_utilization": (
                gate.held / gate.capacity if gate.capacity else 0.0
            ),
            # Counters below accumulate since the previous collection.
            f"{env_id}_pipeline_gate_prepare_blocked_seconds": gate.prepare_blocked_seconds,
            f"{env_id}_pipeline_gate_acquire_calls": gate.acquire_calls,
            f"{env_id}_pipeline_gate_release_calls": gate.release_calls,
            f"{env_id}_pipeline_prepared_count": pipeline.prepared_count,
            f"{env_id}_pipeline_inferred_count": pipeline.inferred_count,
            f"{env_id}_pipeline_assembled_count": pipeline.assembled_count,
            f"{env_id}_pipeline_yielded_count": pipeline.yielded_count,
        })
        for name, samples in (
            ("infer_queue_dwell", pipeline.infer_queue_dwell),
            ("engine_dwell", pipeline.engine_dwell),
            ("assemble_queue_dwell", pipeline.assemble_queue_dwell),
            ("output_queue_dwell", pipeline.output_queue_dwell),
        ):
            if samples:
                arr = np.asarray(samples, dtype=np.float64)
                metrics[f"{env_id}_pipeline_mean_{name}_s"] = float(arr.mean())
                metrics[f"{env_id}_pipeline_max_{name}_s"] = float(arr.max())
                metrics[f"{env_id}_pipeline_p50_{name}_s"] = float(np.percentile(arr, 50))
                metrics[f"{env_id}_pipeline_p99_{name}_s"] = float(np.percentile(arr, 99))
        # Reset accumulators; queue sizes and gate held are point-in-time.
        pipeline.infer_queue_dwell = []
        pipeline.engine_dwell = []
        pipeline.assemble_queue_dwell = []
        pipeline.output_queue_dwell = []
        pipeline.prepared_count = 0
        pipeline.inferred_count = 0
        pipeline.assembled_count = 0
        pipeline.yielded_count = 0
        gate.prepare_blocked_seconds = 0.0
        gate.acquire_calls = 0
        gate.release_calls = 0

    # WeightedMultiTask work distribution (agent_slots / agent_pgts).
    dist = getattr(_ROLLOUT_AGENT, "latest_distribution", None)
    if dist:
        # An env_id can appear more than once in the config (e.g. an active
        # entry plus an evaluation-only twin with zero weight). Sum per
        # env_id so the zero twin does not overwrite the active entry.
        per_env: dict = {}
        for env_id, groups, pgt, slots in zip(
            dist["env_ids"], dist["agent_groups"], dist["agent_pgts"], dist["agent_slots"]
        ):
            g, p, s = per_env.get(env_id, (0, 0, 0.0))
            per_env[env_id] = (g + groups, p + pgt, s + slots)
        for env_id, (groups, pgt, slots) in per_env.items():
            metrics[f"{env_id}_agent_groups"] = groups
            metrics[f"{env_id}_agent_pgts"] = pgt
            metrics[f"{env_id}_agent_slots"] = slots
        metrics["multitask_total_pgt"] = dist["total_pgt"]
    metrics.update(adaptive_sampling_metrics(collect_adaptive_stats()))
    metrics.update(_MIX_GUARD_LAST)
    return metrics


def maybe_log_training_metrics(
    group_stats: RolloutStats,
    current_iteration: int,
    tokenizer: MegatronTokenizer,
    example_groups: dict[str, list[TokenRollout | Rollout]],
):
    """Log training metrics if writers are available.

    Args:
        group_stats: RolloutStats object to pass to writers.
        current_iteration: Current training iteration.
        tokenizer: Tokenizer to untokenize trajectories for logging.
        example_groups: A dict with values as list of rollouts of one group to log examples of trajectories. Keys are env names.
    """

    wandb_writer = get_wandb_writer()
    tb_writer = get_tensorboard_writer()
    if tb_writer:
        tb_writer.add_scalar('mean_reward', np.mean([np.mean(g) for g in group_stats.rewards]), current_iteration)

    # Pipeline instrumentation lives on rank 0 (the only rank that drives
    # rollout generation), while the wandb writer lives on the last rank.
    # Collect on rank 0 and broadcast so the writer rank can log it. This is
    # a collective, so it must run on every rank before the early return.
    pipeline_metrics = _collect_rollout_pipeline_metrics()
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        payload = [pipeline_metrics]
        dist.broadcast_object_list(payload, src=0)
        pipeline_metrics = payload[0]

    if not wandb_writer:
        return

    # We log these metrics for the aggregated data, no split per env.
    metrics = {
        'min_piold_to_inf_prob': group_stats.min_piold_to_inf_prob,
        'max_piold_to_inf_prob': group_stats.max_piold_to_inf_prob,
        'mean_piold_to_inf_prob': group_stats.mean_piold_to_inf_prob,
        'min_inf_train_prob_abs_diff': group_stats.min_inf_train_prob_abs_diff,
        'max_inf_train_prob_abs_diff': group_stats.max_inf_train_prob_abs_diff,
        'mean_inf_train_prob_abs_diff': group_stats.mean_inf_train_prob_abs_diff,
        'min_inf_prob': group_stats.min_inf_prob,
        'max_inf_prob': group_stats.max_inf_prob,
        'mean_inf_prob': group_stats.mean_inf_prob,
    }
    metrics.update(group_algo_metrics(group_stats))
    accept_rounds = [g['ngu_rounds'] for g in (group_stats.group_meta or [])
                     if g.get('ngu_outcome') == 'accept']
    if accept_rounds:
        metrics['ngu_accept_rounds_hist'] = wandb_writer.plot.histogram(
            wandb_writer.Table(columns=['rounds'], data=[[r] for r in accept_rounds]),
            'rounds', 'NGU rounds until solved')
    metrics['group_size_hist'] = wandb_writer.plot.histogram(
        wandb_writer.Table(columns=['size'], data=[[len(g)] for g in group_stats.rewards]),
        'size', 'Group sizes (samples per prompt)')

    traj_lens = group_stats.traj_lens
    turn_lens = group_stats.turn_lens
    rewards = group_stats.rewards
    num_turns = group_stats.num_turns
    advantages = group_stats.advantages
    policy_epoch = group_stats.policy_epoch
    kv_cache_epoch = group_stats.kv_cache_epoch
    completed_epochs = group_stats.completed_epochs
    num_evictions = group_stats.num_evictions

    metrics = metrics | prep_wandb_metrics(wandb_writer=wandb_writer,
        traj_lens=traj_lens, turn_lens=turn_lens, rewards=rewards, num_turns=num_turns, advantages=advantages,
        policy_epoch=policy_epoch, kv_cache_epoch=kv_cache_epoch, completed_epochs=completed_epochs,
        num_evictions=num_evictions, current_iteration=current_iteration)
    env_stats = lambda cont, idx: [cont[i] for i in idx]
    group_turn_counts = [sum(nt) for nt in num_turns]

    for env_id in set(group_stats.env_ids):
        env_idx = [i for i, eidx in enumerate(group_stats.env_ids) if eidx == env_id]

        # Advantages are flattened, we need to be more careful with those.
        env_advantages = []
        for i in env_idx:
            st = sum(group_turn_counts[:i])
            end = st + group_turn_counts[i]
            env_advantages.extend(advantages[st:end])

        env_metrics = prep_wandb_metrics(wandb_writer=wandb_writer, traj_lens=env_stats(traj_lens, env_idx),
            turn_lens=env_stats(turn_lens, env_idx),
            rewards=env_stats(rewards, env_idx),
            num_turns=env_stats(num_turns, env_idx),
            advantages=env_advantages,
            policy_epoch=env_stats(policy_epoch, env_idx),
            kv_cache_epoch=env_stats(kv_cache_epoch, env_idx),
            completed_epochs=env_stats(completed_epochs, env_idx),
            num_evictions=env_stats(num_evictions, env_idx),
            current_iteration=current_iteration,
            example_group=example_groups[env_id],
            tokenizer=tokenizer,
        )
        for k, v in env_metrics.items():
            metrics[f"{env_id}_{k}"] = v

    # Per-pipeline instrumentation (queue sizes, gate state, per-stage
    # timings) and the multi-task work distribution, collected on rank 0
    # and broadcast above.
    metrics.update(pipeline_metrics)

    wandb_writer.log(metrics, step=current_iteration)


PAD_TURN_UNIT = (None, -1)
"""Special filler entry to pad rollout turns for logprobs calculation.
Used to equalize per-rank trajectory counts without contributing to the loss."""


def prepare_trajectories(
    rollout_turns: list[tuple[TokenRollout | Rollout | None, int]],
    tokenizer: MegatronTokenizer,
    seq_length: int,
    skip_bos_token: bool,
):
    """Pad trajectories and extract the generation masks.

    Args:
        rollout_turns: (rollout, turn_idx) pairs; each pair becomes one trajectory.
        tokenizer: Tokenizer to get the padding token and potentially tokenize.
        seq_length:  Maximum sequence length to pad to.

    Returns:
        Trajectories, their generation masks, and per-row inference logprobs
        (unpadded tensor per real row, None per PAD row).

    Raises:
        ValueError:
    """
    # Track counts for each environment ID
    env_id_counts = Counter()

    DEFAULT_PAD_TOKENS = ['<|finetune_right_pad_id|>', '<SPECIAL_999>']

    if tokenizer.library == "huggingface":
        tokenizer : HuggingFaceTokenizer
        if tokenizer.pad is None:  # (id 0 is a valid pad: <unk> after the fallback below)
            for pad_token in DEFAULT_PAD_TOKENS:
                if pad_token in tokenizer._tokenizer.tokenizer.get_vocab():
                    log_single_rank(
                        logger, logging.INFO, f"Updating tokenizer pad token to {pad_token}"
                    )
                    tokenizer._tokenizer.pad_token = pad_token
                    break
            else:
                raise ValueError("No pad token found in tokenizer vocabulary")
        # a pad id outside the embedding (the agent tokenizer's <pad> is id 262144 = the padded
        # vocabulary size) indexes out of bounds in the forward / logprob gather: pad with <unk>
        n_rows = getattr(get_args(), 'padded_vocab_size', None)
        if n_rows and tokenizer.pad is not None and tokenizer.pad >= n_rows:
            for pad_token in ['<unk>'] + DEFAULT_PAD_TOKENS:
                pad_id = tokenizer._tokenizer.tokenizer.get_vocab().get(pad_token)
                if pad_id is not None and pad_id < n_rows:
                    log_single_rank(
                        logger, logging.INFO,
                        f"Pad id {tokenizer.pad} is outside the {n_rows}-row embedding: padding with {pad_token}",
                    )
                    tokenizer._tokenizer.pad_token = pad_token
                    break
            else:
                raise ValueError(f"pad id {tokenizer.pad} >= padded vocab {n_rows} and no fallback pad token")
    elif tokenizer.library == "tiktoken":
        assert "<SPECIAL_233>" in tokenizer.vocab, "Pad token is NOT in the tokenizer"
        tokenizer._pad_id = tokenizer.vocab["<SPECIAL_233>"]

    log_single_rank(logger, logging.INFO, f"Tokenizer vocab size: {tokenizer.vocab_size}")
    log_single_rank(
        logger,
        logging.INFO,
        f"Tokenizer PAD: '{tokenizer.detokenize([tokenizer.pad])} ({tokenizer.pad})'",
    )
    log_single_rank(
        logger,
        logging.INFO,
        f"Tokenizer EOD: '{tokenizer.detokenize([tokenizer.eod])} ({tokenizer.eod})'",
    )

    trajs = []
    generation_masks = []
    inference_logprobs = []
    for rollout, turn_idx in rollout_turns:
        if rollout is None:
            # PAD_TURN_UNIT: inert filler so all DP ranks hold the same number of
            # trajectories. All pad tokens, nothing generated, no inference logprobs.
            trajs.append([tokenizer.pad] * seq_length)
            generation_masks.append([False] * seq_length)
            inference_logprobs.append(None)
            continue
        # traj, gen mask and logprobs are per-turn lists on the rollout;
        # single-turn environments just have single-element lists.
        # We assume that all the structs above have the same lengths (number of turns).
        trajectory = (
            copy.deepcopy(rollout.trajectory[turn_idx])
            if isinstance(rollout, TokenRollout)
            else tokenizer.tokenize(rollout.trajectory)[turn_idx]
        )
        inf_logprobs = rollout.logprobs[turn_idx] if rollout.logprobs is not None else None
        generation_mask = (
            copy.deepcopy(rollout.generation_mask[turn_idx])
            if isinstance(rollout, TokenRollout)
            else None
        )
        length = len(trajectory)
        assert length <= seq_length, "Rollout too long, how did this happen?"

        if length < seq_length:
            trajectory.extend([tokenizer.pad] * (seq_length - length))
            if generation_mask:
                generation_mask.extend([False] * (seq_length - length))
        trajs.append(trajectory)
        generation_masks.append(generation_mask)

        if inf_logprobs is not None:
            inf_logprobs_tensor = torch.Tensor(inf_logprobs)
            # Don't pad individual logprobs here - padding happens later if needed
            inference_logprobs.append(inf_logprobs_tensor)
        else:
            inference_logprobs.append(None)

        if turn_idx == 0:
            env_id_counts[rollout.env_id] += 1

    if torch.distributed.is_initialized():
        logger.info(f"[{dist.get_rank()}] Rollout counts:")
        for env_id, count in env_id_counts.items():
            logger.info(f"[{dist.get_rank()}] \t{env_id}: {count}")

    generation_masks = torch.tensor(generation_masks, dtype=torch.bool, device='cpu')
    trajs = torch.tensor(trajs, device='cpu')

    # Some sanity checks regarding the tokenization. Pad units start with the pad
    # token rather than bos, so the bos-equality check only applies to real rows.
    real_rows = torch.tensor(
        [rollout is not None for rollout, _ in rollout_turns], dtype=torch.bool
    )
    if not skip_bos_token:
        assert (
            tokenizer.bos is None or (trajs[real_rows][:, 0] == tokenizer.bos).all()
        ), "First token should be bos"
    else:
        assert (
            tokenizer.bos is None or (trajs[:, 0] != tokenizer.bos).all()
        ), "First token should not be bos"
    assert (
        tokenizer.bos is None or (trajs[:, 1] != tokenizer.bos).all()
    ), "Second token should not be bos"
    assert (
        (trajs * generation_masks.int() == tokenizer.eod).sum(axis=1) <= 1
    ).all(), "Only one eod per trajectory in generated tokens."
    # TODO(rkirby):
    # We should avoid the tokenizer pad token being the same as the eod token for proper loss masking,
    # But now the deepseek tokenizer has the pad token set to eod, we need to handle this.
    # assert (tokenizer.pad != tokenizer.eod), "Pad and eod should be different"
    return trajs, generation_masks, inference_logprobs


def logprobs_forward_step(data_iterator, model, is_correction, packing_context=None):
    # Avoid self.training checks which will trigger cudagraph capture; this path reuses
    # the forward pass from training after it has been captured on the 1st iteration.
    model.eval()

    if packing_context is not None:
        # When using sequence packing, the data iterator returns a tuple with a single element, the bin index.
        bin_tensor = next(data_iterator)[0]
        set_routing_replay_for_bin(bin_tensor.item(), packing_context)
        #TODO(jalbericiola): change for named tuple
        (b_trajs, _, _, _, b_posids, _, _, _, _, _, b_packed_seq_params) = (
            load_packed_data_by_index(bin_tensor.item(), packing_context, is_correction)
        )
    else:
        b_trajs, b_posids = next(data_iterator)
        b_packed_seq_params = None

    logprobs = (
        get_logprobs(
            model,
            b_trajs.cuda(),
            b_posids.cuda(),
            no_grad=True,
            sequence_packing=packing_context is not None,
            packed_seq_params=b_packed_seq_params,
        ),
        None,
    )
    model.train()
    return logprobs


def compute_logprobs_batch(
    model,
    data_loader,
    forward_backward_func,
    packing_context,
    trajs_batch_size, # n_bins for seq packing, and batch_size for non seq packing
    seq_length,
    logprobs_batch_size,
    decoder_seq_length,
    dtype,
    pp_group,
    is_correction,
    collect_non_loss_data=False,
):
    """Compute logprobs for all batches in the data loader."""
    logprobs_list = []
    data_iterator = iter(data_loader)
    for i in range(len(data_loader)):
        output_tensor = forward_backward_func(
            forward_step_func=partial(logprobs_forward_step, is_correction=is_correction, packing_context=packing_context),
            data_iterator=data_iterator,
            model=model,
            num_microbatches=1,
            seq_length=seq_length,
            micro_batch_size=logprobs_batch_size,
            decoder_seq_length=decoder_seq_length,
            forward_only=True,
            adjust_tensor_shapes_fn=None,
            collect_non_loss_data=collect_non_loss_data,
        )
        if is_pp_last_stage(pp_group):
            logprobs_list.append(output_tensor[0].detach())

    if is_pp_last_stage(pp_group):
        logprobs = torch.concat(logprobs_list, dim=0)
        assert logprobs.dtype == dtype
    else:
        logprobs = torch.empty(
            trajs_batch_size,
            seq_length-1,
            dtype=dtype,
            device=torch.cuda.current_device(),
        )

    # Only PP>1 needs a broadcast from the last stage; for PP=1 the output is already local.
    if get_pg_size(pp_group) > 1:
        dist.broadcast(logprobs, src=get_pp_last_rank(pp_group), group=pp_group)
    return logprobs.cpu()


def prepare_data_for_update(
    model: list[LanguageModule],
    ref_state_dict: Dict[str, Any],
    rollouts: GroupedRollouts,
    tokenizer: MegatronTokenizer,
    sequence_packing: bool,
    is_correction: bool,
) -> tuple[RerunDataIterator, RolloutStats, dict]:
    """Extract data for the update from raw rollouts.

    Args:
        model: Current policy as the zero-eth element.
        ref_state_dict: Reference policy state dict.
        rollouts: Rollouts to extract the data from.
        tokenizer: Tokenizer to pad/tokenize data.
        sequence_packing: Use sequence packing if True.
        is_correction: Prepare data for IS correction if True.

    Returns:
        Tuple of (cycled iterator over dataset batches, group stats, example groups per env).
    """
    args = get_args()
    nvtx_range = get_nvtx_range()
    runtime_state = get_rl_runtime_state()

    if args.cuda_graph_impl != "none" and not args.rl_training_cuda_graphs:
        lang_module = (
            model[0].module.module if hasattr(model[0].module, "module") else model[0].module
        )
        toggle_cuda_graphs(lang_module, "none")

    model = model[0]
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)

    with nvtx_range("rl/prepare-data-for-update", time=True):
        rollouts, num_infra = drop_infra_error_rollouts(rollouts)
        if num_infra:
            log_single_rank(logger, logging.WARNING,
                            f"dropped {num_infra} rollout(s) with infrastructure errors")
        # RLTL;DR internalization samples (sft_weight): no GRPO group, advantage 0, SFT loss
        rollouts, sft_rollouts = split_sft_rollouts(rollouts)
        export = getattr(args, 'rl_tldr_export', None)
        if export and sft_rollouts and torch.distributed.get_rank() == 0:
            # SFTL;DR data: (task, insights) per group
            with open(export, 'a') as f:
                for r in sft_rollouts:
                    f.write(json.dumps({'iteration': args.curr_iteration, 'env_id': r.env_id,
                                        'problem_id': r.problem_id,
                                        'task': getattr(r, 'tldr_task', None),
                                        'insights': getattr(r, 'tldr_insights', [])}) + '\n')
        with nvtx_range("rl/compute-group-stats", time=True):
            group_stats = compute_group_stats(
                rollouts, tokenizer, args.seq_length, algo=get_group_algo_config(args)
            )
            group_stats.num_sft_samples = len(sft_rollouts)
            all_advantages = list(group_stats.advantages) + [
                0.0 for r in sft_rollouts for _ in r.trajectory]
            # TODO(vitalyk): why do we need global_advantages here? go inside packing
            advantages = global_advantages = torch.tensor(all_advantages, dtype=dtype).cuda()

        # Now split the rollouts across the data parallel ranks for training
        # This needs to be done at this point because we are about to calculate logprobs
        # Note :- For EP, do not use the expert data parallel group here. Always
        # use the regular data parallel group.

        # Get example group per environment to log their rollouts.
        example_groups = {}
        for g in rollouts:
            if g[0].env_id not in example_groups:
                example_groups[g[0].env_id] = g

        # Let's expand rollouts getting rid of the groups.
        # We need this to correctly split the rollouts across dp groups.
        # And we do not actually need them grouped in anything below anyways.
        rollouts = [r for g in rollouts for r in g] + sft_rollouts

        # We might sample more than we consume in one step.
        samples_ratio_per_step = args.global_batch_size / (args.grpo_prompts_per_step * args.grpo_group_size)
        assert samples_ratio_per_step <= 1, "You cannot use more data than you sampled."

        # Multi-turn rollouts contribute one trainable trajectory per turn, and turn counts vary.
        # Flatten to single turns and split the turns across DP ranks.

        # advantages is already one entry per turn, so it is sliced with the same range.
        rollout_turns = [
            (rollout, turn_idx)
            for rollout in rollouts
            for turn_idx in range(len(rollout.trajectory))
        ]
        if not rollout_turns:
            raise RuntimeError(
                f"prepare_data_for_update: 0 usable trajectories from {len(rollouts)} rollout(s). "
                "All rollouts have empty trajectories."
            )
        # --grpo-loss-aggregation: per-collection constants (loss tokens / sequences per optimizer
        # step), from the global rollout list every rank holds
        aggregation = getattr(args, 'grpo_loss_aggregation', 'legacy')
        if aggregation != 'legacy':
            runtime_state.loss_normalizer = make_loss_normalizer(
                aggregation,
                [
                    sum(1 for m in rollout.generation_mask[turn_idx] if m)
                    if isinstance(rollout, TokenRollout) and rollout.generation_mask is not None
                    else len(rollout.trajectory[turn_idx])
                    for rollout, turn_idx in rollout_turns
                ],
                steps_per_pass=round(1 / samples_ratio_per_step),
                const_len=getattr(args, 'grpo_loss_const_length', None) or args.seq_length,
            )
        else:
            runtime_state.loss_normalizer = None

        data_parallel_world_size = mpu.get_data_parallel_world_size()
        # The total turn count is data-dependent, so it needs to be padded.
        pad_to_multiple = data_parallel_world_size * args.micro_batch_size
        if pad_n := -len(rollout_turns) % pad_to_multiple:
            rollout_turns = rollout_turns + [PAD_TURN_UNIT] * pad_n
            advantages = global_advantages = torch.cat(
                [advantages, torch.zeros(pad_n, dtype=advantages.dtype, device=advantages.device)]
            )
        total_turns_sampled = len(rollout_turns)
        # routing replay: rows per global turn (the packed bins index the gathered, global order)
        runtime_state.replay_rows = (
            replay_rows_per_turn(rollout_turns)
            if getattr(args, 'rl_routing_replay', 'off') != 'off' else None
        )
        runtime_state.sft_weights = [
            float(getattr(r, 'sft_weight', 0.0) or 0.0) if r is not None else 0.0
            for r, _ in rollout_turns
        ]
        if sft_rollouts and not sequence_packing:
            raise RuntimeError("RLTL;DR SFT samples need --rl-use-sequence-packing")
        from megatron.core.transformer.moe import rl_routing_replay
        rl_routing_replay.clear()
        rl_routing_replay.pop_stats()

        has_inference_logprobs = any(isinstance(rollout, TokenRollout) for rollout, _ in rollout_turns)

        if data_parallel_world_size > 0:
            data_split_size = len(rollout_turns) // data_parallel_world_size
            data_split_range = (
                mpu.get_data_parallel_rank() * data_split_size,
                (mpu.get_data_parallel_rank() + 1) * data_split_size,
            )
            rollout_turns = rollout_turns[data_split_range[0] : data_split_range[1]]
            advantages = advantages[data_split_range[0] : data_split_range[1]]
            # First we calculate them on a global level and then we split and recalculate on a local level.
            # Sequence packing and reporting needs it global but non-packing wants it local.

        with nvtx_range("rl/prepare-trajectories", time=True):
            trajs, generation_masks, inference_logprobs = prepare_trajectories(
                rollout_turns, tokenizer, args.seq_length, args.rl_skip_bos_token,
            )
        if not has_inference_logprobs:
            inference_logprobs = None
        elif sequence_packing:
            # Pad each row to seq_length and stack; an all-PAD (all-None) local slice becomes an
            # all-zero [num_rows, seq_length] tensor so this rank still joins the all_gather.
            inference_logprobs = _pad_nonnull_with_zeros(inference_logprobs, args.seq_length)

        packing_context = None
        # Build trajectories based on sequence packing or standard processing
        if sequence_packing:
            with nvtx_range("rl/sequence-packing", time=True):
                runtime_state.packing_context = packing_context = pack_all_trajectories(
                    trajs,
                    generation_masks,
                    inference_logprobs,
                    global_advantages,
                    args.seq_length,
                    args.rl_sequence_packing_max_sequences_per_bin,
                    args.rl_sequence_packing_algo
                    )

                compute_trajs = packing_context.packed_trajs
                compute_position_ids = packing_context.packed_position_ids
                # Use batch_size=1 for packed computation to enable proper attention masking
                # via PackedSeqParams (TE needs cu_seqlens per bin)
                dataset = TensorDataset(torch.arange(len(compute_trajs)))
                data_loader = DataLoader(dataset, batch_size=1)
                logprobs_batch_size = 1
        else:
            # Always compute standard masks for the original data (we'll need them later)
            with nvtx_range("rl/get-ltor-masks", time=True):
                _, original_loss_mask, original_position_ids = get_ltor_masks_and_position_ids(
                    trajs,
                    tokenizer.eod,
                    tokenizer.pad,
                    args.reset_position_ids,
                    args.reset_attention_mask,
                    eod_mask_loss=False,
                    pad_mask_loss=True,
                )
                original_loss_mask[~generation_masks] = 0.0
                compute_trajs = trajs
                compute_position_ids = original_position_ids
                data_loader = DataLoader(
                    TensorDataset(compute_trajs, compute_position_ids),
                    batch_size=args.micro_batch_size,
                )
                logprobs_batch_size = args.micro_batch_size


        with torch.no_grad(), nvtx_range("rl/compute-logprobs", time=True):
            # Before we can update the model, we need to get the logprobs for the \pi_{old} model.

            forward_backward_func = get_forward_backward_func()
            if args.cuda_graph_impl == "full_iteration":
                forward_backward_func = FullCudaGraphWrapper(
                    forward_backward_func,
                    cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
                    use_single_mempool=args.cuda_graph_use_single_mempool,
                )

            dtype = (
                torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32)
            )

            pg_collection = get_attr_wrapped_model(model, "pg_collection")
            pp_group = pg_collection.pp

            with torch.no_grad(), nvtx_range("rl/compute-old-logprobs", time=True):
                old_logprobs = compute_logprobs_batch(
                    model=model,
                    data_loader=data_loader,
                    forward_backward_func=forward_backward_func,
                    packing_context=packing_context,
                    trajs_batch_size=len(compute_trajs),
                    seq_length=args.seq_length,
                    logprobs_batch_size=logprobs_batch_size,
                    decoder_seq_length=args.decoder_seq_length,
                    dtype=dtype,
                    pp_group=pp_group,
                    is_correction=args.rl_inference_logprobs_is_correction,
                )
                group_stats.replay_stats = rl_routing_replay.pop_stats() or None

            if ref_state_dict is None:
                # no KL term (--grpo-kl-beta 0): no reference weights are kept, the KL is exactly 0
                ref_logprobs = old_logprobs.clone()
            else:
                with torch.no_grad(), nvtx_range("rl/compute-ref-logprobs", time=True):
                    # We need to load the ref model state dict and compute the logprobs for the ref model
                    cur_st_dict = {
                        k: (v.cpu() if v is not None else v) for k, v in model.state_dict().items()
                    }
                    model.load_state_dict(ref_state_dict)
                    ref_logprobs = compute_logprobs_batch(
                        model=model,
                        data_loader=data_loader,
                        forward_backward_func=forward_backward_func,
                        packing_context=packing_context,
                        trajs_batch_size=len(compute_trajs),
                        seq_length=args.seq_length,
                        logprobs_batch_size=logprobs_batch_size,
                        decoder_seq_length=args.decoder_seq_length,
                        dtype=dtype,
                        pp_group=pp_group,
                        is_correction=args.rl_inference_logprobs_is_correction,
                    )

                    # logprobs are [b, seq, h] now.
                    model.load_state_dict(cur_st_dict)

                    with nvtx_range("rl/synchronize-cuda-and-collect-garbage", time=True):
                        torch.cuda.synchronize()
                        gc.collect()
                        torch.cuda.empty_cache()


        if sequence_packing:
            with nvtx_range("rl/pack-logprobs", time=True):
                # Store logprobs on gpu in packing context
                # Since PackingContext is a dataclass, we add these as new attributes
                packing_context.old_logprobs = old_logprobs.cuda()
                packing_context.ref_logprobs = ref_logprobs.cuda()

                if inference_logprobs is not None:
                    # Pack the inference logprobs using the helper function
                    # We do this for logging purposes even if is_correction is disabled
                    packed_inference_logprobs, packed_inference_filled_mask = (
                        pack_inference_logprobs(
                            inference_logprobs=packing_context.original_inference_logprobs,
                            packing_info=packing_context.packing_info,
                            generation_masks=packing_context.original_generation_masks,
                            bin_size=args.seq_length,
                        )
                    )

                    # Compute statistics for logging using packed data
                    compute_packed_inference_logprobs_stats(
                        old_logprobs=old_logprobs,
                        packed_inference_logprobs=packed_inference_logprobs,
                        packed_loss_mask=packing_context.packed_loss_mask,
                        group_stats=group_stats,
                        filled_mask=packed_inference_filled_mask,
                    )
                    if getattr(args, 'rl_routing_replay_compare', False) and \
                            runtime_state.replay_rows is not None:
                        # diagnostic: the same pi_old forward without replay vs the engine's logprobs
                        rows, runtime_state.replay_rows = runtime_state.replay_rows, None
                        try:
                            with torch.no_grad():
                                plain = compute_logprobs_batch(
                                    model=model, data_loader=data_loader,
                                    forward_backward_func=forward_backward_func,
                                    packing_context=packing_context,
                                    trajs_batch_size=len(compute_trajs), seq_length=args.seq_length,
                                    logprobs_batch_size=logprobs_batch_size,
                                    decoder_seq_length=args.decoder_seq_length, dtype=dtype,
                                    pp_group=pp_group,
                                    is_correction=args.rl_inference_logprobs_is_correction,
                                )
                        finally:
                            runtime_state.replay_rows = rows
                        ref = SimpleNamespace()
                        compute_packed_inference_logprobs_stats(
                            old_logprobs=plain, packed_inference_logprobs=packed_inference_logprobs,
                            packed_loss_mask=packing_context.packed_loss_mask, group_stats=ref,
                            filled_mask=packed_inference_filled_mask,
                        )
                        group_stats.replay_stats = dict(group_stats.replay_stats or {})
                        for key in ('mean_abs_logprob_diff', 'mean_inf_train_prob_abs_diff',
                                    'max_inf_train_prob_abs_diff'):
                            if getattr(ref, key, None) is not None:
                                group_stats.replay_stats[f'noreplay_{key}'] = getattr(ref, key)


                    # Store packed inference logprobs in packing context
                    packing_context.packed_inference_logprobs = packed_inference_logprobs.cuda()
            with nvtx_range("rl/create-dataloader", time=True):
                # @vitalyk: This function also reconfigures the data loader to count the
                # global_batch_size in the bins frame of reference.
                # I think it will be a better design if we split the data loader creating and logic
                # that reconfigures the microbatch calculator.

                update_microbatch_calculator(
                    samples_ratio_per_step=samples_ratio_per_step,
                    num_bins_this_rank = len(packing_context.packed_trajs),
                    bin_seq_indices = packing_context.packing_info.bin_seq_indices,
                    global_batch_size=args.global_batch_size,
                    micro_batch_size=args.micro_batch_size,
                    decrease_batch_size_if_needed=args.decrease_batch_size_if_needed,
               )
                loader = get_microbatch_dataloader(len(packing_context.packed_trajs), args.micro_batch_size)
        else:
            with nvtx_range("rl/align-inference-logprobs", time=True):
                if inference_logprobs is not None:
                    inference_logprobs = align_unpacked_inference_logprobs(
                        inference_logprobs=inference_logprobs,
                        old_logprobs_for_data=old_logprobs,
                        generation_masks=generation_masks,
                        group_stats=group_stats,
                    )
                    # We run the above to fill in the inference/train side mismatch stats.
                    # We do the above for logging purposes.
                    # Nullify logprobs if not used in IS correction,
                    if not args.rl_inference_logprobs_is_correction:
                        inference_logprobs = None
            with nvtx_range("rl/create-dataloader", time=True):
                # Because of multiturn, our batch sizes for non-sequence packed trajectories are not fixed anymore.
                # As in sequence packing above, we need to reconfigure it too.
                runtime_state.packing_context = None

                reconfigure_num_microbatches_calculator(
                    rank=torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                    global_batch_size=math.ceil(samples_ratio_per_step*total_turns_sampled),
                    micro_batch_size=args.micro_batch_size,
                    decrease_batch_size_if_needed=args.decrease_batch_size_if_needed,
                    data_parallel_size=mpu.get_data_parallel_world_size(),
                )

                dataset_tensors = [
                    compute_trajs,
                    advantages,
                    old_logprobs,
                    original_loss_mask,
                    original_position_ids,
                    ref_logprobs,
                ]
                if is_correction and inference_logprobs is not None:
                    dataset_tensors.append(inference_logprobs)
                else:
                    dataset_tensors.append(torch.zeros_like(old_logprobs))
                data = TensorDataset(*dataset_tensors)
                loader = DataLoader(data, batch_size=args.micro_batch_size)

    return RerunDataIterator(itertools.cycle(loader)), group_stats, example_groups


def get_grpo_data_iterator(
    model: LanguageModule,
    inference_model: LanguageModule | None,
    optimizer: MegatronOptimizer,
    iteration: int,
    ref_state_dict: Dict[str, torch.Tensor],
    grpo_iterations: int,
    grpo_prompts_per_step: int,
    grpo_group_size: int,
    global_batch_size: int,
    sequence_packing: bool,
    is_correction: bool,
    buffered_rollouts: RerunDataIterator | None = None,
    optimizer_is_on_cpu: bool = False,
) -> RerunDataIterator:
    """
    Get the data iterator for GRPO training.

    Depending on the sampling parameters either performs data collections or returns
    the buffered_rollouts as is.

    Args:
        model: The language model
        optimizer: The Megatron optimizer
        iteration: Current training iteration
        ref_state_dict: Reference model state dict for GRPO
        grpo_iterations: How many steps we reuse the sampled data for.
        grpo_prompts_per_step: How many prompts we sample per data collection.
        grpo_group_size: How many samples we do per prompt.
        global_batch_size: Global batch size.
        sequence_packing: Use sequence packing if True.
        is_correction: Use IS correction if True.
        buffered_rollouts: Previously collected rollouts (if any)
        optimizer_is_on_cpu: If True, the optimizer was offloaded to CPU and must be restored.

    Returns:
        RerunDataIterator for the current training step
    """
    runtime_state = get_rl_runtime_state()
    tokenizer = get_tokenizer()

    # We collect new rollouts when we've gone over the collected data 'grpo_iterations' times.
    global_batches_per_collection = (grpo_prompts_per_step * grpo_group_size) // global_batch_size
    if (
        buffered_rollouts is None or
        iteration == runtime_state.last_collection_iteration +
        (grpo_iterations * global_batches_per_collection)
    ):

        rollouts = get_environment_rollouts(
            model, inference_model, optimizer, grpo_prompts_per_step, grpo_group_size
        )
        # a collection lost entirely to infrastructure errors (every rollout infra_error, e.g. the
        # sandbox service or all vLLM servers down) is collected again with the same weights, up
        # to --rl-infra-recollect times (default 3) after --rl-infra-wait-s (30) s
        for attempt in range(int(rl_setting('rl_infra_recollect'))):
            total = sum(len(g) for g in rollouts)
            if total == 0 or any(not getattr(r, 'infra_error', None) for g in rollouts for r in g):
                break
            log_single_rank(logger, logging.WARNING,
                            f"all {total} rollouts of collection {iteration} had infrastructure errors; "
                            f"collecting again (attempt {attempt + 1})")
            _RL_EXTRA_METRICS['infra_recollections'] = attempt + 1
            time.sleep(float(rl_setting('rl_infra_wait_s')))
            rollouts = get_environment_rollouts(
                model, inference_model, optimizer, grpo_prompts_per_step, grpo_group_size
            )
        buffered_rollouts, group_stats, example_groups = prepare_data_for_update(
            model=model,
            ref_state_dict=ref_state_dict,
            rollouts=rollouts,
            tokenizer=tokenizer,
            sequence_packing=sequence_packing,
            is_correction=is_correction,
        )
        if optimizer_is_on_cpu:
            nvtx_range = get_nvtx_range()
            with nvtx_range("rl/restore-optimizer-after-inference", time=True):
                with nvtx_range("rl/restore/grad-buffers", time=True):
                    model[0].restore_grad_buffers()
                with nvtx_range("rl/restore/optimizer-state", time=True):
                    optimizer.restore_from_cpu()
        runtime_state.group_stats = group_stats
        runtime_state.example_groups = example_groups
        runtime_state.reset_iteration_counters(iteration)
        summary = group_algo_metrics(group_stats)
        adaptive_stats = collect_adaptive_stats()
        summary.update(adaptive_sampling_metrics(adaptive_stats))
        summary.update(group_mix_guard_metrics(adaptive_stats))
        summary['mean_reward'] = float(np.mean([np.mean(g) for g in group_stats.rewards]))
        summary['num_groups'] = len(group_stats.rewards)
        summary['num_samples'] = sum(len(g) for g in group_stats.rewards)
        summary.update(_RL_EXTRA_METRICS)
        _RL_EXTRA_METRICS.clear()
        log_single_rank(
            logger, logging.INFO,
            f"RL collection {iteration}: " + " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in sorted(summary.items())),
        )

    maybe_log_training_metrics(
        group_stats=runtime_state.group_stats,
        current_iteration=iteration,
        tokenizer=tokenizer,
        example_groups=runtime_state.example_groups,
    )

    return buffered_rollouts


def evaluate_and_print_results_rl(
    data_iterator: Iterator[TensorDataset],
    model: list[LanguageModule],
    optimizer: MegatronOptimizer,
    iteration: int,
    write_to_tensorboard: bool = True,
    training_model: Optional[list[LanguageModule]] = None,
):
    """Helper function to evaluate and dump results on screen.

    Args:
        data_iterator: Iterator over batches of evaluation dataset.
        model: Model to evaluate with (may be separate inference model).
        iteration: Current training iteration.
        write_to_tensorboard: Dumpt stuff to tensorboard or not.
        training_model: Training model (if separate from inference model). Used to offload
            grad buffers and restore to train mode. If None, uses model parameter.
    """
    args = get_args()

    # TODO(vitalyk): I do not track eval loss as in training. We probably should.
    # megatron-lm uses forward_step_func to do the above.

    # Use context manager to temporarily disable sequence parallelism for evaluation

    with torch.no_grad():
        with megatron_rl_inference_mode(
            model,
            optimizer,
            args.cuda_graph_impl,
            args.rl_offload_optimizer_during_inference,
            training_model,
        ) as inference_interface:

            loop = get_asyncio_loop()

            rank = torch.distributed.get_rank()
            if rank == 0:
                logger.info("Collecting evaluation results...")
                agent = get_agent(args)
                if _ASYNC_PRODUCER is None and hasattr(inference_interface, "reset_cut"):
                    # the last collection's deadline stays set until the next collection starts;
                    # it must not cut evaluation completions / multi-turn evaluation episodes
                    inference_interface.reset_cut()
                request = EvaluationRequest(
                    inference_interface=inference_interface,
                    num_prompts=args.rl_prompts_per_eval,
                    validation=True,
                    rank_info=None,
                    generation_args={
                        'temperature': args.rl_default_temperature,
                        'max_tokens': args.seq_length,
                        'top_p': args.rl_default_top_p,
                        'top_k': args.rl_default_top_k,
                    },
                )
                with get_nvtx_range()("rl/run-evaluation", time=True):
                    evaluation_responses = loop.run_until_complete(agent.run_evaluation(request))
                    if not isinstance(evaluation_responses, list):
                        evaluation_responses = [evaluation_responses]
            else:
                evaluation_responses = None

        dp_eval_results: list[None | list[EvaluationResponse]] = [
            None for _ in range(args.world_size)
        ]
        dist.gather_object(
            evaluation_responses,
            dp_eval_results if dist.get_rank() == (args.world_size - 1) else None,
            dst=args.world_size - 1,
        )

        if dist.get_rank() == args.world_size - 1:
            dp_eval_results = [x for x in dp_eval_results if x is not None]
            # TODO(rkirby): maybe factor this out into a function?
            eval_metrics = defaultdict(list)
            for responses in dp_eval_results:
                for response in responses:
                    if response is None:
                        continue
                    for k, v in response.metrics().items():
                        eval_metrics[f"{response.env_id}_eval_mean_{k}"].extend(v)
                    for result in response.results:
                        if isinstance(result, RewardEvaluationResult):
                            try:
                                lang_rl_log(
                                    f"Evaluation: [{response.env_id}] [{result.reward}] {result.prompt} {result.response}"
                                )
                            except Exception as e:
                                lang_rl_log(f"Error: {e}")
                                lang_rl_log(f"Result: {result}")
            logger.info(
                "Collected metrics:"
                + "".join([f"\n\t{k} count: {len(v)}" for k, v in eval_metrics.items()])
            )
            eval_metrics = {k: np.mean(v) for k, v in eval_metrics.items()}
            if write_to_tensorboard:
                tb_writer = get_tensorboard_writer()
                if tb_writer:
                    for k, v in eval_metrics.items():
                        tb_writer.add_scalar(k, v, iteration)
            wandb_writer = get_wandb_writer()
            if wandb_writer:
                wandb_writer.log(eval_metrics, step=iteration)
            logger.info(
                "Evaluation results:"
                + "".join([f"\n\t{k}: {v:0.4f}" for k, v in eval_metrics.items()])
            )
            if lang_rl_log_dir:
                with open(
                    lang_rl_log_dir
                    + f'/eval_rank{rank}_iteration{args.curr_iteration}_'
                    + f'{Path(args.langrl_env_config).stem}.json',
                    'w',
                ) as f:
                    json.dump([[r.model_dump() for r in group] for group in dp_eval_results], f)


def calculate_grpo_loss(
    current_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clamp_eps_lower: float,
    clamp_eps_upper: float,
    kl_beta: float,
    entropy_weight: float,
    inference_logprobs: torch.Tensor | None = None,
    is_truncation_coef: float | None = None,
    seq_starts: list | None = None,
    seq_lengths: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Get GRPO loss, the kl term of the loss and the pi/pi_{old} ratios.

    Args:
        current_logprobs: pi logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        old_logprobs: pi_{old} logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        ref_logprobs: pi_{ref} logprobs, [batch, seq] for unpacked or [1, bin_size] for packed.
        advantages: advantages tensor, [batch,] for unpacked or [num_sequences_in_bin,] for packed.
        clamp_eps_lower: eps to clamp ratios from below.
        clamp_eps_upper: eps to clamp ratios from above, if vanilla GRPO, this should be equal to clamp_eps_lower.
        kl_beta: weight for the KL penalty term measuring the distance between pi and pi_{ref}.
        entropy_weight: weight for the entropy term.
        inference_logprobs: pi_{old} logprobs calculated by the inference engine.
            If not None, importance sampling correction will be applied.
        is_truncation_coef: importance sampling truncation coefficient. Will be applied if it is not None and inference_logprobs are present.
        seq_starts: (optional) For packed sequences: start positions of each sequence in the bin.
        seq_lengths: (optional) For packed sequences: original lengths of each sequence.

    Returns:
        total per-token GRPO loss [batch, seq] or [1, bin_size],
        kl_term of the loss [batch, seq] or [1, bin_size],
        pi/pi_{old} ratios [batch, seq] or [1, bin_size],
        entropy_term of the loss [batch, seq] or [1, bin_size],
        truncated_from_above [batch, seq] or [1, bin_size] (whether we clamped the ratios or not),
        truncated_from_below [batch, seq] or [1, bin_size] (whether we clamped the ratios or not).
    """
    # Ensure shapes match before computation
    if current_logprobs.shape != old_logprobs.shape:
        log_single_rank(
            logger,
            logging.WARNING,
            f"WARNING: Shape mismatch - current_logprobs: {current_logprobs.shape}, old_logprobs: {old_logprobs.shape}",
        )

    ratios = (current_logprobs - old_logprobs).exp()
    clamped_ratios = ratios.clamp(1 - clamp_eps_lower, 1 + clamp_eps_upper)
    truncated_from_above = torch.gt(ratios, 1 + clamp_eps_upper)
    truncated_from_below = torch.lt(ratios, 1 - clamp_eps_lower)

    # Handle advantages based on whether this is packed or unpacked
    if seq_starts is not None and seq_lengths is not None:
        # Packed sequences: map each sequence's advantage to its tokens
        bin_size = current_logprobs.shape[1]
        packed_advantages = torch.zeros(
            (1, bin_size), device=current_logprobs.device, dtype=current_logprobs.dtype
        )

        for seq_idx, (start, seq_len) in enumerate(zip(seq_starts, seq_lengths)):
            # Logprobs are 1 token shorter than sequences
            end = min(start + seq_len - 1, bin_size)
            if end > start:
                packed_advantages[0, start:end] = advantages[seq_idx].item()

        advantages = packed_advantages
    else:
        # Unpacked sequences: broadcast single advantage per sequence
        # Reshape to [batch, 1] to match logprobs shape [batch, seq]
        advantages = advantages.view(-1, 1)

    ref_diff = ref_logprobs - current_logprobs
    kl_term = ref_diff.exp() - ref_diff - 1
    entropy_term = -current_logprobs.exp() * current_logprobs

    is_weights = torch.tensor(1.0, dtype=old_logprobs.dtype).to(old_logprobs.device)
    if inference_logprobs is not None:
        is_weights = (old_logprobs - inference_logprobs).exp()
        if is_truncation_coef is not None:
            is_weights = torch.min(
                is_weights,
                torch.tensor(is_truncation_coef, dtype=old_logprobs.dtype).to(old_logprobs.device),
            )

    loss = (
        -is_weights * torch.min(ratios * advantages, clamped_ratios * advantages)
        + kl_beta * kl_term
        - entropy_weight * entropy_term
    )

    return loss, kl_term, ratios, entropy_term, truncated_from_above, truncated_from_below


_VLLM_WEIGHT_SYNC = None
_VLLM_SYNCED_ITERATION = None


@contextmanager
def _vllm_inference_mode(model: list[LanguageModule]):
    """Rollouts on remote vLLM servers: push the weights once per training iteration (all
    ranks: the gather is a collective), then hand out the remote interface. The training
    model never leaves train mode; nothing is offloaded (the trainer GPUs idle meanwhile)."""
    global _VLLM_WEIGHT_SYNC, _VLLM_SYNCED_ITERATION
    args = get_args()
    loop = get_asyncio_loop()
    iteration = args.curr_iteration
    if _VLLM_WEIGHT_SYNC is None:
        from megatron.rl.vllm.weight_sync import VLLMWeightSync

        _VLLM_WEIGHT_SYNC = VLLMWeightSync(model, args)
    if _VLLM_SYNCED_ITERATION != iteration:
        # full async RL: freeze the in-flight requests (they continue under the new weights)
        # instead of draining them
        mode = 'keep' if async_max_ahead() > 0 else None
        with torch.no_grad():
            t0 = time.time()
            _VLLM_WEIGHT_SYNC.pause(mode)
            stats = _VLLM_WEIGHT_SYNC.sync(version=iteration)
            _VLLM_WEIGHT_SYNC.resume()
            stats['paused_s'] = time.time() - t0
        _VLLM_SYNCED_ITERATION = iteration
        log_single_rank(logger, logging.INFO, f"vLLM weights pushed for iteration {iteration}: {stats}")
        _RL_EXTRA_METRICS['vllm_push_paused_s'] = stats['paused_s']
        if stats.get('events'):
            _RL_EXTRA_METRICS['vllm_push_events'] = len(stats['events'])
    inference_interface = get_inference_interface(args, loop, model)
    if torch.distributed.get_rank() == 0:
        inference_interface.set_live_servers(_VLLM_WEIGHT_SYNC.live)
    inference_interface.set_generation_epoch(iteration)
    yield inference_interface


@contextmanager
def megatron_rl_inference_mode(
    model: list[LanguageModule],
    optimizer: MegatronOptimizer,
    cuda_graph_impl: str,
    offload_optimizer_during_inference: bool,
    training_model: Optional[list[LanguageModule]] = None,
):
    """Manage the model inference context when collecting rollouts.

    Args:
        model: model to prepare for inference (may be separate inference model).
        optimizer: optimizer used to train the model.
        cuda_graph_impl: which cuda graph implementation to use.
        offload_optimizer_during_inference: move optimizer to cpu during inference or not.
        training_model: training model (if separate from inference model). Used to offload
            grad buffers and restore to train mode. If None, uses model parameter.

    Yields:
        None: this context manager does not return a value.

    """
    args = get_args()
    if args.rl_inference_backend == 'vllm':
        with _vllm_inference_mode(training_model if training_model is not None else model) as iface:
            yield iface
        return
    loop = get_asyncio_loop()
    nvtx_range = get_nvtx_range()

    logger.debug(f"[{dist.get_rank()}] Entering inference mode")

    # Use local CUDA graphs during rollout inference. An empty module list preserves
    # full-layer capture when the configured inference scope is layer.
    model[0].config.cuda_graph_modules = []
    model[0].config.cuda_graph_impl = "local"
    model[0].config.inference_cuda_graph_scope = args.inference_cuda_graph_scope

    # If we get a lower precision wrapper, we go one object deeper.
    lang_module = model[0].module.module if hasattr(model[0].module, "module") else model[0].module

    # Switch MoE layers to full CUDA graph capture for inference
    if args.rl_training_cuda_graphs and args.num_experts is not None:
        transition_moe_cudagraphs(lang_module, 'full')

    lang_module.eval()
    # If this is a separate RL inference model with offloading enabled, ensure weights are on GPU
    # before any CUDA-graph capture/replay or inference. This is a no-op if already on GPU.
    model_core = unwrap_model(model[0])
    with nvtx_range("rl/prefetch-weights-to-gpu", time=True):
        _maybe_prefetch_separate_inference_model_weights(model_core, to_cpu=False)

    rotary_module = getattr(lang_module, "rotary_pos_emb", None)
    # Vanilla RotaryEmbedding module has lru_cache decorator which breaks RL training
    # as it tries to reuse frequences tensors cached in inference mode.
    has_lru_cache = rotary_module is not None and hasattr(rotary_module.forward, "cache_parameters")
    if has_lru_cache:
        rotary_module.forward.cache_clear()

    with torch.no_grad():

        if offload_optimizer_during_inference:
            with nvtx_range("rl/offload-optimizer-before-inference", time=True):
                if not args.rl_training_cuda_graphs:
                    with nvtx_range("rl/offload/grad-buffers", time=True):
                        model_for_grad_offload = training_model if training_model is not None else model
                        model_for_grad_offload[0].offload_grad_buffers()
                else:
                    logger.warning(
                        "Gradient buffers will not be offloaded when training cudagraphs are enabled!")
                with nvtx_range("rl/offload/optimizer-state", time=True):
                    optimizer.offload_to_cpu()

        if cuda_graph_impl != "none" and not args.rl_training_cuda_graphs:
            toggle_cuda_graphs(lang_module, cuda_graph_impl)

        inference_interface = get_inference_interface(args, loop, model)
        inference_interface.set_generation_epoch(get_args().curr_iteration)
        loop.run_until_complete(inference_interface.resume())

        logger.debug(f"[{dist.get_rank()}] Entered inference mode")
        yield inference_interface

        with nvtx_range("rl/suspend-engine", time=True):
            loop.run_until_complete(inference_interface.suspend())

        if cuda_graph_impl != "none" and not args.rl_training_cuda_graphs:
            toggle_cuda_graphs(lang_module, 'none')

        # Reset drop_and_pad leaked from inference decode
        set_decode_expert_padding(unwrap_model(model[0]), set_to=False)

        # Restore cudagraph scope for training.
        # MoE partial capture requires specific scopes that aren't user-facing.
        model[0].config.cuda_graph_impl = args.cuda_graph_impl
        model[0].config.inference_cuda_graph_scope = args.inference_cuda_graph_scope
        if args.num_experts is not None:
            model[0].config.cuda_graph_modules = [
                CudaGraphModule.mamba,
                CudaGraphModule.attn,
                CudaGraphModule.moe_router,
                CudaGraphModule.moe_preprocess,
            ]
        else:
            model[0].config.cuda_graph_modules = copy.copy(args.cuda_graph_modules)

        # Switch MoE layers to partial CUDA graph capture for training
        if args.rl_training_cuda_graphs and args.num_experts is not None:
            transition_moe_cudagraphs(lang_module, 'partial')

        # If this is a separate RL inference model, prefetch weights back to CPU so they
        # don't consume GPU memory during training.
        with nvtx_range("prefetch-inference-model-weights-to-cpu"):
            _maybe_prefetch_separate_inference_model_weights(model_core, to_cpu=True)

        if offload_optimizer_during_inference:
            with nvtx_range("rl/restore-optimizer-after-inference", time=True):
                with nvtx_range("rl/restore/grad-buffers", time=True):
                    model_for_grad_offload = training_model if training_model is not None else model
                    model_for_grad_offload[0].restore_grad_buffers()
                with nvtx_range("rl/restore/optimizer-state", time=True):
                    optimizer.restore_from_cpu()

        # Set training model back to train mode (not inference model if they're separate)
        training_lang_module = unwrap_model(training_model[0]) if training_model is not None else lang_module
        training_lang_module.train()

        if has_lru_cache:
            rotary_module.forward.cache_clear()

        logger.debug(f"[{dist.get_rank()}] Exiting inference mode")


def rl_inference_interface_shutdown():
    global _INFERENCE_INTERFACE
    global _ROLLOUT_GENERATOR
    global _ROLLOUT_AGENT

    if _ROLLOUT_GENERATOR is not None:
        loop = get_asyncio_loop()
        loop.run_until_complete(_ROLLOUT_GENERATOR.aclose())
        _ROLLOUT_GENERATOR = None
    _ROLLOUT_AGENT = None

    if _INFERENCE_INTERFACE is not None:
        loop = get_asyncio_loop()
        loop.run_until_complete(_INFERENCE_INTERFACE.kill())
        _INFERENCE_INTERFACE = None
    global _VLLM_WEIGHT_SYNC
    if _VLLM_WEIGHT_SYNC is not None:
        _VLLM_WEIGHT_SYNC.shutdown()
        _VLLM_WEIGHT_SYNC = None
    else:
        logger.warning("No inference interface to shutdown. This should not happen.")

    # TODO(rkirby): This is a hack to hard exit. There is a bug that is preventing us from using sys.exit(0).
    # It seem the Flask server has non-daemon threads that are preventing the program from exiting.
    # We need to find a way to gracefully complete all in progress requests and shutdown the Flask server.
    import os
    os._exit(0)


def get_iteration_sequence_count(args):
    """Get the total number of sequences processed in this iteration across all ranks."""
    runtime_state = get_rl_runtime_state()
    sequences_tensor = torch.tensor(
        runtime_state.sequences_this_iteration_on_rank, device='cuda', dtype=torch.long
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(sequences_tensor, group=mpu.get_data_parallel_group())
    return int(sequences_tensor.item())

def _pad_nonnull_with_zeros(data: list[Optional[torch.Tensor]], max_len: int) -> torch.Tensor:
    """Pad each element of a list of tensors to the length required.
    Args:
        data: List of tensors to pad.
        max_len: Maximum length to pad to. Must be higher or equal than the max len of the data tensors.
    Returns:
        A padded tensor which is a stacked list of padded input tensors.

    """
    if all(el is None for el in data):
        # All rows are PAD; return an all-zero tensor so that no DP rank stalls.
        return torch.zeros((len(data), max_len))
    padded_data = []
    for chunk in data:
        if chunk is not None:
            padding_size = max_len - len(chunk)
            if padding_size > 0:
                # Pad with zeros (these positions will be masked anyway)
                padded = torch.nn.functional.pad(chunk, (0, padding_size), value=0.0)
                padded_data.append(padded)
            elif padding_size == 0:
                padded_data.append(chunk)
            else:
                raise ValueError("One of the input tensors has larger length than padding max len.")
        else:
            # Create zero tensor for None logprobs
            padded_data.append(torch.zeros(max_len))
    return torch.stack(padded_data)

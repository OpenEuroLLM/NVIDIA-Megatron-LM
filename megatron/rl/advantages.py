# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reward shaping, group advantages and loss aggregation for GRPO-family RL.

Pure numpy / torch (no megatron.training imports) so it can be unit tested on a CPU.
docs: oellm-autoexp docs/nucleus_hybrid_posttraining/rl_algorithms.md.

Reward shaping (``shape_group``), applied to every group before its advantages:

* DAPO overlong reward shaping (Yu et al. 2025, arXiv 2503.14476): with a response budget
  ``L_max`` and a buffer ``L_cache``,
  ``R_len(y) = 0`` if ``|y| <= L_max - L_cache``,
  ``(L_max - L_cache - |y|) / L_cache`` if ``L_max - L_cache < |y| <= L_max``, ``-1`` beyond,
  times ``overlong_penalty``; added to the task reward.
* DAPO overlong filtering: truncated responses get advantage 0 (no policy gradient).
* Kimi k1.5 length reward (Kimi Team 2025, arXiv 2501.12599 §2.3.3): within a group,
  ``lambda_i = 0.5 - (len_i - min_len) / (max_len - min_len)``; correct responses get ``lambda_i``,
  incorrect ones ``min(0, lambda_i)``; 0 for the whole group if all lengths are equal; added with
  weight ``length_penalty_coef``.
* L1-style length control (Aggarwal & Welleck 2025, arXiv 2503.04697, "L1-Exact"):
  ``-length_target_coef * |len - target|`` when the rollout carries a token budget
  (``rollout.length_budget``) or a global ``length_target`` is set.

Advantages (``group_advantages``):

* ``group_mean``: ``A_i = r_i - mean(r)`` (optionally divided by ``std(r) + 1e-4``: the original
  GRPO; Dr. GRPO, Liu et al. 2025, arXiv 2503.20783, drops the std normalization).
* ``ngu_anchor`` (Never Give Up, arXiv 2609.13443 §4 "anchoring the positives"): the baseline is
  the mean over *every* completion sampled for the prompt, including the ones evicted as stale
  (``extra_sum`` / ``extra_count``); positives (``A_i > 0``) keep ``r_i - r_bar``; the remaining
  advantages are rescaled so the group's advantages sum to zero. For binary rewards each negative
  gets ``-(n_+ / n_-) (1 - r_bar)``, the paper's formula.

Loss aggregation (``loss_token_weights``): per-token weights so that the trainer's loss is a
token mean over the collection (DAPO), a mean of per-sequence token means (the original GRPO), or
per-sequence token sums over a constant length (Dr. GRPO); see the function.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ADVANTAGE_MODES = ("group_mean", "ngu_anchor")
LOSS_AGGREGATIONS = ("legacy", "token_mean", "seq_mean_token_mean", "seq_sum_const")


# ----------------------------------------------------------------------------- reward shaping
@dataclass
class LengthShapingConfig:
    """Length-aware reward shaping; every term is off by default."""

    overlong_buffer: int = 0
    overlong_penalty: float = 1.0
    overlong_max_tokens: int | None = None
    overlong_filter: bool = False
    length_penalty_coef: float = 0.0
    length_target_coef: float = 0.0
    length_target: int | None = None
    success_threshold: float = 1.0
    # multi-turn groups: lengths sum every turn and there is no single generation budget, so the
    # length terms (and overlong filtering) apply to them only when this is set
    multi_turn: bool = False

    @property
    def active(self) -> bool:
        return bool(self.overlong_buffer > 0 or self.overlong_filter or self.length_penalty_coef
                    or self.length_target_coef)

    def without_length_terms(self) -> "LengthShapingConfig":
        return LengthShapingConfig(success_threshold=self.success_threshold)

    def merged(self, overrides: Mapping[str, Any] | None) -> "LengthShapingConfig":
        """A copy with an env's ``reward_shaping`` overrides applied (unknown keys are errors)."""
        if not overrides:
            return self
        names = {f.name for f in fields(self)}
        unknown = set(overrides) - names
        if unknown:
            raise ValueError(f"unknown reward_shaping keys {sorted(unknown)}; allowed: {sorted(names)}")
        return LengthShapingConfig(**{**{n: getattr(self, n) for n in names}, **overrides})


def overlong_reward(length: int, max_len: int, buffer: int, penalty: float = 1.0) -> float:
    """DAPO's soft overlong punishment (0 / linear ramp to -penalty / -penalty)."""
    if buffer <= 0:
        return 0.0
    if length <= max_len - buffer:
        return 0.0
    if length <= max_len:
        return penalty * (max_len - buffer - length) / buffer
    return -penalty


def kimi_length_rewards(lengths: Sequence[int], correct: Sequence[bool]) -> list[float]:
    """Kimi k1.5 group-relative length reward."""
    lengths = np.asarray(lengths, dtype=np.float64)
    lo, hi = float(lengths.min()), float(lengths.max())
    if hi == lo:
        return [0.0] * len(lengths)
    lam = 0.5 - (lengths - lo) / (hi - lo)
    return [float(l if c else min(0.0, l)) for l, c in zip(lam, correct)]


def length_target_penalty(length: int, target: int | None, coef: float) -> float:
    """L1-Exact: ``-coef * |length - target|`` (0 without a target)."""
    if target is None or not coef:
        return 0.0
    return -coef * abs(length - target)


@dataclass
class ShapedGroup:
    rewards: list[float]
    raw_rewards: list[float]
    overlong: list[float]
    length_bonus: list[float]
    target_terms: list[float]
    zero_advantage: list[bool]


def shape_group(
    raw_rewards: Sequence[float],
    lengths: Sequence[int],
    truncated: Sequence[bool],
    budgets: Sequence[int],
    cfg: LengthShapingConfig,
    targets: Sequence[int | None] | None = None,
) -> ShapedGroup:
    """Shaped rewards of one group.

    ``lengths``: generated tokens per completion; ``budgets``: each completion's own generation
    budget (seq_length - prompt) -- DAPO's ``L_max`` unless ``cfg.overlong_max_tokens`` is set;
    ``truncated``: hit the budget without finishing; ``targets``: per-completion token budgets
    from the prompt (``None`` = use ``cfg.length_target``).
    """
    n = len(raw_rewards)
    raw = [float(r) for r in raw_rewards]
    overlong = [0.0] * n
    if cfg.overlong_buffer > 0:
        overlong = [
            overlong_reward(l, cfg.overlong_max_tokens or b, cfg.overlong_buffer,
                            cfg.overlong_penalty)
            for l, b in zip(lengths, budgets)
        ]
    bonus = [0.0] * n
    if cfg.length_penalty_coef:
        correct = [r >= cfg.success_threshold for r in raw]
        bonus = [cfg.length_penalty_coef * x for x in kimi_length_rewards(lengths, correct)]
    target_terms = [0.0] * n
    if cfg.length_target_coef:
        targets = list(targets) if targets is not None else [None] * n
        target_terms = [
            length_target_penalty(l, t if t is not None else cfg.length_target,
                                  cfg.length_target_coef)
            for l, t in zip(lengths, targets)
        ]
    rewards = [r + o + b + t for r, o, b, t in zip(raw, overlong, bonus, target_terms)]
    zero = [bool(cfg.overlong_filter and t) for t in truncated]
    return ShapedGroup(rewards, raw, overlong, bonus, target_terms, zero)


# ----------------------------------------------------------------------------- advantages
def anchor_positives(adv: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Keep positive advantages; rescale the others so the group sums to zero."""
    adv = np.asarray(adv, dtype=np.float64).copy()
    pos = adv > tol
    neg = ~pos
    sum_neg = float(adv[neg].sum())
    if pos.any() and neg.any() and sum_neg < -tol:
        adv[neg] *= -float(adv[pos].sum()) / sum_neg
    return adv


def group_advantages(
    rewards: Sequence[float],
    *,
    mode: str = "group_mean",
    std_norm: bool = True,
    extra_sum: float = 0.0,
    extra_count: int = 0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Per-completion advantages of one group (see the module docstring)."""
    if mode not in ADVANTAGE_MODES:
        raise ValueError(f"advantage mode {mode!r} not in {ADVANTAGE_MODES}")
    r = np.asarray(rewards, dtype=np.float64)
    if mode == "ngu_anchor":
        baseline = (r.sum() + extra_sum) / (len(r) + extra_count)
    else:
        baseline = r.mean()
    adv = r - baseline
    if std_norm:
        adv = adv / (eps + r.std())
    if mode == "ngu_anchor":
        adv = anchor_positives(adv)
    return adv


def positive_ratio_filter(advs: list[np.ndarray], ratio: float, seed: int = 0) -> list[np.ndarray]:
    """RLTL;DR's positive-ratio filtering (arXiv 2609.37633 A.3.2): zero the advantages of randomly
    chosen negative-advantage rollouts until at least ``ratio`` of the nonzero ones are positive."""
    flat = np.concatenate(advs) if advs else np.zeros(0)
    pos, neg = int((flat > 0).sum()), np.flatnonzero(flat < 0)
    if ratio <= 0 or pos + len(neg) == 0 or pos / (pos + len(neg)) >= ratio:
        return advs
    keep_neg = int(np.floor(pos * (1 - ratio) / ratio)) if ratio < 1 else 0
    rng = np.random.default_rng(seed)
    drop = rng.permutation(neg)[: max(len(neg) - keep_neg, 0)]
    flat = flat.copy()
    flat[drop] = 0.0
    out, start = [], 0
    for a in advs:
        out.append(flat[start: start + len(a)])
        start += len(a)
    return out


def compute_advantages(
    rewards: Sequence[Sequence[float]],
    num_turns: Sequence[Sequence[int]],
    *,
    mode: str = "group_mean",
    std_norm: bool = True,
    extras: Sequence[tuple[float, int]] | None = None,
    zero_mask: Sequence[Sequence[bool]] | None = None,
    positive_ratio: float = 0.0,
    seed: int = 0,
) -> list[float]:
    """Flat per-turn advantages for variable-size groups (a rollout's advantage repeats per turn)."""
    advs = []
    for g, group_rewards in enumerate(rewards):
        extra_sum, extra_count = extras[g] if extras is not None else (0.0, 0)
        adv = group_advantages(group_rewards, mode=mode, std_norm=std_norm,
                               extra_sum=extra_sum, extra_count=extra_count)
        if zero_mask is not None:
            adv = np.where(np.asarray(zero_mask[g], dtype=bool), 0.0, adv)
        advs.append(adv)
    if positive_ratio > 0:
        advs = positive_ratio_filter(advs, positive_ratio, seed)
    out: list[float] = []
    for adv, group_turns in zip(advs, num_turns):
        for a, t in zip(adv.tolist(), group_turns):
            out.extend([a] * int(t))
    return out


# ----------------------------------------------------------------------------- loss aggregation
@dataclass
class LossNormalizer:
    """Per-collection constants of the loss aggregation (set when the rollouts are prepared).

    ``tokens_per_step`` / ``seqs_per_step``: loss tokens / trained sequences of the collection
    divided by its optimizer steps per pass; ``const_len``: Dr. GRPO's constant length.
    """

    mode: str = "legacy"
    tokens_per_step: float = 1.0
    seqs_per_step: float = 1.0
    const_len: float = 1.0
    extra: dict = field(default_factory=dict)


def make_loss_normalizer(mode: str, loss_tokens_per_seq: Sequence[int], steps_per_pass: int,
                         const_len: int | None) -> LossNormalizer:
    if mode not in LOSS_AGGREGATIONS:
        raise ValueError(f"loss aggregation {mode!r} not in {LOSS_AGGREGATIONS}")
    steps = max(int(steps_per_pass), 1)
    counts = [int(c) for c in loss_tokens_per_seq if c > 0]
    return LossNormalizer(
        mode=mode,
        tokens_per_step=max(sum(counts) / steps, 1.0),
        seqs_per_step=max(len(counts) / steps, 1.0),
        const_len=float(const_len or 1),
    )


def _segments(shape, seq_starts, seq_lengths):
    """(row, start, end) loss segments in the logprob frame (one token shorter than the inputs)."""
    rows, cols = shape
    if seq_starts is None:
        return [(b, 0, cols) for b in range(rows)]
    segs = []
    for start, length in zip(seq_starts, seq_lengths):
        end = min(int(start) + int(length) - 1, cols)
        if end > start:
            segs.append((0, int(start), end))
    return segs


def loss_token_weights(
    loss_mask: torch.Tensor,
    norm: LossNormalizer,
    seq_starts: Sequence[int] | None = None,
    seq_lengths: Sequence[int] | None = None,
) -> torch.Tensor:
    """Per-token loss weights; ``sum(weights * per_token_loss)`` summed over the optimizer step
    (all microbatches, all data-parallel ranks) is the step's loss:

    * ``token_mean``: every loss token weighs ``1 / tokens_per_step`` (DAPO token-level loss, no
      per-sequence length normalization);
    * ``seq_mean_token_mean``: sequence i's tokens weigh ``1 / (n_i * seqs_per_step)`` (GRPO's
      per-sequence mean, the length bias Dr. GRPO points out);
    * ``seq_sum_const``: ``1 / (const_len * seqs_per_step)`` (Dr. GRPO's constant normalizer).

    ``loss_mask``: [rows, cols] in the logprob frame; packed bins pass ``seq_starts`` /
    ``seq_lengths`` (one row), unpacked rows are one sequence each.
    """
    mask = loss_mask.float()
    if norm.mode == "token_mean":
        return mask / norm.tokens_per_step
    if norm.mode == "seq_sum_const":
        return mask / (norm.const_len * norm.seqs_per_step)
    if norm.mode == "seq_mean_token_mean":
        if seq_starts is None:  # one sequence per row
            n = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            return mask / (n * norm.seqs_per_step)
        # packed bin (one row): segment ids built on the host, counts on the device (no syncs)
        ids = torch.full((mask.shape[1],), -1, dtype=torch.long)
        segs = _segments(mask.shape, seq_starts, seq_lengths)
        for i, (_, start, end) in enumerate(segs):
            ids[start:end] = i
        ids = ids.to(mask.device)
        valid = ids >= 0
        weights = torch.zeros_like(mask)
        if not segs:
            return weights
        vals = mask[0, valid]
        counts = torch.zeros(len(segs), dtype=mask.dtype, device=mask.device)
        counts.scatter_add_(0, ids[valid], vals)
        weights[0, valid] = vals / (counts[ids[valid]].clamp(min=1.0) * norm.seqs_per_step)
        return weights
    raise ValueError(f"loss_token_weights: mode {norm.mode!r} has no token weights")

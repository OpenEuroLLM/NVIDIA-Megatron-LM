# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Per-environment share of the groups admitted to the RL batch, and a guard against a skewed mix.

A collection deadline cuts the slow environments first (multi-turn tool episodes): without resumable
episodes a deadline run admitted only math groups (rl_validation.md §2). The agents count the groups
each collection admits (``adaptive_stats["groups_emitted"]``, agent/adaptive_sampling.py); this module
turns them into shares and compares them with the target mix (the WeightedMultiTask weights).

* ``group_mix_metrics``: ``<env>_group_share`` and ``<env>_group_share_target`` of one collection.
* :class:`MixGuard`: the same over a window of the last ``window`` collections
  (``<env>_group_share_window``, ``group_mix_max_dev``). When the window saw a deadline cut, holds at
  least ``min_groups`` groups and an environment's share differs from its target by more than ``tol``
  (absolute, in share units: 0.10 = 10 percentage points), it logs a warning and sets
  ``group_mix_guard_warn`` = 1. Settings: ``OELLM_RL_MIX_GUARD_TOL`` (0.10, 0 = off),
  ``OELLM_RL_MIX_GUARD_WINDOW`` (8 collections).
"""

from __future__ import annotations

import logging
from collections import deque

logger = logging.getLogger(__name__)


def target_mix(agent) -> dict[str, float]:
    """env_id -> target share of the groups: the normalised WeightedMultiTask weights (summed per
    env_id; evaluation-only twins have weight 0), or 1.0 for a single agent."""
    if agent is None:
        return {}
    subs = getattr(agent, "agents", None)
    weights = getattr(agent, "weights", None)
    if not subs or weights is None:
        return {getattr(agent, "env_id", None) or "agent_0": 1.0}
    out: dict[str, float] = {}
    for i, (sub, w) in enumerate(zip(subs, weights)):
        env = getattr(sub, "env_id", None) or f"agent_{i}"
        out[env] = out.get(env, 0.0) + float(w)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()} if total > 0 else {}


def _shares(counts: dict[str, float]) -> dict[str, float]:
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total > 0 else {}


def group_mix_metrics(stats_by_env: dict[str, dict], target: dict[str, float]) -> dict:
    """Per-environment share of this collection's admitted groups, next to its target share."""
    counts = {env: float(st.get("groups_emitted", 0)) for env, st in stats_by_env.items()}
    metrics = {}
    for env, share in _shares(counts).items():
        metrics[f"{env}_group_share"] = share
    for env, t in target.items():
        metrics[f"{env}_group_share_target"] = t
    return metrics


def _deadline_hit(stats_by_env: dict[str, dict]) -> bool:
    return any(st.get("deadline_cut", 0) or st.get("deadline_at_groups") for st in stats_by_env.values())


class MixGuard:
    """Windowed admitted-group mix vs the target mix (see the module docstring)."""

    def __init__(self, tol: float = 0.10, window: int = 8, min_groups: int = 32):
        self.tol = float(tol)
        self.window = max(1, int(window))
        self.min_groups = int(min_groups)
        self._hist: deque = deque(maxlen=self.window)  # (counts by env, deadline hit)
        self.warnings = 0

    def update(self, stats_by_env: dict[str, dict], target: dict[str, float]) -> dict:
        if not stats_by_env:
            return {}
        counts = {env: float(st.get("groups_emitted", 0)) for env, st in stats_by_env.items()}
        self._hist.append((counts, _deadline_hit(stats_by_env)))
        total: dict[str, float] = {}
        for c, _ in self._hist:
            for env, n in c.items():
                total[env] = total.get(env, 0.0) + n
        shares = _shares(total)
        metrics = {f"{env}_group_share_window": s for env, s in shares.items()}
        envs = set(target) | set(shares)
        devs = {env: shares.get(env, 0.0) - target.get(env, 0.0) for env in envs}
        max_dev = max((abs(d) for d in devs.values()), default=0.0)
        metrics["group_mix_max_dev"] = max_dev
        deadline = any(hit for _, hit in self._hist)
        n_groups = sum(total.values())
        warn = (self.tol > 0 and deadline and n_groups >= self.min_groups and max_dev > self.tol
                and len(target) > 1)
        metrics["group_mix_guard_warn"] = int(warn)
        if warn:
            self.warnings += 1
            worst = sorted(devs.items(), key=lambda kv: -abs(kv[1]))
            logger.warning(
                "RL mix guard: over the last %d collections (%d groups, deadline active) the admitted "
                "group mix deviates from the target by up to %.1f pp (tolerance %.1f pp): %s. "
                "Check the per-environment deadline settings (resume / exempt) and "
                "deadline_max_staleness.",
                len(self._hist), int(n_groups), 100 * max_dev, 100 * self.tol,
                ", ".join(f"{env} {100 * shares.get(env, 0.0):.1f}% vs {100 * target.get(env, 0.0):.1f}%"
                          for env, _ in worst))
        return metrics

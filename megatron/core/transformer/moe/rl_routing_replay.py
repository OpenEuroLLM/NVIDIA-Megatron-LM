# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Partial routing replay for RL (oellm): force the rollout engine's expert choices.

The RL trainer sets, before each forward pass of a micro-batch, the expert choices that the
inference engine (vLLM) made for some (token, MoE layer) pairs -- all of them (full replay) or
only those whose selection-score margin was below a threshold (threshold replay, see vLLM's
``oellm_routing_replay``). ``TopKRouter.routing`` then uses the forced ids for those tokens and
its own top-k for every other token; the routing weights are always the router's own
(differentiable) scores at the chosen experts, normalized as usual.

Targets are ``{layer_number: LongTensor[num_tokens, topk]}`` with ``-1`` rows for tokens without
a forced choice, in the router's flattened token order (sequence-major, ``s * bsz + b``).
They stay set until the next ``set_targets`` / ``clear``, so activation recomputation in the
backward pass of the same micro-batch replays the same choices (pipeline parallel size 1).

Statistics (summed on the device, read with ``pop_stats``): routed (token, layer) pairs, forced
pairs, forced pairs where the router's own top-k differs (flips) and, among those, flips where
the router's own selection margin is >= ``tau`` (the choices threshold replay would not have
recorded), plus the router's own margins at flipped pairs (to choose tau).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

_TARGETS: Optional[Dict[int, torch.Tensor]] = None
_TAU: float = 0.0
_STATS: Dict[str, torch.Tensor] = {}
_FLIP_MARGINS: list = []


def set_targets(targets: Optional[Dict[int, torch.Tensor]], tau: float = 0.0) -> None:
    global _TARGETS, _TAU
    _TARGETS = targets
    _TAU = float(tau)


def clear() -> None:
    set_targets(None)


def active() -> bool:
    return _TARGETS is not None


def get_target(layer_number: Optional[int], num_tokens: int) -> Optional[torch.Tensor]:
    """Forced ids for this layer, [num_tokens, topk] with -1 rows (None: nothing forced)."""
    if _TARGETS is None or layer_number is None:
        return None
    t = _TARGETS.get(int(layer_number))
    if t is None:
        return None
    if t.shape[0] < num_tokens:  # trailing tokens without data (e.g. the appended eod)
        pad = torch.full((num_tokens - t.shape[0], t.shape[1]), -1, dtype=t.dtype, device=t.device)
        t = torch.cat([t, pad])
    return t[:num_tokens]


def _add(name: str, value: torch.Tensor) -> None:
    v = value.detach().double().sum()
    _STATS[name] = _STATS[name] + v if name in _STATS else v


def merge(own_scores: torch.Tensor, own_indices: torch.Tensor, forced: torch.Tensor) -> torch.Tensor:
    """Top-k ids with forced rows replaced; records flip statistics.

    ``own_scores``: the selection scores the router ranks (score + expert bias), [tokens, E];
    ``own_indices``: its own top-k, [tokens, k]; ``forced``: [tokens, k] with -1 rows."""
    forced = forced.to(device=own_indices.device, dtype=own_indices.dtype)
    has = forced[:, 0] >= 0
    with torch.no_grad():
        k = own_indices.shape[1]
        own_sorted = own_indices.sort(dim=1).values
        forced_sorted = forced.sort(dim=1).values
        flip = has & (own_sorted != forced_sorted).any(dim=1)
        if k < own_scores.shape[1]:
            top = own_scores.topk(k + 1, dim=1).values
            margin = top[:, k - 1] - top[:, k]
        else:
            margin = torch.full_like(own_scores[:, 0], float("inf"))
        _add("routed", torch.ones_like(has, dtype=torch.float64))
        _add("forced", has)
        _add("flips", flip)
        _add("flips_above_tau", flip & (margin >= _TAU))
        if flip.any():
            _FLIP_MARGINS.append(margin[flip].float().cpu())
    return torch.where(has.unsqueeze(1), forced, own_indices)


def pop_stats() -> Dict[str, float]:
    """Summed statistics since the last call (host sync), then reset."""
    global _FLIP_MARGINS
    out = {k: float(v) for k, v in _STATS.items()}
    if _FLIP_MARGINS:
        m = torch.cat(_FLIP_MARGINS)
        out["flip_margin_p50"] = float(m.quantile(0.5))
        out["flip_margin_p99"] = float(m.quantile(0.99)) if m.numel() > 1 else float(m.max())
        out["flip_margin_max"] = float(m.max())
    _STATS.clear()
    _FLIP_MARGINS = []
    return out

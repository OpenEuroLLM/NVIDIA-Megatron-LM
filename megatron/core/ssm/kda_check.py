# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Capture the Complex KDA calls that blow up, for an offline replay on one GPU (--linear-fla-kda-check-dir).

Wraps the chunk_kda that fla's Complex KDA layer calls (fla's own or cudnn_kda's) at its boundary: q / k / v / g /
beta pass through an identity autograd function whose backward sees their gradients, the output through one whose
backward sees the upstream gradient. A call triggers when its output (forward) or any of these gradients (backward)
holds a non-finite value or a spike: an absolute maximum above ``spike_factor`` times the largest one this process saw
for that tensor during its first ``warmup`` calls. A trigger logs the layer, the iteration, the tensor and its first
bad token, and (the first ``max_saves`` per rank) saves the call's inputs as the layer passed them, its keyword
arguments, the upstream gradient and the gradients to <dir>/kda_<fwd|bwd>_it<iteration>_l<layer>_r<rank>_<n>.pt.
scripts/korbi/hybrid_speed/kda_check_replay.py replays such a file through fla, cuDNN and fla's fp32 recurrence.

One host sync per call and tensor group: a debugging aid, off by default.
"""

import os
import sys

import torch

_CFG = {"dir": None, "spike_factor": 0.0, "warmup": 400, "max_saves": 2}
_saves = 0
_baseline = {}  # name -> [calls seen, running absmax during the warm-up]
_ORIGINAL = None

_IN_NAMES = ("q", "k", "v", "g", "beta")


def _iteration():
    try:
        from megatron.training.global_vars import get_args

        return getattr(get_args(), "curr_iteration", None)
    except Exception:  # outside Megatron's training loop
        return None


def _rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _first_bad_token(t, nonfinite):
    """(first token index, token count) of the non-finite (or above-threshold) entries; tokens are dim 1 of
    [B, T, ...] or dim 0 of [T, ...]."""
    x = t if t.dim() >= 3 else t.unsqueeze(0)
    x = x[0] if x.shape[0] == 1 else x.flatten(0, 1)
    rows = nonfinite(x).reshape(x.shape[0], -1).any(-1)
    idx = torch.nonzero(rows).flatten()
    return (int(idx[0]) if idx.numel() else None), int(rows.sum())


def _inspect(tensors: dict):
    """{name: reason} of the tensors that trigger; updates the warm-up baselines."""
    names = [n for n, t in tensors.items() if t is not None and t.numel()]
    if not names:
        return {}
    stats = torch.stack([torch.stack([tensors[n].detach().float().abs().amax(),
                                      (~torch.isfinite(tensors[n])).any().float()]) for n in names]).tolist()
    hits = {}
    for n, (amax, bad) in zip(names, stats):
        base = _baseline.setdefault(n, [0, 0.0])
        if bad:
            hits[n] = ("non-finite", _first_bad_token(tensors[n], lambda x: ~torch.isfinite(x)))
            continue
        if base[0] < _CFG["warmup"]:
            base[0] += 1
            base[1] = max(base[1], amax)
        elif _CFG["spike_factor"] > 0 and base[1] > 0 and amax > _CFG["spike_factor"] * base[1]:
            thr = _CFG["spike_factor"] * base[1]
            hits[n] = (f"spike {amax:.4g} > {_CFG['spike_factor']:g} x warm-up max {base[1]:.4g}",
                       _first_bad_token(tensors[n], lambda x, thr=thr: x.float().abs() > thr))
    return hits


def _report(kind, rec, hits, extra):
    global _saves
    path = None
    if _saves < _CFG["max_saves"]:
        os.makedirs(_CFG["dir"], exist_ok=True)
        path = os.path.join(_CFG["dir"], f"kda_{kind}_it{rec['iteration']}_l{rec['layer']}_r{rec['rank']}_{_saves}.pt")
        cpu = lambda d: {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in d.items()}  # noqa: E731
        torch.save({"kind": kind, "iteration": rec["iteration"], "layer": rec["layer"], "rank": rec["rank"],
                    "hits": hits, "inputs": cpu(rec["inputs"]), "kwargs": cpu(rec["kwargs"]), **extra}, path)
        _saves += 1
    print(f"[rank{rec['rank']}] kda_check {kind} iteration {rec['iteration']} layer {rec['layer']}: {hits}; "
          f"saved {path}", flush=True)


class _InTap(torch.autograd.Function):
    """Identity on q / k / v / g / beta; the backward checks their gradients."""

    @staticmethod
    def forward(ctx, rec, *xs):
        ctx.rec = rec
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *grads):
        rec = ctx.rec
        tensors = dict(zip(("d" + n for n in _IN_NAMES), grads))
        tensors["do"] = rec.get("do")
        hits = _inspect(tensors)
        if hits:
            _report("bwd", rec, hits, {"do": rec.get("do").detach().cpu() if rec.get("do") is not None else None,
                                        "grads": {k: v.detach().cpu() for k, v in tensors.items()
                                                  if k != "do" and v is not None}})
        rec.pop("do", None)
        return (None,) + grads


class _OutTap(torch.autograd.Function):
    """Identity on the output; the backward keeps the upstream gradient for _InTap."""

    @staticmethod
    def forward(ctx, rec, o):
        ctx.rec = rec
        return o.view_as(o)

    @staticmethod
    def backward(ctx, do):
        ctx.rec["do"] = do
        return None, do


def checked_chunk_kda(q, k, v, g, beta, **kwargs):
    caller = sys._getframe(1).f_locals.get("self")
    rec = {"iteration": _iteration(), "layer": getattr(caller, "layer_idx", None), "rank": _rank(),
           "inputs": {"q": q, "k": k, "v": v, "g": g, "beta": beta}, "kwargs": kwargs}
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, g, beta)):
        q, k, v, g, beta = _InTap.apply(rec, q, k, v, g, beta)
    o, state = _ORIGINAL(q=q, k=k, v=v, g=g, beta=beta, **kwargs)
    hits = _inspect({"o": o})
    if hits:
        _report("fwd", rec, hits, {"o": o.detach().cpu()})
    if o.requires_grad:
        o = _OutTap.apply(rec, o)
    return o, state


def install(check_dir: str, spike_factor: float = 0.0, warmup: int = 400, max_saves: int = 2) -> None:
    """Wrap the chunk_kda that fla's Complex KDA layer calls (after a backend install; idempotent)."""
    global _ORIGINAL
    import fla.layers.complex_kda_layer as layer

    _CFG.update(dir=check_dir, spike_factor=float(spike_factor or 0.0), warmup=int(warmup), max_saves=int(max_saves))
    if layer.chunk_kda is not checked_chunk_kda:
        _ORIGINAL = layer.chunk_kda
        layer.chunk_kda = checked_chunk_kda

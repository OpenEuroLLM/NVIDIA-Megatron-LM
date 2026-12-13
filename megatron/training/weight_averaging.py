# Copyright (c) 2026, OpenEuroLLM. All rights reserved.

"""OELLM online weight averaging: a host-memory accumulator of the model weights, saved with the checkpoint.

A merge of checkpoints theta_1..theta_n with weights c_i equals theta_1 plus every later update scaled by
S_i = sum_{k>=i} c_k (WSM, arXiv:2507.17634): a decay applied after the fact. This module builds that merge
DURING training, so no input checkpoint has to be kept (docs/nucleus_hybrid_posttraining/cooldown_schedule.md §6):

    --weight-avg-shape 1-sqrt --weight-avg-start 112200 --weight-avg-interval 50 [--weight-avg-end E]
        snapshots at start, start + k, ..., <= end (default --train-iters); weights c_1..c_n of the shape
        (merge_weights below = scripts/posttrain/merge/merge_weights.py), --weight-avg-floor f = a moderate decay
        to f x peak; shapes uniform / linear (1:2:..:n) / 1-sqrt / linear-decay / cosine
    --weight-avg-shape ema --weight-avg-ema-beta 0.9: acc = beta acc + (1 - beta) theta at every snapshot

* The accumulator holds sum_i c_i theta_i (fp32, or fp64 with --weight-avg-dtype fp64) per floating tensor of
  the model state dict -- this rank's local shard of every Megatron-FSDP DTensor (the fp32 main weights), this
  rank's rows of the dp-sharded Engram tables, and the replicated plain tensors -- in host memory. Snapshot j
  adds theta * c_j, chunk by chunk (16M elements: GPU -> host copy, cast, multiply, add).
* Saved with every fsdp_dtensor checkpoint (persistent and rolling) as ``weight_avg.<key>`` next to
  ``model.<key>`` -- the same keys, layout and chunking (the SwiGLU fc1 halves and expert keys of Megatron's
  checkpoint preprocessing are views into the accumulator), the raw (unnormalized) sum in the accumulator's dtype
  -- plus ``weight_avg_state`` (float64: format, plan crc32, sum of the weights so far, count, done flag per
  snapshot). Both are in every save, zeros before the first snapshot, so the checkpoint structure stays constant
  (--ckpt-assume-constant-structure). A resume reloads both; a checkpoint without them (or with another plan)
  starts the accumulator fresh.
* The averaged model of a checkpoint = weight_avg / weight_sum:
  ``scripts/posttrain/merge/merge_megatron.py --from-weight-avg <iter dir>`` writes it as a Megatron checkpoint
  (model.* keys) or an HF export. With fp64 it is bit-identical to merge_megatron.py's offline merge of the
  saves at the same iterations with the same weights (both: acc += x.double() * c, oldest first, / sum c).

Cost (84B, 164B params incl. Engram, 256 GPUs at 64 nodes): 2.6 GB fp32 host per GPU (10 GB per node; fp64
twice that), one device -> host copy of the local shard per snapshot, and the same bytes again per save.
fsdp_dtensor checkpoints only.
"""

from __future__ import annotations

import json
import logging
import math
import time
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)

EMULATING = ("1-sqrt", "linear-decay", "cosine")
SHAPES = EMULATING + ("uniform", "linear", "ema")
_CHUNK = 16 * 1024 * 1024
_AVERAGER: Optional["WeightAverager"] = None


# ---- merge weights (identical to scripts/posttrain/merge/merge_weights.py; tests/unit/test_merge_weights.py) ----
def _target_scale(shape: str, x: float, floor: float) -> float:
    if shape == "1-sqrt":
        s0 = 1.0 - math.sqrt(x)
    elif shape == "linear-decay":
        s0 = 1.0 - x
    elif shape == "cosine":
        s0 = 0.5 * (1.0 + math.cos(math.pi * x))
    else:
        raise ValueError(shape)
    return floor + (1.0 - floor) * s0


def merge_weights(n: int, shape: str, floor: float = 0.0, beta: float = 0.9) -> List[float]:
    """Weights c_1..c_n (oldest first) of n evenly spaced snapshots (midpoint rule)."""
    if shape not in SHAPES:
        raise ValueError(f"unknown weight averaging shape {shape} ({SHAPES})")
    if n == 1:
        return [1.0]
    if shape == "uniform":
        return [1.0] * n
    if shape == "linear":
        return [float(i + 1) for i in range(n)]
    if shape == "ema":
        return [beta ** (n - 1)] + [(1.0 - beta) * beta ** (n - 1 - i) for i in range(1, n)]
    pos = [float(p) for p in range(n)]
    span = pos[-1] - pos[0]
    s = [1.0]
    for i in range(1, n):
        a, b = (pos[i - 1] - pos[0]) / span, (pos[i] - pos[0]) / span
        s.append(_target_scale(shape, 0.5 * (a + b), floor))
    s.append(0.0)
    return [s[i] - s[i + 1] for i in range(n)]


def snapshot_iterations(start: int, interval: int, end: int) -> List[int]:
    return list(range(start, end + 1, interval)) if end >= start else []


# ---- the accumulator --------------------------------------------------------------------------------------
def _local(v):
    return v.to_local() if hasattr(v, "to_local") else v


def _floating_tensors(sd) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and torch.is_floating_point(v):
            out[k] = v
    return out


class WeightAverager:
    def __init__(self, args, model):
        self.shape = args.weight_avg_shape
        self.start = int(args.weight_avg_start)
        self.interval = int(args.weight_avg_interval)
        self.end = int(args.weight_avg_end if args.weight_avg_end is not None else args.train_iters)
        self.floor = float(args.weight_avg_floor)
        self.beta = float(args.weight_avg_ema_beta)
        self.dtype = {"fp32": torch.float32, "fp64": torch.float64}[args.weight_avg_dtype]
        self.async_save = bool(getattr(args, "async_save", False))
        self.model = model
        self.iters = snapshot_iterations(self.start, self.interval, self.end)
        if not self.iters:
            raise ValueError(f"--weight-avg-start {self.start} > --weight-avg-end {self.end}: no snapshot")
        self.weights = merge_weights(len(self.iters), self.shape, self.floor, self.beta)
        self.acc: Dict[str, torch.Tensor] = {}
        self.done: List[int] = []
        self.weight_sum = 0.0
        if torch.distributed.get_rank() == 0:
            print(f"> weight averaging: {self.shape} over {len(self.iters)} snapshots {self.iters[0]}..{self.iters[-1]} "
                  f"every {self.interval}" + (f", floor {self.floor}" if self.floor else "")
                  + (f", beta {self.beta}" if self.shape == "ema" else "")
                  + f", {args.weight_avg_dtype} host accumulator; weights "
                  + ",".join(f"{w:.4g}" for w in self.weights), flush=True)

    # -- plan / meta --
    def plan(self) -> dict:
        return {"shape": self.shape, "iters": self.iters, "weights": self.weights, "floor": self.floor,
                "beta": self.beta, "dtype": str(self.dtype).replace("torch.", "")}

    # -- state --
    def _raw(self) -> Dict[str, torch.Tensor]:
        return _floating_tensors(self.model[0].state_dict_for_save_checkpoint())

    def _ensure_acc(self, raw=None):
        if self.acc:
            return
        raw = raw if raw is not None else self._raw()
        nbytes = 0
        for k, v in raw.items():
            loc = _local(v)
            self.acc[k] = torch.zeros(loc.shape, dtype=self.dtype, device="cpu")
            nbytes += self.acc[k].numel() * self.acc[k].element_size()
        print(f"> weight averaging: rank {torch.distributed.get_rank()} host accumulator "
              f"{len(self.acc)} tensors, {nbytes / 2**30:.2f} GiB", flush=(torch.distributed.get_rank() == 0))

    def _reset(self):
        for a in self.acc.values():
            a.zero_()
        self.done, self.weight_sum = [], 0.0

    def maybe_update(self, iteration: int) -> None:
        if iteration not in self.iters or iteration in self.done:
            return
        j = self.iters.index(iteration)
        if self.done and self.done[-1] > iteration:
            return
        t0 = time.time()
        if self.async_save:  # a pending async save may still read the accumulator
            from megatron.training.async_utils import maybe_finalize_async_save

            maybe_finalize_async_save(blocking=True)
        raw = self._raw()
        self._ensure_acc(raw)
        ema = self.shape == "ema"
        first = not self.done
        w = self.weights[j]
        with torch.no_grad():
            for k, acc in self.acc.items():
                src = _local(raw[k]).detach().reshape(-1)
                dst = acc.view(-1)
                for s in range(0, dst.numel(), _CHUNK):
                    x = src[s:s + _CHUNK].to("cpu").to(self.dtype)
                    d = dst[s:s + _CHUNK]
                    if ema and first:
                        d.copy_(x)
                    elif ema:
                        d.mul_(self.beta)
                        d.add_(x * (1.0 - self.beta))
                    else:
                        d.add_(x * w)
        self.done.append(iteration)
        self.weight_sum = 1.0 if ema else self.weight_sum + w
        if torch.distributed.get_rank() == 0:
            print(f"> weight averaging: snapshot {len(self.done)}/{len(self.iters)} at iteration {iteration} "
                  f"(weight {w:.4g}, sum {self.weight_sum:.4g}) in {time.time() - t0:.2f} s", flush=True)

    # -- checkpoint state dict --
    def _shadow(self, model_sd: dict) -> dict:
        """weight_avg.<key> for every floating key of the (preprocessed) model state dict: a view of the
        accumulator with the key's layout (DTensor spec + Megatron's uneven chunk metadata)."""
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

        raw = self._raw()
        self._ensure_acc(raw)
        by_storage: Dict[int, list] = {}
        for k, v in raw.items():
            loc = _local(v)
            if loc.numel():
                by_storage.setdefault(loc.untyped_storage().data_ptr(), []).append((k, loc))
        out = {}
        for key, v in model_sd.items():
            if not (isinstance(v, torch.Tensor) and torch.is_floating_point(v)):
                continue
            loc = _local(v)
            if loc.numel() == 0:
                view = torch.zeros(loc.shape, dtype=self.dtype)
            else:
                view = None
                off = loc.storage_offset()
                for k, base in by_storage.get(loc.untyped_storage().data_ptr(), []):
                    b0 = base.storage_offset()
                    if b0 <= off < b0 + base.numel():
                        if not base.is_contiguous():
                            raise RuntimeError(f"weight averaging: {k} is not contiguous")
                        view = self.acc[k].as_strided(loc.shape, loc.stride(), off - b0)
                        break
                if view is None:
                    raise RuntimeError(f"weight averaging: checkpoint key {key} is not a view of a model "
                                       f"state dict tensor (a copy made by the checkpoint preprocessing?)")
            if isinstance(v, DTensor):
                spec = DTensorSpec(v._spec.mesh, v._spec.placements,
                                   tensor_meta=TensorMeta(v.shape, v.stride(), self.dtype))
                shadow = DTensor(view, spec, requires_grad=False)
                for attr in ("__create_chunk_list__", "__create_write_items__"):
                    if hasattr(v._local_tensor, attr):
                        setattr(view, attr, getattr(v._local_tensor, attr))
                out[key] = shadow
            else:
                out[key] = view
        return out

    def _state_tensor(self) -> torch.Tensor:
        """weight_avg_state: [format 1, plan crc32, weight_sum, snapshots done, done flag per planned snapshot] --
        a fixed-shape tensor (not a growing byte object), so the checkpoint structure is the same at every save
        (--ckpt-assume-constant-structure / cached save plans)."""
        t = torch.zeros(4 + len(self.iters), dtype=torch.float64)
        t[0], t[1], t[2], t[3] = 1.0, float(self._plan_crc()), self.weight_sum, float(len(self.done))
        for it in self.done:
            t[4 + self.iters.index(it)] = 1.0
        return t

    def _plan_crc(self) -> int:
        import zlib

        return zlib.crc32(json.dumps(self.plan(), sort_keys=True).encode())

    def add_to_save_state_dict(self, state_dict: dict) -> dict:
        """weight_avg.* + weight_avg_state at EVERY save (zeros before the first snapshot): a constant structure."""
        state_dict["weight_avg"] = self._shadow(state_dict["model"])
        state_dict["weight_avg_state"] = self._state_tensor()
        return state_dict

    def add_to_load_state_dict(self, state_dict: dict, checkpoint_md) -> dict:
        md = checkpoint_md.get("weight_avg_state") if hasattr(checkpoint_md, "get") else None
        self._loading = None
        if md is None or tuple(getattr(md, "size", ())) != (4 + len(self.iters),):
            if md is not None and torch.distributed.get_rank() == 0:
                print("> weight averaging: the checkpoint's accumulator has another plan; starting fresh",
                      flush=True)
            return state_dict
        state_dict["weight_avg"] = self._shadow(state_dict["model"])
        self._loading = torch.full((4 + len(self.iters),), -1.0, dtype=torch.float64)
        state_dict["weight_avg_state"] = self._loading
        return state_dict

    def finish_load(self, state_dict: dict) -> None:
        state_dict.pop("weight_avg", None)
        state_dict.pop("weight_avg_state", None)
        t, self._loading = getattr(self, "_loading", None), None
        if t is None:
            return
        rank0 = torch.distributed.get_rank() == 0
        if int(t[0]) != 1 or int(t[1]) != self._plan_crc():
            self._reset()
            if rank0:
                print("> weight averaging: the checkpoint's accumulator has another plan (crc "
                      f"{int(t[1])} != {self._plan_crc()}); starting fresh", flush=True)
            return
        self.done = [it for k, it in enumerate(self.iters) if t[4 + k] > 0.5]
        self.weight_sum = float(t[2])
        if rank0:
            print(f"> weight averaging: resumed with {len(self.done)} of {len(self.iters)} snapshots "
                  f"(sum {self.weight_sum:.6g})", flush=True)


def get_weight_averager() -> Optional[WeightAverager]:
    return _AVERAGER


def init_weight_averager(args, model) -> Optional[WeightAverager]:
    """Called before the checkpoint load (setup_model_and_optimizer); None without --weight-avg-shape."""
    global _AVERAGER
    if not getattr(args, "weight_avg_shape", None):
        return None
    if args.ckpt_format != "fsdp_dtensor":
        raise ValueError("--weight-avg-shape needs --ckpt-format fsdp_dtensor")
    if args.weight_avg_start is None:
        raise ValueError("--weight-avg-shape needs --weight-avg-start")
    _AVERAGER = WeightAverager(args, model)
    return _AVERAGER


# ---- --log-lr-groups: every param group's lr on the iteration line ------------------------------------------
_LR_LOG_OPTIMIZER = None


def set_lr_log_optimizer(optimizer) -> None:
    global _LR_LOG_OPTIMIZER
    _LR_LOG_OPTIMIZER = optimizer


def lr_groups_log_string() -> str:
    """' lr groups: 0=lr[min,max] 1=... |' (one entry per param group, chained optimizers concatenated)."""
    opt = _LR_LOG_OPTIMIZER
    groups = getattr(opt, "param_groups", None) if opt is not None else None
    if not groups:
        return ""

    def f(x):
        return "-" if x is None else f"{float(x):.4e}"

    parts = [f"{i}={f(g.get('lr'))}[{f(g.get('min_lr'))},{f(g.get('max_lr'))}]" for i, g in enumerate(groups)]
    return " lr groups: " + " ".join(parts) + " |"

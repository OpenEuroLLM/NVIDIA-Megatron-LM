"""Name the first layer whose output went non-finite when a rank's loss is NaN -- without a host
synchronisation while training runs.

Why (2026-11-29): the v4b main run and its Engram fork die every few hundred to few thousand steps
with "found NaN in local forward loss calculation" on ONE rank, a different node each time, and the
same step passes on a retry (13 events at 56-58k, 5 at 72.9k). The retrospective trace
(nan_trace.py) cannot see where the NaN starts: under full activation recompute the layers save no
activations, so its autograd walk only reaches the LM head (the final hidden state is already 30-60 %
non-finite, from one token position to the end of the 64k row). The first hook version found the
origin but cost 2x (an ``int()`` host sync at every module boundary).

Here each watched module's output is reduced on the device into its own slot of one fp32 buffer
(``torch.sum(output, all dims, dtype=float32, out=slot)``: one kernel, no sync; a sum is non-finite iff an
element is, short of an fp32 overflow far beyond any activation). The host only records, once per
forward, the order in which the slots were first written. Nothing is read back until a NaN loss
fires; then ``report()`` copies the buffer once and walks the slots in forward order. Watched: the
embedding, every decoder layer and its direct children (``depth=1``: mixer / attention, MLP / MoE,
Engram, mHC, norms), the final norm and the output layer -- a few hundred kernels per forward.

``arm()`` at the start of each forward step and ``disarm()`` once its loss is checked, so the
recompute in the backward does not overwrite the forward's values.

Test hook: ``NAN_WATCH_INJECT=<module name suffix>:<rank>:<forward>[+<forward>...]`` makes that module's
output non-finite from the middle token on, on that rank in its <forward>-th armed forward (1-based), the
shape of the production events -- for end-to-end tests of the report and of --rerun-mode
retry_transient. Unset in production.
"""

import math
import os
import re

import torch

_LAYER = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)((?:\.[^.]+)*)$")
_TOP = re.compile(r"(?:^|\.)(embedding|final_norm|final_layernorm|output_layer)$")

_WATCH = None


def _first_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    return None


def selected(name: str, depth: int) -> bool:
    """Whether a module (by its qualified name) is watched at this depth below a decoder layer."""
    match = _LAYER.search(name)
    if match:
        return match.group(2).count(".") <= depth
    return _TOP.search(name) is not None


class NanWatch:
    """Per-module device-side finiteness slots for one model (a list of model chunks)."""

    def __init__(self, model, depth: int = 1, device=None):
        chunks = model if isinstance(model, (list, tuple)) else [model]
        self.names: list[str] = []
        self.handles = []
        for chunk_id, chunk in enumerate(chunks):
            for name, module in chunk.named_modules():
                if not selected(name, depth):
                    continue
                slot = len(self.names)
                self.names.append(name if len(chunks) == 1 else f"chunk{chunk_id}.{name}")
                self.handles.append(module.register_forward_hook(self._hook(slot)))
        if device is None:
            device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        self.sums = torch.zeros(max(len(self.names), 1), dtype=torch.float32, device=device)
        self.meta: dict[int, tuple[str, tuple]] = {}
        self.order: list[int] = []
        self._seen: set[int] = set()
        self.armed = False
        self.forwards = 0
        self._inject = _parse_inject(os.environ.get("NAN_WATCH_INJECT"), self.names)

    def _hook(self, slot: int):
        def hook(module, inputs, output):
            if not self.armed:
                return
            tensor = _first_tensor(output)
            if tensor is None or tensor.numel() == 0 or not tensor.is_floating_point():
                return
            if tensor.device != self.sums.device:
                return
            inject = self._inject
            if inject is not None and inject[0] == slot and self.forwards in inject[1] and inject[2] == _rank():
                output = _poison(output, tensor)
                tensor = _first_tensor(output)
            torch.sum(
                tensor.detach(),
                dim=tuple(range(tensor.dim())),
                dtype=torch.float32,
                out=self.sums[slot],
            )
            if slot not in self._seen:
                self._seen.add(slot)
                self.order.append(slot)
                self.meta[slot] = (type(module).__name__, tuple(tensor.shape))
            if self._inject is not None and self._inject[0] == slot:
                return output

        return hook

    def arm(self) -> None:
        """Start a forward: forget the previous forward's order (the slots are overwritten)."""
        self.order.clear()
        self._seen.clear()
        self.armed = True
        self.forwards += 1

    def disarm(self) -> None:
        self.armed = False

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.armed = False

    def report(self, rank: int = 0, max_lines: int = 12) -> list[str]:
        """Lines naming the first non-finite module output of the last forward, in forward order.
        One device->host copy; meant for the moment a NaN loss was detected."""
        values = self.sums.detach().cpu().tolist()
        bad = [slot for slot in self.order if not math.isfinite(values[slot])]
        if not self.order:
            return [f"[rank{rank}] NAN WATCH: no watched module ran in this forward"]
        if not bad:
            return [
                f"[rank{rank}] NAN WATCH: all {len(self.order)} watched module outputs finite: the NaN "
                f"arose after the last watched module (output layer / fused cross-entropy)"
            ]
        first = bad[0]
        position = self.order.index(first)
        lines = [
            f"[rank{rank}] NAN WATCH: {len(bad)}/{len(self.order)} watched module outputs non-finite"
        ]
        if position > 0:
            prev = self.order[position - 1]
            lines.append(
                f"[rank{rank}]   last finite before it: '{self.names[prev]}' {self.meta[prev][0]} "
                f"{self.meta[prev][1]} sum={values[prev]:.6g}"
            )
        lines.append(
            f"[rank{rank}] ORIGIN (first non-finite in forward order, #{position}): "
            f"'{self.names[first]}' {self.meta[first][0]} {self.meta[first][1]} sum={values[first]}"
        )
        for slot in bad[1:max_lines]:
            lines.append(
                f"[rank{rank}]   then: '{self.names[slot]}' {self.meta[slot][0]} sum={values[slot]}"
            )
        if len(bad) > max_lines:
            lines.append(f"[rank{rank}]   ... {len(bad) - max_lines} more")
        return lines


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _parse_inject(spec, names):
    """(slot, {forwards}, rank) of NAN_WATCH_INJECT, or None. <forward> may be '25+26' (a
    failure that repeats in the in-place rerun)."""
    if not spec:
        return None
    suffix, rank, forward = spec.rsplit(":", 2)
    slots = [slot for slot, name in enumerate(names) if name.endswith(suffix)]
    if len(slots) != 1:
        raise ValueError(f"NAN_WATCH_INJECT={spec!r} must match exactly one watched module: {slots}")
    return slots[0], {int(f) for f in forward.split("+")}, int(rank)


def _poison(output, tensor):
    """``output`` with its first tensor non-finite from the middle of its token dimension on."""
    seq_dim = 0 if tensor.dim() < 2 else 1 if tensor.shape[0] == 1 else 0
    keep = torch.arange(tensor.shape[seq_dim], device=tensor.device) < tensor.shape[seq_dim] // 2
    shape = [1] * tensor.dim()
    shape[seq_dim] = -1
    poisoned = torch.where(keep.view(shape), tensor, torch.full_like(tensor, float("nan")))
    if torch.is_tensor(output):
        return poisoned
    items = list(output)
    items[next(i for i, item in enumerate(items) if item is tensor)] = poisoned
    return type(output)(items)


def install(model, depth: int = 1) -> NanWatch:
    """The process-wide watch, created on first use."""
    global _WATCH
    if _WATCH is None:
        _WATCH = NanWatch(model, depth=depth)
    return _WATCH


def get():
    return _WATCH


def reset() -> None:
    global _WATCH
    if _WATCH is not None:
        _WATCH.remove()
    _WATCH = None

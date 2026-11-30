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

    def __init__(self, model, depth: int = 1, device=None, capture_dir=None, capture_max: int = 1):
        chunks = model if isinstance(model, (list, tuple)) else [model]
        self.names: list[str] = []
        self.modules: list = []
        self.handles = []
        for chunk_id, chunk in enumerate(chunks):
            for name, module in chunk.named_modules():
                if not selected(name, depth):
                    continue
                slot = len(self.names)
                self.names.append(name if len(chunks) == 1 else f"chunk{chunk_id}.{name}")
                self.modules.append(module)
                self.handles.append(module.register_forward_hook(self._hook(slot)))
        # capture (--nan-watch-capture-dir): after a NaN, the next armed forward (the in-place rerun
        # of the same micro-batch) saves the origin module's and its children's inputs, outputs
        # and (gathered) parameters on this rank, for an offline replay
        self.capture_dir = capture_dir
        self.capture_max = capture_max
        self.captures = 0
        self._capture_slot = None
        self._capture_handles: list = []
        self._capture_files: list[str] = []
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
        if self._capture_slot is not None and not self._capture_handles:
            try:
                self._install_capture(self._capture_slot)
            except Exception as err:  # a diagnostic must never stop the training
                print(f"[nan_watch] capture not installed: {err!r}", flush=True)
                self._capture_slot = None

    def _install_capture(self, slot: int) -> None:
        root = self.modules[slot]
        root_name = self.names[slot]
        targets = [(root_name, root)] + [
            (f"{root_name}.{child_name}", child) for child_name, child in root.named_children()
        ]
        stamp = f"r{_rank()}_f{self.forwards}"
        os.makedirs(self.capture_dir, exist_ok=True)
        record: dict = {"forward": self.forwards, "rank": _rank(), "origin": root_name, "modules": {}}

        def pre(name):
            def hook(module, args, kwargs):
                if not self.armed:
                    return
                try:
                    entry = record["modules"].setdefault(name, {"type": type(module).__name__})
                    entry["args"] = _to_cpu(args)
                    entry["kwargs"] = _to_cpu(kwargs)
                    entry["params"] = {
                        pname: _param_cpu(param) for pname, param in module.named_parameters()
                    }
                    entry["buffers"] = {
                        bname: _to_cpu(buf) for bname, buf in module.named_buffers()
                    }
                except Exception as err:
                    record["modules"].setdefault(name, {})["error"] = repr(err)

            return hook

        def post(name):
            def hook(module, args, output):
                if not self.armed:
                    return
                try:
                    record["modules"].setdefault(name, {})["output"] = _to_cpu(output)
                except Exception as err:
                    record["modules"].setdefault(name, {})["error_out"] = repr(err)
                if module is root:
                    path = os.path.join(self.capture_dir, f"nan_capture_{stamp}.pt")
                    try:
                        torch.save(record, path)
                        self._capture_files.append(path)
                        print(f"[nan_watch] captured {root_name} (+{len(targets) - 1} children) "
                              f"inputs / outputs / parameters -> {path}", flush=True)
                    except Exception as err:
                        print(f"[nan_watch] capture save failed: {err!r}", flush=True)
                    self._remove_capture()

            return hook

        for name, module in targets:
            self._capture_handles.append(
                module.register_forward_pre_hook(pre(name), with_kwargs=True)
            )
            self._capture_handles.append(module.register_forward_hook(post(name)))

    def _remove_capture(self) -> None:
        for handle in self._capture_handles:
            handle.remove()
        self._capture_handles = []
        self._capture_slot = None
        self.captures += 1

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
        if self.capture_dir and self.captures < self.capture_max and not self._capture_handles:
            self._capture_slot = first  # the next armed forward (the in-place rerun) captures it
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


def _to_cpu(value):
    """Tensors (nested in tuples / lists / dicts / dataclass-like objects) detached on the CPU; other
    values as their repr."""
    if torch.is_tensor(value):
        local = getattr(value, "_local_tensor", value)
        return local.detach().to("cpu", copy=True)
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(v) for v in value) if isinstance(value, list) else tuple(
            _to_cpu(v) for v in value
        )
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    fields = getattr(value, "__dict__", None)
    if fields is not None:
        return {"__class__": type(value).__name__, **{k: _to_cpu(v) for k, v in fields.items()
                                                     if not k.startswith("_") and not callable(v)}}
    return repr(value)


def _param_cpu(param):
    """A parameter as its forward sees it (Megatron-FSDP has it gathered inside the forward); a
    sharded DTensor is gathered."""
    if hasattr(param, "full_tensor"):
        try:
            return param.full_tensor().detach().to("cpu", copy=True)
        except Exception:
            pass
    return _to_cpu(param)


def install(model, depth: int = 1, capture_dir=None) -> NanWatch:
    """The process-wide watch, created on first use."""
    global _WATCH
    if _WATCH is None:
        _WATCH = NanWatch(model, depth=depth, capture_dir=capture_dir)
    return _WATCH


def get():
    return _WATCH


def reset() -> None:
    global _WATCH
    if _WATCH is not None:
        _WATCH.remove()
    _WATCH = None

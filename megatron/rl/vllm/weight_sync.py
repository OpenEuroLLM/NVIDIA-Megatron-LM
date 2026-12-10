# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Push the trainer's weights to remote vLLM servers (RL with vLLM rollouts).

Per sync, one pass over the model, one layer group at a time:

1. **Gather** (all ranks, collectives). The model's state dict in the ``fsdp_dtensor``
   checkpoint layout (``preprocess_fsdp_dtensor_state_dict``: SwiGLU fc1 split into
   ``_w`` / ``_v``, experts under their global ids) is materialized group by group:
   every (uneven) DTensor is replicated over its own mesh, so all ranks iterate the
   same *local* key order (experts by local index) and the collectives line up. The
   experts of the other expert-parallel ranks of rank 0's EP group are then broadcast
   to rank 0 inside that group.
2. **Convert** (rank 0). A converter (``--rl-vllm-weight-converter``, module:Class)
   turns the group's checkpoint-named tensors into the served model's names; for the
   ambitious hybrid that is the HF exporter's own per-layer conversion, so the pushed
   tensors are exactly what an HF export would contain.
3. **Send** (rank 0).
   - ``nccl``: rank 0 is NCCL rank 0 of a group with every vLLM worker of every server
     (unique-id rendezvous, ``nccl.py``). Per group one ``/update_weights`` call per
     server carries the names / dtypes / shapes while rank 0 broadcasts the packed bytes
     (vLLM's packed wire format: tensors concatenated as uint8 until a chunk exceeds the
     buffer size). ``/start_weight_update`` and ``/finish_weight_update`` bracket the
     round; the servers' ``oellm_nccl`` engine refits in place.
   - ``disk``: rank 0 writes one safetensors file per group into a version directory on a
     shared file system, then every server reads it (``oellm_disk``).

Engram tables are never sent (frozen in RL; the converter skips them and the servers
refuse them).
"""

from __future__ import annotations

import base64
import importlib
import json
import logging
import os
import re
import shutil
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_LAYER = re.compile(r"^decoder\.layers\.(\d+)\.")
_EXPERT = re.compile(r"(\.mlp\.experts\.linear_fc\d\.weight)(\d+)(_[wv])?$")


def parse_endpoints(spec: str | None, default_workers: int = 1) -> list[tuple[str, int]]:
    """``[(base url, model workers behind it)]`` from ``url[ workers],...`` or ``@file`` (one
    ``url [workers]`` per line). The worker count (DP x TP x PP of that server) sizes the NCCL
    group of the weight push; it defaults to ``--rl-vllm-workers-per-server``."""
    if not spec:
        raise ValueError("--rl-vllm-endpoints is required with --rl-inference-backend vllm")
    if spec.startswith("@"):
        with open(spec[1:]) as f:
            entries = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    else:
        entries = [u.strip() for u in spec.split(",") if u.strip()]
    if not entries:
        raise ValueError(f"no vLLM endpoints in {spec!r}")
    out = []
    for e in entries:
        parts = e.split()
        out.append((parts[0].rstrip("/"), int(parts[1]) if len(parts) > 1 else int(default_workers)))
    return out


# --------------------------------------------------------------------------- control plane


class VLLMServerControl:
    """The RL control routes of one vLLM server (VLLM_SERVER_DEV_MODE=1)."""

    def __init__(self, base_url: str, timeout: float = 1800.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"{self.base_url}/{path.lstrip('/')}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read()
        return json.loads(raw) if raw else {}

    def post(self, path: str, body: dict | None = None) -> dict:
        return self._request("POST", path, body)

    def get(self, path: str) -> dict:
        return self._request("GET", path)

    def wait_healthy(self, deadline_s: float = 3600.0, poll_s: float = 10.0) -> None:
        start = time.time()
        while True:
            try:
                urllib.request.urlopen(f"{self.base_url}/health", timeout=30).read()
                return
            except Exception as e:  # noqa: BLE001
                if time.time() - start > deadline_s:
                    raise TimeoutError(f"{self.base_url} not healthy after {deadline_s:.0f}s: {e}")
                time.sleep(poll_s)


def _fanout(calls) -> list:
    """Run the callables concurrently, re-raise the first error."""
    with ThreadPoolExecutor(max_workers=max(1, len(calls))) as exe:
        futures = [exe.submit(c) for c in calls]
        return [f.result() for f in futures]


# --------------------------------------------------------------------------- gather


def _normalize(key: str) -> str:
    while key.startswith(("module.", "model.")):
        key = key.split(".", 1)[1]
    return key


def _to_full(value: torch.Tensor) -> torch.Tensor:
    """Replicate an (uneven) DTensor over its mesh and return the local full tensor."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        from torch.distributed._tensor import DTensor
    if isinstance(value, DTensor):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
            redistribute_uneven_dtensor_to_replicated,
        )

        return redistribute_uneven_dtensor_to_replicated(value).to_local()
    return value


def _local_expert_key(key: str, offset: int) -> str:
    """The key with its global expert id replaced by the local index (the ordering key)."""
    m = _EXPERT.search(key)
    if not m:
        return key
    return key[: m.start()] + f"{m.group(1)}{int(m.group(2)) - offset:06d}{m.group(3) or ''}"


class CheckpointLayoutGatherer:
    """Yields ``(layer index or None, {checkpoint name: full tensor})`` -- on rank 0 complete,
    on the other ranks only as needed to drive the collectives (the dict is empty there)."""

    def __init__(self, model_chunks, args, skip=lambda name: False) -> None:
        if len(model_chunks) != 1:
            raise NotImplementedError("vLLM weight push: one model chunk (no virtual pipeline)")
        from megatron.core import parallel_state as ps

        if ps.get_pipeline_model_parallel_world_size() != 1:
            raise NotImplementedError("vLLM weight push: pipeline parallelism is not supported")
        if ps.get_tensor_model_parallel_world_size() != 1:
            raise NotImplementedError("vLLM weight push: tensor parallelism is not supported "
                                      "(the ambitious runs use FSDP + EP)")
        self.model = model_chunks[0]
        self.args = args
        self.skip = skip
        self.rank = dist.get_rank()
        self.ep_group = ps.get_expert_model_parallel_group() if args.num_experts else None
        self.ep_size = ps.get_expert_model_parallel_world_size() if args.num_experts else 1
        self.ep_rank = ps.get_expert_model_parallel_rank() if args.num_experts else 0
        self.local_experts = (args.num_experts // self.ep_size) if args.num_experts else 0
        # rank 0's EP group: the only one whose experts travel (to rank 0)
        if self.ep_group is not None:
            ranks = dist.get_process_group_ranks(self.ep_group)
            self.in_rank0_ep_group = 0 in ranks
            self.ep_ranks = ranks
        else:
            self.in_rank0_ep_group, self.ep_ranks = self.rank == 0, [self.rank]

    def _state_dict(self) -> dict[str, torch.Tensor]:
        from megatron.training.checkpointing import preprocess_fsdp_dtensor_state_dict

        model_sd = self.model.state_dict_for_save_checkpoint()
        # the fsdp_dtensor layout (preprocess_fsdp_dtensor_state_dict, handle_swiglu_in_state_dict:
        # model.get_parameter("module." + key)) expects the checkpoint's "module." keys; a wrapper
        # that returns the inner module's names without it (Float16Module under Megatron-FSDP in
        # train_rl) gets the prefix here
        if model_sd and not any(k.startswith("module.") for k in model_sd):
            model_sd = {f"module.{k}": v for k, v in model_sd.items()}
        raw = {"model": model_sd}
        if getattr(self.args, "ckpt_format", None) == "fsdp_dtensor" or getattr(
            self.args, "use_megatron_fsdp", False
        ):
            raw = preprocess_fsdp_dtensor_state_dict(self.args, raw, self.model)
        out = {}
        for key, value in raw["model"].items():
            if "_extra_state" in key or not isinstance(value, torch.Tensor):
                continue
            name = _normalize(key)
            if self.skip(name):
                continue
            out[name] = value
        return out

    def __iter__(self) -> Iterator[tuple[int | None, dict[str, torch.Tensor]]]:
        sd = self._state_dict()
        self.last_keys = list(sd)
        offset = self.ep_rank * self.local_experts
        groups: dict[int | None, list[str]] = defaultdict(list)
        for name in sd:
            m = _LAYER.match(name)
            groups[int(m.group(1)) if m else None].append(name)
        order = [None] if None in groups else []
        order += sorted(k for k in groups if k is not None)
        for g in order:
            names = sorted(groups[g], key=lambda n: _local_expert_key(n, offset))
            full = {n: _to_full(sd[n]) for n in names}
            experts = [n for n in names if _EXPERT.search(n)]
            out = self._collect_experts(full, experts) if experts and self.ep_size > 1 else full
            yield g, (out if self.rank == 0 else {})
            del full, out

    def _collect_experts(self, full: dict, local_names: list[str]) -> dict:
        """Broadcast the other EP ranks' expert tensors to rank 0 (inside rank 0's EP group)."""
        if not self.in_rank0_ep_group:
            return full
        meta = [(n, tuple(full[n].shape), str(full[n].dtype)) for n in local_names]
        metas: list = [None] * self.ep_size
        dist.all_gather_object(metas, meta, group=self.ep_group)
        out = dict(full) if self.rank == 0 else {}
        for peer, peer_meta in enumerate(metas):
            src = self.ep_ranks[peer]
            if src == 0:
                continue
            for name, shape, dtype in peer_meta:
                if self.rank == src:
                    t = full[name].contiguous()
                else:
                    t = torch.empty(shape, dtype=getattr(torch, dtype.split(".")[-1]),
                                    device=torch.cuda.current_device())
                dist.broadcast(t, src=src, group=self.ep_group)
                if self.rank == 0:
                    out[name] = t
        return out


# --------------------------------------------------------------------------- converter


def load_converter(spec: str, args):
    module, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"--rl-vllm-weight-converter {spec!r}: expected module:Class")
    return getattr(importlib.import_module(module), cls)(args)


# --------------------------------------------------------------------------- packed send


def _packed_chunks(items: list[tuple[str, torch.Tensor]], buffer_bytes: int):
    """vLLM's packing rule (pack_tensors / packed_nccl_broadcast_consumer): append tensors
    until the accumulated size exceeds the buffer, then flush."""
    chunk, size = [], 0
    for name, t in items:
        flat = t.contiguous().view(-1).view(torch.uint8)
        chunk.append(flat)
        size += flat.numel()
        if size > buffer_bytes:
            yield torch.cat(chunk)
            chunk, size = [], 0
    if chunk:
        yield torch.cat(chunk)


class VLLMWeightSync:
    """One trainer-side weight push per call to :meth:`sync` (called on every rank)."""

    def __init__(self, model_chunks, args) -> None:
        self.args = args
        self.mode = args.rl_vllm_weight_sync
        self.rank = dist.get_rank()
        self.converter = load_converter(args.rl_vllm_weight_converter, args)
        self.gatherer = CheckpointLayoutGatherer(model_chunks, args, skip=self.converter.skip)
        endpoints = parse_endpoints(args.rl_vllm_endpoints, args.rl_vllm_workers_per_server)
        self.servers = [VLLMServerControl(u) for u, _ in endpoints]
        self.server_workers = [w for _, w in endpoints]
        self.buffer_bytes = args.rl_vllm_packed_buffer_mb * 2**20
        self.comm = None
        self.version = 0

    # -- NCCL group with every worker of every server
    def _init_nccl(self) -> None:
        if self.rank != 0 or self.comm is not None:
            return
        from .nccl import NcclCommunicator, NcclLibrary

        sizes = self.server_workers
        world = 1 + sum(sizes)
        uid = NcclLibrary().unique_id()
        b64 = base64.b64encode(uid).decode()
        offsets = [1 + sum(sizes[:i]) for i in range(len(sizes))]
        calls = [
            (lambda s=s, off=off: s.post("/init_weight_transfer_engine", {"init_info": {
                "rank_offset": off, "world_size": world, "nccl_unique_id_b64": b64,
                "packed": True, "packed_buffer_size_bytes": self.buffer_bytes,
                "packed_num_buffers": 2}}))
            for s, off in zip(self.servers, offsets)
        ]
        # the workers block in ncclCommInitRank until rank 0 joins: init them on side threads
        exe = ThreadPoolExecutor(max_workers=len(calls))
        futures = [exe.submit(c) for c in calls]
        try:
            self.comm = NcclCommunicator(uid, 0, world)
            self.comm.warmup()
            for f in futures:
                f.result()
        finally:
            exe.shutdown(wait=False)
        logger.info("vLLM weight push: NCCL group of %d (trainer + %s workers)", world, sizes)

    def _converted(self) -> Iterator[list[tuple[str, torch.Tensor]]]:
        """Per layer group: the served model's tensors (rank 0; empty lists elsewhere)."""
        for g, tensors in self.gatherer:
            if self.rank != 0:
                yield []
                continue
            items = self.converter.convert(g, tensors, keys=self.gatherer.last_keys)
            dev = torch.cuda.current_device()
            yield [(n, t if t.is_cuda else t.to(dev, non_blocking=True)) for n, t in items]

    def sync(self, version: int | None = None) -> dict:
        """Push the current weights; returns timing / count stats (rank 0)."""
        self.version = self.version + 1 if version is None else int(version)
        t0 = time.time()
        if self.mode == "none":
            return {"mode": "none"}
        if self.mode == "nccl":
            stats = self._sync_nccl()
        elif self.mode == "disk":
            stats = self._sync_disk()
        else:
            raise ValueError(self.mode)
        stats["seconds"] = time.time() - t0
        if self.rank == 0:
            logger.info("vLLM weight push v%d: %s", self.version, stats)
        return stats

    def _sync_nccl(self) -> dict:
        self._init_nccl()
        n_tensors = n_bytes = 0
        if self.rank == 0:
            _fanout([lambda s=s: s.post("/start_weight_update") for s in self.servers])
        for items in self._converted():
            if self.rank != 0 or not items:
                continue
            # widest elements first: the receiver views each tensor straight out of the packed
            # uint8 buffer (unpack_tensor), so every offset must be a multiple of its element size
            items = sorted(items, key=lambda it: -it[1].element_size())
            info = {"names": [n for n, _ in items],
                    "dtype_names": [str(t.dtype).split(".")[-1] for _, t in items],
                    "shapes": [list(t.shape) for _, t in items]}
            exe = ThreadPoolExecutor(max_workers=len(self.servers))
            futures = [exe.submit(s.post, "/update_weights", {"update_info": info})
                       for s in self.servers]
            try:
                for chunk in _packed_chunks(items, self.buffer_bytes):
                    self.comm.broadcast(chunk, src=0)
                torch.cuda.current_stream().synchronize()
                for f in futures:
                    f.result()
            finally:
                exe.shutdown(wait=False)
            n_tensors += len(items)
            n_bytes += sum(t.numel() * t.element_size() for _, t in items)
        if self.rank == 0:
            _fanout([lambda s=s: s.post("/finish_weight_update",
                                        {"weight_version": str(self.version)})
                     for s in self.servers])
        return {"mode": "nccl", "tensors": n_tensors, "gbytes": n_bytes / 1e9}

    def _sync_disk(self) -> dict:
        from safetensors.torch import save_file

        root = self.args.rl_vllm_sync_dir
        if not root:
            raise ValueError("--rl-vllm-weight-sync disk needs --rl-vllm-sync-dir")
        out = os.path.join(root, f"v{self.version:06d}")
        files, n_tensors, n_bytes = [], 0, 0
        if self.rank == 0:
            os.makedirs(out + ".partial", exist_ok=True)
        for i, items in enumerate(self._converted()):
            if self.rank != 0 or not items:
                continue
            name = f"group-{i:05d}.safetensors"
            save_file({n: t.detach().contiguous().cpu() for n, t in items},
                      os.path.join(out + ".partial", name), metadata={"format": "pt"})
            files.append(name)
            n_tensors += len(items)
            n_bytes += sum(t.numel() * t.element_size() for _, t in items)
        if self.rank == 0:
            os.replace(out + ".partial", out)
            payload = {"update_info": {"path": out, "files": files}}
            _fanout([lambda s=s: s.post("/start_weight_update") for s in self.servers])
            _fanout([lambda s=s: s.post("/update_weights", payload) for s in self.servers])
            _fanout([lambda s=s: s.post("/finish_weight_update",
                                        {"weight_version": str(self.version)})
                     for s in self.servers])
            self._prune(root)
        return {"mode": "disk", "tensors": n_tensors, "gbytes": n_bytes / 1e9, "path": out}

    def _prune(self, root: str) -> None:
        keep = max(1, int(self.args.rl_vllm_sync_keep))
        versions = sorted(d for d in os.listdir(root) if re.fullmatch(r"v\d{6}", d))
        for d in versions[:-keep]:
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)

    # -- generation control around a sync
    def pause(self) -> None:
        if self.rank == 0:
            _fanout([lambda s=s: s.post("/pause?mode=wait") for s in self.servers])

    def resume(self) -> None:
        if self.rank == 0:
            _fanout([lambda s=s: s.post("/resume") for s in self.servers])

    def shutdown(self) -> None:
        if self.comm is not None:
            try:
                _fanout([lambda s=s: s.post("/shutdown_weight_transfer_engine")
                         for s in self.servers])
            finally:
                self.comm.destroy()
                self.comm = None

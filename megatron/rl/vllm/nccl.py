# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""A minimal ctypes NCCL communicator for the trainer side of the vLLM weight push.

vLLM's own trainer engine (vllm.distributed.weight_transfer) imports most of vLLM, which
the training container does not carry. The inference workers accept a foreign peer on
the unique-id path (``nccl_unique_id_b64`` in their init info): rank 0 mints the
ncclUniqueId, ships it over HTTP, and every rank calls ncclCommInitRank concurrently.
vLLM's worker then issues a one-element float32 sum all_reduce as a warm-up handshake,
which a foreign peer must match before any other collective (``warmup``).

This file needs only torch and libnccl (torch's own, loaded under its soname).
"""

from __future__ import annotations

import ctypes
import os

import torch

NCCL_UNIQUE_ID_BYTES = 128

_DTYPES = {
    torch.int8: 0,
    torch.uint8: 1,
    torch.int32: 2,
    torch.int64: 4,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bfloat16: 9,
}
_SUM = 0


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * NCCL_UNIQUE_ID_BYTES)]


def _load_library() -> ctypes.CDLL:
    candidates = [os.environ.get("MEGATRON_RL_NCCL_SO"), os.environ.get("VLLM_NCCL_SO_PATH"),
                  "libnccl.so.2", "libnccl.so"]
    errors = []
    for path in [c for c in candidates if c]:
        try:
            return ctypes.CDLL(path)
        except OSError as e:  # noqa: PERF203
            errors.append(f"{path}: {e}")
    raise OSError("libnccl not found (" + "; ".join(errors) + ")")


class NcclLibrary:
    def __init__(self) -> None:
        lib = _load_library()
        lib.ncclGetErrorString.restype = ctypes.c_char_p
        lib.ncclGetErrorString.argtypes = [ctypes.c_int]
        lib.ncclGetUniqueId.restype = ctypes.c_int
        lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
        lib.ncclCommInitRank.restype = ctypes.c_int
        lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                         _UniqueId, ctypes.c_int]
        lib.ncclBroadcast.restype = ctypes.c_int
        lib.ncclBroadcast.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.ncclAllReduce.restype = ctypes.c_int
        lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.ncclCommDestroy.restype = ctypes.c_int
        lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]
        lib.ncclCommAbort.restype = ctypes.c_int
        lib.ncclCommAbort.argtypes = [ctypes.c_void_p]
        self.lib = lib

    def check(self, result: int) -> None:
        if result != 0:
            raise RuntimeError(f"NCCL error {result}: {self.lib.ncclGetErrorString(result).decode()}")

    def unique_id(self) -> bytes:
        uid = _UniqueId()
        self.check(self.lib.ncclGetUniqueId(ctypes.byref(uid)))
        return bytes(bytearray(uid.internal))


class NcclCommunicator:
    """One rank of a trainer + vLLM-workers NCCL group, created from unique-id bytes."""

    def __init__(self, unique_id: bytes, rank: int, world_size: int,
                 device: torch.device | int | None = None) -> None:
        if len(unique_id) != NCCL_UNIQUE_ID_BYTES:
            raise ValueError(f"expected a {NCCL_UNIQUE_ID_BYTES}-byte NCCL unique id")
        self.nccl = NcclLibrary()
        self.rank, self.world_size = rank, world_size
        self.device = torch.device("cuda", torch.cuda.current_device() if device is None else
                                   (device.index if isinstance(device, torch.device) else device))
        uid = _UniqueId()
        ctypes.memmove(uid.internal, unique_id, NCCL_UNIQUE_ID_BYTES)
        self.comm = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            self.nccl.check(self.nccl.lib.ncclCommInitRank(ctypes.byref(self.comm), world_size,
                                                           uid, rank))

    def _stream(self, stream) -> ctypes.c_void_p:
        stream = torch.cuda.current_stream(self.device) if stream is None else stream
        return ctypes.c_void_p(stream.cuda_stream)

    def broadcast(self, tensor: torch.Tensor, src: int = 0, stream=None) -> None:
        if not tensor.is_contiguous() or tensor.device != self.device:
            raise ValueError("broadcast needs a contiguous tensor on the communicator's device")
        self.nccl.check(self.nccl.lib.ncclBroadcast(
            ctypes.c_void_p(tensor.data_ptr()), ctypes.c_void_p(tensor.data_ptr()), tensor.numel(),
            _DTYPES[tensor.dtype], src, self.comm, self._stream(stream)))

    def all_reduce_sum_(self, tensor: torch.Tensor, stream=None) -> None:
        self.nccl.check(self.nccl.lib.ncclAllReduce(
            ctypes.c_void_p(tensor.data_ptr()), ctypes.c_void_p(tensor.data_ptr()), tensor.numel(),
            _DTYPES[tensor.dtype], _SUM, self.comm, self._stream(stream)))

    def warmup(self) -> None:
        """The vLLM worker's handshake: a one-element float32 sum all_reduce."""
        data = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.all_reduce_sum_(data)
        torch.cuda.current_stream(self.device).synchronize()

    def abort(self) -> None:
        """Tear down without waiting for the peers (a group with a dead vLLM server)."""
        if self.comm:
            self.nccl.lib.ncclCommAbort(self.comm)
            self.comm = ctypes.c_void_p()

    def destroy(self) -> None:
        if self.comm:
            self.nccl.check(self.nccl.lib.ncclCommDestroy(self.comm))
            self.comm = ctypes.c_void_p()

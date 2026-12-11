# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-token loss weights next to an indexed (.bin/.idx) token dataset (OELLM).

Masked chat documents (assistant-only loss) inside a pretraining-style blend: the tokens stay a
plain Megatron indexed dataset ``<prefix>.bin/.idx`` (so every existing tool -- blends, caches,
index bundles, packing plans, decontamination, fresh-document views -- reads it unchanged), and a
sidecar holds one byte per token:

    <prefix>.lossmask        uint8, token i of the .bin <-> byte i (same order, no own index)
    <prefix>.lossmask.json   {"format": "oellm-lossmask-v1", "num_tokens", "num_docs",
                              "weights": [w_0, w_1, ...],   # level -> loss weight, default [0, 1]
                              "bos_stored": false, "drop_continued": true, ...provenance}

A byte is a LEVEL into the ``weights`` table (at most 256 levels), so a 0/1 mask is the default
and graded weights (down-weighted spans, curricula) need no format change. The weight of token j
is the weight of predicting token j, i.e. it masks the label at position j - 1.

Neither file ends in .bin / .idx, so directory scans that collect datasets never pick them up.
The sidecar is read only with --dataloader-loss-mask-sidecar; the dataset's cache key (document /
sample / shuffle indices) does not depend on it.

numpy-only on purpose: the preprocessing tool (autoexp scripts/posttrain/anneal/build_chat_mask_data.py)
imports this file by path.
"""

import json
import os
from typing import Optional, Sequence

import numpy

FORMAT = "oellm-lossmask-v1"
SUFFIX = ".lossmask"
META_SUFFIX = ".lossmask.json"
DEFAULT_WEIGHTS = (0.0, 1.0)


def sidecar_paths(prefix: str):
    """(mask path, metadata path) of the dataset ``prefix``."""
    return prefix + SUFFIX, prefix + META_SUFFIX


def has_sidecar(prefix: str) -> bool:
    """Does ``prefix`` carry a loss-mask sidecar (its metadata file exists)?"""
    return os.path.exists(prefix + META_SUFFIX)


class LossMaskSidecar:
    """Reader: the loss weights of a token range of one document of the token dataset.

    Args:
        prefix: the token dataset's path prefix.
        sequence_pointers: the token dataset's .idx byte pointers (IndexedDataset.index).
        dtype_size: bytes per token of the token dataset.
        num_tokens: total tokens of the token dataset (checked against the sidecar).
    """

    def __init__(
        self,
        prefix: str,
        sequence_pointers: numpy.ndarray,
        dtype_size: int,
        num_tokens: Optional[int] = None,
    ) -> None:
        self.prefix = prefix
        self.path, meta_path = sidecar_paths(prefix)
        with open(meta_path) as f:
            self.meta = json.load(f)
        assert self.meta.get("format") == FORMAT, f"{meta_path}: format {self.meta.get('format')}"
        weights = self.meta.get("weights") or list(DEFAULT_WEIGHTS)
        assert 1 <= len(weights) <= 256, f"{meta_path}: {len(weights)} weight levels"
        self.weights = numpy.asarray(weights, dtype=numpy.float32)
        assert (self.weights >= 0).all(), f"{meta_path}: negative weights"
        self.bos_stored = bool(self.meta.get("bos_stored", False))
        self.drop_continued = bool(self.meta.get("drop_continued", True))
        size = os.path.getsize(self.path)
        assert size == int(self.meta["num_tokens"]), (
            f"{self.path}: {size} bytes, metadata says {self.meta['num_tokens']} tokens"
        )
        if num_tokens is not None:
            assert size == num_tokens, (
                f"{self.path}: {size} mask bytes for {num_tokens} tokens of {prefix}.bin"
            )
        self.sequence_pointers = sequence_pointers
        self.dtype_size = int(dtype_size)
        self._mm = None
        self._pid = None

    def _array(self) -> numpy.ndarray:
        # one read-only map per process (dataloader workers fork)
        if self._mm is None or self._pid != os.getpid():
            self._mm = numpy.memmap(self.path, dtype=numpy.uint8, mode="r")
            self._pid = os.getpid()
        return self._mm

    def get(self, doc: int, offset: int = 0, length: Optional[int] = None,
            doc_length: Optional[int] = None) -> numpy.ndarray:
        """float32 weights of tokens [offset, offset + length) of document ``doc``."""
        start = int(self.sequence_pointers[doc]) // self.dtype_size + int(offset)
        if length is None:
            assert doc_length is not None
            length = int(doc_length) - int(offset)
        levels = numpy.asarray(self._array()[start : start + int(length)])
        return self.weights[levels]


def check_levels(levels: numpy.ndarray, weights: Sequence[float]) -> None:
    assert levels.dtype == numpy.uint8
    if levels.size:
        assert int(levels.max()) < len(weights), (
            f"level {int(levels.max())} has no weight (table of {len(weights)})"
        )


class LossMaskWriter:
    """Writes ``<prefix>.lossmask`` + ``.lossmask.json`` document by document, next to the token
    dataset's own writer (same documents, same order)."""

    def __init__(self, prefix: str, weights: Sequence[float] = DEFAULT_WEIGHTS,
                 bos_stored: bool = False, drop_continued: bool = True, append: bool = False):
        self.prefix = prefix
        self.path, self.meta_path = sidecar_paths(prefix)
        self.weights = [float(w) for w in weights]
        self.bos_stored = bos_stored
        self.drop_continued = drop_continued
        self.num_tokens = os.path.getsize(self.path) if append and os.path.exists(self.path) else 0
        self.num_docs = 0
        self._f = open(self.path, "ab" if append else "wb")

    def add_document(self, levels) -> None:
        levels = numpy.asarray(levels, dtype=numpy.uint8)
        check_levels(levels, self.weights)
        self._f.write(levels.tobytes())
        self.num_tokens += levels.size
        self.num_docs += 1

    def finalize(self, num_docs: Optional[int] = None, **provenance) -> dict:
        self._f.close()
        meta = {
            "format": FORMAT,
            "num_tokens": int(self.num_tokens),
            "num_docs": int(self.num_docs if num_docs is None else num_docs),
            "weights": self.weights,
            "bos_stored": self.bos_stored,
            "drop_continued": self.drop_continued,
        }
        meta.update(provenance)
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, self.meta_path)
        return meta

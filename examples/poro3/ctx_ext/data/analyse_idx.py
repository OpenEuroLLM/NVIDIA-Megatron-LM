#!/usr/bin/env python3
"""
Analyse sequence length distribution in Megatron .idx files.

Streams sequence lengths in chunks — memory usage is O(chunk_size), not O(file).

Writes a TSV file where each row = one .idx file with columns:
  file, total_docs, total_tokens,
  docs_lt16k, docs_16k_32k, docs_32k_64k, docs_64k_128k, docs_128k_256k, docs_256k_plus,
  tokens_lt16k, tokens_16k_32k, tokens_32k_64k, tokens_64k_128k, tokens_128k_256k, tokens_256k_plus

Usage:
    python3 analyse_idx.py <output.tsv> <idx_file> [<idx_file> ...]
"""

import struct
import sys
import numpy as np
from pathlib import Path

_INDEX_HEADER = b"MMIDIDX\x00\x00"
HEADER_SIZE = 34  # 9 magic + 8 version + 1 dtype_code + 8 seq_count + 8 doc_count
CHUNK = 1_000_000  # ~4 MB per chunk

BUCKETS = [
    (0,        16_384,  "lt16k"),
    (16_384,   32_768,  "16k_32k"),
    (32_768,   65_536,  "32k_64k"),
    (65_536,   131_072, "64k_128k"),
    (131_072,  262_144, "128k_256k"),
    (262_144,  None,    "256k_plus"),
]

HEADER_ROW = "\t".join([
    "file",
    "total_docs", "total_tokens",
] + [f"docs_{label}" for _, _, label in BUCKETS]
  + [f"tokens_{label}" for _, _, label in BUCKETS])


def analyse_idx(idx_path: str) -> dict:
    with open(idx_path, "rb") as f:
        assert f.read(9) == _INDEX_HEADER, f"Bad magic: {idx_path}"
        assert struct.unpack("<Q", f.read(8))[0] == 1, "Unsupported version"
        f.read(1)  # dtype code
        sequence_count = struct.unpack("<Q", f.read(8))[0]
        f.read(8)  # document count

    doc_counts   = [0] * len(BUCKETS)
    token_counts = [0] * len(BUCKETS)
    remaining = sequence_count
    offset = HEADER_SIZE

    while remaining > 0:
        n = min(CHUNK, remaining)
        chunk = np.fromfile(idx_path, dtype=np.int32, count=n, offset=offset)
        offset += chunk.nbytes
        remaining -= len(chunk)

        for i, (lo, hi, _) in enumerate(BUCKETS):
            mask = (chunk >= lo) if hi is None else ((chunk >= lo) & (chunk < hi))
            doc_counts[i]   += int(mask.sum())
            token_counts[i] += int(chunk[mask].sum())

    return {
        "file":         idx_path,
        "total_docs":   sequence_count,
        "total_tokens": sum(token_counts),
        "doc_counts":   doc_counts,
        "token_counts": token_counts,
    }


def row(r: dict) -> str:
    return "\t".join(str(x) for x in [
        r["file"],
        r["total_docs"], r["total_tokens"],
        *r["doc_counts"],
        *r["token_counts"],
    ])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    out_path = sys.argv[1]
    idx_files = sys.argv[2:]

    with open(out_path, "w") as out:
        out.write(HEADER_ROW + "\n")
        for i, path in enumerate(idx_files, 1):
            print(f"[{i}/{len(idx_files)}] Processing {path} ...", flush=True)
            try:
                r = analyse_idx(path)
                line = row(r)
                out.write(line + "\n")
                out.flush()
                print(f"  -> {r['total_docs']:,} docs, {r['total_tokens']/1e9:.3f}B tokens", flush=True)
            except Exception as e:
                print(f"ERROR {path}: {e}", file=sys.stderr)

    print(f"\nWritten to {out_path}")

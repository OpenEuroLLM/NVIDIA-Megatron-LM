#!/usr/bin/env python3
"""
Fix idx files written by sample_idx.py where doc_count in the header
was written as n instead of n+1 (n = sequence count).

Megatron's assertion is:
    sequence_lengths.shape[0] == document_indices[-1]
  = n == n  (after fix, doc_count=n+1 so all n+1 entries are read, last=n)

Only patches bytes 26-33 (the doc_count uint64 field). Read-modifies-writes
the idx file in place — the .bin file is untouched.

Usage:
    python3 fix_idx_doc_count.py <idx_file> [<idx_file> ...]
    python3 fix_idx_doc_count.py /path/to/dir/   # fixes all *.idx in dir
"""

import struct
import sys
from pathlib import Path

_INDEX_HEADER = b"MMIDIDX\x00\x00"
# Offsets within the idx file:
#   0-8:   magic (9 bytes)
#   9-16:  version uint64 (8 bytes)
#   17:    dtype_code uint8 (1 byte)
#   18-25: sequence_count uint64 (8 bytes)
#   26-33: document_count uint64 (8 bytes)  <-- we fix this
SEQ_COUNT_OFFSET = 18
DOC_COUNT_OFFSET = 26


def fix_idx(path: str) -> str:
    with open(path, "r+b") as f:
        magic = f.read(9)
        assert magic == _INDEX_HEADER, f"Bad magic: {path}"
        f.read(8)  # version
        f.read(1)  # dtype_code
        seq_count = struct.unpack("<Q", f.read(8))[0]
        doc_count = struct.unpack("<Q", f.read(8))[0]

        expected_doc_count = seq_count + 1

        if doc_count == expected_doc_count:
            return f"  already correct (doc_count={doc_count})"

        if doc_count != seq_count:
            return f"  UNEXPECTED doc_count={doc_count}, seq_count={seq_count} — skipping"

        # Patch: overwrite doc_count field
        f.seek(DOC_COUNT_OFFSET)
        f.write(struct.pack("<Q", expected_doc_count))
        return f"  fixed: doc_count {doc_count} -> {expected_doc_count}"


def collect(paths):
    result = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            result.extend(sorted(p.glob("*.idx")))
        elif p.suffix == ".idx":
            result.append(p)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    paths = collect(sys.argv[1:])
    print(f"Checking {len(paths)} idx files...")
    fixed = 0
    for p in paths:
        msg = fix_idx(str(p))
        print(f"  {p.name}: {msg}")
        if "fixed" in msg:
            fixed += 1
    print(f"\nDone. {fixed}/{len(paths)} files patched.")

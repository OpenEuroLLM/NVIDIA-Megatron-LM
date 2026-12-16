#!/usr/bin/env python3
"""Exact-duplicate document check across sampled Megatron .bin/.idx files.

Per document: blake2b(len, first 256 tokens, last 256 tokens) = 'full' key (exact duplicates, and
near-certain for docs <=512 tokens), plus a head-only key (first 256 tokens, docs >=256 tokens) for
near-duplicates sharing a beginning. Reports duplicate groups
  - within one file          (sampler draws without replacement, so only source-level dups)
  - across files, same stage (independent draws from overlapping pools / different sources)
  - across stages            (expected: a doc re-drawn from the same pool in a later stage)
Only docs with len >= --min-len count as "meaningful" (tiny docs duplicate naturally).

Usage: dup_check.py --root DIR... [--min-len 128] [--out DIR]
"""
import argparse, glob, hashlib, os, struct, sys
import numpy as np

HDR = b"MMIDIDX\x00\x00"
K = 256


def read_idx(path):
    with open(path, "rb") as f:
        assert f.read(9) == HDR
        f.read(8)
        dt = {4: np.int32, 8: np.uint16}[struct.unpack("<B", f.read(1))[0]]
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(8)
        lens = np.fromfile(f, np.int32, n)
        ptrs = np.fromfile(f, np.int64, n)
    return dt, lens, ptrs


def hash_file(prefix):
    dt, lens, ptrs = read_idx(prefix + ".idx")
    isz = np.dtype(dt).itemsize
    mm = np.memmap(prefix + ".bin", dtype=dt, mode="r")
    n = len(lens)
    full = np.empty(n, np.uint64)
    head = np.zeros(n, np.uint64)
    for i in range(n):
        a = int(ptrs[i] // isz)
        ln = int(lens[i])
        h = hashlib.blake2b(digest_size=8)
        h.update(ln.to_bytes(8, "little"))
        hd = mm[a:a + min(ln, K)].tobytes()
        h.update(hd)
        h.update(mm[a + max(0, ln - K):a + ln].tobytes())
        full[i] = int.from_bytes(h.digest(), "little")
        if ln >= K:
            head[i] = int.from_bytes(hashlib.blake2b(hd, digest_size=8).digest(), "little")
    return lens, full, head


def stage_of(p):
    return next((x for x in p.split(os.sep) if x.startswith("stage")), "?")


def short(p):
    parts = p.split(os.sep)
    i = next((j for j, x in enumerate(parts) if x.startswith("stage")), 0)
    return "/".join(parts[i:])


def report(name, keys, lens, fid, sid, min_len, files, out):
    """keys: uint64 per doc; groups docs with equal key; classify duplicates."""
    m = (lens >= min_len) & (keys != 0)
    idx = np.nonzero(m)[0]
    k = keys[idx]
    order = np.argsort(k, kind="stable")
    k_s, idx_s = k[order], idx[order]
    brk = np.nonzero(np.diff(k_s))[0] + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk, [len(k_s)]])
    sizes = ends - starts
    dup = np.nonzero(sizes > 1)[0]
    within = cross_file = cross_stage = 0
    tok_dup = 0
    ex = []
    for g in dup:
        members = idx_s[starts[g]:ends[g]]
        fs, ss = set(fid[members].tolist()), set(sid[members].tolist())
        extra = len(members) - 1
        tok_dup += int(lens[members[1:]].sum())
        if len(ss) > 1:
            cross_stage += extra
        elif len(fs) > 1:
            cross_file += extra
        else:
            within += extra
        if len(ex) < 8 and len(fs) == 1:
            ex.append((files[fid[members[0]]], int(lens[members[0]]), len(members)))
    print(f"\n[{name}] docs>= {min_len} tok: {len(idx):,}; duplicate groups: {len(dup):,}; "
          f"redundant docs: within-file {within:,}, cross-file same-stage {cross_file:,}, "
          f"cross-stage {cross_stage:,}; redundant tokens {tok_dup/1e6:.1f}M", flush=True)
    for e in ex:
        print(f"    within-file example: {e[0]} len={e[1]} copies={e[2]}")
    # per-file within-file counts
    return within, cross_file, cross_stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--min-len", type=int, default=128)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = []
    for r in a.root:
        files += [p[:-4] for p in glob.glob(os.path.join(r, "**", "*.idx"), recursive=True)]
    files.sort()
    stages = sorted({stage_of(f) for f in files})
    L, F, H, FID, SID = [], [], [], [], []
    for i, p in enumerate(files):
        lens, full, head = hash_file(p)
        L.append(lens); F.append(full); H.append(head)
        FID.append(np.full(len(lens), i, np.int32))
        SID.append(np.full(len(lens), stages.index(stage_of(p)), np.int32))
        print(f"hashed {short(p)} docs={len(lens):,}", flush=True)
    lens, full, head = map(np.concatenate, (L, F, H))
    fid, sid = np.concatenate(FID), np.concatenate(SID)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, "hashes.npz"), lens=lens, full=full, head=head, fid=fid, sid=sid,
                 files=np.array([short(f) for f in files]))
    sf = [short(f) for f in files]
    report("exact (len+head+tail), all stages", full, lens, fid, sid, a.min_len, sf, a.out)
    report("head-only (first 256 tok), all stages", head, lens, fid, sid, max(a.min_len, K), sf, a.out)
    for s in range(len(stages)):
        m = sid == s
        report(f"exact, {stages[s]} only", full[m], lens[m], fid[m], sid[m], a.min_len, sf, a.out)


if __name__ == "__main__":
    sys.exit(main())

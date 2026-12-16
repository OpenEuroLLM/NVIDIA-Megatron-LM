#!/usr/bin/env python3
"""Integrity check for Megatron MMIDIDX .bin/.idx pairs (full scan, not just the first docs).

Checks per pair: header/dtype, counts, doc_indices == arange(n+1), pointer contiguity,
.bin size, token range, every document ends with EOD and EOD occurs nowhere else,
length bounds for the stage/role, and optionally decodes docs from start/middle/end.

Usage: check_bin_idx.py --root DIR_OR_FILE... [--eod 248044] [--vocab 248320]
       [--tokenizer tokenizer.json] [--decode 2] [--tsv out.tsv]
Exit code 1 if any pair fails.
"""
import argparse, glob, json, os, struct, sys
import numpy as np

HDR = b"MMIDIDX\x00\x00"
DT = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}
CHUNK = 1 << 28  # tokens per scan chunk


def read_idx(path):
    with open(path, "rb") as f:
        assert f.read(9) == HDR, "bad header"
        assert struct.unpack("<Q", f.read(8))[0] == 1, "bad version"
        dt = DT[struct.unpack("<B", f.read(1))[0]]
        n = struct.unpack("<Q", f.read(8))[0]
        nd = struct.unpack("<Q", f.read(8))[0]
        lens = np.fromfile(f, np.int32, n)
        ptrs = np.fromfile(f, np.int64, n)
        docs = np.fromfile(f, np.int64, nd)
        rest = f.read(1)
    return dt, n, nd, lens, ptrs, docs, rest


def bounds_for(path):
    """(max_len_allowed or None, min_len_required or None) from the stage/role directory names."""
    cap = {"stage1_64k": 65536, "stage2_128k": 131072, "stage3_256k": None}
    parts = path.split(os.sep)
    stage = next((p for p in parts if p in cap), None)
    role = next((p for p in parts if p in ("tiered", "short", "mid")), None)
    if stage is None:
        return None, None
    c = cap[stage]
    if role == "short":
        return 16384, None
    if role == "mid":
        return 65536, 16384
    return c, None


def check(prefix, eod, vocab, tok, ndec, rng):
    err, info = [], {}
    dt, n, nd, lens, ptrs, docs, rest = read_idx(prefix + ".idx")
    isz = np.dtype(dt).itemsize
    info.update(docs=n, itemsize=isz)
    if dt is not np.int32:
        err.append(f"dtype {dt.__name__} (expected int32)")
    if rest:
        err.append("trailing bytes in .idx")
    if nd != n + 1 or not np.array_equal(docs, np.arange(n + 1)):
        err.append(f"document_indices not arange(n+1): count {nd} vs n={n}")
    if n == 0:
        return err + ["empty"], info
    if (lens <= 0).any():
        err.append(f"{int((lens <= 0).sum())} non-positive lengths")
    if ptrs[0] != 0 or not np.array_equal(ptrs[1:], ptrs[:-1] + lens[:-1].astype(np.int64) * isz):
        err.append("pointers are not contiguous (ptr[i+1] != ptr[i] + len[i]*itemsize)")
    total = int(lens.sum())
    binsz = os.path.getsize(prefix + ".bin")
    info.update(tokens=total, min_len=int(lens.min()), max_len=int(lens.max()))
    if binsz != total * isz:
        err.append(f".bin size {binsz} != tokens*itemsize {total * isz}")
        return err, info
    cap, lo = bounds_for(prefix)
    if cap is not None and lens.max() > cap:
        err.append(f"max_len {lens.max()} > cap {cap}")
    if lo is not None and lens.min() < lo - 1:
        err.append(f"min_len {lens.min()} < band floor {lo}")

    mm = np.memmap(prefix + ".bin", dtype=dt, mode="r")
    ends = ptrs // isz + lens.astype(np.int64) - 1
    last = np.asarray(mm[ends])
    bad_end = int((last != eod).sum())
    first_eod = int((np.asarray(mm[ptrs // isz]) == eod).sum())
    n_eod = tmin = tmax = None
    n_eod, tmin, tmax = 0, 1 << 60, -1
    for s in range(0, total, CHUNK):
        c = np.asarray(mm[s:s + CHUNK])
        n_eod += int(np.count_nonzero(c == eod))
        tmin, tmax = min(tmin, int(c.min())), max(tmax, int(c.max()))
    info.update(eod_total=n_eod, tok_min=tmin, tok_max=tmax, docs_not_ending_eod=bad_end)
    if bad_end:
        err.append(f"{bad_end}/{n} docs do not end with EOD")
    if n_eod != n:
        err.append(f"EOD count {n_eod} != doc count {n} (interior or missing EOD)")
    if first_eod:
        err.append(f"{first_eod} docs start with EOD (empty doc)")
    if tmin < 0 or tmax >= vocab:
        err.append(f"token ids out of range [{tmin},{tmax}] vs vocab {vocab}")

    if ndec and tok is not None:
        picks = sorted({0, n // 2, n - 1} | set(rng.integers(0, n, size=ndec).tolist()))
        info["decoded"] = []
        for i in picks:
            a = int(ptrs[i] // isz)
            ids = np.asarray(mm[a:a + int(lens[i])]).tolist()
            head = tok.decode(ids[:60]).replace("\n", "\\n")[:160]
            tail = tok.decode(ids[-25:]).replace("\n", "\\n")[-100:]
            info["decoded"].append((i, int(lens[i]), head, tail))
    return err, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", nargs="+", required=True, help="dirs (searched recursively for *.idx) or prefixes")
    ap.add_argument("--eod", type=int, default=248044)
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json (needs the `tokenizers` package)")
    ap.add_argument("--decode", type=int, default=0, help="extra random docs to decode per file (plus first/middle/last)")
    ap.add_argument("--tsv", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    prefixes = []
    for r in a.root:
        if os.path.isdir(r):
            prefixes += [p[:-4] for p in glob.glob(os.path.join(r, "**", "*.idx"), recursive=True)]
        else:
            prefixes.append(r[:-4] if r.endswith((".idx", ".bin")) else r)
    prefixes.sort()
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    rng = np.random.default_rng(a.seed)

    failed, rows = 0, []
    for p in prefixes:
        try:
            err, info = check(p, a.eod, a.vocab, tok, a.decode, rng)
        except Exception as e:  # noqa: BLE001
            err, info = [f"exception: {e!r}"], {}
        status = "OK" if not err else "FAIL"
        failed += bool(err)
        print(f"[{status}] {p}  docs={info.get('docs')} tokens={info.get('tokens')} "
              f"len=[{info.get('min_len')},{info.get('max_len')}] eod={info.get('eod_total')} "
              f"tok=[{info.get('tok_min')},{info.get('tok_max')}]", flush=True)
        for e in err:
            print("    ! " + e, flush=True)
        for i, ln, h, t in info.get("decoded", []):
            print(f"    doc {i} (len {ln}): {h!r} ... {t!r}", flush=True)
        rows.append((p, status, info.get("docs"), info.get("tokens"), info.get("min_len"), info.get("max_len"),
                     info.get("eod_total"), info.get("docs_not_ending_eod"), info.get("tok_min"), info.get("tok_max"),
                     "; ".join(err)))
    if a.tsv:
        with open(a.tsv, "w") as f:
            f.write("prefix\tstatus\tdocs\ttokens\tmin_len\tmax_len\teod_total\tdocs_not_ending_eod\ttok_min\ttok_max\terrors\n")
            for r in rows:
                f.write("\t".join("" if x is None else str(x) for x in r) + "\n")
    print(f"\n{len(prefixes)} pairs checked, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

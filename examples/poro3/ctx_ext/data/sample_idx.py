#!/usr/bin/env python3
"""
Sample sequences from a Megatron .bin/.idx file pair into a new pair.

Splits sequences into three tiers by length and samples documents from each
tier. By default, sampling probability within a tier is proportional to
sequence length (longer docs more likely to be selected); --weighting uniform
samples docs uniformly instead.

Tiers:
  short   : length < --medium-threshold                       (default <16k)
  medium  : medium-threshold <= length < --long-threshold
  long    : long-threshold <= length [< --max-length]         (default >=64k, no upper bound)

--max-length turns the long tier into a band, so that a stage can be prevented
from drawing the longest documents (which are reserved for a later stage).

Budget -- fraction mode (the tier fractions are DOC fractions and must sum to 1.0):
  --target-docs N     total number of docs in the output, or
  --target-tokens N   total number of tokens in the output. The doc count is
                      found iteratively (resampling until the token total is
                      within --token-tol of the target, or the tiers run out).
  If a tier has fewer docs than its fraction implies, all of its docs are taken
  and the surplus is redistributed proportionally to the other tiers.

Budget -- explicit-count mode (--short-docs/--medium-docs/--long-docs): each
tier's doc count is given directly. No redistribution between tiers; a shortfall
is printed as a warning.

Convenience modes (fraction mode only):
  --short-only        every doc from the short tier (< --medium-threshold)
  --band LO HI        every doc from LO <= length < HI
                      (= medium-threshold = long-threshold = LO, max-length = HI, long-frac 1)

Usage:
    python3 sample_idx.py --input SRC --output OUT --target-tokens 2_000_000_000 \\
        --medium-threshold 32768 --long-threshold 65536 --max-length 131072 \\
        --short-frac 0.2 --medium-frac 0.3 --long-frac 0.5 --seed 2 \\
        [--meta stage=2 --meta role=tiered]

    python3 sample_idx.py --input SRC --output OUT --target-tokens 3e8 --short-only --weighting uniform
    python3 sample_idx.py --input SRC --output OUT --target-tokens 3e8 --band 16384 65536 --weighting uniform

Output files:
    <output>.bin         tokenised sequences
    <output>.idx         index (Megatron IndexedDataset v1 format)
    <output>.stats.txt   summary of what was written
    <output>.meta.json   provenance + verification record; written LAST, so its
                         absence means the run did not complete
"""

import argparse
import datetime
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import numpy as np
from pathlib import Path

_INDEX_HEADER = b"MMIDIDX\x00\x00"
HEADER_SIZE = 34   # 9 + 8 + 1 + 8 + 8

# Megatron-Core indexed_dataset.DType
DTYPE_MAP = {
    1: (np.uint8,   1),
    2: (np.int8,    1),
    3: (np.int16,   2),
    4: (np.int32,   4),
    5: (np.int64,   8),
    6: (np.float64, 8),
    7: (np.float32, 4),
    8: (np.uint16,  2),
}

LEN_BUCKETS = [
    (0,       16_384,  "lt16k"),
    (16_384,  32_768,  "16k_32k"),
    (32_768,  65_536,  "32k_64k"),
    (65_536,  131_072, "64k_128k"),
    (131_072, 262_144, "128k_256k"),
    (262_144, None,    "256k_plus"),
]

TIERS = ["short", "medium", "long"]


class IndexedDatasetReader:
    def __init__(self, prefix: str):
        idx_path = prefix + ".idx"
        bin_path = prefix + ".bin"

        with open(idx_path, "rb") as f:
            assert f.read(9) == _INDEX_HEADER, f"Bad magic: {idx_path}"
            assert struct.unpack("<Q", f.read(8))[0] == 1, "Unsupported version"
            dtype_code = struct.unpack("<B", f.read(1))[0]
            self.sequence_count = struct.unpack("<Q", f.read(8))[0]
            self.document_count = struct.unpack("<Q", f.read(8))[0]

        self.dtype, self.dtype_size = DTYPE_MAP[dtype_code]
        self.dtype_code = dtype_code

        self._idx_mm = np.memmap(idx_path, dtype=np.uint8, mode="r")
        off = HEADER_SIZE
        self.lengths = np.frombuffer(
            self._idx_mm, dtype=np.int32, count=self.sequence_count, offset=off)
        off += self.sequence_count * 4
        self.pointers = np.frombuffer(
            self._idx_mm, dtype=np.int64, count=self.sequence_count, offset=off)

        self._bin_mm = np.memmap(bin_path, dtype=np.uint8, mode="r")

    def read_sequence(self, idx: int) -> np.ndarray:
        ptr = self.pointers[idx]
        n   = self.lengths[idx]
        raw = self._bin_mm[ptr : ptr + n * self.dtype_size]
        return np.frombuffer(raw, dtype=self.dtype)


class IndexedDatasetWriter:
    def __init__(self, prefix: str, dtype_code: int):
        self.bin_path = prefix + ".bin"
        self.idx_path = prefix + ".idx"
        self.dtype_code = dtype_code
        self.dtype, self.dtype_size = DTYPE_MAP[dtype_code]

        self._bin_f = open(self.bin_path, "wb")
        self._lengths   = []
        self._pointers  = []
        self._cur_ptr   = 0

    def write_sequence(self, tokens: np.ndarray):
        assert tokens.dtype == self.dtype
        raw = tokens.tobytes()
        self._bin_f.write(raw)
        self._pointers.append(self._cur_ptr)
        self._lengths.append(len(tokens))
        self._cur_ptr += len(raw)

    def finalize(self):
        self._bin_f.close()
        n = len(self._lengths)

        lengths_arr  = np.array(self._lengths,  dtype=np.int32)
        pointers_arr = np.array(self._pointers, dtype=np.int64)
        doc_indices  = np.arange(n + 1, dtype=np.int64)

        with open(self.idx_path, "wb") as f:
            f.write(_INDEX_HEADER)
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<B", self.dtype_code))
            f.write(struct.pack("<Q", n))       # sequence count
            f.write(struct.pack("<Q", n + 1))   # document count (n+1 entries in doc_indices: [0,1,...,n])
            f.write(lengths_arr.tobytes())
            f.write(pointers_arr.tobytes())
            f.write(doc_indices.tobytes())

        return n, int(lengths_arr.sum())


def sample_tier_docs(lengths: np.ndarray, n: int, rng: np.random.Generator,
                     weighting: str) -> np.ndarray:
    """Sample n indices without replacement from a tier. Returns a sorted array."""
    total = len(lengths)
    if n >= total:
        return np.arange(total, dtype=np.int64)
    if weighting == "uniform":
        selected = rng.choice(total, size=n, replace=False)
    else:
        weights = lengths.astype(np.float64)
        weights /= weights.sum()
        selected = rng.choice(total, size=n, replace=False, p=weights)
    return np.sort(selected)


def plan_fraction_targets(avail: dict, fracs: dict, total_docs: int) -> dict:
    """Split total_docs across tiers by fracs; tiers lacking docs are capped and
    the surplus is redistributed proportionally to the rest."""
    targets = {}
    remaining_budget = total_docs
    remaining_frac = 1.0

    for name in ["long", "medium", "short"]:
        target = int(total_docs * fracs[name])
        if avail[name] < target:
            targets[name] = avail[name]
            remaining_budget -= avail[name]
            remaining_frac -= fracs[name]
        else:
            targets[name] = None

    for name in ["long", "medium", "short"]:
        if targets[name] is None:
            if remaining_frac > 0:
                targets[name] = min(int(remaining_budget * fracs[name] / remaining_frac),
                                    avail[name])
            else:
                targets[name] = 0
    return targets


def draw(tier_indices: dict, lengths: np.ndarray, targets: dict, rng, weighting: str) -> dict:
    out = {}
    for name in TIERS:
        idx = tier_indices[name]
        if targets[name] > 0 and len(idx) > 0:
            out[name] = idx[sample_tier_docs(lengths[idx], targets[name], rng, weighting)]
        else:
            out[name] = np.array([], dtype=np.int64)
    return out


def tier_tokens(lengths: np.ndarray, selected: dict) -> int:
    return sum(int(lengths[s].sum()) for s in selected.values() if len(s))


def select_for_token_budget(tier_indices, lengths, fracs, target_tokens, weighting, rng,
                            tol, max_iter=8):
    """Find a total doc count N whose sample hits target_tokens within tol.

    Initial guess from the expected tokens/doc of each tier, then rescale N by
    target/actual and resample. Keeps the closest draw. Stops early if all tiers
    with a non-zero fraction are already exhausted (cannot reach the target).
    """
    avail = {n: len(tier_indices[n]) for n in TIERS}
    total_avail = sum(avail.values())

    per_doc = 0.0
    for name in TIERS:
        if fracs[name] <= 0 or avail[name] == 0:
            continue
        lt = lengths[tier_indices[name]].astype(np.float64)
        per_doc += fracs[name] * (float((lt * lt).sum() / lt.sum()) if weighting == "length"
                                  else float(lt.mean()))
        del lt
    if per_doc <= 0:
        raise SystemExit("ERROR: no documents available in any tier with non-zero fraction")

    n_docs = max(1, min(total_avail, int(target_tokens / per_doc)))
    best = None
    for it in range(1, max_iter + 1):
        targets = plan_fraction_targets(avail, fracs, n_docs)
        selected = draw(tier_indices, lengths, targets, rng, weighting)
        tokens = tier_tokens(lengths, selected)
        err = (tokens - target_tokens) / target_tokens
        print(f"  token-budget iter {it}: N={n_docs:,} docs -> {tokens/1e9:.4f}B tokens "
              f"({err:+.2%} vs target)", flush=True)
        if best is None or abs(err) < abs(best[0]):
            best = (err, targets, selected, tokens)
        if abs(err) <= tol:
            break
        exhausted = all(targets[n] >= avail[n] for n in TIERS if fracs[n] > 0)
        if exhausted and tokens < target_tokens:
            print("  all requested tiers exhausted; target not reachable", flush=True)
            break
        new_n = max(1, min(total_avail, int(round(n_docs * target_tokens / max(tokens, 1)))))
        if new_n == n_docs:
            break
        n_docs = new_n
    return best[1], best[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    num = lambda s: int(float(s.replace("_", "")))
    p.add_argument("--input",  required=True, help="Input prefix (without .bin/.idx)")
    p.add_argument("--output", required=True, help="Output prefix (without .bin/.idx)")
    p.add_argument("--target-docs", type=num, default=None,
                   help="Total docs in output (fraction mode)")
    p.add_argument("--target-tokens", type=num, default=None,
                   help="Total tokens in output (fraction mode); doc count found iteratively")
    p.add_argument("--token-tol", type=float, default=0.02,
                   help="Accepted relative error for --target-tokens (default 0.02)")
    p.add_argument("--medium-threshold", type=int, default=None,
                   help="Lower bound for medium tier (default: 16384)")
    p.add_argument("--long-threshold", type=int, default=None,
                   help="Lower bound for long tier (default: 65536)")
    p.add_argument("--max-length", type=int, default=None,
                   help="Exclusive upper bound for the long tier (default: none)")
    p.add_argument("--short-frac", type=float, default=None)
    p.add_argument("--medium-frac", type=float, default=None)
    p.add_argument("--long-frac", type=float, default=None)
    p.add_argument("--short-docs", type=num, default=None)
    p.add_argument("--medium-docs", type=num, default=None)
    p.add_argument("--long-docs", type=num, default=None)
    p.add_argument("--short-only", action="store_true",
                   help="Sample only docs shorter than --medium-threshold")
    p.add_argument("--band", type=int, nargs=2, metavar=("LO", "HI"), default=None,
                   help="Sample only docs with LO <= length < HI")
    p.add_argument("--weighting", choices=["length", "uniform"], default="length",
                   help="Within-tier sampling probability (default: length)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                   help="Extra provenance recorded in meta.json (repeatable)")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite an existing output (default: refuse)")
    args = p.parse_args()

    explicit = [args.short_docs, args.medium_docs, args.long_docs]
    fractions = [args.short_frac, args.medium_frac, args.long_frac]
    budgets = [args.target_docs, args.target_tokens]

    if any(x is not None for x in explicit):
        if not all(x is not None for x in explicit):
            p.error("--short-docs, --medium-docs and --long-docs must all be given together")
        if any(x is not None for x in fractions + budgets) or args.short_only or args.band:
            p.error("explicit-count mode cannot be combined with fraction-mode options")
    else:
        if (args.target_docs is None) == (args.target_tokens is None):
            p.error("fraction mode needs exactly one of --target-docs / --target-tokens")
    args.explicit_count_mode = any(x is not None for x in explicit)

    if args.short_only and args.band:
        p.error("--short-only and --band are mutually exclusive")
    if (args.short_only or args.band) and any(x is not None for x in fractions):
        p.error("--short-only/--band set the tier fractions themselves")
    if args.band and (args.medium_threshold is not None or args.long_threshold is not None
                      or args.max_length is not None):
        p.error("--band sets the thresholds and --max-length itself")

    if args.band:
        lo, hi = args.band
        if not lo < hi:
            p.error("--band needs LO < HI")
        args.medium_threshold = args.long_threshold = lo
        args.max_length = hi
        args.short_frac, args.medium_frac, args.long_frac = 0.0, 0.0, 1.0
    elif args.short_only:
        args.short_frac, args.medium_frac, args.long_frac = 1.0, 0.0, 0.0

    if args.medium_threshold is None:
        args.medium_threshold = 16384
    if args.long_threshold is None:
        args.long_threshold = 65536
    if args.medium_threshold > args.long_threshold:
        p.error("--medium-threshold must be <= --long-threshold")
    if args.max_length is not None and args.max_length <= args.long_threshold:
        p.error("--max-length must be > --long-threshold")

    if not args.explicit_count_mode:
        defaults = (0.60, 0.25, 0.15)
        if all(x is None for x in fractions) and not (args.short_only or args.band):
            args.short_frac, args.medium_frac, args.long_frac = defaults
        else:
            args.short_frac = 0.0 if args.short_frac is None else args.short_frac
            args.medium_frac = 0.0 if args.medium_frac is None else args.medium_frac
            args.long_frac = 0.0 if args.long_frac is None else args.long_frac
        if abs(args.short_frac + args.medium_frac + args.long_frac - 1.0) > 0.001:
            p.error("tier fractions must sum to 1.0")

    args.meta_kv = {}
    for kv in args.meta:
        if "=" not in kv:
            p.error(f"--meta expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        args.meta_kv[k] = v
    return args


def length_histogram(lengths: np.ndarray) -> dict:
    hist = {}
    for lo, hi, label in LEN_BUCKETS:
        m = (lengths >= lo) if hi is None else ((lengths >= lo) & (lengths < hi))
        hist[label] = {"docs": int(m.sum()), "tokens": int(lengths[m].sum(dtype=np.int64))}
    return hist


def file_info(path: str) -> dict:
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime": st.st_mtime,
            "inode": st.st_ino, "nlink": st.st_nlink, "device": st.st_dev}


def sampler_info() -> dict:
    script = Path(__file__).resolve()
    info = {"script": str(script),
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "git_commit": None, "git_dirty": None}
    try:
        d = str(script.parent)
        info["git_commit"] = subprocess.check_output(
            ["git", "-C", d, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        info["git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", d, "status", "--porcelain", "--", str(script)],
            stderr=subprocess.DEVNULL, text=True).strip())
    except Exception:
        pass
    return info


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    t_start = datetime.datetime.now(datetime.timezone.utc)

    out_meta = args.output + ".meta.json"
    if any(os.path.exists(args.output + s) for s in (".bin", ".idx", ".meta.json")):
        if not args.overwrite:
            sys.exit(f"ERROR: output {args.output}.* already exists (use --overwrite)")
        if os.path.exists(out_meta):
            os.remove(out_meta)

    print(f"Input  : {args.input}")
    print(f"Output : {args.output}")
    if args.explicit_count_mode:
        print(f"Mode   : explicit-count "
              f"(short={args.short_docs:,} medium={args.medium_docs:,} long={args.long_docs:,})")
    else:
        budget = (f"target={args.target_tokens/1e9:.4f}B tokens" if args.target_tokens
                  else f"target={args.target_docs:,} docs")
        print(f"Mode   : fraction ({budget}, weighting={args.weighting})")
        hi = f", <{args.max_length:,}" if args.max_length else ""
        print(f"Tiers  : short(<{args.medium_threshold:,}) {args.short_frac:.0%}  "
              f"medium({args.medium_threshold:,}-{args.long_threshold:,}) {args.medium_frac:.0%}  "
              f"long(>={args.long_threshold:,}{hi}) {args.long_frac:.0%}")

    print("\nReading index...", flush=True)
    reader = IndexedDatasetReader(args.input)
    lengths = reader.lengths
    n_total = reader.sequence_count
    print(f"  {n_total:,} docs, dtype code {reader.dtype_code} ({reader.dtype_size} B/token)")

    # --- split into tiers ---
    long_mask = lengths >= args.long_threshold
    if args.max_length is not None:
        long_mask &= lengths < args.max_length
    tier_indices = {
        "short":  np.where(lengths < args.medium_threshold)[0],
        "medium": np.where((lengths >= args.medium_threshold) & (lengths < args.long_threshold))[0],
        "long":   np.where(long_mask)[0],
    }
    del long_mask

    for name, idx in tier_indices.items():
        tok = int(lengths[idx].sum(dtype=np.int64)) if len(idx) else 0
        print(f"  {name:7s}: {len(idx):>12,} docs, {tok/1e9:.3f}B tokens")

    # --- targets + sampling ---
    avail = {n: len(tier_indices[n]) for n in TIERS}
    if args.explicit_count_mode:
        requested = {"short": args.short_docs, "medium": args.medium_docs, "long": args.long_docs}
        tier_targets = {}
        for name in TIERS:
            if requested[name] > avail[name]:
                print(f"WARNING: {name} tier requested {requested[name]:,} docs but only "
                      f"{avail[name]:,} available -- taking all (shortfall: "
                      f"{requested[name] - avail[name]:,})")
                tier_targets[name] = avail[name]
            else:
                tier_targets[name] = requested[name]
        print("\nSampling...", flush=True)
        tier_selected = draw(tier_indices, lengths, tier_targets, rng, args.weighting)
    else:
        fracs = {"short": args.short_frac, "medium": args.medium_frac, "long": args.long_frac}
        print("\nSampling...", flush=True)
        if args.target_tokens:
            tier_targets, tier_selected = select_for_token_budget(
                tier_indices, lengths, fracs, args.target_tokens, args.weighting, rng,
                args.token_tol)
        else:
            tier_targets = plan_fraction_targets(avail, fracs, args.target_docs)
            tier_selected = draw(tier_indices, lengths, tier_targets, rng, args.weighting)

    selected = np.sort(np.concatenate([tier_selected[n] for n in TIERS]))
    n_sel = len(selected)
    sel_lengths = lengths[selected]
    sel_tokens = int(sel_lengths.sum(dtype=np.int64))
    if n_sel == 0:
        sys.exit("ERROR: nothing selected")

    print(f"\nSelected: {n_sel:,} docs, {sel_tokens/1e9:.3f}B tokens")
    for name in TIERS:
        s = tier_selected[name]
        tok = int(lengths[s].sum(dtype=np.int64)) if len(s) else 0
        print(f"  {name:7s}: {len(s):>10,} / {avail[name]:>10,} available  "
              f"{len(s)/n_sel:6.1%} of docs  {tok/1e9:.3f}B tokens ({tok/sel_tokens:6.1%})")

    # --- write ---
    os.makedirs(Path(args.output).parent, exist_ok=True)
    print(f"\nWriting {args.output}...", flush=True)
    writer = IndexedDatasetWriter(args.output, reader.dtype_code)
    log_every = max(1, n_sel // 20)
    for i, seq_idx in enumerate(selected):
        if i % log_every == 0:
            print(f"  {i:,}/{n_sel:,} ({100*i/n_sel:.0f}%)", flush=True)
        writer.write_sequence(reader.read_sequence(int(seq_idx)))
    n_written, tok_written = writer.finalize()
    print(f"  Done. {n_written:,} docs, {tok_written/1e9:.3f}B tokens written")

    # --- verify what was written, by re-reading the new index ---
    check = IndexedDatasetReader(args.output)
    out_lengths = np.array(check.lengths)
    assert check.sequence_count == n_written == n_sel
    assert int(out_lengths.sum(dtype=np.int64)) == tok_written == sel_tokens
    assert os.path.getsize(args.output + ".bin") == tok_written * reader.dtype_size
    out_max = int(out_lengths.max())
    out_min = int(out_lengths.min())

    # upper bound (exclusive) implied by which tiers were requested
    if args.explicit_count_mode:
        wants = {n: tier_targets[n] > 0 for n in TIERS}
    else:
        wants = {"short": args.short_frac > 0, "medium": args.medium_frac > 0,
                 "long": args.long_frac > 0}
    if wants["long"]:
        ceiling = args.max_length
    elif wants["medium"]:
        ceiling = args.long_threshold
    else:
        ceiling = args.medium_threshold
    if wants["short"]:
        floor = 0
    elif wants["medium"]:
        floor = args.medium_threshold
    else:
        floor = args.long_threshold
    cap_ok = (ceiling is None or out_max < ceiling) and out_min >= floor
    print(f"Verify : min={out_min:,} max={out_max:,} expected [{floor:,}, "
          f"{ceiling if ceiling is not None else 'inf'}) -> {'OK' if cap_ok else 'FAILED'}")

    # --- stats.txt (human readable) ---
    lines = [
        f"input              : {args.input}",
        f"output             : {args.output}",
        f"medium_threshold   : {args.medium_threshold}",
        f"long_threshold     : {args.long_threshold}",
        f"max_length         : {args.max_length}",
        f"weighting          : {args.weighting}",
        f"seed               : {args.seed}",
    ]
    if args.explicit_count_mode:
        lines += ["mode               : explicit-count",
                  f"requested_docs     : short={args.short_docs} medium={args.medium_docs} long={args.long_docs}"]
    else:
        lines += ["mode               : fraction",
                  f"tier_fracs         : short={args.short_frac} medium={args.medium_frac} long={args.long_frac}",
                  f"target_docs        : {args.target_docs}",
                  f"target_tokens      : {args.target_tokens}"]
    lines += ["", f"input_total_docs   : {n_total}"]
    for name in TIERS:
        idx = tier_indices[name]
        tok = int(lengths[idx].sum(dtype=np.int64)) if len(idx) else 0
        lines += [f"input_{name}_docs : {len(idx)}", f"input_{name}_tok  : {tok}"]
    lines += ["", f"output_total_docs  : {n_written}", f"output_total_tok   : {tok_written}",
              f"output_min_len     : {out_min}", f"output_max_len     : {out_max}"]
    for name in TIERS:
        s = tier_selected[name]
        tok = int(lengths[s].sum(dtype=np.int64)) if len(s) else 0
        lines += [f"output_{name}_docs : {len(s)}", f"output_{name}_tok  : {tok}"]
    with open(args.output + ".stats.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    # --- meta.json (written last: its presence marks a complete run) ---
    t_end = datetime.datetime.now(datetime.timezone.utc)
    meta = {
        "schema": 1,
        "extra": args.meta_kv,
        "argv": sys.argv,
        "sampler": sampler_info(),
        "run": {
            "started_utc": t_start.isoformat(), "finished_utc": t_end.isoformat(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_node": os.environ.get("SLURMD_NODENAME"),
        },
        "input": {
            "prefix": args.input, "bin": file_info(args.input + ".bin"),
            "idx": file_info(args.input + ".idx"),
            "docs": int(n_total), "dtype_code": reader.dtype_code,
            "bytes_per_token": reader.dtype_size,
            "tier_docs": avail,
            "tier_tokens": {n: int(lengths[tier_indices[n]].sum(dtype=np.int64)) if avail[n] else 0
                            for n in TIERS},
        },
        "params": {
            "mode": "explicit-count" if args.explicit_count_mode else "fraction",
            "target_docs": args.target_docs, "target_tokens": args.target_tokens,
            "token_tol": args.token_tol,
            "tier_fracs": None if args.explicit_count_mode else
                {"short": args.short_frac, "medium": args.medium_frac, "long": args.long_frac},
            "medium_threshold": args.medium_threshold, "long_threshold": args.long_threshold,
            "max_length": args.max_length, "weighting": args.weighting, "seed": args.seed,
        },
        "output": {
            "prefix": args.output, "docs": n_written, "tokens": tok_written,
            "bin": file_info(args.output + ".bin"), "idx": file_info(args.output + ".idx"),
            "tier_docs": {n: int(len(tier_selected[n])) for n in TIERS},
            "tier_tokens": {n: int(lengths[tier_selected[n]].sum(dtype=np.int64))
                            if len(tier_selected[n]) else 0 for n in TIERS},
            "min_len": out_min, "max_len": out_max,
            "expected_len_range": [floor, ceiling],
            "cap_ok": bool(cap_ok),
            "length_histogram": length_histogram(out_lengths),
        },
    }
    if args.target_tokens:
        meta["output"]["token_error"] = (tok_written - args.target_tokens) / args.target_tokens
    tmp = out_meta + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, out_meta)
    print(f"Stats written to {args.output}.stats.txt and {out_meta}")
    if not cap_ok:
        sys.exit("ERROR: length range check failed")


if __name__ == "__main__":
    main()

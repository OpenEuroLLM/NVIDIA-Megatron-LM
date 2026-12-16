#!/usr/bin/env python3
"""
Plan, submit and verify the 3-stage context-extension sampling for the Qwen3.5-35B-A3B CPT
data.

Subcommands
  list-idx                       print every selected .idx path (input for analyse_idx.py)
  plan     [--stage N|all]       compute per-entry token targets, print table, write plan.json
           [--submit]            ...and sbatch one sample_idx.py job per entry (cpu-pool)
  finalize [--stage N|all]       verify finished outputs; write manifest.{json,tsv},
                                 data_path.yaml / data_path.txt per stage

Each stage blend = three roles (--data-path entries), per source file:
  tiered : length-weighted tier sampling, long tier = band [T2, cap)   (share 1 - reserve - mid)
  short  : uniform from docs < 16k                                      (share reserve)
  mid    : uniform from docs in [16k, 64k)                              (share mid; S2/S3 only)

Entry token target = stage_tokens * scale * role_share * lang_share * source_weight * sub_weight.
--analysis (analyse_idx.py TSV of every `list-idx` file) is required: it gives band supply and
stack-edu sub-weights. Entries whose band supply is too small are capped at supply and the remainder
is redistributed within the same language block, so that the blend does not silently repeat tiny pools.
Inputs match the 223BT CPT files (regmix .train partitions) where they exist; see SRC.

Run on the TW submission node (needs sbatch); the script itself does no heavy processing.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

DATASETS_ROOT = os.environ.get("DATASETS_ROOT", "/shared_silo/scratch/datasets")   # base of all source datasets
CPT = f"{DATASETS_ROOT}/CPT"
TOK = "tokenized/tokenizer/Qwen3.5-35B-A3B-Base"
MEGATRON = f"{DATASETS_ROOT}/tokenized/qwen3.5/megatron"
REGMIX = f"{MEGATRON}/regmix_trainval_2026-09"
OUT_ROOT = os.environ.get("CTX_EXT_OUT_ROOT", f"{MEGATRON}/ctx_ext_35B_v2")
SCRIPTS = Path(os.environ.get("SAMPLER_DIR", Path(__file__).resolve().parent))
os.environ.setdefault("SAMPLER_DIR", str(SCRIPTS))  # inherited by the sbatch jobs submitted below
SBATCH = SCRIPTS / "sample_tw.sbatch"

LANG_SHARE = {"FI": 0.40, "CODE": 0.10, "MATH": 0.05}
if os.environ.get("CTX_EXT_LANG_SHARE"):   # e.g. "FI=0.30,CODE=0.30,MATH=0.10" (pretraining mix); EN = remainder
    LANG_SHARE = {k: float(v) for k, v in (x.split("=") for x in os.environ["CTX_EXT_LANG_SHARE"].split(","))}
LANG_SHARE["EN"] = 1.0 - sum(LANG_SHARE.values())

# FI-driven sizing: every Finnish long-band document is used once (long tier saturated), and the stage
# size follows from the FI share. CTX_EXT_STAGE_TOKENS="1=16.8e9" overrides the driven size of a stage
# (FI then repeats; all long docs are still in the file).
FI_DRIVEN = os.environ.get("CTX_EXT_FI_DRIVEN") == "1"
FI_SAT_MARGIN = 1.03     # file target / (all long tokens / LONG_TOKEN_FRAC), so the long tier saturates
STAGE_TOKENS_OVERRIDE = {int(k): float(v) for k, v in (x.split("=") for x in
                         os.environ.get("CTX_EXT_STAGE_TOKENS", "").split(",") if x)}


def _cpt(ds, sub, stem):
    return f"{CPT}/{ds}/{TOK}/{sub}/{stem}"


def _reg(dial, stem):
    # regmix_trainval_2026-09 .train partition (~99% of docs, hardlinked .bin) as used by the 223BT CPT
    return f"{REGMIX}/{dial}/{stem}.train"


# name: (language block, group, input prefix)
SRC = {
    # not in the 223BT yaml: no .train partition exists for the full files, keep the full files
    "hplt4.0-eng/merge_full_ccc": ("EN", "hplt4.0-eng", _cpt("hplt4.0-eng", "merge_full_ccc", "merge_full_ccc_text_document")),
    "hplt4.0-eng/merge_full_ia":  ("EN", "hplt4.0-eng", _cpt("hplt4.0-eng", "merge_full_ia", "merge_full_ia_text_document")),
    # same file as the 223BT dclm arm (full, no .train split)
    "dclm-1.0-baseline/merge_13pct_shards": ("EN", "dclm-1.0-baseline", _cpt("dclm-1.0-baseline", "merge_13pct_shards", "merge_13pct_shards_text_document")),
    "fineweb-edu/en-train2": ("EN", "fineweb-edu", _reg("fineweb-edu", "fineweb-edu.en-train2_text_document")),
    "finepdfs-edu-eng/eng_Latn": ("EN", "finepdfs-edu-eng", _reg("FinePDFs-Edu-eng", "eng_Latn_text_document")),
    "hplt4.0-fin/hplt4.0_fi_cleaned": ("FI", "hplt4.0-fin", _reg("hplt4.0-fi", "hplt4.0_fi_cleaned_text_document")),
    "finepdfs-edu-fin/fin_Latn": ("FI", "finepdfs-edu-fin", _reg("FinePDFs-Edu-fin", "FinePDFs-Edu-fin_Latn-max-500Btok_text_document")),
    "nemotron-cc-math-v1-4plus/Nemotron-CC-Math-v1-4plus": ("MATH", "nemotron-cc-math-v1-4plus", _reg("Nemotron-CC-Math", "Nemotron-CC-Math-v1-4plus_text_document")),
}
# stack-edu-full: the 40 (language, quality bucket) files of the 223BT yaml (s3-s5; no Java-s2/Markdown-s3)
STACK_FILES = ([(l, s) for l in ("Cpp", "JavaScript", "Java", "SQL", "PHP", "C", "TypeScript", "Shell",
                                 "Swift", "Rust", "Go", "Ruby") for s in (3, 4, 5)]
               + [("Python", 4), ("Python", 5), ("Markdown", 4), ("Markdown", 5)])
for _l, _s in STACK_FILES:
    SRC[f"stack-edu-full/{_l}-s{_s}"] = ("CODE", "stack-edu", _reg("stack-edu-full", f"stack-edu-{_l}-s{_s}_text_document"))

# Source weights inside a block. A = S1/S2 tiered and all short/mid; B = S3 tiered.
# Sources sharing a "group" (hplt4.0-eng ccc/ia, stack-edu files) split the group weight by sub-weight.
# wikipedia-fin removed (it is English Wikipedia; the 223BT mix excludes it) -> its 0.08 spread over the other FI sources.
FAMILY = {
    "A": {"EN": {"hplt4.0-eng": 0.34, "dclm-1.0-baseline": 0.26, "fineweb-edu": 0.22, "finepdfs-edu-eng": 0.18},
          "FI": {"hplt4.0-fin": 0.62 / 0.92, "finepdfs-edu-fin": 0.30 / 0.92},
          "CODE": {"stack-edu": 1.0}, "MATH": {"nemotron-cc-math-v1-4plus": 1.0}},
    "B": {"EN": {"hplt4.0-eng": 0.50, "finepdfs-edu-eng": 0.34, "dclm-1.0-baseline": 0.16},
          "FI": {"hplt4.0-fin": 0.60, "finepdfs-edu-fin": 0.40},
          "CODE": {"stack-edu": 1.0}, "MATH": {"nemotron-cc-math-v1-4plus": 1.0}},
}
SQL_CAP = 0.25        # total SQL share inside the stack-edu group
STACK_MIN_SUB = 0.005  # stack-edu files below this sub-weight (per role) are not sampled; weight redistributed

# Stage definitions. Band edges are all bucket edges of analyse_idx.
STAGES = {
    1: dict(dir="stage1_64k", seq=65536, t1=16384, t2=32768, cap=65536, fracs=(0.25, 0.30, 0.45),
            tokens=16.8e9, scale=25.0 / 16.8, reserve=0.10, mid=0.0, seed=1, tiered_family="A"),
    2: dict(dir="stage2_128k", seq=131072, t1=32768, t2=65536, cap=131072, fracs=(0.20, 0.30, 0.50),
            tokens=3.38e9, scale=1.0, reserve=0.10, mid=0.10, seed=2, tiered_family="A"),
    3: dict(dir="stage3_256k", seq=262144, t1=65536, t2=131072, cap=None, fracs=(0.10, 0.30, 0.60),
            tokens=2.25e9, scale=1.0, reserve=0.10, mid=0.10, seed=3, tiered_family="B"),
}
MID_LO, MID_HI = 16384, 65536
LONG_TOKEN_FRAC_BY_STAGE = {1: 0.72, 2: 0.75, 3: 0.86}   # measured long-tier share of tiered-file tokens (v2 manifests)
BUCKETS = [(0, 16384, "lt16k"), (16384, 32768, "16k_32k"), (32768, 65536, "32k_64k"),
           (65536, 131072, "64k_128k"), (131072, 262144, "128k_256k"), (262144, None, "256k_plus")]
ROLE_IDX = {"tiered": 0, "short": 1, "mid": 2}


def prefix_of(name):
    return SRC[name][2]


def group_of(name):
    return SRC[name][1]


def band_labels(lo, hi):
    return [lab for blo, bhi, lab in BUCKETS if blo >= lo and (hi is None or (bhi is not None and bhi <= hi))]


def load_analysis(path):
    """analyse_idx.py TSV -> {idx_path: {"docs": {label: n}, "tokens": {label: n}, "total_docs": n}}"""
    out = {}
    if not path:
        return out
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["file"]] = dict(docs={lab: int(r[f"docs_{lab}"]) for _, _, lab in BUCKETS},
                                  tokens={lab: int(r[f"tokens_{lab}"]) for _, _, lab in BUCKETS},
                                  total_docs=int(r["total_docs"]), total_tokens=int(r["total_tokens"]))
    return out


def band_tokens(an, lo, hi):
    return sum(an["tokens"][lab] for lab in band_labels(lo, hi))


def band_docs(an, lo, hi):
    return sum(an["docs"][lab] for lab in band_labels(lo, hi))


def group_subweights(names, analysis, role, st):
    """Sub-weights of the files inside one dataset group (sum to 1). Stack-edu: tiny files dropped, SQL capped."""
    if len(names) == 1:
        return {names[0]: 1.0}
    w = {}
    for n in names:
        an = analysis[prefix_of(n) + ".idx"]
        if role == "tiered":
            w[n] = band_docs(an, st["t2"], st["cap"])
        elif role == "mid":
            w[n] = band_docs(an, MID_LO, MID_HI)
        else:
            w[n] = an["total_tokens"]
    tot = sum(w.values()) or 1
    w = {n: v / tot for n, v in w.items()}
    if group_of(names[0]) == "stack-edu":
        w = {n: v for n, v in w.items() if v >= STACK_MIN_SUB}
        tot = sum(w.values())
        w = {n: v / tot for n, v in w.items()}
        sql = [n for n in w if "/SQL-" in n]
        sql_w = sum(w[n] for n in sql)
        if sql_w > SQL_CAP:   # cap SQL in total, redistribute the excess proportionally to the others
            for n in w:
                w[n] = w[n] * SQL_CAP / sql_w if n in sql else w[n] * (1.0 - SQL_CAP) / (1.0 - sql_w)
    return w


def fi_driven_total(stage, analysis):
    """Stage size (consumed tokens) at which the FI tiered block is exactly all FI long-band docs, once."""
    st = STAGES[stage]
    sup = sum(band_tokens(analysis[prefix_of(n) + ".idx"], st["t2"], st["cap"])
              for n in SRC if SRC[n][0] == "FI") * FI_SAT_MARGIN / LONG_TOKEN_FRAC_BY_STAGE[stage]
    return sup / ((1.0 - st["reserve"] - st["mid"]) * LANG_SHARE["FI"])


def stage_total(stage, analysis):
    if stage in STAGE_TOKENS_OVERRIDE:
        return STAGE_TOKENS_OVERRIDE[stage]
    return fi_driven_total(stage, analysis) if FI_DRIVEN else STAGES[stage]["tokens"]


def build_entries(stage, analysis):
    st = STAGES[stage]
    entries = []
    roles = [("tiered", 1.0 - st["reserve"] - st["mid"]), ("short", st["reserve"])]
    if st["mid"] > 0:
        roles.append(("mid", st["mid"]))
    stage_cons = stage_total(stage, analysis)
    scale = 1.0 if FI_DRIVEN else st["scale"]
    by_group = {}
    for n in SRC:
        by_group.setdefault(group_of(n), []).append(n)

    for role, rshare in roles:
        fam = FAMILY[st["tiered_family"] if role == "tiered" else "A"]
        # band used for supply estimation (tokens a sampled file could hold at most)
        if role == "tiered":
            lo, hi, usable = st["t2"], st["cap"], 0.9 / LONG_TOKEN_FRAC_BY_STAGE[stage]
            fi_usable = FI_SAT_MARGIN / LONG_TOKEN_FRAC_BY_STAGE[stage] if FI_DRIVEN else usable
        elif role == "mid":
            lo, hi, usable = MID_LO, MID_HI, 0.9
        else:
            lo, hi, usable = 0, MID_LO, 0.9

        for block, bshare in LANG_SHARE.items():
            # all quantities below are in *consumed* tokens (what training reads from the stage)
            block_tok = stage_cons * rshare * bshare
            items = []   # [name, share_weight, supply_tokens or None]
            for grp, gw in fam[block].items():
                names = by_group[grp]
                sub = group_subweights(names, analysis, role, st)
                for n in sub:
                    an = analysis[prefix_of(n) + ".idx"]
                    u = fi_usable if (role == "tiered" and block == "FI" and FI_DRIVEN) else usable
                    items.append([n, gw * sub[n], band_tokens(an, lo, hi) * u])
            need, capped, overflow = {}, set(), False
            if all(i[2] is not None for i in items) and sum(i[2] for i in items) < block_tok:
                # block cannot be filled from supply: keep the block share (language balance)
                # and spread the repetition evenly, proportionally to supply
                overflow = True
                tot_sup = sum(i[2] for i in items) or 1.0
                need = {i[0]: block_tok * i[2] / tot_sup for i in items}
            else:
                fixed = {}
                while True:   # water-filling inside the block
                    free = [i for i in items if i[0] not in fixed]
                    wsum = sum(i[1] for i in free)
                    left = block_tok - sum(fixed.values())
                    newly = {i[0]: i[2] for i in free
                             if i[2] is not None and wsum > 0 and left * i[1] / wsum > i[2]}
                    if not newly:
                        break
                    fixed.update(newly)
                free = [i for i in items if i[0] not in fixed]
                wsum = sum(i[1] for i in free)
                left = max(block_tok - sum(fixed.values()), 0.0)
                for n, w, _ in items:
                    need[n] = fixed[n] if n in fixed else (left * w / wsum if wsum > 0 else 0.0)
                capped = set(fixed)
            wtot = sum(i[1] for i in items)
            for n, w, supply in items:
                tgt = need[n] * scale
                if supply is not None:
                    tgt = min(tgt, supply)
                entries.append(dict(stage=stage, role=role, block=block, name=n,
                                    nominal=block_tok * w / wtot, need=need[n], target_tokens=tgt,
                                    capped=n in capped, overflow=overflow, supply_cap=supply,
                                    stage_tokens=stage_cons))
    # weights = share of consumed tokens (language shares preserved by construction)
    total = sum(e["need"] for e in entries)
    for i, e in enumerate(entries):
        e["weight"] = e["need"] / total
        e["entry_index"] = i
        e["seed"] = st["seed"] * 10000 + i
        e["output"] = (f"{OUT_ROOT}/{st['dir']}/{e['role']}/{e['name']}")
        e["input"] = prefix_of(e["name"])
    return entries, total


def sampler_args(e):
    st = STAGES[e["stage"]]
    a = ["--input", e["input"], "--output", e["output"],
         "--target-tokens", str(int(e["target_tokens"])), "--seed", str(e["seed"])]
    if e["role"] == "tiered":
        a += ["--medium-threshold", str(st["t1"]), "--long-threshold", str(st["t2"]),
              "--short-frac", str(st["fracs"][0]), "--medium-frac", str(st["fracs"][1]),
              "--long-frac", str(st["fracs"][2])]
        if st["cap"]:
            a += ["--max-length", str(st["cap"])]
    elif e["role"] == "short":
        a += ["--short-only", "--medium-threshold", str(MID_LO), "--weighting", "uniform"]
    else:
        a += ["--band", str(MID_LO), str(MID_HI), "--weighting", "uniform"]
    a += ["--meta", f"stage={e['stage']}", "--meta", f"role={e['role']}",
          "--meta", f"source={e['name']}", "--meta", f"weight={e['weight']:.8f}"]
    return a


def mem_gb(analysis, name):
    n = analysis[prefix_of(name) + ".idx"]["total_docs"]
    return int(min(200, max(24, 8 + n * 100 / 1e9)))


def check_inodes(names):
    seen = {}
    for n in names:
        st = os.stat(prefix_of(n) + ".bin")
        key = (st.st_dev, st.st_ino)
        if key in seen and seen[key] != n:
            sys.exit(f"ERROR: {n} and {seen[key]} share the same .bin inode")
        seen[key] = n


def selected_stages(arg):
    return [1, 2, 3] if arg == "all" else [int(arg)]


def cmd_list_idx(_):
    for n in SRC:
        print(prefix_of(n) + ".idx")


def cmd_plan(args):
    analysis = load_analysis(args.analysis)
    missing = [n for n in SRC if prefix_of(n) + ".idx" not in analysis]
    if missing:
        sys.exit(f"ERROR: --analysis TSV lacks {len(missing)} input files, e.g. {prefix_of(missing[0])}.idx")
    if os.path.exists(prefix_of(next(iter(SRC))) + ".bin"):
        check_inodes(list(SRC))
    for s in selected_stages(args.stage):
        st = STAGES[s]
        entries, total = build_entries(s, analysis)
        sampled = sum(e["target_tokens"] for e in entries)
        print(f"\n=== Stage {s} ({st['dir']}): consumed {total/1e9:.2f}B tokens "
              f"(= {total/2097152:.0f} iters at 2.10M tok/step), sampled {sampled/1e9:.2f}B; entries={len(entries)}")
        print(f"{'role':7s} {'source':52s} {'cons_Mtok':>9s} {'file_Mtok':>9s} {'weight':>8s} {'rep':>5s}  note")
        for e in entries:
            rep = e["need"] / e["target_tokens"] if e["target_tokens"] else 0.0
            note = ""
            if e["overflow"]:
                note = "BLOCK SUPPLY-LIMITED (repeated)"
            elif e["capped"]:
                note = f"capped to supply (nominal {e['nominal']/1e6:.0f}M)"
            if e["capped"] or e["overflow"] or rep > 1.0 or args.verbose:
                print(f"{e['role']:7s} {e['name']:52s} {e['need']/1e6:9.1f} {e['target_tokens']/1e6:9.1f} "
                      f"{e['weight']:8.4f} {rep:5.2f}  {note}")
        for blk in LANG_SHARE:
            for role in ("tiered", "short", "mid"):
                es = [e for e in entries if e["block"] == blk and e["role"] == role]
                if es and role != "short":
                    c = sum(e["need"] for e in es)
                    f_ = sum(e["target_tokens"] for e in es)
                    print(f"   {blk:5s} {role:6s} consumed {c/1e9:6.2f}B  file {f_/1e9:6.2f}B  rep {c/f_:5.2f}x")
        sdir = Path(OUT_ROOT) / st["dir"]
        if args.submit:
            (sdir / "logs").mkdir(parents=True, exist_ok=True)
            (sdir / "plan.json").write_text(json.dumps(entries, indent=2))
            ids = []
            for e in entries:
                if args.only and args.only not in e["name"]:
                    continue
                if os.path.exists(e["output"] + ".meta.json") and not args.overwrite:
                    print(f"skip (done): {e['output']}")
                    continue
                Path(e["output"]).parent.mkdir(parents=True, exist_ok=True)
                tag = f"s{s}-{e['role']}-{e['name'].split('/')[-1]}"[:48]
                cmd = ["sbatch", "--parsable", f"--job-name={tag}", f"--mem={mem_gb(analysis, e['name'])}G",
                       f"--output={sdir}/logs/%j-{tag}.log", str(SBATCH), *sampler_args(e)]
                if args.overwrite:
                    cmd.append("--overwrite")
                jid = subprocess.check_output(cmd, text=True).strip()
                ids.append(jid)
            print(f"Submitted {len(ids)} jobs for stage {s}: {','.join(ids)}")
        else:
            Path("/tmp").joinpath(f"ctx_ext_plan_stage{s}.json").write_text(json.dumps(entries, indent=2))
            print(f"(dry-run; plan in /tmp/ctx_ext_plan_stage{s}.json; add --submit to sbatch)")


def cmd_finalize(args):
    bad = 0
    for s in selected_stages(args.stage):
        st = STAGES[s]
        sdir = Path(OUT_ROOT) / st["dir"]
        entries = json.loads((sdir / "plan.json").read_text())
        rows = []
        # token-weighted blend: file i supplies weight_i of the training tokens
        for e in entries:
            mp = Path(e["output"] + ".meta.json")
            if not mp.exists():
                print(f"[stage{s}] MISSING meta.json: {e['output']}")
                bad += 1
                continue
            m = json.loads(mp.read_text())["output"]
            if not m["cap_ok"]:
                print(f"[stage{s}] CAP FAILED: {e['output']}")
                bad += 1
            consumed = e["weight"] * e.get("stage_tokens", st["tokens"])
            rep = consumed / m["tokens"] if m["tokens"] else float("inf")
            err = (m["tokens"] - e["target_tokens"]) / e["target_tokens"] if e["target_tokens"] else 0.0
            if rep > args.max_repetition:
                print(f"[stage{s}] REPETITION {rep:.2f}x > {args.max_repetition}: {e['output']}")
                bad += 1
            rows.append(dict(stage=s, role=e["role"], source=e["name"], weight=e["weight"],
                             docs=m["docs"], tokens=m["tokens"], target=int(e["target_tokens"]),
                             err=err, repetition=rep, max_len=m["max_len"],
                             tier_tokens=m["tier_tokens"], output=e["output"]))
        (sdir / "manifest.json").write_text(json.dumps(rows, indent=2))
        with open(sdir / "manifest.tsv", "w") as f:
            f.write("role\tsource\tweight\tdocs\ttokens\ttarget\terr\trepetition\tmax_len\toutput\n")
            for r in rows:
                f.write(f"{r['role']}\t{r['source']}\t{r['weight']:.6f}\t{r['docs']}\t{r['tokens']}\t"
                        f"{r['target']}\t{r['err']:+.3f}\t{r['repetition']:.3f}\t{r['max_len']}\t{r['output']}\n")
        if len(rows) == len(entries):
            wsum = sum(r["weight"] for r in rows)
            with open(sdir / "data_path.yaml", "w") as f:
                f.write("data_path:\n")
                for r in rows:
                    f.write(f"  - {r['weight']/wsum:.8f}\n  - {r['output']}\n")
            (sdir / "data_path.txt").write_text(
                " ".join(f"{r['weight']/wsum:.8f} {r['output']}" for r in rows) + "\n")
            print(f"[stage{s}] OK: {len(rows)} entries, "
                  f"{sum(r['tokens'] for r in rows)/1e9:.2f}B tokens sampled, max repetition "
                  f"{max(r['repetition'] for r in rows):.2f}x -> {sdir}/data_path.yaml")
        else:
            print(f"[stage{s}] INCOMPLETE: no data_path written")
    if bad:
        sys.exit(f"{bad} problem(s) found")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-idx").set_defaults(fn=cmd_list_idx)
    pp = sub.add_parser("plan")
    pp.add_argument("--stage", default="all")
    pp.add_argument("--analysis", required=True, help="analyse_idx.py TSV covering every `list-idx` file")
    pp.add_argument("--submit", action="store_true")
    pp.add_argument("--overwrite", action="store_true")
    pp.add_argument("--only", default=None, help="only submit entries whose source name contains this")
    pp.add_argument("--verbose", action="store_true", help="print every entry, not only capped/repeated ones")
    pp.set_defaults(fn=cmd_plan)
    pf = sub.add_parser("finalize")
    pf.add_argument("--stage", default="all")
    pf.add_argument("--max-repetition", type=float, default=2.0)
    pf.set_defaults(fn=cmd_finalize)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

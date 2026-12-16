# Context-extension data preparation (Poro3, Qwen3.5-35B-A3B)

Scripts that build the staged long-context blends (64k / 128k / 256k) from Megatron `.bin/.idx` data.
All scripts are CPU-only (partition `cpu-pool`); run them from the Slurm submission node.

## Pipeline

1. `analyse_tw.sbatch <out.tsv>` (-> `analyse_idx.py`): length histogram per source `.idx` (files from `ctx_ext_sampling.py list-idx`).
2. `ctx_ext_sampling.py plan --analysis <out.tsv> [--stage N|all]`: per-entry token targets, writes `plan.json`;
   add `--submit` to sbatch one `sample_tw.sbatch` (-> `sample_idx.py`) per entry.
3. `ctx_ext_sampling.py finalize [--stage N|all] [--max-repetition X]`: verifies outputs, writes
   `manifest.{json,tsv}` and `data_path.{yaml,txt}` per stage.
4. `check_tw.sbatch --root DIR ...` (-> `check_bin_idx.py`): full integrity scan (header, counts, pointers, EOD, length bounds).
5. `dup_tw.sbatch --root DIR ...` (-> `dup_check.py`): exact-duplicate check within/across files and stages.
6. `fix_idx_doc_count.py <idx|dir>`: patches `.idx` headers written with doc_count = n instead of n+1 (only if check fails on this).

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLER_DIR` | this directory (`*_tw.sbatch`: submit dir) | where the scripts live; set it if you `sbatch` a copy from elsewhere |
| `DATASETS_ROOT` | `/shared_silo/scratch/datasets` | base of the source datasets (`$DATASETS_ROOT/CPT/...`, `$DATASETS_ROOT/tokenized/qwen3.5/megatron/...`); point it at your own copy |
| `CTX_EXT_OUT_ROOT` | `$DATASETS_ROOT/tokenized/qwen3.5/megatron/ctx_ext_35B_v2` | output root of `ctx_ext_sampling.py` (stages 1-3 used `ctx_ext_35B_v3`, see below) |
| `CTX_EXT_LANG_SHARE` | `FI=0.40,CODE=0.10,MATH=0.05` (EN = rest) | language blend |
| `CTX_EXT_FI_DRIVEN`, `CTX_EXT_STAGE_TOKENS` | off | FI-saturating stage sizing / per-stage token override (`1=16.8e9`) |

Source dataset paths are built from `DATASETS_ROOT` in `ctx_ext_sampling.py` (the `SRC` table lists the per-dataset suffixes).

## Reproducing v3 (the blend used for the published models)

`run_v3.sh` sets the v3 knobs (`CTX_EXT_FI_DRIVEN=1`, `CTX_EXT_LANG_SHARE="FI=0.30,CODE=0.30,MATH=0.10"`, output root
`ctx_ext_35B_v3`) and runs one pipeline step at a time: `analyse`, then `plan [--submit]`, then `finalize` once the
sampling jobs have finished. Afterwards run steps 4-5 above (`check_tw.sbatch`, `dup_tw.sbatch`) on the output root.

Design: 30% Finnish / 30% English / 30% code / 10% math (the 223BT CPT mix). Every Finnish document in each stage's
long band (32-64k, 64-128k, >=128k) is taken exactly once, and the stage size follows from that supply. In each stage
10% of the tokens are <16k and, in stages 2-3, 10% are 16-64k. Long code and math supply is below their share, so
Megatron loops those files (max 2.17x / 1.71x / 1.26x per stage). Result: 9.47B / 6.49B / 4.86B sampled tokens.

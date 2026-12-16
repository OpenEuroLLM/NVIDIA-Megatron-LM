#!/bin/bash
# Reproduce the ctx_ext_35B_v3 blend (stages 1-3) used for the Poro3 context extension.
# Mix: 30% FI / 30% EN / 30% code / 10% math; every Finnish doc in each stage's long band is taken once and the
# stage size follows from the Finnish supply. Run from the Slurm submission node. Dry run by default.
#
# Usage: bash run_v3.sh <step> [--submit]
#   analyse   sbatch analyse_tw.sbatch (length histograms of all source .idx files) -> $WORK/analysis.tsv
#   plan      ctx_ext_sampling.py plan: per-entry token targets; with --submit one sampling job per entry
#   finalize  verify outputs, write manifest + data_path.{yaml,txt} per stage (run after the sampling jobs finished)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$PWD/ctx_ext_v3_work}"
export SAMPLER_DIR="$DIR"
export DATASETS_ROOT="${DATASETS_ROOT:-/shared_silo/scratch/datasets}"
export CTX_EXT_OUT_ROOT="${CTX_EXT_OUT_ROOT:-$DATASETS_ROOT/tokenized/qwen3.5/megatron/ctx_ext_35B_v3}"
export CTX_EXT_FI_DRIVEN=1
export CTX_EXT_LANG_SHARE="FI=0.30,CODE=0.30,MATH=0.10"   # EN = remainder (0.30)

STEP="${1:?usage: run_v3.sh <analyse|plan|finalize> [--submit]}"
SUBMIT="${2:-}"
mkdir -p "$WORK"

case "$STEP" in
  analyse)
    sbatch --chdir "$WORK" "$DIR/analyse_tw.sbatch" "$WORK/analysis.tsv" ;;
  plan)
    python3 "$DIR/ctx_ext_sampling.py" plan --stage all --analysis "$WORK/analysis.tsv" ${SUBMIT:+--submit} ;;
  finalize)
    python3 "$DIR/ctx_ext_sampling.py" finalize --stage all --max-repetition 3.0 ;;
  *) echo "unknown step: $STEP" >&2; exit 1 ;;
esac

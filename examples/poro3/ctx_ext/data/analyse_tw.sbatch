#!/bin/bash
#SBATCH --account=dev
#SBATCH --partition=cpu-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --job-name=ctx-analyse
# Usage: sbatch analyse_tw.sbatch <out.tsv>   (analyses every idx listed by ctx_ext_sampling.py list-idx)
set -euo pipefail
SCRIPTS="${SAMPLER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"  # SAMPLER_DIR = directory holding these scripts (default: submit dir)
OUT="${1:?usage: analyse_tw.sbatch <out.tsv>}"
mapfile -t IDX < <(python3 "$SCRIPTS/ctx_ext_sampling.py" list-idx)
echo "host=$(hostname) files=${#IDX[@]}"
exec python3 "$SCRIPTS/analyse_idx.py" "$OUT" "${IDX[@]}"

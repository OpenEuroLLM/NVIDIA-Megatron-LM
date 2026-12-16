#!/bin/bash
#SBATCH --account=dev
#SBATCH --partition=cpu-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0-04:00:00
#SBATCH --job-name=ctx-check
# Generic wrapper: all arguments are passed to check_bin_idx.py.
set -euo pipefail
SCRIPTS="${SAMPLER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"  # SAMPLER_DIR = directory holding these scripts (default: submit dir)
PY=python3
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} args: $*"
exec "$PY" "$SCRIPTS/check_bin_idx.py" "$@"

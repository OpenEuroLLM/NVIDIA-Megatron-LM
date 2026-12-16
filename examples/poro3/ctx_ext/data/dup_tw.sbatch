#!/bin/bash
#SBATCH --account=dev
#SBATCH --partition=cpu-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-04:00:00
#SBATCH --job-name=ctx-dup
# Generic wrapper: all arguments are passed to dup_check.py.
set -euo pipefail
SCRIPTS="${SAMPLER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"  # SAMPLER_DIR = directory holding these scripts (default: submit dir)
PY=python3
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} args: $*"
exec "$PY" "$SCRIPTS/dup_check.py" "$@"

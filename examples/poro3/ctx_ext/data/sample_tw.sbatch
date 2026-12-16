#!/bin/bash
#SBATCH --account=dev
#SBATCH --partition=cpu-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-08:00:00
#SBATCH --job-name=ctx-sample
# cpu-pool QoS caps each user at 8 CPUs / 64G / 2 jobs; the sampler is single-threaded, so 4 CPUs x 2 jobs.
# Generic wrapper: all arguments are passed to sample_idx.py.
# Normally submitted by ctx_ext_sampling.py (which overrides --job-name, --mem, --output).
set -euo pipefail
SCRIPTS="${SAMPLER_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"  # SAMPLER_DIR = directory holding these scripts (default: submit dir)
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} args: $*"
exec python3 "$SCRIPTS/sample_idx.py" "$@"

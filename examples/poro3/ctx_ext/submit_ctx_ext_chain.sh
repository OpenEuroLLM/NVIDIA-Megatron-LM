#!/usr/bin/env bash
# Submit the context-extension chain S1 (64k) -> S2 (128k) -> S3 (256k) in one go, with S2/S3 held by
# --dependency=afterok on the previous stage. DEFAULT IS A DRY RUN (checks + prints the sbatch commands).
#
# Run on the cluster login node, from the directory where ./output/<run>/ should be created
# (the stage scripts use paths relative to the submit dir):
#   submit_ctx_ext_chain.sh --ckpt <start checkpoint dir>             # checks + dry run
#   submit_ctx_ext_chain.sh --ckpt <start checkpoint dir> --submit    # really submit all three
# <start checkpoint dir> is the Megatron dir (latest_checkpointed_iteration.txt + iter_XXXXXXX/) that stage 1
# starts from; it is handed to ctx_ext_stage1_64k.sbatch as PRETRAINED_CKPT.
# Options: --expect-iter N  abort unless the start checkpoint's latest iteration is N.
# Env:     RUN_ROOT (default ./output)  where the stage scripts write ./output/<run>/ (used for the safety checks).
#
# Stage 2 / 3 load their start weights from the previous stage's checkpoint dir via --pretrained-checkpoint in the
# stage scripts, so each stage's checkpoints dir must be empty before the chain starts (a leftover would be picked
# up as "latest" and resume the wrong run). The checks below refuse to submit otherwise.
set -euo pipefail

HERE=$(dirname "$(readlink -f "$0")")
STAGE_DIR=$(dirname "$HERE")                      # examples/poro3
STAGES=(stage1_64k stage2_128k stage3_256k)
RUN_ROOT=${RUN_ROOT:-./output}

CKPT=""; SUBMIT=0; EXPECT_ITER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt) CKPT="$2"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    --expect-iter) EXPECT_ITER="$2"; shift 2 ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$CKPT" ]] || { echo "--ckpt <start checkpoint dir> is required" >&2; exit 2; }

sbatch_file() { echo "$STAGE_DIR/ctx_ext_$1.sbatch"; }
sb_directive() { sed -nE "s/^#SBATCH --$2=(.*)$/\1/p" "$(sbatch_file "$1")" | head -1; }
job_name() { sb_directive "$1" job-name; }
# The stage scripts log to ./output/<run>/slurm-%j.log, so the run dir is the log's directory.
run_dir() { local o; o=$(sb_directive "$1" output); o=${o%/*}; echo "${RUN_ROOT%/}/${o##*/}"; }

echo "== checks =="
for s in "${STAGES[@]}"; do
  [[ -f "$(sbatch_file "$s")" ]] || { echo "FAIL: $(sbatch_file "$s") missing" >&2; exit 1; }
done
grep -q 'PRETRAINED_CKPT' "$(sbatch_file "${STAGES[0]}")" || {
  echo "FAIL: $(sbatch_file "${STAGES[0]}") does not read PRETRAINED_CKPT, so --ckpt would be ignored" >&2; exit 1; }
[[ -d "$CKPT" ]] || { echo "FAIL: $CKPT is not a directory" >&2; exit 1; }
[[ -s "$CKPT/latest_checkpointed_iteration.txt" ]] || { echo "FAIL: $CKPT/latest_checkpointed_iteration.txt missing (not a Megatron checkpoint dir?)" >&2; exit 1; }
ITER=$(tr -d '[:space:]' < "$CKPT/latest_checkpointed_iteration.txt")
[[ "$ITER" =~ ^[0-9]+$ ]] || { echo "FAIL: unparseable latest iteration '$ITER'" >&2; exit 1; }
IT_DIR="$CKPT/iter_$(printf '%07d' "$ITER")"
[[ -d "$IT_DIR" ]] || { echo "FAIL: $IT_DIR missing" >&2; exit 1; }
[[ -z "$EXPECT_ITER" || "$ITER" == "$EXPECT_ITER" ]] || { echo "FAIL: start checkpoint latest iter is $ITER, expected $EXPECT_ITER" >&2; exit 1; }
echo "Start checkpoint: $CKPT  latest iter $ITER  ($(du -sh "$IT_DIR" 2>/dev/null | cut -f1))"

for s in "${STAGES[@]}"; do
  d="$(run_dir "$s")/checkpoints"
  if [[ -d "$d" && -n "$(ls -A "$d" 2>/dev/null)" ]]; then
    echo "FAIL: $d is not empty (the stage would resume from it). Move it aside first." >&2; exit 1
  fi
  if [[ -n "$(squeue --me -h -n "$(job_name "$s")" -o %i)" ]]; then
    echo "FAIL: a Slurm job named $(job_name "$s") is already queued/running" >&2; exit 1
  fi
done
echo "partition $(sb_directive "${STAGES[0]}" partition): $(sinfo -h -p "$(sb_directive "${STAGES[0]}" partition)" -t idle -o '%D' | awk '{n+=$1} END{print n+0}') idle nodes (S1 needs $(sb_directive "${STAGES[0]}" nodes))"

sb() {   # sb <stage> <extra sbatch args...>; sets JOBID (fake in dry run)
  local s=$1; shift
  if [[ $SUBMIT -eq 1 ]]; then
    JOBID=$(sbatch --parsable "$@" "$(sbatch_file "$s")")
    SUBMITTED+=("$JOBID"); echo "  [job $JOBID] sbatch $* $(sbatch_file "$s")"
  else
    FAKE=$((FAKE+1)); JOBID=$FAKE; echo "  [dry $JOBID] sbatch $* $(sbatch_file "$s")"
  fi
}
FAKE=11111110; SUBMITTED=()

if [[ $SUBMIT -eq 0 ]]; then
  echo "== DRY RUN (nothing submitted; job ids are placeholders) =="
else
  echo "== SUBMITTING =="
  trap 'echo "FAILED -- cancelling the jobs submitted by this invocation: ${SUBMITTED[*]:-none}" >&2; [[ ${#SUBMITTED[@]} -gt 0 ]] && scancel "${SUBMITTED[@]}"' ERR
fi

sb "${STAGES[0]}" --export=ALL,PRETRAINED_CKPT="$CKPT"; J1=$JOBID
sb "${STAGES[1]}" --dependency="afterok:$J1"; J2=$JOBID
sb "${STAGES[2]}" --dependency="afterok:$J2"; J3=$JOBID
trap - ERR

if [[ $SUBMIT -eq 0 ]]; then
  for s in "${STAGES[@]}"; do
    f=$(sbatch_file "$s")
    echo "-- $s"; grep -E "^#SBATCH --(time|nodes|no-requeue|job-name)" "$f" | sed 's/^/   /'
    grep -oE -- "--(load|pretrained-checkpoint|save|train-iters|lr|router-lr|min-lr|lr-warmup-iters|global-batch-size|seq-length) [^ ]+" "$f" | tr '\n' ' ' | sed 's/^/   /'; echo
  done
  echo "Re-run with --submit to submit all three."
  exit 0
fi

echo "== submitted =="
squeue --me -h -j "$J1,$J2,$J3" -o "  %i %j %T %r  dependency=%E"
echo "S1=$J1  S2=$J2 (afterok:$J1)  S3=$J3 (afterok:$J2)"
echo "If a stage fails/times out the next one stays pending (DependencyNeverSatisfied): scancel it. Cancel all: scancel $J1 $J2 $J3"

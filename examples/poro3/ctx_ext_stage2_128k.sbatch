#!/bin/bash
# Poro3 (Qwen3.5-35B-A3B) context extension, stage 2 of 3: sequence length 131072.
# 1721 iters, GBS 32 (~7.2B tokens), TP1 (default) / PP1 / EP4 / ETP1 / CP8, 8 nodes x 8 GPUs (DP 8).
# Chain: Base -> 8k CPT -> merged start -> stage 1 (64k) -> stage 2 (128k) -> stage 3 (256k).
# Trained with Megatron-LM commit 4a8135685d64865e967a039b5ee78cd29ea691d2 (exp_risto / v0.17-mcore line),
# container primus_v26.1.sif. Run from the directory that contains ./submodules/Megatron-LM, as 223bt_cpt.sbatch.
# Create the run dir first (slurm log goes there): mkdir -p ./output/qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k
# Submit after stage 1 finishes, e.g. sbatch --dependency=afterok:<stage1_jobid> examples/poro3/ctx_ext_stage2_128k.sbatch
# Initial weights: stage 1 final checkpoints (--pretrained-checkpoint); override with PRETRAINED_CKPT.
#SBATCH --account=dev
#SBATCH --nodes=8
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --time=1-12:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:8
#SBATCH --gpus-per-node=8
#SBATCH --output=./output/qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k/slurm-%j.log
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --open-mode=append
#SBATCH --job-name=qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k_0
#SBATCH --no-requeue

# set HF_HOME here or in .bashrc

RUN_DIR="${RUN_DIR:-./output/qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k}"
DATA_ROOT="${DATA_ROOT:-/shared_silo/scratch/datasets/tokenized/qwen3.5/megatron}"
DATA_CACHE_PATH="${DATA_CACHE_PATH:-./output/megatron_data_cache/ctx_ext_v3_merged/stage2}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-./output/qwen3_5_35B_A3B_ctx_v3_merged_stage1_64k/checkpoints}"

export WANDB_MODE=${WANDB_MODE:-online}
export MACHINE_NAME=MI325X
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=9999
export WORLD_SIZE=64
export NVTE_DEBUG=0
export NVTE_DEBUG_LEVEL=0
export OMP_NUM_THREADS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RCCL_NET_GDR_LEVEL=2
export RCCL_ENABLE_DIRECT_COPY=1
export NCCL_BUFFSIZE=8388608
export RCCL_MSCCL_ENABLE=0
export HSA_ENABLE_SDMA=1
export RCCL_P2P_DISABLE=0
export HSA_FORCE_FINE_GRAIN_PCIE=1
export RCCL_MIN_NCHANNELS=8
export RCCL_NCHANNELS=8
export NCCL_NTHREADS=512
export NCCL_NET_GDR_READ=1
export RCCL_ENABLE_SMI_P2P=1
export NCCL_SOCKET_IFNAME=eno0
export GLOO_SOCKET_IFNAME=eno0
export NCCL_CROSS_NIC=0
export NCCL_IB_HCA=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TIMEOUT=22
export NCCL_IB_RETRY_CNT=13
export NCCL_IB_QPS_PER_CONNECTION=4
export HSA_NO_SCRATCH_RECLAIM=1
export NVTE_CK_USES_BWD_V3=1
export NVTE_CK_IS_V3_ATOMIC_FP32=1
export USE_ROCM_AITER_ROPE_BACKEND=0
export SLURM_PARTITION=amd-tw-verification
export APPTAINER_BIND="/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so,/shared_silo/scratch"
export SINGULARITY_BIND="/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so,/shared_silo/scratch"
export WANDB_API_KEY=local
export FASTTRACKML_URL=http://tus1-vm-amd-k8s-001:5000
export FASTTRACKML_EXPERIMENT=poro3-ctx-ext
export DASHBOARD_URL=http://tus1-vm-amd-k8s-001:8080
export TW_GROUP=qwen3_5_35B_A3B_ctx_ext
export OUTPUT_DIR=./output

echo "Launching qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k_0 on MI325X (Apptainer/ROCm)"
srun bash -c '\
 export LOCAL_ADDR=$(nslookup $(hostname) | grep "Address: " | sed "s/Address: //" | tail) ; \
export RANK=$SLURM_PROCID ; export LOCAL_RANK=$SLURM_LOCALID ; export AITER_JIT_DIR=/tmp/$USER/aiter_jit_dir ; \
apptainer exec --rocm --overlay /shared_silo/scratch/containers/fla-overla-for-primus-v26.1.img:ro --bind /shared_silo/scratch \
 --bind /shared_silo/scratch/dzautner/rocm71_signalpool_fix/libamdhip64.so.7.1-3ad064d:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so \
 --bind /shared_silo/scratch/dzautner/rocm71_signalpool_fix/libamdhip64.so.7.1-3ad064d:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so.7 \
 --bind /shared_silo/scratch/shared/tw-dashboard/wandb_shim/wandb:/opt/venv/lib/python3.10/site-packages/wandb \
 /shared_silo/scratch/containers/primus_v26.1.sif python ./submodules/Megatron-LM/pretrain_gpt.py \
   --adam-beta2 0.95\
   --disable-bias-linear\
   --apply-wd-to-qk-layernorm\
   --attention-dropout 0.0\
   --attention-output-gate\
   --attention-softmax-in-fp32\
   --bf16\
   --context-parallel-size 8\
   --no-create-attention-mask-in-dataloader\
   --data-cache-path '"$DATA_CACHE_PATH"'\
   --data-path 0.17282474 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/hplt4.0-fin/hplt4.0_fi_cleaned 0.06717526 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/finepdfs-edu-fin/fin_Latn 0.02415813 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Cpp-s3 0.02579633 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/JavaScript-s3 0.00673051 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Java-s3 0.11184082 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/SQL-s3 0.00702498 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/SQL-s4 0.01233703 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/PHP-s3 0.00999866 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/C-s3 0.01169229 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/TypeScript-s3 0.00633111 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Shell-s3 0.00190294 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Shell-s4 0.00206999 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Swift-s3 0.00722089 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Rust-s3 0.00197409 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Go-s3 0.00205927 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Ruby-s3 0.00128992 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Python-s4 0.00757304 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/stack-edu-full/Markdown-s4 0.08 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/nemotron-cc-math-v1-4plus/Nemotron-CC-Math-v1-4plus 0.05566662 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/hplt4.0-eng/merge_full_ccc 0.02593338 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/hplt4.0-eng/merge_full_ia 0.0624 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/dclm-1.0-baseline/merge_13pct_shards 0.0528 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/fineweb-edu/en-train2 0.0432 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/tiered/finepdfs-edu-eng/eng_Latn 0.02021739 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/hplt4.0-fin/hplt4.0_fi_cleaned 0.00978261 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/finepdfs-edu-fin/fin_Latn 0.00531908 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Cpp-s3 0.00054291 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Cpp-s4 0.0037594 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/JavaScript-s3 0.00039175 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/JavaScript-s4 0.00349164 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Java-s3 0.00057441 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Java-s4 0.0031743 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/SQL-s3 0.00039084 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/SQL-s4 0.00338439 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/PHP-s3 0.00189241 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/C-s3 0.00032355 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/C-s4 0.00112148 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/TypeScript-s3 0.00065875 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Shell-s3 0.00047944 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Shell-s4 0.00065408 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Swift-s3 0.00061999 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Rust-s3 0.00061135 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Go-s3 0.00050422 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Ruby-s3 0.00106283 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Python-s4 0.00104318 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/stack-edu-full/Markdown-s4 0.01 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/nemotron-cc-math-v1-4plus/Nemotron-CC-Math-v1-4plus 0.00679572 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/hplt4.0-eng/merge_full_ccc 0.00340428 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/hplt4.0-eng/merge_full_ia 0.0078 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/dclm-1.0-baseline/merge_13pct_shards 0.0066 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/fineweb-edu/en-train2 0.0054 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/short/finepdfs-edu-eng/eng_Latn 0.02021739 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/hplt4.0-fin/hplt4.0_fi_cleaned 0.00978261 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/finepdfs-edu-fin/fin_Latn 0.00558347 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Cpp-s3 0.0036123 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/JavaScript-s3 0.0014568 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Java-s3 0.00685576 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/SQL-s3 0.00064424 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/SQL-s4 0.00310439 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/PHP-s3 0.00232192 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/C-s3 0.00101164 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/TypeScript-s3 0.00087352 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Shell-s3 0.0003698 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Shell-s4 0.00027007 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Swift-s3 0.00118309 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Rust-s3 0.00039081 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Go-s3 0.00026334 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Ruby-s3 0.00032946 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Python-s4 0.00172939 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/stack-edu-full/Markdown-s4 0.01 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/nemotron-cc-math-v1-4plus/Nemotron-CC-Math-v1-4plus 0.00612004 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/hplt4.0-eng/merge_full_ccc 0.00407996 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/hplt4.0-eng/merge_full_ia 0.0078 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/dclm-1.0-baseline/merge_13pct_shards 0.0066 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/fineweb-edu/en-train2 0.0054 '"$DATA_ROOT"'/ctx_ext_35B_v3/stage2_128k/mid/finepdfs-edu-eng/eng_Latn\
   --dataloader-type cyclic\
   --dist-ckpt-strictness log_unexpected\
   --distributed-timeout-minutes 60\
   --eval-interval 1000000\
   --eval-iters 0\
   --experimental-attention-variant gated_delta_net\
   --expert-model-parallel-size 4\
   --expert-tensor-parallel-size 1\
   --ffn-hidden-size 512\
   --global-batch-size 32\
   --group-query-attention\
   --hidden-dropout 0.0\
   --hidden-size 2048\
   --kv-channels 256\
   --norm-epsilon 1e-06\
   --apply-layernorm-1p\
   --linear-attention-freq 4\
   --load '"$RUN_DIR"'/checkpoints\
   --log-interval 1\
   --log-progress\
   --log-throughput\
   --log-timers-to-tensorboard\
   --lr 6e-06\
   --lr-decay-iters 1721\
   --lr-decay-style cosine\
   --lr-warmup-iters 130\
   --make-vocab-size-divisible-by 256\
   --manual-gc\
   --manual-gc-interval 100\
   --max-position-embeddings 262144\
   --micro-batch-size 1\
   --min-lr 2.5e-06\
   --moe-aux-loss-coeff 0.0001\
   --moe-ffn-hidden-size 512\
   --moe-hybridep-num-sms 0\
   --moe-per-layer-logging\
   --moe-permute-fusion\
   --moe-router-dtype fp32\
   --moe-router-load-balancing-type global_aux_loss\
   --moe-router-topk 8\
   --moe-shared-expert-gate\
   --moe-shared-expert-intermediate-size 512\
   --moe-shared-expert-overlap\
   --moe-token-dispatcher-type alltoall\
   --normalization RMSNorm\
   --num-attention-heads 16\
   --num-experts 256\
   --num-layers 40\
   --num-query-groups 2\
   --num-workers 4\
   --overlap-grad-reduce\
   --overlap-param-gather\
   --override-opt_param-scheduler\
   --position-embedding-type rope\
   --pretrained-checkpoint '"$PRETRAINED_CKPT"'\
   --qk-layernorm\
   --recompute-granularity full\
   --recompute-method uniform\
   --recompute-num-layers 40\
   --rotary-base 10000000\
   --rotary-percent 0.25\
   --router-lr 2e-6\
   --save '"$RUN_DIR"'/checkpoints\
   --save-extra-steps 860 1721\
   --save-interval 1000000\
   --seq-length 131072\
   --sequence-parallel\
   --split 1000,0,0\
   --swiglu\
   --te-rng-tracker\
   --tensorboard-dir '"$RUN_DIR"'/tensorboard\
   --tokenizer-model Qwen/Qwen3.5-35B-A3B-Base\
   --tokenizer-type HuggingFaceTokenizer\
   --train-iters 1721\
   --untie-embeddings-and-output-weights\
   --use-distributed-optimizer\
   --use-flash-attn\
   --use-rotary-position-embeddings\
   --vocab-size 248320\
   --wandb-exp-name qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k\
   --wandb-project poro3-ctx-ext\
   --wandb-save-dir '"$RUN_DIR"'/wandb\
   --weight-decay 0.1'

#!/bin/bash
#SBATCH --account=dev
#SBATCH --nodes=8
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --time=2-00:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:8
#SBATCH --gpus-per-node=8
#SBATCH --output=./output/qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k/slurm-%j.log
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --open-mode=append
#SBATCH --job-name=qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k_0
#SBATCH --no-requeue

# set HF_HOME here or in .bashrc
# SFT with a frozen MoE router (--router-lr 0), 32k seq length, packed-sft data.
# Initializes from a Megatron checkpoint via --finetune --no-load-optim --no-load-rng.

export WANDB_MODE=online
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
export FASTTRACKML_EXPERIMENT=poro3-sft
export DASHBOARD_URL=http://tus1-vm-amd-k8s-001:8080
export TW_GROUP=qwen3_5_35B_A3B_frozerouter_sft
export OUTPUT_DIR=./output

echo "Launching qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k_0 on MI325X (Apptainer/ROCm)"
srun bash -c '\
 export LOCAL_ADDR=$(nslookup $(hostname) | grep "Address: " | sed "s/Address: //" | tail) ; \
export RANK=$SLURM_PROCID ; export LOCAL_RANK=$SLURM_LOCALID ; export AITER_JIT_DIR=/tmp/$USER/aiter_jit_dir ; \
apptainer exec --rocm --overlay /shared_silo/scratch/containers/fla-overla-for-primus-v26.1.img:ro --bind /shared_silo/scratch \
 --bind /shared_silo/scratch/dzautner/rocm71_signalpool_fix/libamdhip64.so.7.1-3ad064d:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so \
 --bind /shared_silo/scratch/dzautner/rocm71_signalpool_fix/libamdhip64.so.7.1-3ad064d:/opt/venv/lib/python3.10/site-packages/torch/lib/libamdhip64.so.7 \
 --bind /shared_silo/scratch/shared/tw-dashboard/wandb_shim/wandb:/opt/venv/lib/python3.10/site-packages/wandb \
 /shared_silo/scratch/containers/primus_v26.1.sif python ./pretrain_gpt.py \
   --apply-layernorm-1p\
   --apply-wd-to-qk-layernorm\
   --attention-dropout 0.0\
   --attention-output-gate\
   --attention-softmax-in-fp32\
   --bf16\
   --ckpt-format torch_dist\
   --clip-grad 1.0\
   --context-parallel-size 1\
   --data-cache-path /shared_silo/scratch/elaizosa/sft/cache/qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k\
   --data-path /shared_silo/scratch/datasets/SFT/rahul-sft-data/ablation-enreason2x-odp1x-32k/train_sft_qwen_tools_packed_32k_droplong_shuf.jsonl\
   --dataloader-type cyclic\
   --disable-bias-linear\
   --dist-ckpt-strictness log_unexpected\
   --distributed-timeout-minutes 240\
   --eval-interval 5000\
   --eval-iters 0\
   --experimental-attention-variant gated_delta_net\
   --expert-model-parallel-size 8\
   --expert-tensor-parallel-size 1\
   --ffn-hidden-size 512\
   --finetune\
   --global-batch-size 128\
   --group-query-attention\
   --hidden-dropout 0.0\
   --hidden-size 2048\
   --kv-channels 256\
   --linear-attention-freq 4\
   --load /shared_silo/scratch/jouluoma/output/qwen3_5_35B_A3B_ctx_v3_merged/qwen3_5_35B_A3B_ctx_v3_merged_stage3_256k/checkpoints\
   --log-interval 10\
   --log-progress\
   --log-throughput\
   --log-timers-to-tensorboard\
   --lr 1e-5\
   --lr-decay-iters 11279\
   --lr-decay-style linear\
   --lr-warmup-iters 338\
   --make-vocab-size-divisible-by 256\
   --manual-gc\
   --manual-gc-interval 100\
   --max-position-embeddings 262144\
   --micro-batch-size 1\
   --min-lr 1e-6\
   --moe-aux-loss-coeff 0.0001\
   --moe-ffn-hidden-size 512\
   --moe-permute-fusion\
   --moe-router-dtype fp32\
   --moe-router-load-balancing-type global_aux_loss\
   --moe-router-topk 8\
   --moe-shared-expert-gate\
   --moe-shared-expert-intermediate-size 512\
   --moe-token-dispatcher-type alltoall\
   --no-create-attention-mask-in-dataloader\
   --no-load-optim\
   --no-load-rng\
   --norm-epsilon 1e-6\
   --normalization RMSNorm\
   --num-attention-heads 16\
   --num-experts 256\
   --num-layers 40\
   --num-query-groups 2\
   --num-workers 7\
   --overlap-grad-reduce\
   --packed-sft\
   --pipeline-model-parallel-size 1\
   --position-embedding-type rope\
   --qk-layernorm\
   --recompute-activations\
   --recompute-granularity full\
   --rotary-base 10000000\
   --rotary-percent 0.25\
   --router-lr 0\
   --save ./output/qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k/checkpoints\
   --save-interval 1000\
   --seed 1234\
   --seq-length 32768\
   --sequence-parallel\
   --split 1000,0,0\
   --swiglu\
   --te-rng-tracker\
   --tensor-model-parallel-size 2\
   --tensorboard-dir ./output/qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k/tensorboard\
   --tokenizer-model /shared_silo/scratch/models/Qwen3.5-35B-A3B-Base\
   --tokenizer-type HuggingFaceTokenizer\
   --train-iters 11279\
   --untie-embeddings-and-output-weights\
   --use-distributed-optimizer\
   --use-flash-attn\
   --use-rotary-position-embeddings\
   --vocab-size 248320\
   --wandb-exp-name qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k\
   --wandb-project poro3-sft\
   --wandb-save-dir ./output/qwen3_5_35B_A3B_cpt_enreason2x_odp1x_frozerouter_32k/wandb'

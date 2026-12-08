#!/bin/bash
#SBATCH --account=dev
#SBATCH --nodes=8
#SBATCH --partition=amd-tw-verification
#SBATCH --qos=normal
#SBATCH --time=9-00:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --gres=gpu:8
#SBATCH --gpus-per-node=8
#SBATCH --output=./output/qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X/slurm-%j.log
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --open-mode=append
#SBATCH --job-name=qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X_0
#SBATCH --no-requeue

# set HF_HOME here or in .bashrc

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
export APPTAINER_BIND="/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so,/shared_silo/scratch,/shared_silo/scratch/avirtane/oellm-autoexp"
export SINGULARITY_BIND="/usr/local/lib/libbnxt_re-rdmav34.so:/usr/lib/x86_64-linux-gnu/libibverbs/libbnxt_re-rdmav34.so,/shared_silo/scratch,/shared_silo/scratch/avirtane/oellm-autoexp"
export WANDB_API_KEY=local
export FASTTRACKML_URL=http://tus1-vm-amd-k8s-001:5000
export FASTTRACKML_EXPERIMENT=poro3-cpt
export DASHBOARD_URL=http://tus1-vm-amd-k8s-001:8080
export TW_GROUP=qwen3_5_35B_A3B_223BT
export OUTPUT_DIR=./output

echo "Launching qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X_0 on MI325X (Apptainer/ROCm)"
srun bash -c '\
 export LOCAL_ADDR=$(nslookup $(hostname) | grep "Address: " | sed "s/Address: //" | tail) ; \
export RANK=$SLURM_PROCID ; export LOCAL_RANK=$SLURM_LOCALID ; export AITER_JIT_DIR=/tmp/$USER/aiter_jit_dir ; \
apptainer exec --rocm --overlay /shared_silo/scratch/containers/fla-overla-for-primus-v26.1.img:ro --bind /shared_silo/scratch \
 --bind /shared_silo/scratch/avirtane/oellm-autoexp \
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
   --no-create-attention-mask-in-dataloader\
   --data-cache-path /shared_silo/scratch/avirtane/data_cache\
   --data-path 0.3 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/hplt4.0-fi/hplt4.0_fi_cleaned_text_document.train 0.3 /shared_silo/scratch/datasets/CPT/dclm-1.0-baseline/tokenized/tokenizer/Qwen3.5-35B-A3B-Base/merge_13pct_shards/merge_13pct_shards_text_document 0.1 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/Nemotron-CC-Math/Nemotron-CC-Math-v1-4plus_text_document.train 1.1204e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Cpp-s5_text_document.train 0.0057510693 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Cpp-s4_text_document.train 0.0365329339 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Cpp-s3_text_document.train 0.000292637 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-JavaScript-s5_text_document.train 0.004151648 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-JavaScript-s4_text_document.train 0.0378509222 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-JavaScript-s3_text_document.train 1.83258e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Java-s5_text_document.train 0.0060870246 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Java-s4_text_document.train 0.0361898568 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Java-s3_text_document.train 0.0001750267 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-SQL-s5_text_document.train 0.0041375931 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-SQL-s4_text_document.train 0.0335835067 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-SQL-s3_text_document.train 1.0886e-06 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-PHP-s5_text_document.train 0.0004943995 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-PHP-s4_text_document.train 0.0358414855 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-PHP-s3_text_document.train 4.73635e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-C-s5_text_document.train 0.0034284434 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-C-s4_text_document.train 0.0200368244 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-C-s3_text_document.train 1.01656e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-TypeScript-s5_text_document.train 0.0005364094 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-TypeScript-s4_text_document.train 0.0118806578 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-TypeScript-s3_text_document.train 1.94214e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Shell-s5_text_document.train 0.0050770211 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Shell-s4_text_document.train 0.0069805899 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Shell-s3_text_document.train 0.0004890489 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Python-s5_text_document.train 0.0112660185 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Python-s4_text_document.train 2.91072e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Markdown-s5_text_document.train 0.0110426073 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Markdown-s4_text_document.train 3.48514e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Swift-s5_text_document.train 0.0004197994 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Swift-s4_text_document.train 0.0069288001 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Swift-s3_text_document.train 9.584e-07 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Rust-s5_text_document.train 0.0005753564 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Rust-s4_text_document.train 0.0065624288 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Rust-s3_text_document.train 5.227e-06 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Go-s5_text_document.train 0.0004598306 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Go-s4_text_document.train 0.006474124 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Go-s3_text_document.train 6.84474e-05 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Ruby-s5_text_document.train 0.0011641942 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Ruby-s4_text_document.train 0.0053435824 /shared_silo/scratch/datasets/tokenized/qwen3.5/megatron/regmix_trainval_2026-09/stack-edu-full/stack-edu-Ruby-s3_text_document.train\
   --dataloader-type cyclic\
   --dist-ckpt-strictness log_unexpected\
   --distributed-timeout-minutes 60\
   --eval-interval 5000\
   --eval-iters 0\
   --experimental-attention-variant gated_delta_net\
   --expert-model-parallel-size 8\
   --ffn-hidden-size 512\
   --finetune\
   --global-batch-size 512\
   --group-query-attention\
   --hidden-dropout 0.0\
   --hidden-size 2048\
   --kv-channels 256\
   --norm-epsilon 1e-06\
   --apply-layernorm-1p\
   --linear-attention-freq 4\
   --load /shared_silo/scratch/rluukkon/oellm/Megatron-Bridge/megatron_ckpt/Qwen3.5-35B-A3B-Base\
   --log-interval 10\
   --log-progress\
   --log-throughput\
   --log-timers-to-tensorboard\
   --lr 3e-05\
   --lr-decay-iters 53167\
   --lr-decay-style WSD\
   --lr-warmup-iters 100\
   --lr-wsd-decay-iters 10633\
   --lr-wsd-decay-style linear\
   --make-vocab-size-divisible-by 256\
   --manual-gc\
   --manual-gc-interval 100\
   --max-position-embeddings 262144\
   --micro-batch-size 2\
   --min-lr 3e-07\
   --moe-aux-loss-coeff 0.0001\
   --moe-ffn-hidden-size 512\
   --moe-hybridep-num-sms 0\
   --moe-permute-fusion\
   --moe-router-dtype fp32\
   --moe-router-load-balancing-type global_aux_loss\
   --moe-router-topk 8\
   --moe-shared-expert-gate\
   --moe-shared-expert-intermediate-size 512\
   --moe-shared-expert-overlap\
   --moe-token-dispatcher-type alltoall\
   --no-load-optim\
   --no-load-rng\
   --normalization RMSNorm\
   --num-attention-heads 16\
   --num-experts 256\
   --num-layers 40\
   --num-query-groups 2\
   --num-workers 7\
   --overlap-grad-reduce\
   --overlap-param-gather\
   --override-opt_param-scheduler\
   --position-embedding-type rope\
   --qk-layernorm\
   --recompute-activations\
   --recompute-granularity full\
   --rotary-base 10000000\
   --rotary-percent 0.25\
   --router-lr 1.0e-5\
   --save ./output/qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X/checkpoints\
   --save-extra-steps 2384 4768 7153 9537 11921 14305 16689 19073 21458 23842 26226 28610 30994 33379 35763 38147 40531 42533 42915 45300 47684 50068 52452 53167\
   --save-interval 1000000\
   --seq-length 8192\
   --sequence-parallel\
   --split 1000,0,0\
   --swiglu\
   --te-rng-tracker\
   --tensorboard-dir ./output/qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X/tensorboard\
   --tokenizer-model Qwen/Qwen3.5-35B-A3B-Base\
   --tokenizer-type HuggingFaceTokenizer\
   --train-iters 53167\
   --untie-embeddings-and-output-weights\
   --use-distributed-optimizer\
   --use-flash-attn\
   --use-rotary-position-embeddings\
   --vocab-size 248320\
   --wandb-exp-name qwen3_5_35B_A3B_223BT_dclm_lr3e5\
   --wandb-project poro3-cpt\
   --wandb-save-dir ./output/qwen3_5_35B_A3B_223BT_dclm_lr3e5_MI325X/wandb\
   --weight-decay 0.1'

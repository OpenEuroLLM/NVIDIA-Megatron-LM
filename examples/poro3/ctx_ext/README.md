# Poro3 context extension: training (Qwen3.5-35B-A3B)

Launch scripts for extending the context of the Poro3 35B-A3B model after continued pre-training (CPT) from 8k to 256k
in three stages. Everything here runs on the TensorWave cluster (MI325X, Slurm partition `amd-tw-verification`).

```
Qwen3.5-35B-A3B-Base -> 8k CPT -> merged start -> stage 1 (64k) -> stage 2 (128k) -> stage 3 (256k)
```

The merged start is a weight average: 0.5 x final 8k CPT + 0.4 x CPT iter 4768 + 0.1 x Base.

| Stage | Script | Seq len | Iters | GBS | Tokens | Parallelism (8 nodes x 8 GPUs) | LR (min) | Router LR |
|---|---|---|---|---|---|---|---|---|
| 1 | `ctx_ext_stage1_64k.sbatch` | 65536 | 2677 | 64 | ~11.2B | TP1 EP4 CP8 | 8e-6 (2e-6), warmup 200 | 2.6667e-6 |
| 2 | `ctx_ext_stage2_128k.sbatch` | 131072 | 1721 | 32 | ~7.2B | TP1 EP4 CP8 | 6e-6 (2.5e-6), warmup 130 | 2e-6 |
| 3 | `ctx_ext_stage3_256k.sbatch` | 262144 | 1184 | 16 | ~5.0B | TP2 EP4 CP8 | 4e-6 (3e-7), warmup 90 | 1.3333e-6 |

All stages: cosine decay, `--override-opt_param-scheduler`, full recompute, `--save-extra-steps` at the half and final
iteration (stages 2 and 3), `--moe-per-layer-logging`, data blends in `--data-path` over
`$DATA_ROOT/ctx_ext_35B_v3/stage*/{short,mid,tiered}/...`
(the data is an input here; the scripts that build it are not part of this directory).

## Layout

| Path | Content |
|---|---|
| `ctx_ext_stage{1_64k,2_128k,3_256k}.sbatch` | Training launch scripts, house style of `223bt_cpt.sbatch`. Each is standalone: submit it with plain `sbatch` |
| `ctx_ext/submit_ctx_ext_chain.sh` | Optional convenience wrapper: submits the three stages with `afterok` dependencies (dry run by default). Contains no training arguments |

## Running

Run from the directory that contains `./submodules/Megatron-LM`; the scripts use paths relative to it and write to
`./output/<run>/`. Create the run dir before submitting (Slurm does not create the log directory).

One stage by hand:

```bash
mkdir -p output/qwen3_5_35B_A3B_ctx_v3_merged_stage1_64k
PRETRAINED_CKPT=<merged start checkpoint> sbatch examples/poro3/ctx_ext_stage1_64k.sbatch
# once stage 1 has finished (or with --dependency=afterok:<jobid>):
mkdir -p output/qwen3_5_35B_A3B_ctx_v3_merged_stage2_128k
sbatch examples/poro3/ctx_ext_stage2_128k.sbatch      # starts from stage 1's ./output/.../checkpoints
```

Or the whole chain:

```bash
mkdir -p output/qwen3_5_35B_A3B_ctx_v3_merged_stage{1_64k,2_128k,3_256k}
examples/poro3/ctx_ext/submit_ctx_ext_chain.sh --ckpt <merged start checkpoint> --expect-iter <N>            # dry run
examples/poro3/ctx_ext/submit_ctx_ext_chain.sh --ckpt <merged start checkpoint> --expect-iter <N> --submit
```

Environment overrides in the stage scripts: `DATA_ROOT` (directory holding `ctx_ext_35B_v3/`; defaults to
`/shared_silo/scratch/datasets/tokenized/qwen3.5/megatron`), `RUN_DIR`, `DATA_CACHE_PATH` (use a fresh one per stage and per data
change), `PRETRAINED_CKPT` (required for stage 1, defaults to the previous stage's checkpoints for stages 2 and 3).
Stages 2 and 3 start from the previous stage's final checkpoint via `--pretrained-checkpoint`, so each stage's
`checkpoints/` dir must be empty when the stage starts; the chain script checks this.

## Provenance and caveats

- **Software used for the published models.** The three stages were trained with Megatron-LM commit
  `4a8135685d64865e967a039b5ee78cd29ea691d2` (on the `exp_risto/v0.17-mcore` line, launched through oellm-autoexp
  `exp_risto`), container `primus_v26.1.sif` plus the `fla-overla-for-primus-v26.1.img` overlay, and the ROCm 7.1
  signal-pool `libamdhip64` fix. That commit is **not** an ancestor of `poro3-training`. The Megatron arguments in these
  scripts are exactly those of the runs; the flags they depend on (`--router-lr`, `--save-extra-steps`,
  `--moe-per-layer-logging`, `gated_delta_net`) exist on `poro3-training`, but the scripts have not been re-run on a
  `poro3-training` build. Smoke-test one stage (a few iterations at the target sequence length) before relying on it.
- **Wrapper differences.** The original runs were launched by oellm-autoexp-generated `job.sbatch` files. These scripts
  keep every Megatron argument and `--data-path`, and differ only in the wrapper: house-style header (`--account=dev`,
  `--qos=normal`), relative output paths, parameterised checkpoint/cache paths, no autoexp bind, wandb project/experiment renamed to `poro3-ctx-ext`, `WANDB_MODE` defaults to `online` (the runs used `offline`; set `WANDB_MODE=offline` to reproduce) with the
  dashboard shim bind.
- **Merged-start checkpoint** (`Qwen3.5-35B-A3B-merged_base10p_iter4k40p_final50p`, Megatron dist-ckpt) is not
  produced by anything in this directory and is not yet in a shared location.

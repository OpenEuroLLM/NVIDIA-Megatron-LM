# Poro 3

CPT and SFT training scripts for [Poro-3-35B-A3B](https://huggingface.co/LumiOpen/Poro-3-35B-A3B) (Qwen3.5-35B-A3B). Training parameters are in the scripts.

| Script | Run |
|---|---|
| `223bt_cpt.sbatch` | Continued pretraining, 223B tokens |
| `sft_poro3_35b_a3b_frozerouter_32k.sbatch` | SFT, frozen MoE router, 32k sequence length |


Checkpoint conversion used these scripts from [Megatron-Bridge-LUMI](https://github.com/OpenEuroLLM/Megatron-Bridge-LUMI/tree/feat/qwen3.5_conv/tw-tools) (`feat/qwen3.5_conv`):

- [`import_hf_to_megatron.sh`](https://github.com/OpenEuroLLM/Megatron-Bridge-LUMI/blob/feat/qwen3.5_conv/tw-tools/import_hf_to_megatron.sh) — Hugging Face to Megatron
- [`rewrap_text_to_vl_and_export.sh`](https://github.com/OpenEuroLLM/Megatron-Bridge-LUMI/blob/feat/qwen3.5_conv/tw-tools/rewrap_text_to_vl_and_export.sh) — rewrap the text checkpoint into the VL layout and export

# ROCm fine-tuning notes

A growing list of things that work, things that bite, and workarounds. ROCm 6.2.x assumed unless noted.

## What works out of the box

- `torch` ROCm wheels (2.4+) — drop-in for `import torch`. CUDA→HIP is transparent for ~99% of training code.
- `transformers` — full support, no patches.
- `peft` (LoRA, QLoRA, DoRA) — works.
- `trl` (SFTTrainer, DPOTrainer, GRPOTrainer) — works.
- `accelerate` — works including DeepSpeed ZeRO-2.
- BF16 mixed precision — works and is preferred over FP16.
- Gradient checkpointing — works.
- `datasets` streaming + map — works.

## What needs replacement

| CUDA library            | ROCm equivalent                                          |
|-------------------------|----------------------------------------------------------|
| `bitsandbytes`          | `bitsandbytes-rocm` fork OR `optimum-quanto` for QLoRA   |
| `flash-attn`            | `flash-attn-rocm` (pre-built wheels for ROCm 6.2+)       |
| `xformers`              | not needed — use FlashAttention-2 ROCm                    |
| `apex`                  | not needed — `torch.cuda.amp` covers it                   |
| `triton`                | works on ROCm 6.2+, some kernels still upstream-only      |

## Gotchas

### `bitsandbytes` install fails

The official `bitsandbytes` package builds for CUDA. On ROCm:

```bash
pip uninstall -y bitsandbytes
pip install bitsandbytes-rocm
```

Or skip QLoRA-via-bnb entirely and use `optimum-quanto` for INT4 quantization — slower but no fork dependency.

### `torch.compile` regresses on some models

On ROCm 6.2.x, `torch.compile` mode `default` regresses ~5-10% on some Llama variants. Recommended: benchmark with and without `compile=True` on your specific model + recipe before committing.

### DeepSpeed ZeRO-3 hangs

Default `bucket_size` of 5e8 hangs on 70B models on ROCm. Tuning `reduce_bucket_size` to `1e8` and `stage3_max_live_parameters` to `1e9` resolves it. See `recipes/qlora-llama3-70b/ds_config.json` for a working baseline.

### `attn_implementation="flash_attention_2"` errors

Make sure you have the ROCm flash-attn:

```bash
pip install flash-attn-rocm --no-build-isolation
```

If your model doesn't list FA-2 as supported in `transformers`, fall back to `attn_implementation="sdpa"` — still uses the platform's fastest attention via PyTorch SDPA.

### Multi-GPU on a single MI300X

The MI300X presents as 8 GPUs to ROCm via spatial partitioning (CPX mode). For training, you usually want 1 logical device with all 192 GB visible. Check `rocm-smi --showid` shows 1 ID, or set `HIP_VISIBLE_DEVICES=0`.

## Useful environment variables

```bash
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_OFFLINE=0
export HSA_FORCE_FINE_GRAIN_PCIE=1   # AMD recommends for MI300X
export NCCL_DEBUG=WARN                # or INFO when debugging
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
```

The last one (`expandable_segments`) materially reduces memory fragmentation during long fine-tuning runs and is the ROCm equivalent of `PYTORCH_CUDA_ALLOC_CONF`.

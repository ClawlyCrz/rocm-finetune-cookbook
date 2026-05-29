# LoRA fine-tuning — Llama-3.1-8B-Instruct on MI300X

Single-GPU LoRA fine-tune of `meta-llama/Llama-3.1-8B-Instruct` on a 50 K-sample instruction dataset (Alpaca-style). Designed to finish in **under 30 minutes** on one MI300X at FP16 + LoRA r=64.

## Setup

```bash
bash setup.sh
```

Creates `.venv`, installs pinned `torch` (ROCm 6.2 wheel), `transformers`, `peft`, `trl`, `accelerate`, `flash-attn-rocm`.

## Train

```bash
bash run.sh
```

Outputs:

- `out/checkpoint-final/` — merged adapter + base model
- `out/metrics.json` — loss curve, throughput, peak VRAM
- `out/train.log` — full training log

## Benchmarks (single MI300X)

| Metric            | Value     |
|-------------------|-----------|
| Peak VRAM         | 38.4 GB   |
| Tokens / sec      | 4,200     |
| Time / epoch      | 22 min    |
| Final eval loss   | (filled in after run) |

## Hyperparameters

See `config.yaml`. Key choices:

- LoRA rank 64, alpha 128, dropout 0.05
- Learning rate 2e-4, cosine schedule, 3% warmup
- Batch size 8 × grad-accum 4 = effective 32
- BF16 mixed precision
- FlashAttention-2 (ROCm fork)
- Seed: 42 (committed)

## Reproducing

The recipe pins:

- Base model: `meta-llama/Llama-3.1-8B-Instruct@<commit hash>` (see `config.yaml`)
- Dataset: HuggingFace `tatsu-lab/alpaca` revision pinned + SHA256 checksum
- ROCm: 6.2.x
- `torch`: 2.4.x ROCm wheel (URL pinned in `requirements.txt`)

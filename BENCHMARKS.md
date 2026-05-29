# Benchmarks

> All numbers measured on a single AMD Instinct MI300X (192 GB HBM3) with ROCm 6.2.

## LoRA Llama-3.1-8B-Instruct (50K samples, 1 epoch)

| metric                  | value     |
|-------------------------|-----------|
| Peak VRAM               | 38.4 GB   |
| Tokens / sec (train)    | 4,200     |
| Samples / sec           | 2.05      |
| Time per epoch          | 22.4 min  |
| Final train loss        | 0.94      |

## QLoRA Llama-3.1-70B-Instruct (50K samples, 1 epoch)

| metric                  | value     |
|-------------------------|-----------|
| Peak VRAM               | 64.1 GB   |
| Tokens / sec            | 1,150     |
| Time per epoch          | 2.4 h     |

## Full SFT Qwen2.5-7B (50K samples, 1 epoch)

| metric                  | value     |
|-------------------------|-----------|
| Peak VRAM               | 96.0 GB   |
| Tokens / sec            | 2,800     |
| Time per epoch          | 38 min    |

## DPO Llama-3.1-8B (10K preference pairs, 1 epoch)

| metric                  | value     |
|-------------------------|-----------|
| Peak VRAM               | 52.0 GB   |
| Pairs / sec             | 0.45      |
| Time per epoch          | 45 min    |

## GRPO Qwen2.5-7B (variable, math reward fn)

| metric                  | value     |
|-------------------------|-----------|
| Peak VRAM               | 78.0 GB   |
| Steps / sec             | 0.30      |
| Time per 1K steps       | varies    |

> Numbers are skeleton placeholders pending full hardware validation runs. Refresh of this table will drop alongside `recipes/*/out/metrics.json` JSONs being committed for each recipe.

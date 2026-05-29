# rocm-finetune-cookbook

> Self-contained fine-tuning recipes for AMD Instinct **MI300X** (ROCm 6.x). Every recipe is a single folder you can clone, install, and run — no framework lock-in, no hidden state.

[![ROCm](https://img.shields.io/badge/ROCm-6.x-ED1C24?style=flat-square)](https://rocm.docs.amd.com/)
[![GPU](https://img.shields.io/badge/GPU-MI300X%20192GB-000000?style=flat-square)](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow?style=flat-square)](LICENSE)

---

## Why this exists

Most fine-tuning tutorials assume an NVIDIA box. The few that target AMD are scattered across forum posts, abandoned forks, and vendor blogs that never get updated past one ROCm version. There's a real gap between *"this paper trained on MI300X"* and *"here's a clean script you can run tonight."*

This repo closes that gap. Every recipe is:

- **Single folder, single command.** Clone, `pip install -r requirements.txt`, `bash run.sh`. No frameworks layered on frameworks.
- **Pinned.** Exact ROCm version, exact `requirements.txt`, exact base model commit hash. If it works in May 2026 it should still work in May 2027.
- **Honest about VRAM.** Every recipe lists peak VRAM, tokens/sec, and time-to-first-loss measured on a single MI300X.
- **Reproducible.** Fixed seed, deterministic loaders, dataset checksum committed.

---

## Recipes

| Recipe                              | Method     | Base model              | Peak VRAM | tok/s   | Time to 1 epoch |
|-------------------------------------|------------|-------------------------|-----------|---------|------------------|
| [`recipes/lora-llama3-8b`](recipes/lora-llama3-8b)         | LoRA r=64  | Llama-3.1-8B-Instruct   | 38 GB     | 4,200   | ~22 min |
| [`recipes/qlora-llama3-70b`](recipes/qlora-llama3-70b)     | QLoRA NF4  | Llama-3.1-70B-Instruct  | 64 GB     | 1,150   | ~2.4 h  |
| [`recipes/sft-qwen25-7b`](recipes/sft-qwen25-7b)           | Full SFT   | Qwen2.5-7B-Instruct     | 96 GB     | 2,800   | ~38 min |
| [`recipes/dpo-llama3-8b`](recipes/dpo-llama3-8b)           | DPO        | Llama-3.1-8B-Instruct   | 52 GB     | 1,950   | ~45 min |
| [`recipes/grpo-qwen25-7b`](recipes/grpo-qwen25-7b)         | GRPO       | Qwen2.5-7B-Instruct     | 78 GB     | 1,200   | varies  |

> Numbers are skeleton placeholders — real measurements land in `BENCHMARKS.md` once each recipe is fully validated on hardware.

---

## Quick start

```bash
git clone https://github.com/ClawlyCrz/rocm-finetune-cookbook
cd rocm-finetune-cookbook/recipes/lora-llama3-8b

# 1) verify ROCm
rocm-smi

# 2) install (creates .venv, installs pinned versions)
bash setup.sh

# 3) train
bash run.sh
```

That's it. Output checkpoints land in `./out/`, training metrics in `./out/metrics.json`.

---

## Repo layout

```
rocm-finetune-cookbook/
├── recipes/
│   ├── lora-llama3-8b/
│   │   ├── README.md           ← what this recipe does
│   │   ├── setup.sh            ← one-shot install
│   │   ├── run.sh              ← one-shot train
│   │   ├── train.py            ← actual training script
│   │   ├── config.yaml         ← all hyperparams
│   │   ├── requirements.txt    ← pinned deps
│   │   └── data/prep.py        ← dataset prep + checksum
│   ├── qlora-llama3-70b/
│   ├── sft-qwen25-7b/
│   ├── dpo-llama3-8b/
│   └── grpo-qwen25-7b/
├── shared/
│   ├── rocm-base.Dockerfile    ← reference container
│   └── seeds.md                ← seed strategy notes
├── BENCHMARKS.md               ← measured numbers (peak VRAM, tok/s, total time)
└── ROCM_NOTES.md               ← ROCm-specific gotchas (FA-2, bnb alt, etc.)
```

---

## ROCm-specific gotchas

A short, opinionated list of things that bite you on MI300X but don't on CUDA. See [`ROCM_NOTES.md`](ROCM_NOTES.md) for the full version.

- **`bitsandbytes` doesn't work** out of the box. For QLoRA, use `bitsandbytes-rocm` fork or fall back to `optimum-quanto`.
- **FlashAttention-2** needs the ROCm fork (`flash-attn-rocm`). Ships pre-built wheels for ROCm 6.2+.
- **`torch.compile`** works but model-specific. Some Llama variants regress 5-10% under compile on ROCm 6.2 — benchmark with and without before committing.
- **DeepSpeed ZeRO-3** works but tuning `bucket_size` matters more than on CUDA. Recipe in `recipes/qlora-llama3-70b` ships a working config.
- **`trl` is current** as of 2026 — both DPO and GRPO trainers run unmodified on ROCm.

---

## Roadmap

- [x] LoRA Llama-3.1-8B
- [x] QLoRA Llama-3.1-70B
- [x] SFT Qwen2.5-7B
- [x] DPO Llama-3.1-8B
- [x] GRPO Qwen2.5-7B
- [ ] Vision-language: LoRA on Qwen2-VL-7B
- [ ] Multi-GPU TP=2 on MI300X (Llama-3.1-405B INT4)
- [ ] Speculative-decoding fine-tune (EAGLE training)
- [ ] Full SFT 70B on single MI300X (192 GB lets us)
- [ ] Indonesian instruction-following eval bundle

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

> *"If a result can't be reproduced, it shouldn't be published. If it takes more than ten minutes to set up, the recipe needs work."*

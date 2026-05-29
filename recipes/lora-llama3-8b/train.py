"""LoRA training script — Llama-3.1-8B on MI300X."""
import json
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer


def load_config(path: str = "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    cfg = load_config()
    print(f"[recipe] base model  : {cfg['model']['base']}")
    print(f"[recipe] dataset     : {cfg['dataset']['name']}")
    print(f"[recipe] LoRA rank   : {cfg['lora']['r']}")

    # ── tokenizer + model ───────────────────────────────────────
    tok = AutoTokenizer.from_pretrained(cfg["model"]["base"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["base"],
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["training"]["attn_implementation"],
        device_map="auto",
    )
    model.config.use_cache = False

    # ── LoRA wrap ───────────────────────────────────────────────
    peft_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
        bias="none",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    # ── data ────────────────────────────────────────────────────
    ds = load_dataset(cfg["dataset"]["name"], split=cfg["dataset"]["split"])
    if cfg["dataset"]["max_samples"]:
        ds = ds.shuffle(seed=cfg["training"]["seed"]).select(
            range(cfg["dataset"]["max_samples"])
        )

    def fmt(example):
        instr = example.get("instruction", "")
        inp = example.get("input", "")
        out = example.get("output", "")
        prompt = f"### Instruction:\n{instr}\n\n"
        if inp:
            prompt += f"### Input:\n{inp}\n\n"
        prompt += f"### Response:\n{out}"
        return {"text": prompt}

    ds = ds.map(fmt, remove_columns=ds.column_names)

    # ── training args ───────────────────────────────────────────
    args = TrainingArguments(
        output_dir=cfg["training"]["output_dir"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        learning_rate=cfg["training"]["learning_rate"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        optim=cfg["training"]["optim"],
        bf16=cfg["training"]["bf16"],
        logging_steps=cfg["training"]["logging_steps"],
        save_strategy=cfg["training"]["save_strategy"],
        seed=cfg["training"]["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        args=args,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=cfg["dataset"]["max_seq_length"],
        packing=True,
    )

    # ── train ───────────────────────────────────────────────────
    t0 = time.time()
    train_out = trainer.train()
    elapsed = time.time() - t0

    # ── peak VRAM ───────────────────────────────────────────────
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0

    metrics = {
        "elapsed_seconds": round(elapsed, 1),
        "peak_vram_gb": round(peak_gb, 2),
        "train_samples": len(ds),
        "samples_per_second": round(len(ds) / elapsed, 2) if elapsed > 0 else 0,
        "final_loss": train_out.metrics.get("train_loss"),
    }
    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

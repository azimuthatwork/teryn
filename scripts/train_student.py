#!/usr/bin/env python3
"""
LoRA fine-tune of a small Thai-capable student model (Phase 1, task 1.5).

Intended to run on Kaggle free tier (2x NVIDIA T4, ~30 h/week, $0).
Students target 500M–1.5B parameters; LoRA adapters are trained so base-model
general Thai ability is preserved while adapters specialize on Thai text
plus teacher-distillation data.

Training data (both optional):
  --corpus  data/thai_corpus/train.jsonl       (task 1.2 output: {"text": ..., "source": ...})
  --distill-data training_data.jsonl            (task 1.9 output: {"prompt": ..., "response": ...})

Usage (Kaggle notebook):
    pip install torch transformers accelerate peft
    python scripts/train_student.py \
        --base-model Qwen/Qwen2.5-1.5B \
        --corpus /kaggle/input/thai_corpus/train.jsonl \
        --distill-data /kaggle/input/teacher_data/training_data.jsonl \
        --output-dir /kaggle/working/student_lora \
        --epochs 1 --merge

Requirements:
    pip install torch transformers accelerate peft datasets

Resume-on-interruption:
    Re-run the same command with --resume-from-checkpoint:
    python scripts/train_student.py \
        --base-model Qwen/Qwen2.5-1.5B \
        --corpus /kaggle/input/thai_corpus/train.jsonl \
        --output-dir /kaggle/working/student_lora \
        --resume-from-checkpoint \
        --epochs 1 --merge

    Trainer will find the latest checkpoint-* directory inside
    <output-dir>/<ckpt-dir>/ and continue from that global step.
"""

import argparse
import json
import math
import os
import random
import sys
import time

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        LoraConfig = None
        get_peft_model = None
except ImportError as exc:
    print("torch/transformers/peft required: pip install torch transformers accelerate peft")
    raise


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path):
    """Read one JSON object per line."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_texts(corpus_rows, distill_rows):
    """Build a list of plain-text strings from corpus + distillation rows."""
    texts = []
    for row in corpus_rows:
        text = row.get("text", "").strip()
        if text:
            texts.append(text)
    # Distillation pairs: format as instruction/response blocks.
    for row in distill_rows:
        prompt = (row.get("prompt") or "").strip()
        response = (row.get("response") or "").strip()
        if prompt and response:
            texts.append(f"{prompt}\n\n{response}")
        elif response:
            texts.append(response)
        elif prompt:
            texts.append(prompt)
    return texts


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.examples = []
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding=False,
                return_attention_mask=False,
            )
            self.examples.append({"input_ids": enc["input_ids"], "labels": enc["input_ids"].copy()})

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_latest_checkpoint(output_dir: str) -> str | None:
    """Look for Trainer checkpoint directories inside output_dir.

    Trainer creates directories like: checkpoint-<global_step>.
    Returns the path of the newest one, or None if none exist.
    """
    if not os.path.isdir(output_dir):
        return None
    ckpts = [
        d for d in os.listdir(output_dir)
        if os.path.isdir(os.path.join(output_dir, d)) and d.startswith("checkpoint-")
    ]
    if not ckpts:
        return None

    def step_num(name: str) -> int:
        try:
            return int(name.split("-")[1])
        except Exception:
            return -1

    ckpts.sort(key=step_num)
    return os.path.join(output_dir, ckpts[-1])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune a small Thai-capable student model (Phase 1 task 1.5)."
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B",
        help="Base HF model id (default Qwen/Qwen2.5-1.5B; ~1.5B params, multilingual incl. Thai).",
    )
    parser.add_argument(
        "--corpus",
        default="data/thai_corpus/train.jsonl",
        help="Thai corpus JSONL (task 1.2 output).",
    )
    parser.add_argument(
        "--distill-data",
        default="training_data.jsonl",
        help="Teacher-distillation JSONL (task 1.9 output).",
    )
    parser.add_argument(
        "--output-dir",
        default="student_lora",
        help="Directory to write adapters (and merged model if --merge).",
    )
    parser.add_argument(
        "--ckpt-dir",
        default="checkpoints",
        help="Subdirectory within output-dir to store Trainer checkpoints.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        action="store_true",
        help="If set, Trainer resumes from the latest checkpoint found under "
             "--output-dir / --ckpt-dir (if any).",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Cap number of samples loaded from EACH source (for quick tests).")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--merge", action="store_true",
                        help="Merge LoRA adapters into base weights and save full model for export.")
    return parser.parse_args()


def train(args) -> str:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ------------------------------------------------------------------
    # Load corpus / distillation data
    # ------------------------------------------------------------------
    corpus_rows = []
    distill_rows = []
    if args.corpus and os.path.exists(args.corpus):
        corpus_rows = load_jsonl(args.corpus)
        print(f"Corpus rows: {len(corpus_rows):,}")
    else:
        print(f"Corpus file not found: {args.corpus} (skipping)")
    if args.distill_data and os.path.exists(args.distill_data):
        distill_rows = load_jsonl(args.distill_data)
        print(f"Distillation rows: {len(distill_rows):,}")
    else:
        print(f"Distillation file not found: {args.distill_data} (skipping)")

    texts = build_texts(corpus_rows, distill_rows)
    if not texts:
        raise SystemExit("No training data found. Provide --corpus and/or --distill-data.")
    random.shuffle(texts)
    if args.max_samples:
        texts = texts[: args.max_samples]
    print(f"Training samples after shuffle/cap: {len(texts):,}")

    # ------------------------------------------------------------------
    # Load base model + LoRA
    # ------------------------------------------------------------------
    print(f"Loading base model {args.base_model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    print("Base model loaded on GPU.")

    if LoraConfig is None:
        raise SystemExit("peft is required for LoRA fine-tuning: pip install peft")

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Prepare train / validation datasets
    # ------------------------------------------------------------------
    val_ratio = 0.05
    n_val = int(len(texts) * val_ratio)
    train_texts = texts[n_val:]
    val_texts = texts[:n_val]
    train_ds = TextDataset(train_texts, tokenizer, args.max_length)
    val_ds = TextDataset(val_texts, tokenizer, args.max_length) if n_val > 0 else None
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ------------------------------------------------------------------
    # Resume logic: find latest checkpoint under output_dir / ckpt_dir
    # ------------------------------------------------------------------
    ckpt_dir = os.path.join(args.output_dir, args.ckpt_dir)
    resume_checkpoint = None
    if args.resume_from_checkpoint:
        cp = find_latest_checkpoint(ckpt_dir)
        if cp:
            resume_checkpoint = cp
            print(f"Resuming from checkpoint: {cp}")
        else:
            print("No checkpoint found; starting fresh.")

    os.makedirs(ckpt_dir, exist_ok=True)

    # Re-seed deterministically so resumed runs stay reproducible
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        fp16=True,
        logging_steps=50,
        save_steps=500,
        save_total_limit=3,
        warmup_ratio=0.05,
        evaluation_strategy="steps" if val_ds is not None else "no",
        eval_steps=500 if val_ds is not None else None,
        report_to="none",
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # ------------------------------------------------------------------
    # Post-training: save LoRA adapters + optional merge
    # ------------------------------------------------------------------
    out = args.output_dir
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"LoRA adapters saved to {out}")

    if args.merge:
        print("Merging LoRA adapters into base weights ...")
        merged = model.merge_and_unload()
        merged_dir = os.path.join(out, "merged")
        os.makedirs(merged_dir, exist_ok=True)
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged model saved to {merged_dir}")
        return merged_dir
    return out


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Generate synthetic Thai training data using the teacher model
iapp/OpenThai2.2-Qwen4-35b-a3b (Qwen4-35B-A3B MoE, Apache-2.0) for
knowledge distillation of the ternary student model.

Designed to run on Kaggle GPU (Kaggle Notebook: Settings > Accelerator > GPU).
Also saves the teacher model checkpoint so it can be downloaded later.

Usage (Kaggle notebook):
    !python generate_teacher_data.py --output-dir /kaggle/working/teacher_data

Requirements:
    pip install torch transformers huggingface_hub

Outputs inside --output-dir:
    - training_data.jsonl     one JSON object per line: {"prompt": ..., "response": ...}
    - teacher_model/          saved teacher checkpoint (skip with --skip-save-model)
    - metadata.json           generation metadata
"""

import argparse
import json
import os
import sys

import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError as exc:
    print("transformers/torch is required: pip install torch transformers huggingface_hub")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Prompt templates used to ask the teacher model to produce Thai data.
# Includes general Thai content PLUS use-case-specific prompts for:
#   - Thai SME (customer service, business, legal, marketing)
#   - Everyday coding tasks (explain, write, debug code)
# These ensure the distilled student performs well on agentic tasks for those domains.
# ---------------------------------------------------------------------------
_PROMPT_TEMPLATES = [
    "Write a short Thai poem about {topic}.",
    "Explain in Thai: {topic}.",
    "Summarize in Thai: {topic}.",
    "Translate to Thai: {topic}.",
]

_THAI_SME_TEMPLATES = [
    "Write a Thai customer-service reply to {topic}.",
    "Write a short Thai business announcement about {topic}.",
    "Explain in Thai how a small business should handle {topic}.",
    "Write a simple Thai contract clause for {topic}.",
]

_CODING_TEMPLATES = [
    "Explain this Python code in Thai: {topic}.",
    "Write a Python function to {topic}.",
    "Fix this Python code in Thai: {topic}.",
    "Convert this code to Thai comments: {topic}.",
]

_THAI_SME_TOPICS = [
    "การคืนสินค้า", "ใบเสร็จรับเงิน", "ภาษีมูลค่าเพิ่ม", "การจ้างพนักงาน",
    "สัญญาเช่า", "การตลาดออนไลน์", "การจัดส่งสินค้า", "การรับประกันสินค้า",
]

_CODING_TOPICS = [
    "read a CSV file", "calculate total price", "validate an email",
    "sort a list of numbers", "parse JSON", "remove duplicates from a list",
    "check a palindrome", "reverse a string",
]

_TOPICS = [
    "ความรัก", "ธรรมชาติ", "อาหารไทย", "การท่องเที่ยว", "ประวัติศาสตร์ไทย",
    "ศิลปะวัฒนธรรม", "เทคโนโลยี", "สุขภาพ", "การศึกษา", "เศรษฐกิจ",
]


def build_prompts(num_samples: int) -> list[str]:
    """Build `num_samples` Thai instruction prompts using SME, coding, and general templates."""
    prompts = []
    # We'll generate a mix of the different prompt types
    all_templates = _PROMPT_TEMPLATES + _THAI_SME_TEMPLATES + _CODING_TEMPLATES
    # Use each template roughly equally, rotating through topics
    for i in range(num_samples):
        t_idx = i % len(_PROMPT_TEMPLATES)
        topic = _TOPICS[i % len(_TOPICS)]
        prompts.append(_PROMPT_TEMPLATES[t_idx].format(topic=topic))
    # Now add SME and coding prompts interspersed
    for i in range(num_samples):
        t_idx = len(_PROMPT_TEMPLATES) + i % len(_THAI_SME_TEMPLATES)
        prompts.append(_THAI_SME_TEMPLATES[i % len(_THAI_SME_TEMPLATES)].format(topic=_THAI_SME_TOPICS[i % len(_THAI_SME_TOPICS)]))
    for i in range(num_samples):
        t_idx = len(_PROMPT_TEMPLATES) + len(_THAI_SME_TEMPLATES) + i % len(_CODING_TEMPLATES)
        prompts.append(_CODING_TEMPLATES[i % len(_CODING_TEMPLATES)].format(topic=_CODING_TOPICS[i % len(_CODING_TOPICS)]))
    return prompts


def load_model(model_id: str, quantization: str = "4bit"):
    """Load the teacher model and tokenizer from Hugging Face Hub."""
    quant_cfg = None
    if quantization == "4bit":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        quantization_config=quant_cfg,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )
    return model, tokenizer


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 64) -> str:
    """Generate a single completion for `prompt`; return only the continuation."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    full = tokenizer.decode(out[0], skip_special_tokens=True)
    # Strip the prompt prefix so we only keep the teacher's continuation.
    response = full[len(prompt):].strip()
    return response


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Thai training data from the teacher model."
    )
    parser.add_argument(
        "--model-id",
        default="iapp/OpenThai2.2-Qwen4-35b-a3b",
        help="Hugging Face model id of the teacher model.",
    )
    parser.add_argument(
        "--output-dir",
        default="/kaggle/working/teacher_data",
        help="Directory to write training data and checkpoint into.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50,
        help="Number of synthetic training samples to generate.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Max new tokens per generated sample.",
    )
    parser.add_argument(
        "--skip-save-model",
        action="store_true",
        help="Skip saving the teacher model checkpoint.",
    )
    parser.add_argument(
        "--quantization",
        choices=["fp16", "4bit"],
        default="4bit",
        help="Model quantization for loading (default: 4bit to fit a 24 GB GPU).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading teacher model {args.model_id} ...")
    model, tokenizer = load_model(args.model_id, quantization=args.quantization)
    print(f"Model loaded on device: {model.device}")

    prompts = build_prompts(args.num_samples)

    rows = []
    for i, prompt in enumerate(prompts, 1):
        print(f"Generating {i}/{args.num_samples} ...")
        response = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
        )
        rows.append({"prompt": prompt, "response": response})

    dataset_path = os.path.join(args.output_dir, "training_data.jsonl")
    with open(dataset_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "model_id": args.model_id,
        "num_samples": len(rows),
        "max_new_tokens": args.max_new_tokens,
        "dataset_path": dataset_path,
    }
    with open(os.path.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    print(f"Dataset written to: {dataset_path} ({len(rows)} samples)")

    if not args.skip_save_model:
        ckpt_dir = os.path.join(args.output_dir, "teacher_model")
        print(f"Saving teacher checkpoint to {ckpt_dir} ...")
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        print("Checkpoint saved.")
    else:
        print("Skipped saving teacher checkpoint (--skip-save-model).")

    print("Done.")


if __name__ == "__main__":
    main()

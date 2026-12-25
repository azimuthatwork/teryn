#!/usr/bin/env python3
"""
Quality evaluation for the trained ternary student model.

Evaluates the model on two use cases:
1. Thai SME (Small Medium Enterprise) - customer service, business, legal
2. Everyday coding tasks - code explanation, generation, debugging

Works against the trained HF model directory (before ternary export).
Reports qualitative outputs so the user can judge whether the model is
good enough for the target use cases.
"""

import argparse
import json
import sys

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as exc:
    print("torch/transformers required: pip install torch transformers")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Test prompts for the two target use cases
# ---------------------------------------------------------------------------

THAI_SME_PROMPTS = [
    # Customer service
    {
        "category": "SME/customer-service",
        "prompt": "ลูกค้าต้องการคืนสินค้า แต่ทำใบเสร็จหาย จะต้องทำอย่างไร?",
    },
    {
        "category": "SME/customer-service",
        "prompt": "เขียนข้อความตอบลูกค้าที่บอกว่าสินค้าชำรุด โดยเป็นภาษาไทยที่สุภาพ",
    },
    # Business announcements
    {
        "category": "SME/business",
        "prompt": "เขียนประกาศสั้น ๆ ภาษาไทยแจ้งลูกค้าว่าร้านปิดทำการในวันอาทิตย์นี้",
    },
    # Legal-ish / contract
    {
        "category": "SME/contract",
        "prompt": "เขียนข้อความสัญญาเช่าอพาร์ตเมนต์สั้น ๆ เป็นภาษาไทย รวมค่าเช่าและเงินประกัน",
    },
    # Marketing
    {
        "category": "SME/marketing",
        "prompt": "เขียนข้อความโฆษณาร้านกาแฟสั้น ๆ ภาษาไทย ดึงดูดลูกค้าวัยทำงาน",
    },
]

CODING_PROMPTS = [
    # Explain code
    {
        "category": "coding/explain",
        "prompt": "อธิบายโค้ด Python นี้เป็นภาษาไทย: def add(a, b): return a + b",
    },
    # Write function
    {
        "category": "coding/write",
        "prompt": "เขียนฟังก์ชัน Python สำหรับคำนวณราคาสินค้าหลังหักภาษีแล้ว",
    },
    # Debug
    {
        "category": "coding/debug",
        "prompt": "แก้ไขโค้ด Python นี้เป็นภาษาไทย: for i in range(5) print(i)",
    },
    # Code comments
    {
        "category": "coding/comments",
        "prompt": "แปลงโค้ดนี้ให้มีคำอธิบายเป็นภาษาไทย: import json; data = json.loads('{}')",
    },
    # File handling
    {
        "category": "coding/write",
        "prompt": "เขียนฟังก์ชัน Python อ่านไฟล์ CSV แล้วคืนค่าเป็นลิสต์ของข้อมูล",
    },
]


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 96) -> str:
    """Generate a single completion for prompt; return only the continuation."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    full = tokenizer.decode(out[0], skip_special_tokens=True)
    return full[len(prompt):].strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate trained Thai student model on Thai SME + coding tasks."
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="Path to fine-tuned model directory (e.g. student_lora/merged).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=96,
        help="Max new tokens per generation.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional JSONL output path to write results.",
    )
    args = parser.parse_args()

    print(f"Loading model from {args.model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    all_prompts = THAI_SME_PROMPTS + CODING_PROMPTS
    results = []

    for item in all_prompts:
        prompt = item["prompt"]
        category = item["category"]
        print(f"\n[{category}] Prompt: {prompt}")
        try:
            response = generate(model, tokenizer, prompt, args.max_new_tokens)
            print(f"Response: {response[:200]}")
        except Exception as exc:
            response = f"<ERROR: {exc}>"
            print(f"Generation failed: {exc}")

        results.append(
            {
                "category": category,
                "prompt": prompt,
                "response": response,
            }
        )

    # Write optional output file
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nResults written to {args.out}")

    print("\nQuality assessment:")
    print("  Read each response above and judge whether the model:")
    print("  - Responds in Thai for Thai-language prompts")
    print("  - Understands SME/business context for SME prompts")
    print("  - Produces plausible Python code for coding prompts")
    print("If responses are coherent and on-topic, the model quality is sufficient "
          "for Phase 1. If not, consider more training data or fewer quantization steps.")


if __name__ == "__main__":
    main()

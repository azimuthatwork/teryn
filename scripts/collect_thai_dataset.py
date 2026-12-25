#!/usr/bin/env python3
"""
Collect and preprocess Thai corpora for Ternary Engine Phase 1 (task 1.2).

Sources (Hugging Face Hub):
  - iapp/AIEAT                            OpenThai 2.0 training data (gated; needs HF_TOKEN)
  - pythainlp/thai_wikipedia_clean_20230101   Thai Wikipedia plain text
  - iapp/iapp_wiki_qa_squad               Thai QA over Wikipedia (SQuAD format)
  - iapp/rag_thai_laws                    Cleaned Thai law texts
  - iapp/openthaeval                      Thai eval benchmark (test split only)
  - iapp/OpenThai-LangTest-v1             Thai/English language test (test split only)

Pipeline:
  1. Download each source with `datasets`.
  2. Extract text fields from every string column / SQuAD-style fields.
  3. Clean: strip, collapse whitespace, drop empty/short/non-Thai rows.
  4. Dedup exact rows (sha1).
  5. Split into train / validation / test (eval sources go fully into test).
  6. Write JSONL files + manifest.json (provenance, counts).

Outputs (inside --output-dir):
  train.jsonl  validation.jsonl  test.jsonl  manifest.json

Usage (local):
    python scripts/collect_thai_dataset.py --output-dir data/thai_corpus

Usage (Kaggle notebook):
    !python scripts/collect_thai_dataset.py --output-dir /kaggle/working/thai_corpus

Requirements:
    pip install datasets huggingface_hub tqdm

Notes:
  - iapp/AIEAT is gated: set HF_TOKEN (Settings > Access Tokens on huggingface.co).
  - Run with --list-sources to see the plan, --sources to pick a subset.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

try:
    from datasets import Dataset, DatasetDict, load_dataset
except ImportError:
    print("datasets is required: pip install datasets huggingface_hub tqdm")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Source registry
# ---------------------------------------------------------------------------

SOURCES = [
    {
        "repo_id": "iapp/AIEAT",
        "name": "OpenThai 2.0 training data (iApp/AIEAT)",
        "role": "train",
        "config": None,
        "split": "train",
        "text_columns": None,
        "requires_auth": True,
    },
    {
        "repo_id": "pythainlp/thai_wikipedia_clean_20230101",
        "name": "Thai Wikipedia (pythainlp clean dump 2023-01-01)",
        "role": "train",
        "config": None,
        "split": "train",
        "text_columns": None,
        "requires_auth": False,
    },
    {
        "repo_id": "iapp/iapp_wiki_qa_squad",
        "name": "Thai Wikipedia QA (SQuAD format)",
        "role": "train",
        "config": None,
        "split": None,
        "text_columns": ["context", "question", "answers"],
        "requires_auth": False,
    },
    {
        "repo_id": "iapp/rag_thai_laws",
        "name": "Thai law texts (Office of the Council of State)",
        "role": "train",
        "config": None,
        "split": None,
        "text_columns": None,
        "requires_auth": False,
    },
    {
        "repo_id": "iapp/OpenThai-LangTest-v1",
        "name": "OpenThai LangTest v1 (Thai/English language test)",
        "role": "eval",
        "config": None,
        "split": None,
        "text_columns": None,
        "requires_auth": False,
    },
]

# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_MIN_LEN = 16
_MAX_LEN = 100_000
_THAI_MIN_RATIO = 0.05


def is_thai_char(c: str) -> bool:
    return "\u0e01" <= c <= "\u0e5b"


def thai_ratio(text: str) -> float:
    if not text:
        return 0.0
    thai = sum(1 for c in text if is_thai_char(c))
    return thai / len(text)


def clean_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def keep_row(text: str) -> bool:
    if len(text) < _MIN_LEN or len(text) > _MAX_LEN:
        return False
    return thai_ratio(text) >= _THAI_MIN_RATIO


def row_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _strings_from_value(val):
    """Yield every readable string nested in a str/list/dict value."""
    if isinstance(val, str):
        if val.strip():
            yield val.strip()
    elif isinstance(val, list):
        for item in val:
            yield from _strings_from_value(item)
    elif isinstance(val, dict):
        for v in val.values():
            yield from _strings_from_value(v)


def string_columns(ds) -> list:
    """Column names holding string values in a datasets.Dataset."""
    if isinstance(ds, DatasetDict):
        return []  # caller should iterate splits manually
    feats = ds.features
    cols = []
    for name, feat in feats.items():
        t = str(getattr(feat, "dtype", feat))
        if "string" in t or t == "Value('string')":
            cols.append(name)
    return cols


def _extract_from_row_dict(row: dict, preferred_columns):
    parts = []
    for col in preferred_columns:
        val = row.get(col)
        if val is None:
            continue
        parts.extend(_strings_from_value(val))
    return parts


def extract_texts(ds, preferred_columns=None):
    """Yield one text string per dataset row (joined string fields)."""

    if isinstance(ds, DatasetDict):
        for split_name in ds.keys():
            yield from extract_texts(ds[split_name], preferred_columns)
        return

    columns = preferred_columns or string_columns(ds)
    if not columns:
        first = ds[0] if len(ds) else {}
        if isinstance(first, dict):
            columns = list(first.keys())
        else:
            return

    for row in ds:
        parts = _extract_from_row_dict(row, columns)
        if parts:
            yield "\n".join(parts)


# ---------------------------------------------------------------------------
# Main collection pipeline
# ---------------------------------------------------------------------------

def collect_source(src, verbose=True):
    t0 = time.time()
    repo_id = src["repo_id"]
    if src.get("requires_auth") and not os.environ.get("HF_TOKEN"):
        return None, "skipped (gated dataset; set HF_TOKEN)"
    try:
        ds = load_dataset(repo_id, src.get("config"), split=src.get("split"))
    except Exception as exc:
        return None, f"skipped ({type(exc).__name__}: {str(exc)[:200]})"

    seen = set()
    cleaned = []
    raw = 0
    for text in extract_texts(ds, src.get("text_columns")):
        raw += 1
        text = clean_text(text)
        if not keep_row(text):
            continue
        h = row_hash(text)
        if h in seen:
            continue
        seen.add(h)
        cleaned.append(text)

    stats = {
        "repo_id": repo_id,
        "rows_raw": raw,
        "rows_kept": len(cleaned),
        "seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"  {repo_id}: kept {stats['rows_kept']:,} / {raw:,} rows in {stats['seconds']}s")
    return cleaned, stats


def write_jsonl(path, rows, source_by_row=None):
    with open(path, "w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            rec = {"text": row}
            if source_by_row is not None:
                rec["source"] = source_by_row[i]
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and preprocess Thai corpora (Phase 1, task 1.2)."
    )
    parser.add_argument(
        "--output-dir",
        default="data/thai_corpus",
        help="Output directory (default: data/thai_corpus).",
    )
    parser.add_argument(
        "--sources",
        default=None,
        help="Comma-separated repo ids to include (default: all registered sources).",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List registered sources and exit.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Validation fraction carved out of the train pool (default 0.05).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Shuffle seed for the train/val split.",
    )
    args = parser.parse_args()

    if args.list_sources:
        for s in SOURCES:
            tag = "eval->test" if s["role"] == "eval" else "train"
            auth = " [gated: HF_TOKEN]" if s.get("requires_auth") else ""
            print(f"  {s['repo_id']:<45} {tag}{auth}")
        return

    selected = SOURCES
    if args.sources:
        wanted = [x.strip() for x in args.sources.split(",")]
        selected = [s for s in SOURCES if s["repo_id"] in wanted]
        missing = set(wanted) - {s["repo_id"] for s in selected}
        if missing:
            print(f"warning: unknown sources ignored: {missing}")

    os.makedirs(args.output_dir, exist_ok=True)

    train_pool = []
    train_sources = []
    test_pool = []
    test_sources = []
    manifest_sources = []

    for src in selected:
        print(f"Collecting {src['repo_id']} ({src['name']}) ...")
        texts, stats = collect_source(src)
        if texts is None:
            print(f"  {stats}")
            manifest_sources.append({**src, "status": stats})
            continue
        manifest_sources.append({**src, "status": "ok", **stats})
        if src["role"] == "train":
            train_pool.extend(texts)
            train_sources.extend([src["repo_id"]] * len(texts))
        else:
            test_pool.extend(texts)
            test_sources.extend([src["repo_id"]] * len(texts))

    # Shuffle train pool deterministically, then carve validation.
    import random
    random.Random(args.seed).shuffle(train_pool)
    # Re-shuffle sources in the same order — keep parallel alignment by index
    import numpy as np
    # Actually simpler: just shuffle indices
    idx = list(range(len(train_pool)))
    random.Random(args.seed).shuffle(idx)
    train_rows = [train_pool[i] for i in idx]
    train_srcs = [train_sources[i] for i in idx]
    n_val = int(len(train_rows) * args.val_ratio)
    val_rows = train_rows[:n_val]
    val_srcs = train_srcs[:n_val]
    train_rows_final = train_rows[n_val:]
    train_srcs_final = train_srcs[n_val:]

    write_jsonl(os.path.join(args.output_dir, "train.jsonl"), train_rows_final, train_srcs_final)
    write_jsonl(os.path.join(args.output_dir, "validation.jsonl"), val_rows, val_srcs)
    write_jsonl(os.path.join(args.output_dir, "test.jsonl"), test_pool, test_sources)

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "counts": {
            "train": len(train_rows_final),
            "validation": len(val_rows),
            "test": len(test_pool),
        },
        "sources": manifest_sources,
        "cleaning": {
            "min_len": _MIN_LEN,
            "max_len": _MAX_LEN,
            "thai_min_ratio": _THAI_MIN_RATIO,
            "dedup": "sha1 exact-match",
        },
    }
    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    print()
    print(f"train      : {len(train_rows_final):,} rows")
    print(f"validation : {len(val_rows):,} rows")
    print(f"test       : {len(test_pool):,} rows")
    print(f"manifest   : {os.path.join(args.output_dir, 'manifest.json')}")
    print("Done.")


if __name__ == "__main__":
    main()
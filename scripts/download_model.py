#!/usr/bin/env python3
"""
Easy way to download a model (or dataset) from the Hugging Face Hub.

Examples:

    # Download the teacher model used in this project:
    python download_model.py iapp/OpenThai2.2-Qwen4-35b-a3b --local-dir models/teacher

    # Download the student model after it has been uploaded:
    python download_model.py <your-org>/<your-student-model> --local-dir models/student

Requires:
    pip install huggingface_hub
"""

import argparse
import sys

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print("huggingface_hub is required: pip install huggingface_hub")
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a model repository from the Hugging Face Hub."
    )
    parser.add_argument(
        "model_id",
        nargs="?",
        default="iapp/OpenThai2.2-Qwen4-35b-a3b",
        help="Hugging Face repo id (default: the project teacher model).",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Local directory to download into (default: the HF cache location).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional revision (branch/tag/commit) to download.",
    )
    args = parser.parse_args()

    kwargs = {}
    if args.local_dir:
        kwargs["local_dir"] = args.local_dir
    if args.revision:
        kwargs["revision"] = args.revision

    print(f"Downloading {args.model_id} ...")
    path = snapshot_download(repo_id=args.model_id, **kwargs)
    print(f"Model downloaded to: {path}")


if __name__ == "__main__":
    main()

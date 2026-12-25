#!/usr/bin/env python3
"""
Export a fine-tuned Thai student model to:
  - the Ternary Engine model file format (2-bit ternary weights, "TERN" magic), or
  - an int8 comparison artifact (.npz with per-row scales).

Phase 1 tasks 1.5 / 1.7.

The binary layout mirrors `crates/ternary-model/src/lib.rs` (ModelFile::save/load):

    [4 bytes "TERN"][u32 LE version=1]
    [u32 LE header_size][header JSON]
    [u32 LE layers_size][layers JSON]
    [packed ternary weight data: 4 weights per byte, LSB first]

Ternary packing: MinusOne=0b00, Zero=0b01, PlusOne=0b10 (padded with Zero).

Usage (real model):
    python scripts/export_ternary.py --model models/student_merged \
        --out models/student.ternary.bin --format ternary

    python scripts/export_ternary.py --model models/student_merged \
        --out models/student.int8.npz --format int8

Self-test (no model needed, verifies format round-trip):
    python scripts/export_ternary.py --self-test
"""

import argparse
import json
import os
import struct
import sys
import tempfile

import numpy as np

MAGIC = b"TERN"
VERSION = 1


# ---------------------------------------------------------------------------
# Quantization + packing
# ---------------------------------------------------------------------------

def quantize_ternary(w: np.ndarray):
    """Per-row ternary quantization: q = clip(round(w / mean(|w_row|)), -1, 1)."""
    w = w.astype(np.float32)
    scale = np.mean(np.abs(w), axis=1, keepdims=True) + 1e-8
    q = np.clip(np.rint(w / scale), -1, 1).astype(np.int8)
    return q, scale.squeeze(-1).astype(np.float32)


def pack_ternary(q: np.ndarray) -> bytes:
    """Pack flat ternary values (-1/0/1) 4 per byte, LSB first."""
    flat = q.ravel().astype(np.int8)
    rem = (-len(flat)) % 4
    if rem:
        flat = np.concatenate([flat, np.zeros(rem, dtype=np.int8)])  # pad with Zero
    bits = np.where(flat == -1, 0, np.where(flat == 0, 1, 2)).astype(np.uint8)
    b = bits.reshape(-1, 4)
    packed = (b[:, 0] | (b[:, 1] << 2) | (b[:, 2] << 4) | (b[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes()


def unpack_ternary(data: bytes, count: int) -> np.ndarray:
    """Inverse of pack_ternary; returns `count` values in {-1, 0, 1}."""
    arr = np.frombuffer(data, dtype=np.uint8)
    bits = np.stack(
        [(arr >> 0) & 3, (arr >> 2) & 3, (arr >> 4) & 3, (arr >> 6) & 3], axis=1
    ).ravel()
    vals = np.where(bits == 0, -1, np.where(bits == 1, 0, np.where(bits == 2, 1, 0)))
    return vals[:count].astype(np.int8)


def quantize_int8(w: np.ndarray):
    """Per-row symmetric int8 quantization."""
    w = w.astype(np.float32)
    scale = np.max(np.abs(w), axis=1, keepdims=True) / 127.0 + 1e-8
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale.squeeze(-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Layer mapping (HF parameter name -> Rust LayerType variant + clean name)
# ---------------------------------------------------------------------------

def map_layer(name: str):
    """Return (layer_type, clean_name) matching the Rust LayerType enum."""
    n = name.lower()
    if "embed_tokens" in n:
        return "Embedding", "embedding"
    if "q_proj" in n:
        return "AttentionQ", name
    if "k_proj" in n:
        return "AttentionK", name
    if "v_proj" in n:
        return "AttentionV", name
    if "o_proj" in n:
        return "AttentionO", name
    if "gate_proj" in n or "up_proj" in n:
        return "FeedForwardUp", name
    if "down_proj" in n:
        return "FeedForwardDown", name
    if "lm_head" in n:
        return "Other", "lm_head"
    return "Other", name


# ---------------------------------------------------------------------------
# Model file writing / reading (matches Rust ModelFile)
# ---------------------------------------------------------------------------

def write_model_file(path: str, header: dict, layers: list, weights: bytes) -> None:
    header_json = json.dumps(header, ensure_ascii=False).encode("utf-8")
    layers_json = json.dumps(layers, ensure_ascii=False).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", VERSION))
        fh.write(struct.pack("<I", len(header_json)))
        fh.write(header_json)
        fh.write(struct.pack("<I", len(layers_json)))
        fh.write(layers_json)
        fh.write(weights)


def read_model_file(path: str):
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != MAGIC:
            raise ValueError(f"bad magic: {magic!r}")
        version = struct.unpack("<I", fh.read(4))[0]
        header_size = struct.unpack("<I", fh.read(4))[0]
        header = json.loads(fh.read(header_size))
        layers_size = struct.unpack("<I", fh.read(4))[0]
        layers = json.loads(fh.read(layers_size))
        weights = fh.read()
    return version, header, layers, weights


def export_ternary(tensors: dict, out_path: str, header: dict, scales_out: str = None) -> dict:
    """Quantize 2D tensors to ternary and write a TERN model file.

    tensors: ordered dict name -> np.ndarray (2D).
    Returns stats dict.
    """
    layers = []
    blobs = []
    offset = 0
    scales = {}
    total_weights = 0
    for name in tensors:
        w = tensors[name]
        q, scale = quantize_ternary(w)
        packed = pack_ternary(q)
        layer_type, clean = map_layer(name)
        layers.append({
            "name": clean,
            "layer_type": layer_type,
            "shape": list(w.shape),
            "offset": offset,
            "count": int(w.size),
            "shared": False,
        })
        blobs.append(packed)
        scales[clean] = scale.tolist()
        offset += len(packed)
        total_weights += int(w.size)

    weights = b"".join(blobs)
    write_model_file(out_path, header, layers, weights)

    if scales_out:
        with open(scales_out, "w", encoding="utf-8") as fh:
            json.dump(scales, fh)

    return {
        "layers": len(layers),
        "total_weights": total_weights,
        "packed_bytes": len(weights),
        "fp16_bytes": total_weights * 2,
    }


def export_int8(tensors: dict, out_path: str) -> dict:
    """Write an int8 comparison artifact: quantized arrays + per-row scales."""
    arrays = {}
    scales = {}
    total = 0
    for name in tensors:
        w = tensors[name]
        q, s = quantize_int8(w)
        arrays[name] = q
        scales[name] = s
        total += int(w.size)
    np.savez_compressed(out_path, **arrays)
    scale_path = out_path + ".scales.json"
    with open(scale_path, "w", encoding="utf-8") as fh:
        json.dump({k: v.tolist() for k, v in scales.items()}, fh)
    return {"total_weights": total, "int8_bytes": total, "scales_file": scale_path}


# ---------------------------------------------------------------------------
# Loading a real HF model directory
# ---------------------------------------------------------------------------

def load_tensors_from_model_dir(model_dir: str):
    """Return (ordered dict of 2D float tensors, config dict)."""
    config = {}
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as fh:
            config = json.load(fh)

    safetensors_path = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(safetensors_path):
        try:
            from safetensors import safe_open
        except ImportError:
            raise SystemExit("safetensors required: pip install safetensors")
        tensors = {}
        with safe_open(safetensors_path, framework="np") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if t.ndim == 2:
                    tensors[name] = t.astype(np.float32)
        return tensors, config

    bin_path = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.exists(bin_path):
        import torch
        state = torch.load(bin_path, map_location="cpu")
        tensors = {k: v.float().numpy() for k, v in state.items() if v.ndim == 2}
        return tensors, config

    # Fallback: scan the directory for any .safetensors file
    for fname in sorted(os.listdir(model_dir)):
        if fname.endswith(".safetensors"):
            try:
                from safetensors import safe_open
            except ImportError:
                raise SystemExit("safetensors required: pip install safetensors")
            tensors = {}
            with safe_open(os.path.join(model_dir, fname), framework="np") as f:
                for name in f.keys():
                    t = f.get_tensor(name)
                    if t.ndim == 2:
                        tensors[name] = t.astype(np.float32)
            return tensors, config

    raise SystemExit(f"No model weights found in {model_dir}")


def header_from_config(tensors: dict, config: dict) -> dict:
    embed = next((v for k, v in tensors.items() if "embed_tokens" in k), None)
    vocab_size = int(config.get("vocab_size") or (embed.shape[0] if embed is not None else 0))
    embedding_dim = int(config.get("hidden_size") or (embed.shape[1] if embed is not None else 0))
    num_layers = int(config.get("num_hidden_layers") or 0)
    context_len = int(config.get("max_position_embeddings") or 4096)
    return {
        "model_type": "ternary-thai-llm",
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "num_layers": num_layers,
        "context_len": context_len,
        "zamba2_like": False,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def self_test() -> None:
    rng = np.random.default_rng(0)
    tensors = {
        "model.embed_tokens.weight": rng.normal(size=(10, 8)).astype(np.float32),
        "model.layers.0.q_proj.weight": rng.normal(size=(8, 8)).astype(np.float32),
        "model.layers.0.down_proj.weight": rng.normal(size=(8, 8)).astype(np.float32),
    }
    header = {
        "model_type": "ternary-thai-llm",
        "vocab_size": 10,
        "embedding_dim": 8,
        "num_layers": 1,
        "context_len": 16,
        "zamba2_like": False,
    }
    tmp = tempfile.mkdtemp()
    out = os.path.join(tmp, "tiny.ternary.bin")
    stats = export_ternary(tensors, out, header, scales_out=os.path.join(tmp, "scales.json"))
    version, h, layers, weights = read_model_file(out)
    assert version == VERSION
    assert h["vocab_size"] == 10 and h["embedding_dim"] == 8
    assert len(layers) == 3
    assert layers[0]["layer_type"] == "Embedding"
    assert layers[1]["layer_type"] == "AttentionQ"
    assert layers[2]["layer_type"] == "FeedForwardDown"
    # Round-trip check of packed weights for the embedding layer.
    q, _ = quantize_ternary(tensors["model.embed_tokens.weight"])
    back = unpack_ternary(weights[layers[0]["offset"]:layers[0]["offset"] + layers[0]["count"] // 4 + 1], layers[0]["count"])
    assert np.array_equal(back.reshape(q.shape), q), "ternary round-trip mismatch"
    assert stats["packed_bytes"] == sum(((l["count"] + 3) // 4) for l in layers)
    print("self-test PASSED:", stats)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Export a Thai student model (ternary/int8).")
    parser.add_argument("--model", default=None, help="HF model directory (merged student).")
    parser.add_argument("--out", default=None, help="Output file path.")
    parser.add_argument("--format", choices=["ternary", "int8"], default="ternary")
    parser.add_argument("--self-test", action="store_true", help="Run format self-test.")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.model or not args.out:
        parser.error("--model and --out are required (or use --self-test)")

    tensors, config = load_tensors_from_model_dir(args.model)
    if not tensors:
        raise SystemExit("No 2D weight tensors found.")
    print(f"Loaded {len(tensors)} 2D tensors from {args.model}")

    if args.format == "ternary":
        header = header_from_config(tensors, config)
        scales_out = args.out + ".scales.json"
        stats = export_ternary(tensors, args.out, header, scales_out=scales_out)
        print(f"Wrote ternary model file: {args.out}")
        print(f"  layers={stats['layers']} weights={stats['total_weights']:,} "
              f"packed={stats['packed_bytes']:,} bytes "
              f"(fp16 would be {stats['fp16_bytes']:,})")
        print(f"  per-row scales: {scales_out}")
    else:
        stats = export_int8(tensors, args.out)
        print(f"Wrote int8 artifact: {args.out} ({stats['int8_bytes']:,} bytes)")

    print("Done.")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Export large models (27B+) as 1-bit / 1.58-bit quantized weight shards
for CPU-only inference on 8GB machines.

Usage:
    python scripts/quantize_extreme.py \
        --model-id meta-llama/Llama-3.1-8B \
        --output-dir models/llama-3.1-8b-1bit \
        --quant 1bit  # or 1.58bit

Output layout:
    <output-dir>/
        model.safetensors.index.json   # layer -> shard file mapping
        layer_000.safetensors          # layer 0 weights (1-bit packed + scales)
        layer_001.safetensors
        ...
        config.json                    # model config + quantization metadata
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
except ImportError:
    print("torch/transformers required: pip install torch transformers")
    sys.exit(1)


def quantize_1bit(w: np.ndarray):
    """
    Quantize weight matrix to 1-bit (sign bit) + per-channel scales.

    For each output channel (row), compute scale = mean(|w_row|).
    Quantized value q = sign(w) ∈ {-1, +1} packed as 1 bit.
    Reconstruction: w ≈ q * scale.
    """
    w = w.astype(np.float32)
    # Per-channel scale (per output feature row)
    scale = np.mean(np.abs(w), axis=1, keepdims=True) + 1e-8
    # Sign bit: 1 if positive, 0 if negative
    q = (w >= 0).astype(np.uint8)  # 1-bit per element
    return q, scale.squeeze(-1).astype(np.float32)


def quantize_158bit(w: np.ndarray):
    """
    Quantize to 1.58-bit ternary {-1, 0, +1} + per-channel scales.

    For each output channel:
    - scale = mean(|w_row|)
    - q = clip(round(w / scale), -1, 1) ∈ {-1, 0, +1}
    - Pack 2 bits per weight.
    """
    w = w.astype(np.float32)
    scale = np.mean(np.abs(w), axis=1, keepdims=True) + 1e-8
    q = np.clip(np.round(w / scale), -1, 1).astype(np.int8)
    # Pack 2 bits per weight: map {-1->0b00, 0->0b01, 1->0b10}
    packed = np.zeros((w.shape[0], (w.shape[1] + 3) // 4), dtype=np.uint8)
    for j in range(0, w.shape[1], 4):
        chunk = q[:, j:j+4]
        if chunk.shape[1] < 4:
            chunk = np.pad(chunk, ((0, 0), (0, 4 - chunk.shape[1])), constant_values=0)
        packed[:, j//4] = (
            (chunk[:, 0] & 0x3) |
            ((chunk[:, 1] & 0x3) << 2) |
            ((chunk[:, 2] & 0x3) << 4) |
            ((chunk[:, 3] & 0x3) << 6)
        )
    return packed, scale.squeeze(-1).astype(np.float32)


def pack_1bit(q: np.ndarray) -> bytes:
    """Pack 1-bit values 8 per byte (MSB first)."""
    flat = q.ravel().astype(np.uint8)
    rem = (-len(flat)) % 8
    if rem:
        flat = np.concatenate([flat, np.zeros(rem, dtype=np.uint8)])
    bits = flat.reshape(-1, 8)
    packed = np.zeros(len(bits), dtype=np.uint8)
    for i in range(8):
        packed |= (bits[:, i] & 0x1) << (7 - i)
    return packed.tobytes()


def write_safetensors_shard(path: str, tensors: dict):
    """Write a safetensors shard file manually (avoid needing safetensors lib)."""
    # Simple safetensors format: header (JSON) + raw data
    import json as json_mod

    header_dict = {}
    offset = 0
    for name, tensor in tensors.items():
        if tensor.dtype == np.uint8:
            dtype_str = "U8"
        elif tensor.dtype == np.float32:
            dtype_str = "F32"
        elif tensor.dtype == np.int8:
            dtype_str = "I8"
        else:
            raise ValueError(f"Unsupported dtype: {tensor.dtype}")

        header_dict[name] = {
            "dtype": dtype_str,
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + tensor.nbytes]
        }
        offset += tensor.nbytes

    header_bytes = json_mod.dumps(header_dict).encode("utf-8")
    header_len = struct.pack("<Q", len(header_bytes))

    with open(path, "wb") as f:
        f.write(header_len)
        f.write(header_bytes)
        for name, tensor in tensors.items():
            f.write(tensor.tobytes())


def read_safetensors_shard(path: str) -> dict:
    """Read a safetensors shard file."""
    import json as json_mod
    import struct as struct_mod

    with open(path, "rb") as f:
        header_len = struct_mod.unpack("<Q", f.read(8))[0]
        header_bytes = f.read(header_len)
        header = json_mod.loads(header_bytes.decode("utf-8"))
        tensors = {}
        data = f.read()

        for name, meta in header.items():
            dtype_str = meta["dtype"]
            shape = meta["shape"]
            offset_start, offset_end = meta["data_offsets"]

            if dtype_str == "U8":
                dtype = np.uint8
            elif dtype_str == "F32":
                dtype = np.float32
            elif dtype_str == "I8":
                dtype = np.int8
            else:
                raise ValueError(f"Unsupported dtype: {dtype_str}")

            arr = np.frombuffer(data[offset_start:offset_end], dtype=dtype).reshape(shape)
            tensors[name] = arr

    return tensors


def export_model(model_id: str, output_dir: str, quant: str = "1bit"):
    """Export a model as quantized shards."""
    print(f"Loading model {model_id} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

    print(f"Model loaded: {config.model_type}, {config.num_hidden_layers} layers")
    print(f"Hidden size: {config.hidden_size}, Intermediate size: {getattr(config, 'intermediate_size', 'N/A')}")

    os.makedirs(output_dir, exist_ok=True)

    # Save config
    config_dict = config.to_dict()
    config_dict["quantization"] = quant
    config_dict["original_model"] = model_id
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    # Export each layer
    layer_mapping = {}
    total_params = 0

    for layer_idx in range(config.num_hidden_layers):
        layer_tensors = {}

        # Collect all weights for this layer
        for name, param in model.named_parameters():
            if f"layers.{layer_idx}." in name or f"h.{layer_idx}." in name:
                w = param.detach().cpu().numpy().astype(np.float32)

                if quant == "1bit":
                    q, scale = quantize_1bit(w)
                    packed = pack_1bit(q)
                    layer_tensors[f"{name}.q1bit"] = packed
                    layer_tensors[f"{name}.scale"] = scale
                    layer_tensors[f"{name}.shape"] = np.array(list(w.shape), dtype=np.int64)
                    total_params += w.size
                elif quant == "1.58bit":
                    packed, scale = quantize_158bit(w)
                    layer_tensors[f"{name}.q158bit"] = packed
                    layer_tensors[f"{name}.scale"] = scale
                    layer_tensors[f"{name}.shape"] = np.array(list(w.shape), dtype=np.int64)
                    total_params += w.size

        shard_name = f"layer_{layer_idx:03d}.safetensors"
        shard_path = os.path.join(output_dir, shard_name)
        write_safetensors_shard(shard_path, layer_tensors)
        layer_mapping[f"layers.{layer_idx}"] = shard_name

        if layer_idx % 5 == 0:
            print(f"  Exported layer {layer_idx}/{config.num_hidden_layers}")

    # Also export non-layer weights (embeddings, lm_head, etc.)
    non_layer_tensors = {}
    for name, param in model.named_parameters():
        if not any(f"layers.{i}." in name or f"h.{i}." in name for i in range(config.num_hidden_layers)):
            w = param.detach().cpu().numpy().astype(np.float32)
            if quant == "1bit":
                q, scale = quantize_1bit(w)
                packed = pack_1bit(q)
                non_layer_tensors[f"{name}.q1bit"] = packed
                non_layer_tensors[f"{name}.scale"] = scale
                non_layer_tensors[f"{name}.shape"] = np.array(list(w.shape), dtype=np.int64)
            elif quant == "1.58bit":
                packed, scale = quantize_158bit(w)
                non_layer_tensors[f"{name}.q158bit"] = packed
                non_layer_tensors[f"{name}.scale"] = scale
                non_layer_tensors[f"{name}.shape"] = np.array(list(w.shape), dtype=np.int64)
            total_params += w.size

    if non_layer_tensors:
        shard_path = os.path.join(output_dir, "non_layer.safetensors")
        write_safetensors_shard(shard_path, non_layer_tensors)
        layer_mapping["non_layer"] = "non_layer.safetensors"

    # Write index mapping
    index = {
        "metadata": {
            "total_parameters": total_params,
            "quantization": quant,
            "model_type": config.model_type,
            "num_layers": config.num_hidden_layers,
        },
        "weight_map": layer_mapping,
    }
    with open(os.path.join(output_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)

    print(f"\nExport complete!")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Quantization: {quant}")
    print(f"  Output: {output_dir}/")
    print(f"  Shards: {len(layer_mapping)} files")

    # Estimate size
    total_size = sum(os.path.getsize(os.path.join(output_dir, f))
                     for f in os.listdir(output_dir) if f.endswith(".safetensors"))
    print(f"  Total size: {total_size / 1e9:.2f} GB")


def main():
    parser = argparse.ArgumentParser(
        description="Export large models as 1-bit / 1.58-bit quantized shards"
    )
    parser.add_argument(
        "--model-id",
        required=True,
        help="HuggingFace model ID or local path",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for quantized shards",
    )
    parser.add_argument(
        "--quant",
        choices=["1bit", "1.58bit"],
        default="1bit",
        help="Quantization scheme (default: 1bit)",
    )
    args = parser.parse_args()

    export_model(args.model_id, args.output_dir, args.quant)


if __name__ == "__main__":
    main()

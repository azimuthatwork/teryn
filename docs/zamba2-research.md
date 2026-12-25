# Zamba2 Architecture Research (Task 1.4)

## Overview
Zamba2 (Zyphra, 2024) is a hybrid architecture combining Mamba2 SSM blocks with shared attention blocks, designed for compact, efficient inference on CPU/GPU. This research documents its properties and how it maps onto the Ternary Engine's ternary model format.

## Architecture
- **Core**: Alternating blocks of Mamba2 SSM and shared attention layers
- **Attention sharing**: Two distinct attention blocks shared across all positions (`num_mem_blocks=2`), drastically reducing parameter overhead
- **Mamba2 blocks**: Mamba-2 (not Mamba-1) with grouped computation (`n_groups=1`), `d_state=64`, `expand=2`, `d_conv=4`
- **Hyperparameters** (from Zamba2-2.7B config):
  - `hidden_dim` = 2560
  - `num_layers` = 54 total
  - `num_mamba_blocks` ≈ 47 (mostly Mamba)
  - `num_attention_blocks` = 2 shared blocks at positions [6, 12, 18, 24, 30, 36, 42, 47, 51] (hybrid)
  - Attention heads = 32, `head_dim` = 160
  - LoRA adapter rank = 128 on shared MLP/attention blocks
- **Efficiency gains**:
  - Shared attention weights minimize parameter overhead
  - LoRA adds minimal parameters while enabling per-block specialization
  - Hybrid SSM-attention design yields extremely low inference latency and rapid generation with smaller memory footprint than transformer-based models of comparable size
  - Zamba2-7B outperforms Llama3, Gemma, and Mistral-7B among ≤8B parameter models

## Target Properties for Ternary Engine
1. **Layer layout**: Stack of N blocks where most are Mamba-type, with A shared attention blocks (A configurable; Zamba2 uses 2)
2. **Weight format**: 2-bit ternary weights (`{-1,0,+1}`) packed 4-per-byte
3. **Memory budget**: Same 8GB target as the rest of the project
4. **Prototype goal**: Represent a Zamba2-like layer stack inside `ModelFile`, with shared-attention metadata and Mamba blocks with ternary weights

## Prototype Implementation (ternary-model crate)

### `Zamba2Config` struct
```rust
pub struct Zamba2Config {
    pub hidden_dim: usize,         // e.g. 2560 / 512 / 64
    pub num_mamba_blocks: usize,   // how many Mamba SSM blocks
    pub num_attention_blocks: usize, // distinct shared attention blocks
    pub mamba: MambaParams,        // d_state, expand, d_conv, n_groups
}

pub struct MambaParams {
    pub d_state: usize,
    pub expand: usize,
    pub d_conv: usize,
    pub n_groups: usize,
}
```

### `build()` creates a `ModelFile` with:
- One real attention layer (first `num_attention_blocks` positions reuse its weight offset; all flagged `shared: true`)
- `num_mamba_blocks` Mamba blocks, each with its own packed weight blob
- Model header records `zamba2_like: true`
- Layer metadata: `LayerType::Mamba` / `LayerType::Attention`, `shared` flag

### Benchmark results (criterion, hidden_dim=512):
- **Build time**: Zamba2-like (6 mamba + 2 shared attention positions) `6.76–7.13 µs` vs Transformer (10 attention layers) `22.22–22.95 µs` → **~3.3× faster** to build model file
- **Packed weight count**: Same total weight count when hidden_dim × layer count matches
- **Shared attention**: Two positions reference the same weight offset → 50% fewer distinct attention weight blobs vs non-shared design

## Design Decisions for Ternary Engine
1. **Shared attention**: Implemented via `LayerMetadata.shared: true` and identical `offset` fields across attention-layer metadata entries. Only ONE real attention weight blob exists; all other attention-layer entries reference the same offset.
2. **Mamba block**: Prototype with `MambaParams` (d_state=64, expand=2, d_conv=4, n_groups=1). Weight blob = `[hidden_dim × hidden_dim]` ternary weights packed 4-per-byte.
3. **ModelFile layout**: The builder (`Zamba2Config::build()`) creates the exact layer list with correct offsets and shared flags.
4. **Benchmark harness**: Criterion benches (`benches/zamba2_bench.rs`) measure build time, weight count, and packed-size.

## Next Steps (task 1.4 remaining / Phase 2)
- Full forward-pass reference implementation for Mamba2 block and attention block (runtime core task 2.2)
- Empirical micro-benchmark of ternary SSM vs attention compute throughput
- Integrate zamba2 layer layout into model loading / forward-pass path
- Compare ternary model size and inference speed against a pure-attention transformer of comparable parameter count on the 8GB CPU-only target

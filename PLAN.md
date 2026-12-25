# Project Plan — Ternary Engine (ternary-engine)

This plan documents the clarified and extended requirements for the Ternary Engine project and lays out the work required to reach the acceptance criteria.

## Contents

- [Purpose](#purpose)
- [Assumptions & Clarified Requirements](#assumptions--clarified-requirements)
- [Definitions](#definitions)
- [Architecture](#architecture)
- [Phases & Milestones](#phases--milestones)
- [Performance Engineering](#performance-engineering)
- [Memory Budget](#memory-budget)
- [Acceptance Criteria](#acceptance-criteria)
- [Risks & Mitigations](#risks--mitigations)
- [Open Questions](#open-questions)

## Purpose

Ternary Engine has two main components:

1. **Component A — Ternary Weight Model Development (research)** — Thai-language model research with ternary weights (`{-1,0,+1}`) and Zamba-2-like layers; training runs on cloud GPU (Kaggle / rented GPU); output is a ternary model file consumed by Component B.
2. **Component B — Inferent Engine** — Rust inference engine inspired by llama.cpp / llama-server: memory-mapped ternary model loader, forward-pass runtime over zamba2-like layers, KV cache, sampling, HTTP server (llama.cpp-style + OpenAI-compatible + OpenAPI), interactive CLI, and MCP integration for claude / opencode / openclaw.

Both components are implemented in **Rust** with high-performance optimization as a first-class requirement.

## Assumptions & Clarified Requirements

| # | Original statement | Clarification | Rationale |
|---|---|---|---|
| 1 | "Ternary Weight LLM" | Weights quantized to `{-1, 0, +1}` | Standard ternary (3-level) quantization |
| 2 | "zamba2 like layer" | Zamba-2-style layer design; exact layer spec is an open question — target properties defined below | Design details to be confirmed with the project owner |
| 3 | "without CPU" | No dedicated GPU (CPU-only inference target) | Most plausible interpretation |
| 4 | "10+ k/s" | **≥ 10 tokens/s inference generation speed** — tokens the engine *generates* per second during inference (`generate()` forward pass + sampling). Not training speed, not requests/s. Revised downward from 10,000 tokens/s after performance analysis | Realistic for a ternary-quantized 500M–1.5B parameter model on CPU |
| 5 | "target to Thai language" | Thai (th) language support: Thai tokenizer + Thai datasets/benchmarks | Thai language requirement |
| 6 | "working with ai agent tool (claude, opencode, openclaw)" | Integration via MCP (Model Context Protocol), stdio + streamable HTTP | claude / opencode / openclaw are MCP clients |
| 7 | "OpenAPI compatible" | Engine exposes an OpenAPI spec (`/openapi.json`) and OpenAI-compatible chat/completions APIs | OpenAPI-compatible clients can consume the engine |
| 8 | "Use iapp/OpenThai2.2-Qwen4-35b-a3b as teacher for finetuning" | Knowledge distillation: the teacher (Qwen4-35B-A3B MoE — 35B total / ~3B active parameters, Apache-2.0, Thai + English, tool calling) generates synthetic Thai training data / soft targets to fine-tune the small ternary student. The teacher runs on cloud GPU only — it cannot fit on the 8GB target machine | Transfers the teacher's Thai capability into the 500M–1.5B ternary student |

Extended requirements (derived from the above):

- **Rust-only core**: all engine and model code is Rust (Python or other languages only allowed for out-of-band research tooling; nothing in the runtime path).
- **High performance**: SIMD, zero-copy memory-mapped weights, KV cache, batched/parallel inference, tuned release profile.
- **Memory budget**: total runtime memory must fit within 8GB on the target machine.
- **Thai language**: tokenizer must handle Thai script (no-space word segmentation); evaluation must include Thai benchmarks.
- **Model size policy**: minimal viable — target **500M–1.5B parameters** (ternary) for Phase 1; 70M–300M is likely too small for reliable coding/agentic tasks. The 8GB RAM budget is NOT the binding constraint (ternary 1.5B uses ~375 MB weights); inference speed (≥10 tokens/s) is. Training runs on cloud GPU (Kaggle) later; CPU-only inference only consumes the exported ternary model.
- **Teacher model (distillation)**: fine-tune the student with knowledge distillation from `iapp/OpenThai2.2-Qwen4-35b-a3b` (Qwen4-35B-A3B MoE: 35B total / ~3B active, 1M context, Apache-2.0, Thai + English, tool calling). The teacher runs on cloud GPU only — it cannot fit on the 8GB CPU-only target machine.
- **Knowledge distillation**: training the small ternary student to imitate the large teacher. Default approach: **response distillation** (teacher-generated Thai data as training targets); optional Phase 1 experiment: soft-label (logit) distillation.

## Definitions

- **Ternary Weight**: a weight value drawn from the set `{-1, 0, +1}`. Ternary quantization stores each weight as one of these three values.
- **Zamba-2-like layer (zamba2)**: a layer design family referenced by the project. Target properties (to validate in Phase 1):
  - improved compute/memory efficiency per layer compared with a standard transformer block,
  - fusible layer primitives (attention + feed-forward variants, including MoE-style structures if applicable),
  - memory layouts friendly to SIMD and cache lines.
- **Inferent Engine**: Component B — the Rust inference engine (runtime + server + CLI + MCP).
- **Teacher model**: `iapp/OpenThai2.2-Qwen4-35b-a3b` — a Qwen4-35B-A3B MoE (35B total / ~3B active parameters, long context, Apache-2.0) tuned for Thai + English. Used only for fine-tuning (data generation) on cloud GPU; never runs on the target machine.
- **Knowledge distillation**: training the small ternary student to imitate the large teacher. Default approach: **response distillation** (teacher-generated Thai data as training targets); optional Phase 1 experiment: soft-label (logit) distillation.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│ PHASE 1 — COMPONENT A: MODEL RESEARCH (Python / cloud GPU / Kaggle)     │
│                                                                          │
│ Thai corpus                    Teacher model                            │
│ (1M rows, data/thai_corpus)    (iapp/OpenThai2.2-Qwen4-35b-a3b, 35B MoE) │
│          ┌───────────────────────┴──────────────────────┐              │
│          ▼                                              ▼              │
│ Thai tokenizer                LoRA fine-tune (task 1.5)               │
│ (task 1.3)     ┌───────────────────────────────────────┘              │
│     ▼         ┌──────────────────────┐                                 │
│ export        ▼  Export ternary      │                                 │
│ (.bin)   export_ternary.py   student_lora/merged                    │
│          (.bin, ModelFile format)                                      │
│                                                                          │
└───────────────────────────┬────────────────────────────────────────────┘
                            │ binary model artifact (.ternary.bin)
                            ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ PHASE 2–7 — COMPONENT B: INFERENT ENGINE (Rust / CPU-only target)       │
│                                                                          │
│ ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│ │ Model loader │→ │ Forward pass │→ │   Sampling   │→ │   Output     │ │
│ │ (mmap, 2-bit │  │ (zamba2-like │  │ temperature, │  │ tokens/s     │ │
│ │ packed)      │  │   layers)    │  │ top-k, top-p │  │ ≥10 tokens/s │ │
│ └──────────────┘  └──────────────┘  └──────────────┘  └──────────────┘ │
│        │                                                                 │
│        ▼                                                                 │
│ ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│ │   KV cache   │  │ HTTP server  │  │   Interactive│  │   MCP server │ │
│ │ (paged)      │  │ llama.cpp-   │  │   CLI (REPL) │  │ (stdio/HTTP) │ │
│ └──────────────┘  │ style API    │  │   commands   │  │ for claude/  │ │
│                   │ SSE, OpenAPI │  │ /help,/exit  │  │   opencode/  │ │
│                   └──────────────┘  └──────────────┘  │   openclaw │ │
│                                                       └──────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘
                         8GB RAM target machine (no GPU)
```

### Component A — Ternary Weight Model Development (research)

Scope:

- Thai dataset collection and preprocessing (Thai Wikipedia, Thai QA, Thai laws, LangTest). ~1M rows pre-collected in `data/thai_corpus/`.
- Thai tokenizer (must handle Thai script: no-space word segmentation). Skeleton in `crates/tokenizer`.
- Base model training on Thai data via LoRA fine-tune (`scripts/train_student.py`), target 500M–1.5B parameters. Runs on cloud GPU (Kaggle free tier).
- Teacher distillation: use `iapp/OpenThai2.2-Qwen4-35b-a3b` (Qwen4-35B-A3B MoE, 35B total / ~3B active) as the teacher — generate synthetic Thai instruction/response corpus (response distillation by default) and fine-tune the student on it. The teacher runs on cloud GPU only (rented RTX 3090 / SaladCloud / RunPod, ~$1–5 for dataset generation).
- Zamba-2-like layer research: propose, prototype, and benchmark layer designs against target properties. Documented in `docs/zamba2-research.md`; prototype (`Zamba2Config::build()`) implemented in `crates/ternary-model/src/zamba2.rs` with criterion benchmarks (`benches/zamba2_bench.rs`).
- Ternary quantization experiments: compare ternary vs. int8 vs. fp16 on quality and throughput.
- Thai evaluation: summarization, question answering, and generation quality benchmarks.
- Model export: a model file format the engine can load (`crates/ternary-model/src/lib.rs` — header + layer metadata + ternary weight blobs, 2-bit packed, `ModelFile::save`/`load`). Verified against Rust loader.

### Component B — Inferent Engine

Scope:

- **Runtime core**: model loading (mmap, zero-copy), tokenizer integration, forward pass (zamba2-like layers), KV cache, sampling (temperature, top-k, top-p, repetition penalty, stop tokens), batching and parallel decode.
- **Server** (llama.cpp llama-server-like): HTTP endpoints `/health`, `/completion` (llama.cpp-style), `/v1/chat/completions`, `/v1/completions`, `/models`; SSE streaming; tool/function calling; OpenAPI spec at `/openapi.json`.
- **Interactive CLI** (llama.cpp interactive-like): REPL with `/help`, `/exit`, `/model`, `/status` commands; streaming output; history; configuration via flags/env.
- **Agent integration**: MCP server (stdio and streamable HTTP transports) exposing the engine as tools for claude, opencode, openclaw; documented registration snippets for each agent; OpenAPI-compatible client support.

## Phases & Milestones

Task IDs referenced below are defined in [TASKS.md](TASKS.md).

### Phase 0 — Foundation (Milestone M0)

- Objective: working Rust workspace, CI, and documentation baseline.
- Tasks: 0.1–0.3
- Deliverables: workspace with crate skeletons (`ternary-model`, `tokenizer`, `runtime`, `server`, `cli`), CI (build + test + clippy + fmt), README/PLAN/TASKS in place.
- Exit criteria: `cargo build --release` and `cargo test --workspace` pass in CI.

### Phase 1 — Ternary Weight Model Research (Milestone M1)

- Objective: a Thai-capable ternary-weight model and validated zamba2-like layer designs.
- Tasks: 1.1–1.9
- Deliverables: Thai dataset(s) plus teacher-generated synthetic Thai distillation data; Thai tokenizer; distilled base model; zamba2-like layer prototypes with benchmark results (`docs/zamba2-research.md`); ternary quantization experiment report; Thai benchmark results; exported model file loadable by the engine.
- Exit criteria: model quality targets for Thai benchmarks agreed and met; model runs within the 8GB memory budget.

### Phase 2 — Inferent Engine Core (Milestone M2)

- Objective: single-process inference from a model file to generated text (no server yet).
- Tasks: 2.1–2.5
- Deliverables: model loader; forward pass; KV cache; sampling; tokenizer integration; concurrency/batching baseline.
- Exit criteria: `generate(model, prompt, params) -> text` works end-to-end with streaming; initial throughput baseline measured.

### Phase 3 — Server (Milestone M3)

- Objective: llama.cpp llama-server-style HTTP server, OpenAI-compatible, with OpenAPI.
- Tasks: 3.1–3.3
- Deliverables: HTTP server with `/health`, `/completion`, `/v1/chat/completions`, `/v1/completions`, `/models`; SSE streaming; tool calling; `/openapi.json`.
- Exit criteria: an OpenAI-compatible client (and curl) can complete chat requests, streaming and non-streaming.

### Phase 4 — Interactive CLI (Milestone M4)

- Objective: llama.cpp interactive-like CLI experience.
- Tasks: 4.1–4.3
- Deliverables: REPL with commands (`/help`, `/exit`, `/model`, `/status`), streaming output, history, flag/env configuration.
- Exit criteria: interactive chat works on the terminal with streaming and command handling.

### Phase 5 — Agent Integration (Milestone M5)

- Objective: engine usable from claude, opencode, openclaw, and any OpenAPI-compatible client.
- Tasks: 5.1–5.4
- Deliverables: MCP server (stdio + streamable HTTP); registration snippets for claude, opencode, openclaw; OpenAPI-compatibility validation; tool-calling loop support.
- Exit criteria: at least one agent tool (e.g. claude) successfully drives the engine through MCP; an OpenAPI client drives it through `/v1/chat/completions`.

### Phase 6 — Performance Optimization & Acceptance (Milestone M6)

- Objective: meet the acceptance criteria on the target machine.
- Tasks: 6.1–6.4
- Deliverables: profiling results; optimization passes (SIMD, batching, allocator, cache layout); benchmark suite; acceptance report.
- Exit criteria: ≥ 10 tokens/s inference generation speed (tokens generated per second by the engine) measured on a consumer PC with 8GB RAM and no GPU, with total memory ≤ 8GB.

### Phase 7 — Release (Milestone M7)

- Objective: shippable artifacts and complete documentation.
- Tasks: 7.1–7.3
- Deliverables: release binaries, usage docs, examples (CLI, server, agent registration).
- Exit criteria: a tagged release with docs; acceptance benchmark published.

## Performance Engineering

Requirements and techniques (applies across Phases 2–6):

- **Zero-copy model loading**: memory-map (`mmap`) model files; decode ternary weights in place; avoid per-token allocation where possible.
- **SIMD**: explicit kernels for the hot paths (matmul-with-ternary-weights, sampling) using `std::simd` or equivalent; measure with criterion.
- **KV cache**: pre-allocated, paged if needed; supports long contexts without reallocation storms.
- **Batching & parallel decode**: multi-request batching and a thread pool sized to physical cores; NUMA-aware allocation where applicable.
- **Profiling**: criterion benchmarks for micro-kernels; flamegraph/perf for end-to-end; a benchmark suite run in CI on performance changes.
- **Release profile**: tuned `Cargo.toml` release profile (opt-level, lto, codegen-units, panic=abort consideration).

## Memory Budget

- Hard budget: **8GB total** on the target machine.
- Ternary weights are the primary lever: a ternary-quantized model packs weights densely (e.g., 2 bits per weight → ~4x smaller than int8, ~16x smaller than fp16).
- Phase 1 must choose the model size so that: weights + KV cache + runtime buffers + OS overhead ≤ 8GB with headroom (target ≤ 6GB engine-resident).
- Phase 6 validates the budget with measurements.

## Teacher Model Hosting Decision (Phase 1, task 1.8)

The teacher (`iapp/OpenThai2.2-Qwen4-35b-a3b`, 35B MoE) is too large for the target machine; it runs only on cloud GPU.

Approx. model size for the 35B teacher:

| Quantization | Model size (approx.) | Fits Kaggle free (2x T4, 16 GB each)? | Fits RTX 3090 (24 GB)? |
|---|---|---|---|
| fp16 | ~70 GB | No | No |
| int8 | ~35 GB | No | No (barely) |
| 4-bit (Q4_K_M) | ~18-21 GB | No | Yes |
| 3-bit (Q3_K_M) | ~14-16 GB | Borderline | Yes |

Recommended cheapest path: rent an **RTX 3090 24 GB** GPU from a marketplace (vast.ai, RunPod, SaladCloud) at ~$0.15-0.35/hr; use 4-bit (Q4_K_M) and generate a full synthetic dataset in a few hours — total cost ~$1-5 for a solid dataset.

Alternatives:
- **Kaggle free tier** (2x T4, $0): only viable for a tiny pilot with aggressive quants (3-bit/Q2) — very slow and quality loss.
- **HF Inference Providers**: not available for this model (no `inferenceProviderMapping`).
- **Colab Pro** ($9.99/mo): overkill for one-off dataset generation.

## Student Training Decision (Phase 1, task 1.5)

Platform: **Kaggle free tier** (2x NVIDIA T4, ~16 GB each, ~30 h/week, $0). Method: **LoRA fine-tune of a small pretrained Thai-capable base** (default `Qwen/Qwen2.5-0.5B`).

Rationale:
- A 500M-1.5B student in fp16 (1-3 GB weights) fits comfortably in Kaggle's RAM; LoRA keeps optimizer states small.
- Cheapest option ($0). Fallback if quota is exhausted: rent an RTX 3090 (24 GB) on vast.ai / SaladCloud / RunPod at ~$0.15-0.35/hr (~$1-5 total).
- Rejected: training from scratch (too many GPU-hours for the free quota), full fine-tune (3-4x memory/time), Colab Pro ($9.99/mo, overkill).

Pipeline (`scripts/train_student.py` → `scripts/export_ternary.py`):

1. LoRA fine-tune on `data/thai_corpus/train.jsonl` (task 1.2) + `training_data.jsonl` (task 1.9 teacher data, optional), fp16, adapters only.
2. Merge adapters (`--merge`) to produce the full student for export.
3. Export ternary (`ModelFile` format, task 1.1) and int8 comparison artifacts; verify with `cargo run -p ternary-model --example inspect_model`.

## Acceptance Criteria

1. **Inference generation speed**: ≥ 10 tokens/s (tokens generated per second by the engine's `generate()` loop — forward pass, sample, decode) on a consumer PC with 8GB RAM and no GPU (CPU-only), measured with the Phase 6 benchmark workload.
2. **Memory**: total engine memory ≤ 8GB during the acceptance benchmark.
3. **Thai language quality**: Phase 1 Thai benchmark targets met (targets set in Phase 1).
4. **Feature parity**: llama.cpp-style endpoints, interactive CLI, MCP integration (claude / opencode / openclaw), and OpenAPI-compatible endpoints all functional.
5. **Rust**: core engine and model code are Rust; no non-Rust code in the runtime path.

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| The chosen model size cannot reach ≥ 10 tokens/s generation speed on CPU-only | Medium | High | Choose a small model (500M–1.5B) in Phase 1; measure generation speed early (Phase 2 baseline); optimize in Phase 6 |
| Ternary quantization degrades Thai quality too much | Medium | High | Compare ternary vs int8 vs fp16 in Phase 1; tune quantization; fall back to int8 for sensitive layers if needed |
| zamba2 layer design unclear | Medium | Medium | Treat as research: prototype in Phase 1, benchmark against standard transformer blocks; confirm spec with project owner |
| Thai tokenizer quality issues (no-space segmentation) | Medium | Medium | Use established Thai segmentation approaches; include tokenizer-specific tests and Thai benchmark checks |
| MCP integration drift across agent tools | Low | Medium | Test against the latest MCP spec; provide per-agent registration snippets and smoke tests |
| 8GB memory budget exceeded | Medium | High | Memory budget enforced in Phase 1 model sizing; measured in Phases 2 and 6 |
| Teacher (35B MoE) does not fit Kaggle free-tier GPU memory | Medium | High | Load the teacher quantized (4-bit = ~18-20 GB) sharded across Kaggle dual T4s, or use a lower-bit quant / bigger rented GPU / inference API; cache teacher outputs as a dataset so training can repeat without re-running the teacher |

## Open Questions

1. **zamba2 layer spec**: what exactly is the Zamba-2-like layer design (layer types, MoE components, fusion rules)? Confirm with the project owner.
2. **Model size details**: confirm the exact parameter count and architecture for the Thai base model (Phase 1 decision, constrained by the 8GB budget and throughput target).
3. **Teacher on Kaggle**: the teacher is a 35B MoE (~18-20 GB even at 4-bit) — confirm whether Kaggle's free GPU quota (2x T4, 16 GB each) suffices for teacher data generation, or whether it needs a bigger/rented GPU or an inference API.

**Resolved questions:**

- "Without CPU" → confirmed: target machine is CPU-only (no dedicated GPU).
- "10+ k/s" → confirmed: the metric is **inference generation speed** (tokens generated per second by the engine during `generate()`), with a revised target of ≥ 10 tokens/s.
- Model size → confirmed: minimal is best; target 500M–1.5B parameters (ternary) for Phase 1.
- Training → confirmed: to be done in the cloud (Kaggle) later; target machine is inference-only.
- Teacher model → confirmed: `iapp/OpenThai2.2-Qwen4-35b-a3b` (Qwen4-35B-A3B MoE, Apache-2.0) is the teacher for fine-tuning via knowledge distillation.
- Q6 → confirmed: Kaggle free tier cannot fit a 4-bit 35B teacher; cheapest path is renting a ~24 GB GPU (vast.ai / RunPod / SaladCloud, ~$0.15-0.35/hr) with 4-bit (Q4_K_M) quantization; dataset generation cost ≈ $1-5.

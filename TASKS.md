# Tasks — Ternary Engine (ternary-engine)

Task tracking for the Ternary Engine project. See [PLAN.md](PLAN.md) for phase objectives and acceptance criteria.

## Contents

- [Progress Summary](#progress-summary)
- [Status Legend](#status-legend)
- [Phase 0 — Foundation (Milestone M0)](#phase-0--foundation-milestone-m0)
- [Phase 1 — Ternary Weight Model Research (Milestone M1)](#phase-1--ternary-weight-model-research-milestone-m1)
- [Phase 2 — Inferent Engine Core (Milestone M2)](#phase-2--inferent-engine-core-milestone-m2)
- [Phase 3 — Server (Milestone M3)](#phase-3--server-milestone-m3)
- [Phase 4 — Interactive CLI (Milestone M4)](#phase-4--interactive-cli-milestone-m4)
- [Phase 5 — Agent Integration (Milestone M5)](#phase-5--agent-integration-milestone-m5)
- [Phase 6 — Performance Optimization & Acceptance (Milestone M6)](#phase-6--performance-optimization--acceptance-milestone-m6)
- [Phase 7 — Release (Milestone M7)](#phase-7--release-milestone-m7)
- [How to Update](#how-to-update)

## Progress Summary

| Phase | Milestone | Tasks | Done | In Progress | Pending |
|-------|-----------|-------|------|-------------|---------|
| Phase 0 | M0 — Foundation | 3 | 3 | 0 | 0 |
| Phase 1 | M1 — Model Research | 9 | 3 | 3 | 3 |
| Phase 2 | M2 — Engine Core | 5 | 0 | 0 | 5 |
| Phase 3 | M3 — Server | 3 | 0 | 0 | 3 |
| Phase 4 | M4 — Interactive CLI | 3 | 0 | 0 | 3 |
| Phase 5 | M5 — Agent Integration | 4 | 0 | 0 | 4 |
| Phase 6 | M6 — Performance & Acceptance | 4 | 0 | 0 | 4 |
| Phase 7 | M7 — Release | 3 | 0 | 0 | 3 |
| **Total** | — | **34** | **6** | **3** | **25** |

Status legend:

| Status | Meaning |
|--------|---------|
| `[ ]` | Pending — not started |
| `[/]` | In Progress — actively being worked on (e.g. script ready, execution pending) |
| `[x]` | Done — finished, verified against acceptance criteria |
| `[-]` | Blocked — waiting on an external decision or dependency |

## Phase 0 — Foundation (Milestone M0)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 0.1 | Initialize Rust workspace | Create `crates/` workspace: `ternary-model`, `tokenizer`, `runtime`, `server`, `cli`; `Cargo.toml` with release profile tuning | `[x]` | High | 2–3 days | — |
| 0.2 | CI pipeline | GitHub Actions: build + `cargo test --workspace` + clippy (`-D warnings`) + fmt check | `[x]` | High | 1 day | 0.1 |
| 0.3 | Documentation baseline | Review README.md, PLAN.md, TASKS.md; confirm open questions with project owner | `[x]` | Medium | 1 day | — |

## Phase 1 — Ternary Weight Model Research (Milestone M1)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 1.1 | Ternary weight encoding spec | Define model file format: header, layer metadata, ternary weight blobs (`{-1, 0, +1}`, packed storage), export from training | `[x]` | High | 2–3 days | 0.1 | `crates/ternary-model` (ModelFile, pack/unpack) + tests pass |
| 1.2 | Thai dataset collection | Gather and preprocess Thai corpora (Thai Wikipedia, Thai QA, Thai laws, LangTest); cleaning and dedup pipeline | `[x]` | High | 1 week | — | `data/thai_corpus` ≈ 1.04M rows (985,685 train / 51,878 val / 2,647 test) |
| 1.3 | Thai tokenizer | Tokenizer supporting Thai script (no-space segmentation); train/evaluate on Thai corpus | `[/]` | High | 1 week | 1.2 | skeleton in `crates/tokenizer` (`ThaiTokenizer`, `segment_thai`); trained vocab pending |
| 1.4 | zamba2-like layer research | Prototype and benchmark Zamba-2-style layer designs against target properties (efficiency, memory layout, layer fusion) | `[x]` | High | 1–2 weeks | 0.3 | `docs/zamba2-research.md`; `crates/ternary-model/src/zamba2.rs`; criterion bench ~3.3× faster build |
| 1.5 | Training pipeline & quantization | Fine-tune Thai student model (target **500M–1.5B parameters**) with knowledge distillation from teacher `iapp/OpenThai2.2-Qwen4-35b-a3b`; ternary quantization experiments; compare ternary vs int8 vs fp16 (quality + throughput) | `[/]` | High | 2–3 weeks | 1.1, 1.3, 1.4, 1.9 | `scripts/train_student.py` ready (checkpoint/resume); Kaggle/Colab run pending |
| 1.6 | Thai benchmarks | Define and run Thai benchmarks (summarization, question answering, generation quality); evaluate model on SME + coding prompts (task 1.5 artifacts); record baseline metrics | `[ ]` | High | 1 week | 1.5 |
| 1.7 | Model export | Export final Thai ternary-weight model (**500M–1.5B parameters**) in the engine-loadable format | `[/]` | High | 2–3 days | 1.1, 1.5 | `scripts/export_ternary.py` ready; format verified vs Rust `ModelFile::load`; export run pending |
| 1.8 | Teacher model setup | Download and run teacher `iapp/OpenThai2.2-Qwen4-35b-a3b` (Qwen4-35B-A3B MoE) on rented cloud GPU (e.g., vast.ai / RunPod / SaladCloud, ~$0.15–0.35/hr with 4-bit quantization if needed); verify Thai output quality | `[ ]` | High | 3–5 days | — |
| 1.9 | Distillation dataset generation | Generate synthetic Thai instruction/response corpus with the teacher (response distillation); optional soft-label (logit) distillation experiment; cache outputs as a reusable dataset | `[ ]` | High | 1–2 weeks | 1.8 | `scripts/generate_teacher_data.py` ready (4-bit) |

## Phase 2 — Inferent Engine Core (Milestone M2)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 2.1 | Model loader | Memory-mapped model file loader; decode ternary weights with zero-copy access; build layer graph at load time | `[ ]` | High | 1–2 weeks | 1.1 |
| 2.2 | Runtime core | Forward pass implementation for layers (zamba2-like layers, self-attention, feed-forward/MoE); KV cache | `[ ]` | High | 2–3 weeks | 1.1, 1.4 |
| 2.3 | Sampling | Temperature, top-k, top-p, repetition penalty, stop tokens, max tokens | `[ ]` | Medium | 1 week | 2.2 |
| 2.4 | Tokenizer integration | Prompt encoding / response decoding with the Phase 1 Thai tokenizer; special tokens | `[ ]` | Medium | 1 week | 1.3 |
| 2.5 | Concurrency & batching | Multi-request batching, thread pool sized to physical cores, parallel decode baseline | `[ ]` | Medium | 1–2 weeks | 2.2 |

## Phase 3 — Server (Milestone M3)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 3.1 | HTTP server routes | Axum/hyper-based server: `/health`, `/completion` (llama.cpp-style), `/v1/chat/completions`, `/v1/completions`, `/models` | `[ ]` | High | 1–2 weeks | 2.2, 2.3 |
| 3.2 | Streaming & tool calling | SSE streaming responses; function/tool calling support in chat completions | `[ ]` | High | 1 week | 3.1 |
| 3.3 | OpenAPI spec | `/openapi.json` spec of all endpoints; validate with an OpenAPI client | `[ ]` | Medium | 3–5 days | 3.1 |

## Phase 4 — Interactive CLI (Milestone M4)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 4.1 | CLI REPL | Interactive prompt with multiline input, history, streaming output; `/help`, `/exit`, `/model`, `/status` commands | `[ ]` | High | 1–2 weeks | 2.2, 2.3 |
| 4.2 | Configuration | Flags/env for model path, port, sampling params, context size | `[ ]` | Medium | 2–3 days | 4.1 |
| 4.3 | CLI smoke test | End-to-end interactive chat on the terminal | `[ ]` | Medium | 1–2 days | 4.1 |

## Phase 5 — Agent Integration (Milestone M5)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 5.1 | MCP server | MCP server exposing engine capabilities (generate/chat) over stdio and streamable HTTP transports | `[ ]` | High | 1–2 weeks | 2.2, 2.3 |
| 5.2 | Agent tool registration | Registration snippets and smoke tests for claude, opencode, openclaw | `[ ]` | High | 1 week | 5.1 |
| 5.3 | OpenAPI clients | Validate an OpenAPI-compatible client drives `/v1/chat/completions` (streaming + non-streaming) | `[ ]` | Medium | 2–3 days | 3.3 |
| 5.4 | Tool-calling loop | Engine supports the agent tool loop (function calling from server-generated tool calls) | `[ ]` | Medium | 1 week | 3.2 |

## Phase 6 — Performance Optimization & Acceptance (Milestone M6)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 6.1 | Profiling | criterion benchmarks for micro-kernels; perf/flamegraph for end-to-end; profile on target hardware | `[ ]` | High | 1–2 weeks | 2.5 |
| 6.2 | Optimization passes | SIMD kernels (ternary matmul, sampling), batching tuner, allocator/cache-layout improvements | `[ ]` | High | 2–3 weeks | 6.1 |
| 6.3 | Benchmark suite | Reproducible benchmark workload measuring inference generation speed (tokens/s generated), p50/p95 latency, memory usage reporting | `[ ]` | High | 1 week | 6.2 |
| 6.4 | Acceptance validation | Measure ≥ 10 tokens/s inference generation speed on a consumer PC (8GB RAM, no GPU); total memory ≤ 8GB; publish acceptance report | `[ ]` | High | 1 week | 6.3 |

## Phase 7 — Release (Milestone M7)

| ID | Task | Description | Status | Priority | Estimate | Depends on |
|----|------|-------------|--------|----------|----------|------------|
| 7.1 | Release binaries | Tagged release with Linux binaries (and Windows/macOS if CI permits) for CLI and server | `[ ]` | Medium | 1 week | M6 met |
| 7.2 | Documentation & examples | Usage docs: CLI commands, server endpoints, MCP registration for claude/opencode/openclaw, OpenAPI examples | `[ ]` | Medium | 3–5 days | 7.1 |
| 7.3 | Final review | Verify acceptance criteria still met on release build; close out project tasks | `[ ]` | Medium | 2–3 days | 7.1, 7.2 |

## How to Update

1. Edit `TASKS.md` directly.
2. Change a task's `[ ]` status to `[/]` when starting, `[x]` when finished (verify against acceptance criteria first), `[-]` if blocked.
3. Update the "Progress Summary" counts after each work session so the totals stay accurate.

Open questions to resolve before starting (also in [PLAN.md](PLAN.md)):

- Q1: resolved — Zamba2-like layer design researched and prototyped: `docs/zamba2-research.md` and `crates/ternary-model/src/zamba2.rs` (`Zamba2Config::build()`, criterion benches show ~3.3× faster build vs transformer stack).
- Q2: confirmed "without CPU" means no dedicated GPU (CPU-only inference).
- Q3: confirmed model size — minimal is best; target 500M–1.5B parameters (ternary) for Phase 1.
- Q4: confirmed training runs in the cloud (Kaggle free tier for the student LoRA; rented ~24 GB GPU for teacher data generation); target machine is inference-only.
- Q5: confirmed "10+ k/s" means **inference generation speed** (tokens generated per second during inference), with revised target ≥ 10 tokens/s.
- Q6: resolved — Kaggle free tier cannot fit a 4-bit 35B teacher; cheapest path is renting a ~24 GB GPU (vast.ai / RunPod / SaladCloud, ~$0.15–0.35/hr) with 4-bit (Q4_K_M) quantization; dataset generation cost ≈ $1–5.

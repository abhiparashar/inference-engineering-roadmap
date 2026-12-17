# Projects Index

Every project below maps to a phase in [`ROADMAP.md`](../ROADMAP.md). Status is tracked manually — update it as you go. "Small" projects should take days; "Large" projects should take 1-3 weeks each.

## The spine: `00-my-engine` (this is the main build)

One engine, one model (Qwen3-0.6B → Qwen3-8B), built by hand and grown one milestone per phase. Full spec, estimates, and acceptance criteria: [`ENGINE.md`](../ENGINE.md). Every milestone needs a [`LAB-NOTEBOOK.md`](../LAB-NOTEBOOK.md) entry with a prediction written before the run.

| M | Phase | Milestone | Status |
|---|---|---|---|
| M0 | 0 | Serve Qwen3-0.6B the boring way (llama.cpp + `transformers`), estimate vs measured tok/s | Not started |
| M1 | 1 | Forward pass + KV-cache by hand; correctness gate vs `transformers` | Not started |
| M2 | 2 | Profile on a real GPU; one measured low-level win; read its SASS | Not started |
| M3 | 3 | HTTP + SSE streaming; naive / static / continuous batching; p50/p99 TTFT/TPOT | Not started |
| M4 | 4 | Paged KV + prefix sharing; INT8 by hand; **speculative decoding paper reproduction** | Not started |
| M5 | 5 | vs vLLM + SGLang on one harness; gap decomposition; **OSS PR posted** | Not started |
| M6 | 6 | TP=2 + prefix-aware router | Not started |
| M7 | 7 | Metrics, SLO, dated $/1M-token comparison vs hosted API | Not started |
| M8 | 8 | Container + CI benchmark gate | Not started |
| M9 | 9 | *(optional)* CPU/GGUF run of the anchor model | Not started |
| M10 | 10 | Harden to capstone bar + write-up; **upstream fix merged** | Not started |

## Practice projects

Reps around the spine. Projects marked *spine* are covered by a milestone above — do them only if you want a second, standalone version. Phase 9 projects are optional.

| # | Project | Phase | Size | Status | Path |
|---|---|---|---|---|---|
| 01 | Tiny inference server: naive vs dynamic-batched, benchmarked | 3 | Small | Not started | `01-tiny-inference-server` |
| 02 | Continuous-batching engine (in-flight scheduling) — *spine M3* | 3 | Large | Not started | `02-continuous-batching-engine` |
| 03 | GPT-2 forward pass from scratch (NumPy/raw tensors, manual KV-cache) — warm-up for M1 | 1 | Small→Large | Not started | `03-gpt2-from-scratch` |
| 04 | Roofline profiling: matmul + elementwise op benchmarking | 2 | Small | Not started | `04-roofline-profiling` |
| 05 | Fused Triton kernel (softmax or bias+GELU) vs eager PyTorch | 2 | Large | Not started | `05-triton-fused-kernel` |
| 06 | Quantization shootout: FP16 vs INT8 (bitsandbytes) vs INT4 (GPTQ/AWQ) | 4 | Small | Not started | `06-quantization-shootout` |
| 07 | Mini PagedAttention: block-based KV-cache manager with prefix sharing — *spine M4* | 4 | Large | Not started | `07-mini-paged-attention` |
| 08 | Speculative decoding end-to-end (draft + verify) — *spine M4* | 4 | Large | Not started | `08-speculative-decoding` |
| 09 | Framework shootout: vLLM vs TGI on identical benchmark harness | 5 | Small | Not started | `09-framework-shootout` |
| 10 | Triton Inference Server multi-stage ensemble pipeline | 5 | Large | Not started | `10-triton-ensemble-pipeline` |
| 11 | Manual tensor parallelism with `torch.distributed` | 6 | Small | Not started | `11-manual-tensor-parallel` |
| 12 | Multi-replica serving + prefix-aware sticky load balancer | 6 | Large | Not started | `12-sticky-load-balancer` |
| 13 | Prometheus + Grafana observability stack for an inference server | 7 | Small | Not started | `13-observability-stack` |
| 14 | Canary/shadow deployment harness with automated quality diff | 7 | Large | Not started | `14-canary-shadow-harness` |
| 15 | Multi-stage Dockerfile + GPU-aware CI/CD benchmark gate | 8 | Small→Large | Not started | `15-docker-cicd-gate` |
| 16 | *(optional)* CPU-only serving shootout: ONNX Runtime quantized vs `llama.cpp` GGUF vs GPU FP16 | 9 | Small | Not started | `16-cpu-vs-gpu-serving` |
| 17 | *(optional)* Mini RAG pipeline with per-stage latency budgets, rate limiting, and prompt-injection guardrail | 9 | Large | Not started | `17-rag-pipeline-guardrails` |
| 18 | **Capstone (required)**: nano-vLLM — this *is* `00-my-engine` at M10, not a new repo | 10 | Capstone | Not started | `00-my-engine` |
| 19 | **Capstone**: multi-modal production pipeline (STT → LLM → TTS or similar) | 10 | Capstone | Not started | `19-multimodal-pipeline` |
| 20 | **Capstone**: cost-optimization case study with real cloud GPU numbers | 10 | Capstone | Not started | `20-cost-optimization-study` |
| 21 | **Capstone**: production-grade RAG service (retrieval + observability + CI gate + guardrails) | 10 | Capstone | Not started | `21-production-rag-service` |

## How to work a project
1. Read the matching phase in `ROADMAP.md` fully (Learn + Study-this-code sections) before writing code. Write the paper estimate and prediction into [`LAB-NOTEBOOK.md`](../LAB-NOTEBOOK.md) before running anything.
2. Do the matching lab(s) in `labs/README.md` first — they prime you with the exact real-world code patterns you're about to reimplement.
3. Build. Run the [`playbooks/benchmarking.md`](../playbooks/benchmarking.md) methodology on your result — every project should end with a real, honest numbers table, not just "it works."
4. Run [`playbooks/production-readiness-checklist.md`](../playbooks/production-readiness-checklist.md) against large projects before considering them done.
5. Apply the [keep rule](../HABITS.md#12-the-keep-rule-boring-wins) to every optimization; log the ones that fail in the notebook's graveyard.
6. Update this table's Status column and commit.

## Notes
Nothing is pre-built here on purpose — build each project yourself once you've studied the matching phase. Folders get created when you start a project, not before.

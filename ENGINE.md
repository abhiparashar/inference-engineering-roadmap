# The Spine Project: `my-engine`

One project runs through the whole roadmap. You build a small inference engine for **one model** by hand, and every phase adds one layer to it. The separate projects in [`projects/README.md`](projects/README.md) become practice reps. `my-engine` is what you're actually building.

```mermaid
flowchart LR
    M0[M0 serve it<br/>the boring way] --> M1[M1 forward pass<br/>+ KV-cache by hand]
    M1 --> M2[M2 profile it<br/>on a real GPU]
    M2 --> M3[M3 HTTP + streaming<br/>+ continuous batching]
    M3 --> M4[M4 paged KV, INT8,<br/>spec decode repro]
    M4 --> M5[M5 vs vLLM / SGLang<br/>gap decomposition]
    M5 --> M6[M6 tensor parallel<br/>+ router]
    M6 --> M7[M7 metrics, SLO,<br/>$ per 1M tokens]
    M7 --> M8[M8 container<br/>+ CI perf gate]
    M8 --> M10[M10 capstone:<br/>harden + write-up]
```

**Where it lives:** `projects/00-my-engine/`. Create it when you start M0, not before.

**The anchor model:** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Mac, Colab T4, any GPU). Scale up to [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) on a rented 24 GB+ GPU from M4. Why this model: [`HABITS.md`](HABITS.md#1-one-model-end-to-end).

| | Qwen3-0.6B | Qwen3-8B |
|---|---|---|
| Layers | 28 | 36 |
| Hidden size | 1024 | 4096 |
| Query heads / KV heads (GQA) | 16 / 8 | 32 / 8 |
| Head dim | 128 | 128 |
| MLP (SwiGLU) intermediate | 3072 | 12288 |
| Vocab | 151,936 | 151,936 |
| LM head tied to embedding? | yes | no |
| Params (computed from config) | ~0.60B | ~8.19B |

---

## The loop every milestone follows

```mermaid
flowchart LR
    E[1 Estimate<br/>on paper] --> P[2 Predict<br/>write the number] --> B[3 Build<br/>you type it] --> M[4 Measure<br/>fixed load, 3 runs] --> R[5 Profile<br/>before/after trace] --> L[6 Log<br/>notebook or graveyard]
    L --> E
```

1. **Estimate:** use the formulas in [`HABITS.md`](HABITS.md#5-do-the-arithmetic-first).
2. **Predict:** write the number in [`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md) *before* running.
3. **Build:** by hand. Reading reference code is fine. Copying it isn't.
4. **Measure:** follow [`playbooks/benchmarking.md`](playbooks/benchmarking.md): fixed load, percentiles, warm-up, 3 runs.
5. **Profile:** save the trace next to the numbers.
6. **Log:** kept changes go to the notebook. Failed ones go to the graveyard, with the reason.

**Correctness gate (it runs before every measurement, from M1 on):** greedy decoding from `my-engine` must produce the same tokens as Hugging Face `transformers` for a fixed set of 20 prompts × 64 tokens. In FP32 they should match exactly. In BF16/FP16, record the first position where they diverge; small late divergence is expected. A fast engine that produces wrong tokens has no value.

---

## Milestones

| M | Phase | You add to `my-engine` | Estimate first | Compare against | Done when |
|---|---|---|---|---|---|
| M0 | 0 | Nothing yet. Serve the model with existing tools. | Batch-1 decode ceiling on your machine | Your estimate | Streaming works via `curl`. tok/s recorded next to the estimate. |
| M1 | 1 | Forward pass by hand + KV-cache | KV bytes per token, speedup from the cache | HF `transformers` | Correctness gate passes. Cache vs no-cache tok/s explained. |
| M2 | 2 | One measured low-level win | Kernel launches per token, MBU, roofline position | M1 on the same GPU | Trace shows the bottleneck. One win kept, or one failure logged. |
| M3 | 3 | HTTP + SSE streaming + continuous batching | Little's Law concurrency, TTFT/TPOT | Naive and static batching | p50/p99 TTFT/TPOT table at 3 fixed loads |
| M4 | 4 | Paged KV + prefix sharing, INT8 weights, speculative decoding | Blocks per GPU, bytes saved, expected spec speedup | M3, and the paper's claim | Claim-vs-mine table for spec decoding |
| M5 | 5 | Nothing new. You measure the gap. | Where you think the gap is, before profiling | vLLM and SGLang, same harness | Gap decomposed into named, measured causes. OSS PR opened. |
| M6 | 6 | Tensor parallelism (TP=2) + prefix-aware router | All-reduce bytes and count per token | TP=1, round-robin | TP output matches TP=1. Cache-hit-rate gain measured. |
| M7 | 7 | Prometheus metrics, SLO, cost | $/1M tokens at your SLO | A hosted API's price for the same model | Dashboard + cost table with dates |
| M8 | 8 | Container + CI benchmark gate | Noise band, to set gate thresholds | Previous commit | CI fails on a deliberate regression |
| M9 | 9 | *(optional)* CPU/GGUF run of the same model | CPU bandwidth ceiling | Your GPU numbers | Only if you want breadth |
| M10 | 10 | Harden to capstone bar + write-up | Final gap to vLLM | vLLM | [Capstone bar](phases/phase-10/03-capstone-nano-vllm.md) met. One upstream fix merged. |

---

### M0 — Serve it the boring way (Phase 0, on your Mac)

Goal: by the end of week one, the model is no longer a black box behind someone else's API.

- Run Qwen3-0.6B with **llama.cpp's `llama-server`** (Metal on Mac, OpenAI-compatible endpoint), and separately with a ~30-line Hugging Face `transformers` script on `mps`.
- Hit the server with `curl`, with streaming on. Look at the raw SSE lines.
- **Estimate first:** look up your Mac chip's memory bandwidth. Compute ceiling = bandwidth ÷ weight bytes. Watch out: a GGUF Q8_0 file is about half the bytes of BF16, so redo the arithmetic for the file you actually load.
- **Log:** estimate vs measured tok/s for both runtimes, and why they differ.

### M1 — Forward pass and KV-cache by hand (Phase 1)

Optional warm-up: [Phase 1 lesson 9](phases/phase-1/09-build-gpt2-from-scratch.md) (GPT-2, simpler). Then build the real thing for Qwen3-0.6B. In `my-engine` you may use PyTorch tensor ops only: no `nn.Module` layers from `transformers`, no `generate()`.

What you implement, and the one new idea each piece teaches beyond GPT-2:

| Piece | What's new compared with GPT-2 |
|---|---|
| Load `safetensors` weights into plain tensors | You see exactly what's on disk |
| RMSNorm | No mean subtraction, no bias |
| RoPE (θ = 1,000,000) | Position goes *into* q and k, not added to the input |
| QK-norm | RMSNorm applied to each head's q and k before RoPE (Qwen3-specific) |
| GQA | 16 query heads share 8 KV heads, which halves the KV-cache |
| SwiGLU MLP | Three matrices (gate, up, down) instead of two |
| Tied LM head | Output projection reuses the embedding matrix |
| KV-cache | Preallocated tensors per layer, written at position `t` |

- **Estimate first:** KV bytes per token (answer in [`HABITS.md`](HABITS.md#5-do-the-arithmetic-first)). Also: how much faster generating token 500 is with the cache than without. Reason in FLOPs.
- **Done when:** correctness gate passes, and you have one table: tok/s with and without the cache at 64, 256, and 1024 generated tokens, next to your prediction.

### M2 — Profile it on a real GPU (Phase 2)

Move `my-engine` to Colab T4 (use FP16: the T4 has no BF16) or a rented GPU.

- **Estimate first:** batch-1 ceiling (T4 ≈ 320 GB/s ÷ 1.19 GB ≈ 268 tok/s), and the number of kernel launches per decode token (count the ops in one layer × 28).
- **Profile:** `torch.profiler` trace of one decode step. Record GPU-busy % of wall time, launches per token, top 5 kernels, MBU. Name the bottleneck: compute, memory, or overhead.
- **One win, chosen by the trace:** likely CUDA-graph capture of the decode step, `torch.compile`, or a fused RMSNorm in Triton. Then read the SASS of whatever kernel you touched ([lesson 11](phases/phase-2/11-one-level-below.md)).
- **Done when:** before/after traces are saved, and the win is kept under the [keep rule](HABITS.md#12-the-keep-rule-boring-wins) or logged in the graveyard.

### M3 — Serve many users (Phase 3)

- FastAPI server with an OpenAI-style streaming endpoint (SSE).
- Three schedulers behind one flag: **naive** (one request at a time), **static batching**, **continuous batching** (admit and evict at every decode step).
- A load generator with Poisson arrivals at a fixed QPS.
- **Estimate first:** with Little's Law, how many requests are in flight at your target QPS and latency? At what QPS should naive serving collapse?
- **Done when:** table of p50/p99 TTFT, p50/p99 TPOT, and throughput for each scheduler, at 3 fixed loads. The saturation knee is identified.

### M4 — Make each token cheaper (Phase 4)

Three additions. Each one is a separate notebook entry with its own prediction.

1. **Paged KV-cache + prefix sharing:** block pool, block table per sequence, reference counts, copy-on-write. *Estimate:* how many 16-token blocks fit in your free GPU memory?
2. **INT8 weight-only quantization, by hand:** per-channel scales, dequantize inside the matmul path. *Estimate:* bytes saved, and the resulting decode ceiling. Then measure the quality change (perplexity on a small text set).
3. **Speculative decoding: paper reproduction.** Draft model Qwen3-0.6B, target Qwen3-8B (24 GB+ GPU) or Qwen3-1.7B/4B if you're on a T4. Same tokenizer, so no remapping needed.
   - The claim: Leviathan et al., [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192), report **2×-3×** speedups (on T5-XXL).
   - *Estimate:* measure the acceptance rate α first. Expected tokens per target step = (1 − α^(γ+1)) / (1 − α) for draft length γ. Turn that into a predicted speedup, counting the draft's own cost.
   - **Done when:** you have a claim-vs-mine table (paper, your prediction, your measurement, reasons for each gap), measured at batch 1 *and* at your M3 batch size, where the speedup usually shrinks or disappears.

### M5 — Meet the masters (Phase 5)

- Serve the same model with **vLLM** and **SGLang** using the same harness, workload, and GPU, with tuned flags published.
- **Predict before profiling:** write down the three reasons you expect them to be faster than `my-engine`, with a guessed % for each.
- Profile all three and build a **gap decomposition** table: each cause, measured contribution, and whether you fix it in M10.
- Read nano-vllm end to end, then the vLLM V1 path ([`READING-LOG.md`](READING-LOG.md)). You'll recognize every piece.
- **OSS gate:** at least one PR or bug reproduction posted upstream. Use the concept → file map in [`CONTRIBUTING-UPSTREAM.md`](CONTRIBUTING-UPSTREAM.md#3-map-what-you-built--where-it-lives-upstream) to pick an issue in an area you built.

### M6 — Beyond one GPU (Phase 6)

- TP=2 inside `my-engine`: column-parallel q/k/v and gate/up, row-parallel o and down, two all-reduces per layer.
- **Estimate first:** for Qwen3-8B, all-reduces per decode token = 2 × 36 = 72. Bytes per token at batch 1 = 72 × 4096 × 2 B ≈ 576 KiB. Will latency or bandwidth dominate on your interconnect?
- A router in front of 2 replicas: round-robin vs prefix-aware hashing.
- **Done when:** TP=2 output matches TP=1 (correctness gate), and you have a cache-hit-rate + TTFT table for the two routing policies.

### M7 — Know the bill (Phase 7)

- Prometheus metrics in `my-engine`: TTFT/TPOT histograms, queue depth, running batch size, KV block usage.
- An SLO (e.g. p99 TTFT < 500 ms) and the max QPS that meets it.
- **Cost:** $/1M output tokens = GPU $/hour ÷ (tokens/sec at SLO × 3600) × 1,000,000. Compare with a hosted API's published price for the same model, with the date recorded.
- **Done when:** a cost table for `my-engine`, vLLM, and the hosted API, plus one sentence on what it would take to close the gap.

### M8 — Ship it (Phase 8)

- A multi-stage Docker image for `my-engine`. Cold start broken into its parts and measured.
- A CI job that runs a short benchmark and fails when tok/s or p99 regresses by more than your measured noise band.
- **Done when:** a deliberately slowed commit turns CI red.

### M10 — Capstone (Phase 10)

`my-engine` becomes the [nano-vLLM capstone](phases/phase-10/03-capstone-nano-vllm.md). You don't start over; you harden what you've already built against that brief's acceptance bar. Add one more capstone from [Phase 10](phases/phase-10/README.md) only if you have time.

The write-up is your portfolio: the gap decomposition from M5 updated, the claim-vs-mine table from M4, the cost table from M7, the graveyard, and the link to your merged upstream fix.

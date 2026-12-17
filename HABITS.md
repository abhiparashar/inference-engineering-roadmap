# The 12 Habits of a Top-1% Inference Engineer

Advice from an inference engineer at a top tech company in Bangalore, shared on X. This file connects each habit to a concrete rule in this repo, so the habit runs by default and doesn't depend on willpower.

| # | Habit | How this repo makes you do it | Where |
|---|---|---|---|
| 1 | Pick one open model and serve it yourself, end to end | One **anchor model** (Qwen3) used for every milestone. You serve it on day one and keep serving it until the capstone. | [`ENGINE.md`](ENGINE.md) M0 |
| 2 | Write down the number you expect before you change anything | Each notebook entry starts with a **prediction field**, filled in *before* the run. A prediction scorecard tracks how often you were right. | [`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md) |
| 3 | Build a tiny inference engine from scratch once | `my-engine` grows through milestones M1-M4 (Phases 1-4), **before** you open vLLM's source in Phase 5 | [`ENGINE.md`](ENGINE.md) |
| 4 | Spend more time in the profiler than in the editor | A milestone isn't done without a before/after profiler trace. You don't keep an optimization without one. | [`ENGINE.md`](ENGINE.md), [`playbooks/profiling.md`](playbooks/profiling.md) |
| 5 | Do the arithmetic before you open the profiler | Each notebook entry has a **paper estimate** field. Each milestone gives the estimate to do first. | Formulas below |
| 6 | Read serving-engine source like a novel, a little every day | 20 minutes a day, following a fixed reading order, one log line per session | [`READING-LOG.md`](READING-LOG.md) |
| 7 | Reproduce one paper's speedup on your own hardware | M4 has you reproduce the speculative decoding speedup with your own draft and target models | [`ENGINE.md`](ENGINE.md) M4 |
| 8 | Learn the hardware one level below where you work | You work in PyTorch, so one level below is kernels, and below that PTX/SASS. Phase 2 lesson 11 covers this. | [`phases/phase-2/11-one-level-below.md`](phases/phase-2/11-one-level-below.md) |
| 9 | Keep a log of every optimization that failed, and why | The **Graveyard** section of the notebook. You don't delete a failed experiment; you move it there. | [`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md#graveyard--optimizations-that-failed) |
| 10 | Sit with the people who pay the GPU bill | Every entry has a **cost** field. M7 prices your engine in $/1M tokens and compares it with what hosted APIs charge. | [`ENGINE.md`](ENGINE.md) M7 |
| 11 | Contribute one real fix to an open-source inference engine | Required gate: a PR opened during Phase 5, and one merged fix before you call the capstone done | [`resources/README.md`](resources/README.md#your-first-oss-contribution-the-real-top-1-differentiator) |
| 12 | Pick boring, measurable wins over clever ones | The **keep rule** (below) decides whether a change stays. Its order of attack puts cheap config wins before custom kernels. | Keep rule below |

---

## 1. One model, end to end

**Anchor model: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)**, scaling to [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) once you rent a GPU.

Why this one:
- It runs on an Apple Silicon Mac, a free Colab T4, and any rented GPU.
- 0.6B and 8B share the same architecture and tokenizer. Code you write for the small one works on the big one by changing the config.
- Being the same family also makes 0.6B a natural **draft model** for 8B in speculative decoding (M4).
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) is about 1,200 lines and uses Qwen3-0.6B as its example model. It's the best single file set to read after you build your own.
- vLLM and SGLang both support it, so the Phase 5 comparison is apples to apples.

"End to end" means: weights on disk → your code → HTTP → a client streaming tokens → metrics → a $/1M-token number. Stopping at "it generates text" doesn't count.

## 2. Predict first

Rule: **no run without a written prediction.** Fill in the prediction field of the notebook entry, then run.

How you were wrong is the lesson. "I predicted 80 tok/s and got 31" is useful information. "It got faster" isn't.

## 3. Build the tiny engine before reading the big one

Order matters. In Phases 1-4 you build `my-engine` yourself: forward pass, KV-cache, batching, paged KV, quantization, speculative decoding. Then in Phase 5 you read vLLM. By then every file answers a question you already had.

## 4. Live in the profiler

- Each milestone has a **Profile** step: a trace from before your change and one from after.
- Target ratio: for each hour editing, an hour or more reading traces (`torch.profiler`, Nsight Systems, `ncu`, `py-spy`).
- "It's faster" without a trace showing *which kernel* or *which gap* shrank is just a claim.

## 5. Do the arithmetic first

These formulas cover most estimates in this roadmap. Write one into the notebook before each run.

| What | Formula | Qwen3-0.6B (BF16) | Qwen3-8B (BF16) |
|---|---|---|---|
| Weight bytes | params × bytes per param | 0.596B × 2 ≈ **1.19 GB** | 8.19B × 2 ≈ **16.4 GB** |
| KV-cache per token | 2 (K and V) × layers × kv_heads × head_dim × bytes | 2×28×8×128×2 = **112 KiB** | 2×36×8×128×2 = **144 KiB** |
| KV for one 4k-token sequence | KV per token × 4096 | **448 MiB** | **576 MiB** |
| Batch-1 decode ceiling | memory bandwidth ÷ weight bytes | 100 GB/s Mac → **~84 tok/s** | A100 80GB (2.0 TB/s) → **~124 tok/s** |
| Prefill time (compute-bound) | 2 × params × prompt tokens ÷ (peak FLOPs × efficiency) | 1k tokens = 1.19 TFLOP | 1k tokens = 16.4 TFLOP |
| Concurrency you need | Little's Law: in-flight = arrival rate × latency | 5 req/s × 4 s = 20 in flight | same |
| Max concurrent sequences | (GPU memory − weights − overhead) ÷ KV per sequence | | 80 GB card: (80 − 16.4 − ~4) ÷ 0.56 GB ≈ **100** at 4k |

The parameter counts come from each model's `config.json`. These are paper estimates, not measurements. **Expect your measurement to miss them, and explain the gap.** One example to try: on a big GPU, Qwen3-0.6B at batch 1 will be nowhere near its bandwidth ceiling. Write down why before you profile (hint: [Phase 2 lesson 6](phases/phase-2/06-overhead-bound-and-cuda-graphs.md)).

## 6. Read source daily

20 minutes a day beats a 6-hour weekend binge. Engines are big, and what you need is familiarity built a little at a time. Reading order and log: [`READING-LOG.md`](READING-LOG.md).

## 7. Reproduce a paper's speedup

Pick a claim and measure it on your own hardware. Then write a **claim vs mine** table: paper number, your number, and the reasons they differ (hardware, model pair, acceptance rate, batch size). Most claims shrink when you do this. Working out why is the skill you're building. Default target: speculative decoding, in [`ENGINE.md`](ENGINE.md) M4. The longer version is [capstone: paper reproduction](phases/phase-10/06-capstone-paper-reproduction.md).

## 8. One level below

You write PyTorch, so one level below is the kernels PyTorch launches. Below that is the PTX/SASS those kernels compile to. You don't need to write SASS. You need to *read* enough to answer questions like "did tensor cores run?", "is this load 128 bits wide?", and "is this kernel spilling registers?". Covered in [Phase 2 lesson 11](phases/phase-2/11-one-level-below.md).

## 9. The failure log

When an optimization doesn't help, record it in the [Graveyard](LAB-NOTEBOOK.md#graveyard--optimizations-that-failed): what you expected, what you got, why, and what would have to change for it to work. Re-read the graveyard at the start of each phase. After a year, this log is your judgment.

## 10. Know the bill

While you're learning, the GPU bill is your own rental spend. Treat it like a production bill:
- Every notebook entry records **$ spent** and, where it applies, **$/1M tokens**.
- At M7, price your engine at its SLO and compare it with the per-token price hosted providers charge for the same model. Record the date, because prices change.
- Once you have a job, ask to see the real inference bill: which models, which GPUs, what utilization. Cost tells you what matters faster than papers do.

## 11. One real fix upstream

Progression in [`resources/README.md`](resources/README.md#your-first-oss-contribution-the-real-top-1-differentiator). Gates:
- **Phase 5 exit:** at least one PR or bug reproduction posted to vLLM, SGLang, llama.cpp, or nano-vllm.
- **Before the capstone is done:** one merged fix with real substance, i.e. a bug or perf fix, not a typo.

## 12. The keep rule (boring wins)

Keep a change only if **all** of these hold:
1. The win is larger than the noise band. Run 3 times at a fixed load; the gain must beat the run-to-run spread.
2. The win shows up at **p99** under realistic load, not just in a batch-1 microbenchmark.
3. The correctness gate still passes (greedy output matches the reference).
4. You can explain the win with a trace (habit 4) and roughly predict it (habit 5).

**Order of attack**, cheapest first: configuration (batch size, `max_num_batched_tokens`, dtype) → batching/scheduling → CUDA graphs / `torch.compile` → quantization → custom kernels. Most real 20% wins come from the first three.

---

## A weekly rhythm (10-15 h/week)

| When | What |
|---|---|
| Every day, 20 min | One [`READING-LOG.md`](READING-LOG.md) session |
| Each build session | Notebook entry first (estimate + prediction), then build, measure, profile |
| End of week | Fill the prediction scorecard. Move failures to the graveyard. Total the week's GPU spend. |
| Start of each phase | Re-read the graveyard |

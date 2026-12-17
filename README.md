# Inference Engineering Roadmap

A practical, project-driven path from newbie → **top 1% inference engineer**: someone who can build, profile, optimize, scale, and operate model-serving systems — not just call an API.

**Inference engineering** = taking a trained model and serving it to real users fast, cheap, and reliably. Training gets headlines; inference is where >90% of production AI compute cost lives (ChatGPT, Google AI Overviews, Instagram ranking, Netflix recommendations).

---

## Start here

1. **[`GETTING-STARTED.md`](GETTING-STARTED.md)** ← read this first. Prerequisites, and (critically) **how to get GPU access** — including what you can and cannot do on an Apple Silicon Mac.
2. **[`HABITS.md`](HABITS.md)** — the 12 habits of a top-1% inference engineer, and the concrete rule in this repo that enforces each one.
3. **[`ENGINE.md`](ENGINE.md)** — **the spine project.** One model (Qwen3), one engine you build by hand, growing one milestone per phase from "serve it with existing tools" to "harden it against vLLM". This is the thing you are actually building.
4. **[`ROADMAP.md`](ROADMAP.md)** — the full 11-phase track: what to learn, read, and study for each milestone.
5. **[`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md)** — predict → measure → explain, for every experiment. Includes the **graveyard** of failed optimizations and your GPU bill.
6. **[`READING-LOG.md`](READING-LOG.md)** — 20 minutes a day of serving-engine source (nano-vllm → vLLM V1 → SGLang), in a fixed order, one log line per session.
7. **[`CONTRIBUTING-UPSTREAM.md`](CONTRIBUTING-UPSTREAM.md)** — how to land real fixes in **vLLM and SGLang**: a map from what you built in `my-engine` to their source files, then finding issues, dev setup, repro, root cause, tests, PR format, and the review loop.
8. **[`projects/README.md`](projects/README.md)** — the spine milestones plus 21 practice projects mapped to phases. Nothing pre-built; you build them.
9. **[`labs/README.md`](labs/README.md)** — bite-sized "read this exact file in this real repo and answer this" exercises per phase.
10. **[`playbooks/`](playbooks/)** — reusable methodology: [benchmarking](playbooks/benchmarking.md), [profiling](playbooks/profiling.md), [production readiness](playbooks/production-readiness-checklist.md).
11. **[`GLOSSARY.md`](GLOSSARY.md)** — every acronym in this repo (TTFT, TPOT, HBM, MIG, TP/PP, roofline...) in plain English.
12. **[`resources/README.md`](resources/README.md)** — books (incl. free online ones), papers, **must-read engineering posts mapped to each milestone**, official engine design docs, communities, and OSS repos to read.

## The 11 phases

| Phase | Topic | Core question it answers |
|---|---|---|
| 0 | Systems & ML Foundations | How does a computer actually run my model? |
| 1 | Transformer Internals & Inference Math | What happens, tensor by tensor, to generate one token? |
| 2 | GPU Architecture & Low-Level Perf | Why is my model slow — compute, memory, or overhead? |
| 3 | Serving Fundamentals (batching, queueing, scheduling) | How do I serve many users at once without wrecking tail latency? |
| 4 | Optimization (quantization, PagedAttention, speculative decoding) | How do I make it 10-100x cheaper? |
| 5 | Production Frameworks (vLLM, TensorRT-LLM, Triton, TGI, SGLang) | How do the real engines work internally? |
| 6 | Distributed Inference (TP/PP, disaggregation, load balancing) | How do I serve a model too big for one GPU, to millions of users? |
| 7 | Observability, Reliability, Cost (SRE for inference) | How do I know it's healthy, and what does it cost per token? |
| 8 | MLOps Glue (Docker, K8s, CI/CD, IaC) | How do I ship and roll it back safely? |
| 9 | *(Optional)* Beyond LLMs (recsys/vision/speech, TPU/Inferentia/CPU, edge, security, RAG) | What about the 50% of inference that isn't an LLM? |
| 10 | Capstones | Can I prove all of the above with real artifacts? |

Full diagrams: [`assets/roadmap-diagram.md`](assets/roadmap-diagram.md).

## How this repo is meant to be used

- **One model, one engine, end to end.** Every phase adds a milestone to `my-engine` ([`ENGINE.md`](ENGINE.md)) for the same anchor model. You build a tiny engine yourself in Phases 1-4, *then* read vLLM in Phase 5.
- **Predict before you measure.** Every experiment starts with a paper estimate and a written prediction in [`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md). Failures go to the graveyard, never the trash.
- **Boring, measurable wins.** A change is kept only if it passes the [keep rule](HABITS.md#12-the-keep-rule-boring-wins): beats the noise band, holds at p99, keeps outputs correct, and is explained by a trace.
- **Ratio discipline**: 1 hour reading → 3 hours building/profiling/reading source code. Top 1% comes from hours inside a profiler and inside other people's codebases, not papers read.
- **Every phase ends with a committed artifact** (a benchmark table, a profiler screenshot + writeup, a working service). If a phase produced no artifact, it isn't finished. See the exit-artifact rule in [`ROADMAP.md`](ROADMAP.md).
- **Be honest in your numbers.** Follow [`playbooks/benchmarking.md`](playbooks/benchmarking.md) — percentiles at fixed load, never averages of "as fast as possible" loops.

## Progress

Track status in [`projects/README.md`](projects/README.md) (spine milestones first) and commit as you go. Suggested pace for a part-time newbie (10-15 hr/week): **~7-8 months** end to end, less if you skip the optional Phase 9. Phases 2-4 (milestones M2-M4) are where real differentiation happens — don't rush them.

Two gates no phase can skip: a **reproduced paper speedup** (M4) and **one merged fix in an open-source inference engine** (before the capstone is done).

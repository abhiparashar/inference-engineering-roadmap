# Consolidated Resources

Everything referenced across the roadmap, in one place, so you can use it as a reading queue instead of hunting through phases. Phase numbers tell you *when* it becomes relevant.

---

## Books

| Book | Author | Phase | What to read |
|---|---|---|---|
| Designing Data-Intensive Applications | Kleppmann | 0, 3 | Ch. 1-2 early; Ch. 8 during Phase 3 (tail latency, distributed trouble) |
| Computer Systems: A Programmer's Perspective | Bryant & O'Hallaron | 0-2 | Ch. 1, 6 (memory hierarchy), 9 (virtual memory) — the last one makes PagedAttention obvious |
| Programming Massively Parallel Processors | Kirk, Hwu, El Hajj | 2 | Ch. 1-6 minimum (CUDA model, memory, tiling) |
| Designing Machine Learning Systems | Chip Huyen | 5, 8 | Ch. 7 (deployment), 9-10 (infrastructure/MLOps) |
| Systems Performance | Brendan Gregg | 7 | Methodology chapters (USE method); reference the rest |
| Site Reliability Engineering (free online) | Google | 7 | Ch. 4 (SLOs), Ch. 6 (monitoring distributed systems) |
| [Inference Engineering](https://www.baseten.co/inference-engineering/) (free to read online) | Philip Kiely (Baseten, 2026) | 0-8 | The closest thing to a textbook for this exact job: runtime, infrastructure, tooling, production. Read the chapter matching each phase. |
| [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (free) | Austin, Douglas et al. (Google DeepMind) | 1, 2, 6 | Part 1 (rooflines) with Phase 2; Part 7 ([inference](https://jax-ml.github.io/scaling-book/inference)) and Part 8 (serving LLaMA) with Phases 4-6. The best "do the arithmetic first" training available. Written for TPUs; the math transfers. |
| Build a Large Language Model (From Scratch) | Sebastian Raschka | 1 | Ch. 2-5 alongside Phase 1. Its companion repo has a [standalone Qwen3 from-scratch notebook](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3) (with and without KV-cache). Use it to *check* your M1, not to copy. |
| AI Engineering | Chip Huyen (O'Reilly, 2025) | 4, 7 | Ch. 9 (inference optimization) for the product/cost view of Phases 4 and 7 |
| Performance Modeling and Design of Computer Systems | Mor Harchol-Balter | 3 | Queueing theory done properly: M/M/1, M/G/1, why p99 explodes near saturation. Read the single-server queueing chapters during Phase 3. |
| Computer Architecture: A Quantitative Approach | Hennessy & Patterson | 2 | The GPU and memory-hierarchy chapters. "One level below" for the hardware itself (habit 8). |
| [Performance Analysis and Tuning on Modern CPUs](https://github.com/dendibakh/perf-book) (free) | Denis Bakhvalov | 9 | CPU-side "one level below": caches, SIMD, perf counters. For `llama.cpp`/CPU serving. |
| [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (free) | Hugging Face | 6 | Training-focused, but the clearest visual explanation of TP/PP/EP and collectives |
| [Machine Learning Engineering Open Book](https://github.com/stas00/ml-engineering) (free) | Stas Bekman | 5-8 | Field notes on GPUs, networking, storage, debugging hangs. A reference, not a cover-to-cover read. |

## Papers (roughly in reading order)

| Paper | Why it matters | Phase |
|---|---|---|
| Attention Is All You Need (Vaswani et al., 2017) | The architecture everything else optimizes | 1 |
| FlashAttention / FlashAttention-2 (Dao et al.) | IO-aware attention; the canonical "memory movement is the bottleneck" result | 2 |
| Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22) | Origin of iteration-level / continuous batching | 3 |
| Efficient Memory Management for LLM Serving with PagedAttention (vLLM, SOSP '23) | KV-cache paging; the basis of modern serving | 4 |
| GPTQ (Frantar et al.) | Post-training weight quantization with error compensation | 4 |
| AWQ (Lin et al.) | Activation-aware quantization; widely used in production stacks | 4 |
| Fast Inference from Transformers via Speculative Decoding (Leviathan et al.) | Draft-and-verify decoding | 4 |
| Megatron-LM (Shoeybi et al.) | Tensor/pipeline parallelism mechanics | 6 |
| DistServe (OSDI '24) | Prefill/decode disaggregation, goodput framing | 6 |
| Splitwise (Microsoft, ISCA '24) | Phase-splitting LLM inference across hardware pools | 6 |
| Mooncake (Moonshot AI) | KV-cache-centric disaggregated production architecture | 6 |
| DLRM (Naumov et al., Meta) | Recommendation inference: embedding-dominated, not FLOP-dominated | 9 |

## Must-read engineering posts, by milestone

Specific posts, in the order you need them. Read each one *after* writing your own prediction for its topic in [`LAB-NOTEBOOK.md`](../LAB-NOTEBOOK.md). Then compare.

| Post | Author / source | Milestone | Why |
|---|---|---|---|
| [GPT in 60 Lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/) | Jay Mody | M1 | The smallest complete forward pass. Warm-up before your Qwen3 one. |
| [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | kipply | M0-M2 | The original "estimate it on paper" post: KV-cache size, memory-bound decode, latency from first principles. Habit 5 in one article. |
| [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | Databricks | M2-M3 | Defines TTFT/TPOT/MBU the way the industry uses them |
| [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) | Horace He | M2 | Compute vs memory vs overhead. Read twice. |
| [GPU Glossary](https://modal.com/gpu-glossary) | Modal | M2 | Every GPU term (SM, warp, PTX, SASS, tensor core) explained and cross-linked |
| [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM) | Simon Boehm | M2 | A naive kernel improved step by step toward cuBLAS speed, each step explained in terms of memory traffic. The best "one level below" walkthrough. |
| [Inside NVIDIA GPUs: Anatomy of high performance matmul kernels](https://aleksagordic.com/blog/matmul) | Aleksa Gordić | M2 | GPU architecture and PTX/SASS up to modern tensor-core pipelines. Pairs with [Phase 2 lesson 11](../phases/phase-2/11-one-level-below.md). |
| [Accelerating Generative AI with PyTorch II: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) | PyTorch team | M2, M4 | `torch.compile` + CUDA graphs + INT8/INT4 + speculative decoding in under 1,000 lines. Shows exactly the boring wins of habit 12. |
| [How continuous batching enables 23x throughput](https://www.anyscale.com/blog/continuous-batching-llm-inference) | Anyscale | M3 | The continuous-batching explainer |
| [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) | LMSYS / SGLang team | M4 | RadixAttention prefix reuse, explained by its authors |
| [FlashAttention-3](https://tridao.me/blog/2024/flash3/) | Tri Dao et al. | M4 | How attention kernels use Hopper hardware (asynchrony, FP8) |
| [Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) | NVIDIA | M4 | Survey of batching, paging, quantization, and speculative decoding from the hardware vendor's view |
| [vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://vllm.ai/blog/2025-01-27-v1-alpha-release) | vLLM team | M5 | Why vLLM was rewritten: lessons from V0 and the design of V1 |
| [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/anatomy-of-vllm) | Aleksa Gordić | M5 | A file-by-file walk through the V1 engine. Read it with your [reading log](../READING-LOG.md) open. |
| [SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer](https://lmsys.org/blog/2024-12-04-sglang-v0-4/) | SGLang team | M5, M6 | Hiding CPU scheduling overhead behind GPU work, plus a prefix-aware router (your M6) |
| [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) | Horace He / Thinking Machines | M1, M5 | Why `temperature=0` still varies across batch sizes. Explains why your correctness gate might break. |
| [DistServe retrospective](https://hao-ai-lab.github.io/blogs/distserve-retro/) | Hao AI Lab | M6 | Prefill/decode disaggregation, from the authors, after the industry adopted it |
| [Deploying DeepSeek with PD Disaggregation and Large-Scale EP on 96 H100s](https://lmsys.org/blog/2025-05-05-large-scale-ep/) | SGLang team | M6 | Real large-scale serving: expert parallelism, disaggregation, measured |
| [Optimizing AI Inference at Character.AI](https://research.character.ai/optimizing-inference/) | Character.AI | M7 | Serving cost cut through KV-cache design and INT8. Cost-first engineering. |
| [DeepSeek-V3/R1 Inference System Overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) | DeepSeek | M7 | A real production fleet's throughput, GPU count, and cost-vs-revenue numbers. "Sit with the people who pay the GPU bill" in document form (habit 10). |
| [InferenceX (formerly InferenceMAX)](https://inferencex.semianalysis.com/) | SemiAnalysis | M5, M7 | Open, continuously re-run benchmark of vLLM/SGLang/TensorRT-LLM across GPUs, reported as cost per million tokens. Compare your M7 table against it. |

## Engine design docs (official, kept current)

Read these before the source files they describe. Each one is shorter than the code and written by the people who maintain it.
- vLLM design docs: [architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html), plus the pages on prefix caching, paged attention, CUDA graphs, `torch.compile`, metrics, and multiprocessing under [`docs/design/`](https://github.com/vllm-project/vllm/tree/main/docs/design)
- vLLM [profiling guide](https://docs.vllm.ai/en/latest/contributing/profiling.html)
- SGLang [learning materials](https://github.com/sgl-project/sgl-learning-materials) (slides and talks by the core team) and the [developer guide](https://docs.sglang.io/docs/developer_guide/contribution_guide)

## Communities (where the experts answer questions)

- [GPU MODE](https://github.com/gpu-mode/lectures): lecture series and Discord on GPU programming, kernels, and inference. The best place to learn habit 8 from practitioners.
- [vLLM Slack](https://slack.vllm.ai): `#pr-reviews` and the topic channels
- SGLang Slack: linked from SGLang's PR template and docs

## Engineering blogs worth reading regularly

**Inference-specific (highest signal):**
- [vLLM blog](https://blog.vllm.ai/) — release notes double as inference-optimization tutorials
- [Anyscale blog](https://www.anyscale.com/blog) — the continuous batching explainer is required reading (Phase 3)
- [LMSYS org blog](https://lmsys.org/blog/) — SGLang, RadixAttention, serving benchmarks
- [NVIDIA Technical Blog](https://developer.nvidia.com/blog/) — TensorRT-LLM, CUDA, Nsight, quantization
- [HuggingFace blog](https://huggingface.co/blog) — TGI, quantization (bitsandbytes/GPTQ/AWQ), practical deployment
- [PyTorch blog](https://pytorch.org/blog/) — `torch.compile`, CUDA graphs, "Accelerating Generative AI" series
- Inference-cost-focused startups (unusually detailed engineering writeups): **Baseten**, **Modal**, **Together AI**, **Fireworks AI**, **Character.AI** engineering blogs

**Systems/perf fundamentals:**
- [Horace He — "Making Deep Learning Go Brrrr From First Principles"](https://horace.io/brrr_intro.html) (Phase 2 — read this twice)
- [Lilian Weng — "Large Transformer Model Inference Optimization"](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) (Phase 1/4 orientation)
- [Marc Brooker (AWS)](https://brooker.co.za/blog/) — queueing, tail latency, distributed systems reality
- [Julia Evans](https://jvns.ca/) — systems/networking/debugging fundamentals explained accessibly
- [Jay Alammar — Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (Phase 1)

**Scale/platform case studies:**
- [Uber Engineering — Michelangelo](https://www.uber.com/blog/michelangelo-machine-learning-platform/), Netflix Tech Blog, Meta AI blog, Google Cloud AI/GKE blog (GPU autoscaling), AWS ML blog (Inferentia/Trainium)

## Open-source codebases to read (not just install)

| Repo | Read this specifically | Phase |
|---|---|---|
| `karpathy/nanoGPT` | `model.py` — whole GPT in ~300 lines | 1 |
| `huggingface/transformers` | `models/llama/modeling_llama.py` — KV-cache handling in plain PyTorch | 1 |
| `Dao-AILab/flash-attention` | README algorithm section + kernel tiling comments | 2 |
| `pytorch/pytorch` | `aten/src/ATen/native/cuda/` — real kernel structure | 2 |
| `vllm-project/vllm` | `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_manager.py`, `vllm/v1/core/block_pool.py`, `vllm/entrypoints/openai/`, `vllm/benchmarks/serve.py` | 3, 4, 5, 7 |
| `GeeeekExplorer/nano-vllm` | the whole repo (~1,200 lines); `nanovllm/engine/` first | 3, 4, 5 — read before vLLM ([`READING-LOG.md`](../READING-LOG.md)) |
| `huggingface/text-generation-inference` | Rust router queue/batching logic | 3, 5 |
| `triton-inference-server/server` | `config.pbtxt` dynamic batching + ensemble models | 5 |
| `sgl-project/sglang` | RadixAttention prefix-sharing tree | 4, 5 |
| `NVIDIA/TensorRT-LLM` | In-flight batching + quantization toolkit | 5 |
| `ray-project/ray` | Ray Serve autoscaling + deployment graphs | 5, 6 |
| `NVIDIA/Megatron-LM` | `ColumnParallelLinear` / `RowParallelLinear` | 6 |
| `microsoft/DeepSpeed` | Tensor-parallel inference kernels, ZeRO-inference offload | 6 |
| `ggerganov/llama.cpp` | GGUF format, CPU SIMD kernels, Metal backend | 9 |
| `microsoft/onnxruntime` | Execution provider abstraction | 9 |
| `pytorch/executorch` | On-device/edge runtime | 9 |
| `facebookresearch/faiss` / `qdrant/qdrant` | ANN index internals (HNSW/IVF) | 9 |
| `ray-project/llmperf` | Reference LLM load-testing harness | 3, 5 |

## Tools checklist by phase

- **Phase 0-1**: Python, PyTorch, `transformers`, FastAPI, `httpx`
- **Phase 2**: `nvidia-smi`, Nsight Systems, Nsight Compute, `torch.profiler` + Perfetto/`chrome://tracing`, `triton`, `py-spy`
- **Phase 3**: `locust` (or `k6`/`vegeta`), `asyncio`, vLLM's `benchmark_serving.py` as a reference harness
- **Phase 4**: `bitsandbytes`, `auto-gptq`, `autoawq`, `torch.compile`, CUDA graphs
- **Phase 5**: vLLM, TGI, Triton Inference Server, TensorRT-LLM, Ray Serve, Docker
- **Phase 6**: `torch.distributed`/NCCL, NGINX or Envoy (routing), multi-GPU box
- **Phase 7**: `prometheus_client`, Prometheus, Grafana, DCGM exporter, structured logging
- **Phase 8**: Docker (multi-stage), Kubernetes, Helm, GitHub Actions, Terraform
- **Phase 9**: ONNX Runtime, `llama.cpp`, FAISS/Qdrant, ExecuTorch/CoreML/TFLite

---

## Staying current (after the roadmap, forever)

- **Conferences to follow proceedings of** (papers here become production practice within ~12 months): **MLSys**, **OSDI**, **SOSP**, **NSDI**, **ASPLOS/ISCA** (hardware), **NVIDIA GTC** talks (free recordings — often the most practical content available).
- **Watch these repos' releases** on GitHub: `vllm`, `sglang`, `TensorRT-LLM`, `text-generation-inference`, `llama.cpp`, `flash-attention`. Release notes are a free curriculum on what's currently state of the art.
- **Read the issue trackers**, not just the docs. Real performance problems, regressions, and workarounds live in GitHub issues and PR discussions — this is where you learn how experienced engineers reason about these systems.

## Your first OSS contribution (the real top-1% differentiator)

Reading source code makes you good; contributing makes it verifiable. A merged PR in a serving framework is worth more than any certificate. **The full step-by-step guide for vLLM and SGLang (finding issues, dev setup, repro, root cause, tests, PR format, review) is [`CONTRIBUTING-UPSTREAM.md`](../CONTRIBUTING-UPSTREAM.md).** The progression that works:

1. **Learn the workflow on something real and small.** A docs fix that corrects behavior users actually hit, or a missing test. Not a lone typo: vLLM explicitly discourages one-off busywork PRs.
2. **Reproduce and triage a bug**: pick an open performance/correctness issue, reproduce it locally, post a minimal reproduction with profiler evidence. Maintainers value this enormously and it's often the hardest part of the fix.
3. **Add a benchmark or test** for an existing feature — low review risk, high learning, directly uses your [`playbooks/benchmarking.md`](../playbooks/benchmarking.md) skills.
4. **Fix a small bug** you triaged in step 2.
5. **Implement a feature** (a new quantization backend hook, a scheduler policy option, a metric) — by now you know the codebase and the maintainers know you.

Do steps 1-2 during Phase 5, when you're already deep in these codebases anyway. **These are gates, not suggestions** ([`HABITS.md`](../HABITS.md#11-one-real-fix-upstream)): a PR or bug reproduction posted is required to exit Phase 5, and one merged substantive fix (step 4 or 5 — not a typo) is required before the capstone counts as done. Your `my-engine` gap decomposition (M5) and reading log are the best source of real, fixable issues.

## Career layer — what this roadmap qualifies you for

Job titles that map to this skillset: **Inference Engineer**, **ML Systems Engineer**, **Performance Engineer (ML)**, **ML Platform/Infrastructure Engineer**, **GPU/Kernel Engineer** (with more Phase 2 depth), **AI Infrastructure SRE** (with more Phase 7-8 depth).

What interviews for these roles actually probe (map each to a phase):
- "Walk me through what happens when a request hits your inference server." → Phases 1, 3
- "Your p99 latency doubled after a deploy; how do you debug it?" → Phases 2, 7 (methodology matters more than the answer)
- "How would you cut serving cost in half?" → Phases 4, 6, 7 (expect follow-ups on quality tradeoffs)
- "Design a serving system for N QPS with a p99 SLO of X ms." → Phases 3, 6 (capacity math, Little's Law, batching tradeoffs)
- "This model doesn't fit on one GPU. Options?" → Phases 4, 6 (quantize, shard, offload — with tradeoffs)
- Deep-dive on your own projects → this is why the *artifact-per-phase* rule matters. Your capstone writeups with honest numbers are the interview.

Portfolio presentation tips: for each project, publish a short writeup with (1) the problem, (2) baseline numbers, (3) what you changed, (4) after numbers with percentiles, (5) what you'd do next and why. That structure signals seniority far more than the code itself.

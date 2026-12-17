# Reading Log — Serving-Engine Source, 20 Minutes a Day

Habit 6 from [`HABITS.md`](HABITS.md): read the source code of serving engines like a novel, a little every day. You won't understand everything on the first pass. What you're after is familiarity: after three months the vLLM tree feels like a town you've lived in.

## How to read

- **Pin a commit.** Write `git rev-parse --short HEAD` in the log entry. vLLM changes weekly and files move. If a path below doesn't exist, `git grep` for the class name.
- **One question per session.** Read with a question, not "from the top". Each stop below gives you one.
- **Keep `my-engine` open next to it.** Each time you find something your engine lacks, write it down. That list becomes your M5 gap decomposition and your M10 to-do list.
- **20 minutes, then stop.** Consistency matters more than session length.

## Reading order

Read these in order, starting with **Stage 1 during Phase 1-2**. Each row takes about 1-3 sessions.

### Stage 1 — nano-vllm (~1,200 lines, same model as yours)

[`GeeeekExplorer/nano-vllm`](https://github.com/GeeeekExplorer/nano-vllm). Small enough to read completely, and its example model is Qwen3-0.6B, your anchor model.

| # | File | Question to answer |
|---|---|---|
| 1 | `nanovllm/llm.py`, `nanovllm/engine/llm_engine.py` | What happens between `generate()` and the first scheduler call? |
| 2 | `nanovllm/engine/sequence.py` | What state does one request carry? Which fields change each step? |
| 3 | `nanovllm/engine/scheduler.py` | When does it run prefill vs decode? What does it do when memory runs out? |
| 4 | `nanovllm/engine/block_manager.py` | How are prefix blocks found and shared? What is hashed? |
| 5 | `nanovllm/engine/model_runner.py` | Where are CUDA graphs captured, and for which batch sizes? |
| 6 | `nanovllm/models/qwen3.py` | Compare it line by line with your M1 forward pass. What did they do differently? |
| 7 | `nanovllm/layers/` (attention, linear, sampler) | Where does the paged KV-cache get written? How is TP split in `linear.py`? |

### Stage 2 — vLLM V1: one request, end to end (Phase 3-5)

[`vllm-project/vllm`](https://github.com/vllm-project/vllm). Follow a single request through the system. First session: read Aleksa Gordić's [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/anatomy-of-vllm) and the official [architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) as your map. The design pages under `docs/design/` (prefix caching, CUDA graphs, metrics) are worth reading before their source files.

| # | File | Question to answer |
|---|---|---|
| 8 | `vllm/entrypoints/openai/api_server.py` | Which function handles `/v1/chat/completions`, and what does it hand the request to? |
| 9 | `vllm/v1/engine/async_llm.py` | How does the API process talk to the engine core? Why are they separate processes? |
| 10 | `vllm/v1/engine/core.py` | What does one `step()` do, in order? |
| 11 | `vllm/v1/core/sched/scheduler.py` | How is the token budget split between running and waiting requests? What triggers preemption? |
| 12 | `vllm/v1/core/sched/output.py` | What exactly does the scheduler send to the workers each step? |
| 13 | `vllm/v1/core/kv_cache_manager.py` | How does allocation fail, and who handles that failure? |
| 14 | `vllm/v1/core/block_pool.py`, `kv_cache_utils.py` | How are blocks hashed for prefix caching? What gets evicted first? |
| 15 | `vllm/v1/worker/` (GPU worker + model runner) | How are inputs from many requests flattened into one batch? Where are CUDA graphs used? |
| 16 | `vllm/v1/attention/backends/flash_attn.py` | How does the block table reach the attention kernel? |
| 17 | `vllm/model_executor/models/qwen3.py` | Compare it with nano-vllm's and yours. What do the extra lines handle? |
| 18 | `vllm/v1/engine/output_processor.py` | How does detokenization stay out of the hot path? |

### Stage 3 — scale-out and other designs (Phase 5-6)

| # | File | Question to answer |
|---|---|---|
| 19 | `vllm/model_executor/layers/linear.py` | Find the column- and row-parallel linear layers. Where is the all-reduce? |
| 20 | `vllm/distributed/parallel_state.py` | How are TP/PP process groups built? |
| 21 | `vllm/v1/executor/multiproc_executor.py` | How does one step get broadcast to N GPU workers? |
| 22 | SGLang `python/sglang/srt/mem_cache/radix_cache.py` | How does a radix tree beat block hashing for prefix reuse? When doesn't it? |
| 23 | SGLang `python/sglang/srt/managers/scheduler.py` | How does SGLang's scheduling policy differ from vLLM's? |
| 24 | llama.cpp `ggml` CPU matmul for one quant type | What does a quantized dot product look like in SIMD? |

After Stage 3, keep going with what's live: read one merged PR a day in vLLM or SGLang (filter by labels like `performance`). Reviews of real PRs show how maintainers think, and they lead straight into habit 11. The full contribution workflow is in [`CONTRIBUTING-UPSTREAM.md`](CONTRIBUTING-UPSTREAM.md).

## Log

One line per session. Newest first.

| Date | Repo @ commit | File:lines | What I learned (one sentence) | Open question | Gap vs my-engine |
|---|---|---|---|---|---|
| | | | | | |

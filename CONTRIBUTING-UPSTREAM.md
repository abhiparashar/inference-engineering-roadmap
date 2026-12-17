# Contributing to vLLM and SGLang — A Field Guide

Habit 11 from [`HABITS.md`](HABITS.md): *contribute one real fix to an open-source inference engine. Reviewers there will train you for free.*

This guide takes you from "I've never opened a PR to a big project" to "my fix is merged in vLLM or SGLang". It assumes you've built `my-engine` up to M3-M5 ([`ENGINE.md`](ENGINE.md)). That's what makes the code readable to you. Each part of both engines maps to something you already built by hand.

> **Rules change.** Everything about process below (title formats, sign-off, CI labels) was checked against the official guides in December 2026. Before every PR, re-read the current guide: [vLLM contributing](https://docs.vllm.ai/en/latest/contributing/) · [SGLang contribution guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).

---

## 1. The whole journey

```mermaid
flowchart TD
    A[Find an issue in an area<br/>you built in my-engine] --> B[Reproduce it yourself<br/>smallest model, smallest input]
    B --> C{Reproduced?}
    C -- no --> C2[Comment what you tried + your env.<br/>Still useful to maintainers.] --> A
    C -- yes --> D[Find the root cause<br/>read the code path, add logs, profile]
    D --> E[Comment on the issue:<br/>repro + cause + proposed fix]
    E --> F[Write the fix + a regression test]
    F --> G[Collect evidence<br/>correctness, and speed if relevant]
    G --> H[Open the PR<br/>right title, template, sign-off]
    H --> I[Review loop<br/>answer every comment]
    I --> J[Merged. Log it.]
```

Most of the value is in **B → D**. A clean reproduction with a root cause is often most of the fix, and maintainers notice whoever posts one.

---

## 2. Words you'll meet

| Word | Meaning | Where it shows up |
|---|---|---|
| **Fork** | Your own copy of the repo on GitHub. You push there, then open a PR into the original. | Both |
| **PR (pull request)** | A request to merge your branch into the project | Both |
| **Repro (reproduction)** | The smallest exact steps that make the bug happen | Every bug issue |
| **pre-commit** | A tool that runs formatters and linters before each `git commit` | Both require it |
| **DCO / sign-off** | A line `Signed-off-by: Your Name <email>` on each commit, certifying you have the right to submit the code. Added with `git commit -s`. | vLLM requires it |
| **RFC (Request for Comments)** | An issue that proposes a design *before* code. vLLM expects one for big architectural changes (>500 lines, excluding kernels/tests). | vLLM |
| **CI (continuous integration)** | The automated tests that run on a PR. GPU CI is expensive, so both projects gate it behind labels or trusted users. | Both |
| **Regression test** | A test that fails before your fix and passes after it, so the bug can't silently come back | Both |
| **Bisect** | Binary search over commits to find the one that introduced a bug | Both |
| **Maintainer / committer / codeowner** | People who review and merge. Codeowners are responsible for specific directories. | Both |

---

## 3. Map: what you built → where it lives upstream

This table connects the two codebases to your own engine. When an issue mentions a symptom, find the row and you know which file to open first.

| Concept | You built it in | vLLM | SGLang |
|---|---|---|---|
| OpenAI-compatible HTTP server | M3 | `vllm/entrypoints/openai/api_server.py` | `python/sglang/srt/entrypoints/http_server.py` |
| Tokenize, hand off to engine | M3 | `vllm/v1/engine/async_llm.py` | `python/sglang/srt/managers/tokenizer_manager.py` |
| Main engine loop | M3 | `vllm/v1/engine/core.py` | `python/sglang/srt/managers/scheduler.py` |
| Scheduling policy, token budget, preemption | M3 | `vllm/v1/core/sched/scheduler.py` | `python/sglang/srt/managers/scheduler.py`, `schedule_batch.py` |
| What one step's batch looks like | M3 | `vllm/v1/core/sched/output.py` | `python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/model_executor/forward_batch_info.py` |
| KV-cache blocks and allocation | M4 | `vllm/v1/core/kv_cache_manager.py`, `block_pool.py` | `python/sglang/srt/mem_cache/memory_pool.py` |
| Prefix caching | M4 | `vllm/v1/core/kv_cache_utils.py` (block hashing) | `python/sglang/srt/mem_cache/radix_cache.py` (radix tree) |
| Running the model on GPU | M2 | `vllm/v1/worker/` | `python/sglang/srt/model_executor/model_runner.py` |
| CUDA graphs | M2 | [`docs/design/cuda_graphs.md`](https://docs.vllm.ai/en/latest/design/cuda_graphs.html), `vllm/v1/worker/` | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` |
| Attention backends | M4 | `vllm/v1/attention/backends/` | `python/sglang/srt/layers/attention/` |
| The model itself (Qwen3) | M1 | `vllm/model_executor/models/qwen3.py` | `python/sglang/srt/models/qwen3.py` |
| Speculative decoding | M4 | `vllm/v1/spec_decode/` | `python/sglang/srt/speculative/` |
| Detokenize + stream back | M3 | `vllm/v1/engine/output_processor.py` | `python/sglang/srt/managers/detokenizer_manager.py` |
| Tensor parallel layers | M6 | `vllm/model_executor/layers/linear.py`, `vllm/distributed/parallel_state.py` | `python/sglang/srt/layers/`, `python/sglang/srt/distributed/` |
| Metrics (Prometheus) | M7 | `vllm/v1/metrics/` | `python/sglang/srt/observability/` |
| CLI flags / server args | M5 | `vllm/engine/arg_utils.py` | `python/sglang/srt/server_args.py` |
| Serving benchmark | M3, M5 | `vllm bench serve` (`vllm/benchmarks/serve.py`) | `python -m sglang.benchmark.server_traffic` |
| Environment report for issues | — | `vllm collect-env` | `python -m sglang.check_env` |

Paths move. If one is missing, `git grep` for the class or function name. Pin the commit you read in your [`READING-LOG.md`](READING-LOG.md).

---

## 4. Step by step

### Step 1 — Find an issue

Start with labels that exist in both trackers (checked December 2026):

| | vLLM | SGLang |
|---|---|---|
| Beginner | [`good first issue`](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22), [onboarding tasks board](https://github.com/orgs/vllm-project/projects/6) | [`good first issue`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22), [`good second issue`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20second%20issue%22) |
| Wanted | [`help wanted`](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22) | [`help wanted`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22) |
| Bugs | [`bug`](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20state%3Aopen%20label%3Abug) | [`bug`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue%20state%3Aopen%20label%3Abug) |
| Performance | [`performance`](https://github.com/vllm-project/vllm/issues?q=is%3Aissue%20state%3Aopen%20label%3Aperformance) | [`performance`](https://github.com/sgl-project/sglang/issues?q=is%3Aissue%20state%3Aopen%20label%3Aperformance) |

How to choose:
- **Pick an area you've built.** Scheduler, KV-cache, prefix cache, streaming API, metrics: the M3-M7 rows in the map above. That's where you have an advantage.
- **Check that nobody is already on it.** Read the comments, and look for linked PRs in the issue's sidebar. If someone said "I'll take this" weeks ago with no PR, ask politely whether they're still working on it.
- **Prefer issues with a clear repro** and recent activity.
- **Avoid at first:** new hardware backends, big kernels, distributed multi-node bugs, anything tagged RFC.
- **Don't open single-typo PRs.** vLLM's guide explicitly calls one-off "busywork" PRs (single typo, isolated style cleanup) unwanted. Docs fixes are fine when they correct something users actually hit.

### Step 2 — Set up a dev environment

You need an NVIDIA GPU for most tests. Rent one ([`GETTING-STARTED.md`](GETTING-STARTED.md#paid-rentals-for-phases-5-6-and-capstones)). On your Mac you can read code, run `pre-commit`, and run some CPU-only unit tests.

**vLLM** (Python-only changes, which covers most first PRs):

```bash
git clone https://github.com/<you>/vllm.git
cd vllm
# install without compiling CUDA: reuse prebuilt kernels for this commit
VLLM_USE_PRECOMPILED=1 uv pip install -e .
# linters run automatically on every commit from now on
uv pip install pre-commit
pre-commit install
```

**SGLang:**

```bash
git clone https://github.com/<you>/sglang.git
cd sglang
# editable install (source builds need a Rust toolchain; see SGLang's install docs)
uv pip install --prerelease=allow -e "python"
pip3 install pre-commit
pre-commit install
```

Both projects add steps over time (Python version, Rust, extra requirements). If a command fails, check the official guide linked at the top before debugging your machine.

### Step 3 — Reproduce it yourself

Shrink the bug until it's tiny:
- **Smallest model that shows it.** Often Qwen3-0.6B, which you already know inside out.
- **Smallest input:** one prompt, few tokens, `temperature=0` so the run is deterministic.
- **One exact command** someone can paste.
- **Environment:** output of `vllm collect-env` or `python -m sglang.check_env`.

Then **bisect** if it's a regression ("worked in version X, broken in Y"). vLLM publishes a wheel for every commit on `main` ([install docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html)), so you can binary-search over commits without compiling anything. For SGLang, bisect with `git bisect` on a source install.

A reproduction comment that maintainers love:

```markdown
Reproduced on <commit sha> (env: collect-env output attached).

Minimal repro:
    vllm serve Qwen/Qwen3-0.6B --enable-prefix-caching
    curl ... (exact request)

Expected: <what should happen>
Actual: <what happens, with the error or wrong output>

Bisect: first bad commit is <sha> (<PR link>). Last good is <sha>.
```

### Step 4 — Find the root cause

This is where the roadmap pays off:
1. Open the file from the map in section 3. Trace the request path the way you did in the [reading log](READING-LOG.md).
2. Add temporary `print`/logging at the boundaries: scheduler input/output, block allocation, sampler output.
3. For performance issues, **profile before you guess.** vLLM: [`docs/contributing/profiling.md`](https://docs.vllm.ai/en/latest/contributing/profiling.html). SGLang: set `SGLANG_TORCH_PROFILER_DIR` and run the benchmark with `--profile` (see SGLang's *Benchmark and Profiling* docs).
4. Write the cause in one sentence: *"X happens because Y, introduced in Z."* If you can't, you haven't found it yet.

Then **comment on the issue** with the repro, the cause, and the fix you propose, *before* you write a lot of code. If you're on the wrong track, a maintainer will tell you, and that saves you days.

### Step 5 — Fix it, with a regression test

- **Keep the diff small.** Change only what the bug needs, and copy the surrounding code style.
- **Add a test that fails without your fix.**
  - vLLM: `pytest` tests under `tests/`, mirroring the source tree. For example, scheduler and KV-cache tests live in `tests/v1/core/` (`test_scheduler.py`, `test_prefix_caching.py`). Run one file: `pytest -s -v tests/v1/core/test_prefix_caching.py`.
  - SGLang: unit tests live under `test/registered/unit/`, mirroring `python/sglang/srt/` (e.g. `srt/mem_cache/radix_cache.py` → `unit/mem_cache/test_radix_cache_unit.py`). Run one file directly: `python3 test/registered/unit/mem_cache/test_radix_cache_unit.py`.
- **Run only the tests near your change**, not the whole suite. CI runs the rest.
- `pre-commit run --all-files` before pushing (SGLang asks for this explicitly; vLLM's hooks run on commit).

### Step 6 — Collect evidence

Same discipline as [`LAB-NOTEBOOK.md`](LAB-NOTEBOOK.md). Reviewers trust numbers they can reproduce.
- **Correctness:** before/after output for the repro. If model output can change, add an accuracy check. SGLang asks for one, e.g. `sgl-eval run gsm8k` against a running server, and notes it varies by 1-5% between runs.
- **Performance (if you claim any):** before/after with the project's own benchmark at a fixed load (`vllm bench serve` / `python -m sglang.benchmark.server_traffic`), same GPU, same flags, 3 runs, commit SHAs listed. Apply the [keep rule](HABITS.md#12-the-keep-rule-boring-wins). If the gain is inside the noise, don't claim it.

### Step 7 — Open the PR

| | vLLM | SGLang |
|---|---|---|
| Title format | Bracketed tags + description: `[Bugfix][Scheduler] Fix priority handling` | `[Type] scope: title`, e.g. `[Fix] attention: Fix KV cache indexing` |
| Common types | `[Bugfix]` `[Feature]` `[Perf]` `[Refactor]` `[Doc]` `[Test]` `[CI/Build]` `[Misc]` | `Feat` `Fix` `Refactor` `Perf` `Doc` `Test` `CI` `Chore` `Misc` |
| Description template | Motivation (with root-cause analysis) · Modifications · Result (evidence, exact pytest summary, commit SHA) | Motivation · Modifications · Accuracy Tests · Speed Tests and Profiling · Checklist |
| Commit requirement | `git commit -s` (DCO sign-off) on every commit | Branch from your fork, never commit to `main` |
| AI-assisted code | Must disclose in the PR and mark commits (e.g. `Co-authored-by:` trailer). No "pure agent" PRs. | Follow the guide's current policy |
| Big changes | >500 LOC (excl. kernels/tests/config) needs an RFC issue first | Discuss in the issue or on Slack first |

Link the issue in the description (`Fixes #1234`). Write the motivation so it makes sense without the reader having to open the issue.

### Step 8 — The review loop (where the free training happens)

- **vLLM:** a reviewer is assigned. Expect status updates every 2-3 days. If there's no review within 7 days, you may ping. `action-required` means it's your turn. Not every CI job runs automatically; the `ready` label and `/ci` commands control the full GPU CI. Your branch must be up to date with `main` for CI to run. Non-maintainers are capped at 6 open PRs.
- **SGLang:** CI needs the `run-ci` label and a non-draft PR, triggered by trusted contributors. You can use `/rerun-failed-ci` on your own PR. Ping the Merge Oncall and codeowners (see `.github/MAINTAINER.md`) once it's ready.
- **Answer every comment**, with either a change or a reason. If you disagree, explain with evidence. Push follow-up commits rather than rewriting history mid-review, unless asked.
- **Write down every review lesson** in your [lab notebook](LAB-NOTEBOOK.md). Review comments from these maintainers are the free training the habit is about.
- Community channels: [vLLM Slack](https://slack.vllm.ai) (`#pr-reviews` for finding a reviewer), SGLang Slack (link in their PR template).

---

## 5. What kind of contribution fits each milestone

| After milestone | You can credibly take on | Example shape (not real issues) |
|---|---|---|
| M3 (serving) | OpenAI-API compatibility bugs, streaming/SSE edge cases, request cancellation, error messages for bad input | "`stream=true` with `n>1` drops the final chunk"; "client disconnect leaves a request running" |
| M4 (KV/prefix/spec) | Prefix-cache hit accounting, block-leak bugs, spec-decode acceptance metrics, small scheduler fixes | "prefix cache hit rate metric double-counts"; "blocks not freed after abort" |
| M2 (profiling) | Perf regressions with profiler evidence, CUDA-graph coverage gaps, unnecessary host syncs | "a `.item()` call in the hot path forces a GPU sync every step" |
| M5 (engines) | Benchmark-script bugs, docs that are wrong about a flag's actual behavior, missing tests for existing features | "benchmark reports TPOT including the first token" |
| M7 (metrics) | Missing or wrong Prometheus metrics, histogram bucket issues | "TTFT histogram has no bucket near common SLO thresholds" |

The "example shape" column shows the *type* of bug, so you recognize one when you see it. Look for real ones with the labels above.

---

## 6. Mistakes that get PRs ignored

- Opening a PR with no linked issue and no explanation of *why*
- A huge diff that mixes a fix with refactoring and style changes
- Claiming a speedup without before/after numbers on the same hardware
- No regression test for a bug fix
- Claiming an issue and then going silent. If you can't finish, say so in the issue.
- Arguing with a reviewer without evidence
- Ignoring the title format, sign-off, or pre-commit. CI bots will block you anyway.

---

## 7. Your contribution log

Track every attempt here, including the ones that went nowhere. The ones that went nowhere also go in the [graveyard](LAB-NOTEBOOK.md#graveyard--optimizations-that-failed) with the reason.

| Date | Project | Issue | What I did (repro / cause / PR) | PR link | Status | What the review taught me |
|---|---|---|---|---|---|---|
| | | | | | | |

# Lab Notebook

Every experiment gets an entry, **written before you run it**. This file is where habits 2, 5, 9, and 10 from [`HABITS.md`](HABITS.md) happen. Keep it at the repo root so it's one `git log` away from your code.

## Rules

1. Fill in **Paper estimate** and **Prediction** before running anything. Commit them first if you don't trust yourself. The commit timestamp proves the order.
2. Change **one thing** per entry.
3. Results come from [`playbooks/benchmarking.md`](playbooks/benchmarking.md) runs: fixed load, warm-up, 3 runs, percentiles.
4. The **Why** field needs evidence (a trace, a counter, a calculation), not just a guess.
5. Use the [keep rule](HABITS.md#12-the-keep-rule-boring-wins) to decide. If it fails, the entry also gets a line in the Graveyard.
6. Never delete an entry. Being wrong is the data.

## Entry template

Copy this block for each experiment. Newest entries go at the top of **Entries**.

```markdown
### YYYY-MM-DD — <one-line change>  (milestone M_)

- **Setup:** model + dtype · GPU/CPU · workload (input/output length, QPS) · commit `abc1234`
- **Change (one thing):**
- **Paper estimate:** <formula with numbers plugged in> = <number>
- **Prediction:** <number + unit>, because <reason>
- **Result:** p50 / p99 / throughput / memory (3 runs, spread)
- **Gap:** predicted vs measured, in % — I was off by ___
- **Why:** <the explanation, with evidence: trace file, ncu metric, arithmetic>
- **Decision:** kept / reverted / parked — keep-rule checks: noise ☐ p99 ☐ correctness ☐ explained ☐
- **Cost:** $ spent on this experiment · $/1M tokens if relevant
```

---

## Prediction scorecard

Fill in weekly. Calibration means your estimates get closer over time, and you can say *in which direction* you're usually wrong.

| Week | Predictions made | Within 20% | Within 2× | Off by >2× | Most common reason I was wrong |
|---|---|---|---|---|---|
| | | | | | |

---

## Graveyard — optimizations that failed

One line per failed or reverted change. Re-read this at the start of every phase. After a year it's the most valuable file in the repo.

| Date | Change | Expected gain | Actual | Why it failed | What would make it work |
|---|---|---|---|---|---|
| | | | | | |

---

## GPU bill

Your own rental spend, treated like a production bill ([habit 10](HABITS.md#10-know-the-bill)).

| Date | Provider · GPU | Hours | $ | What it bought (entry link) |
|---|---|---|---|---|
| | | | | |

---

## Entries

<!-- Newest first. -->

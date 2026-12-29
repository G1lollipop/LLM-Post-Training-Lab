# Main SQL experiment | Does RL with a database tool improve Qwen3.5-2B-Base, and how close does it come to the official 2B?

> **Done.** Results: [SQL_MAIN_RESULTS.md](SQL_MAIN_RESULTS.md). The text below is unchanged from before the run.

26 December 2026. **Approved. The first start stopped in its first test, before any GRPO update** ([cause and fix](SQL_MAIN_MEMORY.md)). No limit and no plan field changed. All numbers and limits are in [`sql_main_plan.json`](../../src/sql_main_plan.json). `python src/sql_main.py show` prints its hash, and every start needs `--approve` with it. Environment and reward: [SQL_AGENT.md](SQL_AGENT.md). Public data only. No question, database or correction is generated.

## Runs

| Run, float32 on a T4, five seeds (201 to 205) | T4 hours per seed |
|---|---:|
| `sft`: 16 supervised updates of 32 Spider traces, 1e-4 | 0.4 |
| `grpo`: from `sft`, **128 updates** of 8 questions with 4 sampled episodes each, 1e-5 | 6.4 |
| `same`: from `sft`, 32 supervised updates on exactly the questions of `grpo`, once, 1e-4 | 0.8 |
| Starts and repeated updates after a move | 0.4 |

**All together 41.5 T4 hours, limit 42, budget 45.** This includes one float32 comparison (1.5 h) and the test batch. Supervised updates are measured (82 s). A GRPO update is **assumed** to take 175 s.

- **Why 16 supervised updates:** in the first check the loss fell from 0.50 to 0.11 by update 16, and only to 0.09 by update 32. The 32 updates gave 44% on 100 questions, and 3 examples without training gave 43%. The accuracy after 16 is not measured.
- **An arm with the T4 time of `grpo` does not fit.** It needs 6.4 hours per seed, and an interval needs two seeds. So nothing is claimed for equal compute.

## The first test is part of the run

Nobody has measured a GRPO update on a T4 or trained with the new prompt. So seed 201 tests both first:

1. **Before any training:** the largest sampling batch and the longest possible training sequence. A memory error shows within about 10 minutes of the start.
2. **The first 8 GRPO updates of seed 201,** about 50 minutes after the start. No other seed starts GRPO before the result.

| Measured | All runs stop and save if |
|---|---|
| Reserved memory | above 14.0 GiB, or out of memory |
| Mean time of an update | above 380 s |
| Loss, gradient, weights | not finite |
| Groups with right and wrong episodes | below 20% (expected: 50%) |
| Right answers that copy a shown value | above 5% (first check: 0 of 314) |

**The only rule that shortens the runs** uses the mean time of these 8 updates: **up to 175 s 128 updates, up to 245 s 96, up to 380 s 64.** It holds for all five seeds, and `same` always gets the same questions. It never changes later. If the runs get slower, they go on in the next Kaggle week.

## Comparisons

- **Main number: `grpo` minus `same`** on all 1,034 questions of Spider dev, with the official test suites and one greedy episode each. Better or worse if the 95% interval over databases and seeds excludes 0. Practically equal if the 90% interval is inside ±3 points. Otherwise inconclusive.
- **What the owner asked for, with intervals but without a verdict:** `grpo` minus the untrained 2B-Base and minus the official 2B, **each with 0 and with 3 examples and the same prompt,** and the share of that gap that is closed.
- **Second test:** the same on 528 held-out train questions in 29 databases. No trained model was ever scored on them. It never changes the main verdict, and its scorer is weaker. The other held-out questions shaped this design.
- **Second queries:** how often a model tries another query after a failed one, and how often that ends right. **We do not expect much.** In the first check 56 of 238 sampled episodes tried another query after a failure, and only 8 of 672 episodes (1.2%) ended right that way.
- **Closed until `lock`:** all scores of trained models, dev and test. Every seed must have the same number of updates. After a failure of the training itself the last good weights count, and the report names the run. Seeds count up to the first gap, at least three.

**What five seeds can find,** simulated with assumed spreads: on dev a true gain of **about 9 points** is found in 80% of the trials (half-width ±6), on the second test 8 points. With small spreads 3.5 points are enough. **Published gains of RL after supervised training are often 0 to 2 points, so "inconclusive" is a likely result.**

## What each result allows

| Result | The owner can say | Not |
|---|---|---|
| `grpo` better than `same` | "RL with a real database improved this 2B base model on Spider beyond supervised training on the same questions" | that it is better for the same compute, or that the tool use caused it |
| Practically equal | "Here RL gave no useful gain (under 3 points)" | that RL never helps |
| Inconclusive | "I built and ran the full experiment. The effect is between X and Y" | that both are equal |
| `grpo` worse | "RL hurt in this setting" | the reason |
| `grpo` above 2B-Base with 0 **and** with 3 examples | "Training beats prompting with examples" | that RL did it, if `same` does the same |
| Above only with 0 examples | "Training taught the format of the task" | a gain in SQL |
| `grpo` at or above the official 2B with 0 **and** 3 examples | "On Spider with this prompt and tool, my model reaches the official one" | a generally better model, or one better than the official one with thinking |

## Where and when

Kaggle first: about 26 session hours until 2 January 00:00 UTC, two T4s side by side. **Seeds 201 to 204 and the float32 comparison need about 17.5 of them,** each seed on one card. Seed 205 runs on free Colab T4s, which guarantee nothing. If Colab fails, it goes on from its last update and fits into the Kaggle hours that are left, in about 7. Modal stays a reserve and needs a new yes.

| 2026, UTC, if approved on 26 December | |
|---|---|
| 26 Dec | Download E13's final answers, then the first Kaggle session (11 h). Local card: new baselines, about 6 h |
| 27 Dec | Second Kaggle session (about 7 h). Seed 205 on Colab, which needs `size.json` of the first session |
| 28 to 29 Dec | Local card: the 528 held-out questions with the trained models, about 8 h |
| 30 to 31 Dec | `lock`, then dev: about 25 h with the four baselines |
| **31 December or 1 January, at the latest about 4 January** | **Final numbers** |

The local hours are estimates. Only 2B-Base with 0 examples is measured, 6.3 s per question.

Commands: [SQL_MAIN_RUN.md](SQL_MAIN_RUN.md). **Scoring** runs on the local card in bfloat16 ([baselines](SQL_BASELINES.md)). `grpo` and `same` of seed 201 are also scored in float32 on a T4 with 300 questions. The report warns if their difference shifts by more than 3 points.

**Untested:** a real GRPO update and its memory, training and scores with the new prompt, a whole session of `sql_main.py` on Kaggle, a Colab session of many hours, and the real test suites. BIRD stays closed until its databases are pinned, and gets no verdict.

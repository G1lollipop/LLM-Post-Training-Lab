# Next experiment, plan | An SQL agent that must look up the schema first

28 December 2026. **A proposal. No training has run, and nothing is locked.** Untrained models were measured (below).

## Decision

**Approve a pilot of about 2 Kaggle hours now, and the full run only if the pilot passes.** The prompt no longer shows the tables. The model must list them, describe the ones it needs, and then write its query. The question: **does GRPO beat supervised training with the same T4 time when the steps before the query matter?**

- **For it:** the search is a real problem for the base model. On questions that need several tables, 2B-Base with 3 examples left out a needed table in 44% of the episodes, with one table in 11%.
- **Against it:** the official 2B already finds all needed tables in 83% of the episodes. A short supervised stage may teach the search completely. Then this is the main experiment again, and RL has nothing new to win. **The pilot tests exactly this.**

## What the untrained models do

Questions of the RL part of Spider train, one database for each score, greedy. Peak memory: 4.9 GiB reserved.

| Schema hidden, up to 8 calls | Questions | Right | Calls | Looked up first | Found all needed tables | Wrong, and a needed table was missing | Tokens of an episode, median / longest | Seconds per question |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 2B-Base, 0 examples | 72 | 22% | 5.5 | 100% | 64% | 33% | 1,167 / 2,704 | 10.2 |
| 2B-Base, 3 examples | 150 | 34% | 5.7 | 96% | 76% | 23% | 1,818 / 2,804 | 11.6 |
| Official 2B, 0 examples | 150 | 58% | 4.2 | 99% | 83% | 11% | 902 / 2,429 | 7.2 |
| Official 2B, 3 examples | 75 | 43% | 4.7 | 75% | 61% | 29% | 1,617 / 2,209 | 9.2 |

"Looked up first": a table was described before the first query. **Only shared questions may be compared:**

| Same 75 questions | Schema hidden | Schema in the prompt | Right only hidden / only shown |
|---|--:|--:|--:|
| 2B-Base, 3 examples | 32% | 44% | 2 / 11 |
| Official 2B, 0 examples | 53% | 43% | 15 / 7 |

- With 150 questions a score is exact to about ±8 points, with 75 to ±11. The time limit left out the other two conditions with the schema shown, and 3 of 75 questions of 2B-Base with 0 examples.
- The two settings also differ in the number of calls (8 and 3), so the second table does not show the effect of hiding alone.
- 2B-Base with 3 examples often repeats itself: 53 of 150 episodes ran one and the same query three times or more, sometimes a right one. Why the examples hurt the official model is not known.

## 1. Environment

- **Tools:** `list_tables` (names only), `describe_table` (columns, types and keys of one table), `execute_sql` as before. At most 8 calls and 512 generated tokens. A perfect search needs 3 to 7 calls, 3.5 on average. The answer is the last query that ran.
- **Skipping is possible, and it is measured.** SQLite's own schema tables are closed, so every lookup is counted. A *guess* is a last query with a table that was never described. For the official 2B with 0 examples 9% of the right answers were guesses, for 2B-Base with 3 examples 4%. Lookups earn nothing. The test databases are in no training part, but names known from pre-training cannot be excluded.

## 2. Arms, all from Qwen3.5-2B-Base, 4 seeds

| Arm | Training | T4 hours per seed |
|---|---|--:|
| `sft`, the common start | 16 supervised updates of 32 scripted traces | 0.4 |
| `grpo` | then 96 GRPO updates, 8 questions with 4 episodes each | 5.3 |
| `same` | then supervised traces of exactly these 768 questions, once | 0.6 |
| **`long`, the main control** | then supervised traces of the whole RL part for **the T4 time of `grpo`**, about 200 updates | 5.3 |

- **Scripted traces:** list the tables, describe those in the correct query, run that query. A program derives them from public data, and nothing else is made up. **They need the owner's word,** because the lookup steps are not in Spider.
- **What they give each arm:** `same` and `long` are told which tables are right, which the correct query gives away. For its RL questions `grpo` never is. That is an advantage of the controls. But traces show no wrong turn and no recovery, which only `grpo` can learn. **So the premise "no gold answer for the steps" holds only for `grpo`.**
- **References:** 2B-Base with 3 examples, the official 2B with 0 and with 3.

## 3. Reward

**1 if the last query gives the right result on the original database, else 0, as before.** The official suites cannot be used in training: the archive has all 20 dev databases, **but 0 of the 140 train and 0 of the 40 test databases.** One more database would cost only about 2 ms.

This matters. The saved dev answers of the main experiment, judged again:

| `grpo` minus `same` | All 1,034 questions | Without 75 whose right result is empty or 0 |
|---|--:|--:|
| One database | +0.6 | +0.7 |
| Official suites | **-2.6** | **-1.9** |
| Wrong answers that one database accepts, `grpo` / `same` | 97 / 67 | 62 / 41 |

**A score on one database flatters GRPO by about 3 points.** Extra copies of a database with some rows removed were tried and do not help (84 and 53 instead of 97 and 67). So the verdict needs a guard.

## 4. Final test and verdict

**Spider test: 1,145 different queries in 40 databases.** No model of this project has seen it. One wording is taken for each query, and 42 queries with an empty or zero result are left out. License CC BY-SA 4.0. No published error rate was found for this split (in our sample of train, 3 of 40 items were wrong). It is public, so the base model may know it.

**Main number: `grpo` minus `long`,** 95% interval over databases and seeds, one greedy episode each.

| Result | Rule | The owner can say |
|---|---|---|
| Better | Interval above 0 against `long` **and** `same`, **and** `grpo` minus `long` above 0 on Spider dev with the official suites | "RL taught a tool-using agent more than supervised training with the same compute" |
| Not confirmed | Above 0 on the test, but the guard fails | "The gain is only on a weak judge" |
| Equal | 90% interval inside ±3 points | "No useful gain from RL here" |
| Worse | Interval below 0 | "Supervised training was better for the same compute" |
| Else inconclusive | | "I built and ran it. The effect is between X and Y" |

**The idea is wrong if** the result is "equal" or "worse". Dev was used before, so it is only a guard. Second number, without a verdict: the 476 test queries that need several tables, where the idea predicts the larger gain.

## 5. Size, memory and time

- **Four seeds find a true gain of about 5 to 5.5 points in 80% of the trials** (half-width 3.4 to 3.8), with the spreads of the main experiment. If they are twice as large: 9 points. The three conditions together find less often. Published gains of RL after supervised training are often 0 to 2 points, so **"inconclusive" or "equal" is likely.**
- **Memory:** T4 in float32 as before. The longest episode had 2,804 tokens, the old worst case was 4,372 with 10.9 GiB, and the limit stays 14.0. The 8 GB card only scores.
- **Training: 12 T4 hours per seed, 48 for four, or 24 Kaggle hours with two cards.** Assumed: 200 s for a GRPO update, from a fit to the logs of the main experiment (99 to 167 s with fewer turns).
- **Scoring: at most about 45 hours on the local card,** at the measured 7 to 12 s per question. Trained models rarely run on without an end, so about 30 hours are more likely.

| 2026/27 | |
|---|---|
| 28 to 29 Dec | Owner's decisions, training code, review |
| **30 Dec** | **Pilot, about 2 of the 9.2 Kaggle hours left. Go or stop on the same day** |
| 31 Dec to 1 Jan | Seed 1, about 6 hours |
| 2 to 4 Jan | Seeds 2 to 4, 18 of the new 30 hours |
| **8 to 10 Jan** | **Final result.** Only the pilot fits into one week |

Colab is the backup. Modal is not needed. The code for training is not written yet.

## 6. Pilot, and what could fail

`sft` of seed 1, then 100 unused questions of the RL part, greedy and with 4 samples, then 8 GRPO updates. **Stop if one of these fails:**

| Measured | Go only if | Otherwise |
|---|---|---|
| Wrong, and a needed table was missing, greedy | at least 10% of the questions | Supervised training solved the search. Use larger databases (BIRD train), with a new plan |
| Samples of one question describe different tables | at least 10% of the questions | Nothing to choose from, so RL cannot improve the search |
| Questions with right and wrong samples | at least 25% | Too little signal |
| Guesses among right answers | at most 15% | Tool use is not needed. Change the task |
| Memory, time of an update | 14.0 GiB, 260 s | 64 updates, or stop |

With 100 questions the 10% limits are rough: a true 10% shows as 5 to 16%.

## Questions to the owner

1. **May the supervised arms use scripted lookup steps, derived from the correct queries?** Recommended: yes. Without them there is no fair control.
2. **May Spider test be opened once, at the end, as the final test?** Recommended: yes, with dev and its official suites as the guard.
3. **May the reward stay on one original database?** Recommended: yes. The alternative is generated databases, against the present rule.
4. **Pilot now, full run only if it passes?** Recommended: yes.

Files: `sql_hidden*.py`, `spider_copies.py` and their tests. Results: [baselines](../../reports/sql_hidden_baselines.json), [simulation](../../reports/sql_hidden_simulation.json), [judges](../../reports/spider_copies.json). Not run: a condition without any lookup tool. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0.

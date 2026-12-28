# Next experiment, plan | An SQL agent that must look up the schema first

28 December 2026, second version after a design review. **A proposal. No training has run, and nothing is locked.** Untrained models were measured.

## Decision

**Approve the pilot: one Kaggle session of about 2.2 hours, never more than 2.5. The full run starts only if the pilot passes.** The prompt no longer shows the tables. The model must list them, describe the ones it needs, and then write its query.

**The question: can GRPO teach the untrained Qwen3.5-2B-Base this search with a prompt and a reward only?** No arm sees a correct query or a scripted lookup. The first version gave such traces to its supervised arms. That would have taught them the search from the answers.

- **For it:** there is much to learn. 2B-Base with 0 examples answers 22%, the official 2B 58%. On questions that need several tables it misses a needed table in 62% (32 questions).
- **Against it:** beating an untrained model is a low bar. **Whether online RL beats simple self-training is the harder question, and with this budget it will probably stay open** (section 5).

## 1. Task, and what untrained models do

Tools: `list_tables`, `describe_table`, `execute_sql`. At most 8 calls and 512 generated tokens. The last query is the answer. Lookups earn nothing, but each is counted. **New: the same call for the third time ends the episode without a reward,** and one episode shows at most 3,000 bytes. This saves about a quarter of the sampling time and cost 2 of 186 right answers. Saved answers were counted again with these rules:

| RL part of Spider train, greedy, one database | Questions | Right | Found all needed tables | Wrong, needed table missing | Same call 3 times | Guesses among right |
|---|--:|--:|--:|--:|--:|--:|
| 2B-Base, 0 examples | 72 | 22% | 64% | 33% | 36% | 2 of 16 |
| 2B-Base, 3 examples | 150 | 33% | 76% | 23% | 44% | 2 of 49 |
| Official 2B, 0 examples | 150 | 58% | 83% | 11% | 8% | 8 of 87 |
| Official 2B, 3 examples | 75 | 43% | 61% | 29% | 19% | 6 of 32 |

A *guess* reads a table that was never described. The rows have different questions, and a score is exact to about ±8 to ±11 points.

## 2. Arms, 3 seeds

| Arm | Training |
|---|---|
| **`grpo`** | From 2B-Base with the prompt only. 32 to 48 updates of 8 questions with 4 episodes, rate 3e-5. Reward 1 if the last query gives the right result on the one original database, else 0 |
| **`self`**, the control | 2B-Base answers **the same questions, equally often, with the same prompt.** Supervised training on its own right episodes, rate 1e-4 |
| References, untrained | 2B-Base with the same prompt. Official 2B with 0 and with 3 examples |

- **Compute rule:** `self` gets the T4 time of `grpo`. After sampling it trains until that time is used, but passes over its right episodes at most 3 times. The number of updates is fixed from the times of the pilot. The real times are reported.
- **The 3 examples of a prompt are demonstrations too:** they show lookups and correct queries. With them the owner could not say "without any demonstration". So 0 examples wins if the pilot is close.
- **Optional later:** an arm trained on correct queries (about 2 T4 hours). It gets its own comparison and changes no verdict below.

## 3. Final test and the two verdicts, fixed before anything runs

**Spider test: 1,145 different queries in 40 databases, never used in this project.** Greedy, one database for each question. No official test suites exist for it. One database flatters RL: in the main experiment the gain of `grpo` over the untrained model was 5.6 (0 examples) and 2.7 points (3 examples) larger than with the official suites, and `grpo` minus `same` was +0.6 instead of -2.6.

**First result: `grpo` minus the untrained model with the same prompt.**

| Rule (95% interval) | The owner can say | Not allowed |
|---|---|---|
| **Learned:** all above +5 | "With a prompt and a reward only, GRPO taught a 2B base model to search a hidden schema, from X% to Y%" | "RL is better than other training" |
| **Some gain:** above 0, not above +5 | "It improved, but part of that may be the weak judge" | "It learned the task" |
| **Not shown:** the rest | "I built and ran it. No clear gain" | "RL cannot do this" |

**The distance to the official 2B** with 0 examples is given with its interval. "Reached" needs all of it above -3 points. Also reported: how much of the gain is only ending in time (a right last query without an end: 1 point with 0 examples, 8 with 3).

**Second result: `grpo` minus `self`.**

| Rule | The owner can say | Not allowed |
|---|---|---|
| **Better:** 95% interval above 0, **and** the guard passes | "Online RL beat self-training with the same questions and T4 time" | "RL beats supervised training on correct queries" |
| **Not confirmed:** above 0, but the guard fails | "The gain is only on a weak judge" | "RL was better" |
| **Equal:** 90% interval inside ±3 | "Self-training was enough here" | |
| **Worse:** 95% interval below 0 | "Self-training was better here" | |
| **Inconclusive:** the rest | "The difference is between X and Y" | "They are the same" |

**The guard:** on Spider dev with the official suites (564 different queries) `grpo` minus `self` must be **above +2 points.** It runs only if the interval on the test is above 0, because it cannot change another verdict. If +5 points were only flattery, 12 to 14% would still pass (20 to 35% with a margin of 0). If +5 is real, the margin costs 3 points of power.

## 4. Pilot: one prompt on each T4, at the same time

1. **Memory test** with the longest possible episode.
2. **Rollouts of the untrained model:** up to 96 questions with 4 sampled episodes, at least 48. The time decides the number, never a result.
3. **8 GRPO updates** on 64 other questions, the same for both prompts. The numbers below use the episodes of 2 and 3 together.

| Go only if | Limit | Review | Why another limit |
|---|---|---|---|
| Wrong, and a needed table missing | at least 20% | 20% | |
| Samples of a question describe different tables | at least 20% | 20% | |
| Questions with right and wrong samples | at least 30% | 35% | 35% stops a true 38% in about one of five trials |
| Guesses among all right episodes | at most 20% | 10% | 0 examples has 2 of 16 now |
| Same call 3 times, in the updates | at most 45% | 20% | 36% and 44% now, and 8 updates cannot halve that |
| Memory, time of an update | 14.0 GiB, 450 s | | The full run fits into 30 T4 hours |

**Choice, fixed now:** 0 examples, unless it fails, or unless 3 examples passes with at least 10 points more mixed questions. If both are equal, 3 examples wins by chance in 3%.
**Wrong decisions** (simulated for 128 to 160 questions, with assumed true values near those of section 1): a useful prompt is stopped in 2 to 5% (0 examples) or 13 to 17% (3 examples), a barely useful one in 19 to 29%. 3 examples is stopped more often, about every second time, if it keeps repeating calls in 44%. A prompt with one clear defect passes in at most 2%. **The pilot cannot show that GRPO will learn.** 8 updates are too few for that.

## 5. What 3 seeds can show

The base case is a wide spread, twice that of `grpo` minus `same` in the main experiment. Other pairs there had as much between databases.

| Seeds | T4 hours with pilot | "Learned" in 80%, true gain (narrow spread) | "Better" in 80%, true difference (narrow) | Half-width of the second interval |
|--:|--:|--:|--:|--:|
| 2 | 21 | 21.5 (14) | 21.5 (16) | 14 |
| **3** | **29** | **15.5 (12)** | **11 (7)** | **7** |
| 4 | 37 | 14.5 (11.5) | 9 (5.5) | 6 |

- **3 is the smallest honest number.** With 2 the interval is too wide for any useful answer.
- **The price of about 29 instead of 37 hours:** for a true difference of 5 points to `self`, "better" comes in 27% instead of 33% of the trials. If there is no difference, the result is "inconclusive" in 94%, and "equal" almost never.
- **Both results together** (wide spread): 24% if `grpo` is truly 15 points above the untrained model and 5 above `self`, 74% if it is 25 and 10 above.

## 6. Time, memory, calendar

- **Correction: a GRPO update takes about 340 s (0 examples) or 435 s (3 examples), not 200.** A fit to the logs of the main experiment (R² 0.99) was applied to the measured episodes. So 40 or 32 updates are expected. The pilot decides: 48 up to 300 s, 40 up to 360 s, 32 up to 450 s.
- **Training: 24 T4 hours** (3 seeds, 3.8 for each arm, starts included), **with the pilot at most 29, or 14.4 Kaggle hours.**
- **Scoring on the local card: 20 to 29 hours** (9 models, 7 to 10 s per question). The guard adds 7 to 9, only if needed. The official 2B with 3 examples is needed by no rule and runs last (3 hours).
- **Memory:** the longest possible episode has 4,370 tokens with 0 examples and 5,088 with 3. The main experiment measured 10.9 GiB for an update with 4,372 and 12.1 for the largest sampling batch. For 5,088 about 11.8 GiB are estimated from the growth on the local card, where only up to 3,500 fit. The pilot tests the real case first.

| | |
|---|---|
| 29 Dec | Owner's decision. Pilot on the same day, from the 9.2 Kaggle hours left |
| 30 to 31 Dec | Code of `self` and of the final scoring, review, lock |
| 1 to 2 Jan | Training, 12 Kaggle hours in two sessions, the second from the new week's quota |
| 3 to 5 Jan | Scoring, then the guard if needed |
| **5 to 6 Jan** | **Result, about 8 days after the decision** |

**Largest doubt:** 320 questions may be too few for GRPO from an untrained model, and its rate is not tuned for this start. Then the first result is "some gain".

## Questions to the owner

1. **Pilot now, and the full run only if it passes?** Recommended: yes.
2. **Is a likely open second result acceptable for about 29 T4 hours?** Recommended: yes. A fourth seed costs 8 more hours and helps little.
3. **May Spider test be opened once, at the end?** Recommended: yes.

Code: `sql_hidden*.py`, `spider_copies.py`. Results: [baselines](../../reports/sql_hidden_baselines.json), [simulation](../../reports/sql_hidden_simulation.json), [memory](../../reports/sql_hidden_memory.json), [judges](../../reports/spider_copies.json). Pilot: [settings](../../src/sql_hidden_pilot.json). Test schemas were checked with a program that prints only counts: 0 of 40 have a table of SQLite that gives names away. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0.

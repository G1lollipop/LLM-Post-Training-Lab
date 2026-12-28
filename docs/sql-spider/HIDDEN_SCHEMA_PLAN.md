# Next experiment, plan | An SQL agent that must look up the schema first

28 December 2026, fourth version. **The pilot has run and passed. The full run has not started. It needs the owner's yes.** The decision rules in section 3 are unchanged since the second version.

## Decision

**Approve the full run: three Kaggle sessions, one for each seed. Each takes about 3.5 hours and never more than 4.25.** The prompt does not show the tables. The model must list them, describe the ones it needs, and then write its query.

**The question: can GRPO teach the untrained Qwen3.5-2B-Base this search with a prompt and a reward only?** No arm sees a correct query or a scripted lookup.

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
| **`grpo`** | From 2B-Base with the prompt only, 0 examples. **32 updates** of 8 questions with 4 episodes, rate 3e-5. Reward 1 if the last query gives the right result on the one original database, else 0 |
| **`self`**, the control | 2B-Base answers **the same 256 questions, equally often, with the same prompt.** Then supervised training on its own right episodes: **26 updates of 16 episodes,** rate 1e-4 |
| References, untrained | 2B-Base with the same prompt. Official 2B with 0 and with 3 examples |

- **Compute rule:** `self` gets the T4 time of `grpo`, but passes over its right episodes at most 3 times. From the times of the pilot, `grpo` takes 12,100 s and the sampling of `self` 10,500 s. 26 updates fit into the 1,600 s that are left (about 1,595 s, 2.2 passes at the 19% right answers of the untrained model). With fewer than 139 right episodes the limit of 3 passes cuts the updates. The real times are reported.
- **The size of an update of `self` was missing in this plan. It was chosen after the pilot and before the full run, and was not tuned.** 13 updates of 32 episodes would cost the same. 26 of 16 give the control twice as many steps, because an undertrained control would flatter `grpo`. The main experiment only used 32, with no sign of trouble. **A reviewer should look at this choice.**
- **Questions:** each seed has its own 256 different queries. None was used by the pilot or by the table in section 1. The pilot took at most 2 questions per database, but the full run draws at random (up to 15 per database).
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

## 4. Pilot: passed with 0 examples

One session on 28 December, 2.2 Kaggle hours. Gates and choice were fixed before it. [All numbers](../../reports/sql_hidden_pilot.json).

| Go only if | Limit | 0 examples | 3 examples |
|---|---|--:|--:|
| Wrong, and a needed table missing | at least 20% | 31% | 32% |
| Samples of a question describe different tables | at least 20% | 69% | 79% |
| Questions with right and wrong samples ("mixed") | at least 30% | 37% (of 136) | 43% (of 120) |
| Guesses among all right episodes | at most 20% | 7% | 6% |
| Same call 3 times, in the updates | at most 45% | 13% | 21% |
| Memory | at most 14.0 GiB | 12.6 | 12.0 |
| Mean time of an update | at most 450 s | 378 | **548, fails** |

**By the rules: 0 examples and 32 updates** (40 only up to 360 s). The weak points:

- **The share of mixed questions is not safely above its limit.** The interval is 29 to 45%. In the 72 questions before any training it was 29.2%, and in the 64 questions of the updates 45%. Those were easier: 73% need only one table, before it was 54%.
- **The time is close to the step at 360 s.** The median is 359 s. The first update took 512 s. Without it the mean is 359 s, which would have meant 40 updates.
- **Questions with several tables hardly give a signal:** the untrained model was right in 4 of 132 episodes, against 50 of 156 with one table. So GRPO may improve the simple questions and not the search.
- **1 of 5 episodes ran out of tokens.** Part of a gain can be only ending in time. Section 3 reports that part.
- **8 updates cannot show that GRPO learns,** and nobody should read the scores of the pilot that way.

## 5. What 3 seeds can show

The base case is a wide spread, twice that of `grpo` minus `same` in the main experiment. Other pairs there had as much between databases.

| Seeds | T4 hours with pilot, planned | "Learned" in 80%, true gain (narrow spread) | "Better" in 80%, true difference (narrow) | Half-width of the second interval |
|--:|--:|--:|--:|--:|
| 2 | 22 | 21.5 (14) | 21.5 (16) | 14 |
| **3** | **30** | **15.5 (12)** | **11 (7)** | **7** |
| 4 | 38 | 14.5 (11.5) | 9 (5.5) | 6 |

- **3 is the smallest honest number.** With 2 the interval is too wide for any useful answer.
- **The price of 30 instead of 38 hours:** for a true difference of 5 points to `self`, "better" comes in 27% instead of 33% of the trials. If there is no difference, the result is "inconclusive" in 94%, and "equal" almost never.
- **Both results together** (wide spread): 24% if `grpo` is truly 15 points above the untrained model and 5 above `self`, 74% if it is 25 and 10 above.

## 6. Time, calendar, safety

- **Training:** one session for each seed, both arms side by side on the two T4s. By the compute rule both take the same time, so no other packing is faster. Expected 3.5 hours, planned end after 4.15, hard limit 4.25. **All sessions together: about 10.5 Kaggle hours, never more than 12.8. With the pilot at most 15.**
- **Every update is saved.** A session that breaks off goes on from there, and first repeats the last update to check the machine. Only one session can exist at a time. The commands show progress and times, but no score, so no result of a seed can change a later one.
- **Scoring on the local card: 20 to 29 hours** (9 models, 7 to 10 s per question). The guard adds 7 to 9, only if needed. The official 2B with 3 examples is needed by no rule and runs last. It can be paused at any moment.
- **Spider test stays closed until all 6 trained models are complete and locked.** One approval hash covers the settings and the code of the training, the scoring and the two verdicts. Other code, a failed run or another number of test questions needs a written reason, which the report shows.

| | |
|---|---|
| Before 2 Jan, 00:00 UTC | Owner's yes. Seed 1, from the 6.3 Kaggle hours left |
| 2 Jan | Seeds 2 and 3, from the new week's quota |
| 3 to 5 Jan | Scoring, then the guard if needed |
| **5 to 6 Jan** | **Result** |

**Largest doubt:** 256 questions for each seed may be too few for GRPO from an untrained model, and its rate is not tuned for this start. Then the first result is "some gain" or "not shown".

## Question to the owner

**Start the full run, with a likely open second result, for about 10.5 and at most 12.8 more Kaggle hours?** Recommended: yes. The pilot and the single use of Spider test at the end are already approved.

Code: `sql_hidden*.py`, `spider_copies.py`. Results: [baselines](../../reports/sql_hidden_baselines.json), [simulation](../../reports/sql_hidden_simulation.json), [memory](../../reports/sql_hidden_memory.json), [judges](../../reports/spider_copies.json). Settings: [pilot](../../src/sql_hidden_pilot.json), [full run](../../src/sql_hidden_full.json), [scoring](../../src/sql_hidden_score.json). Commands: `sql_hidden_full_kaggle.py` and `sql_hidden_score.py`. Test schemas were checked with a program that prints only counts: 0 of 40 have a table of SQLite that gives names away. Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0.

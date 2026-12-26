# Main SQL experiment | What does RL with a database tool add on the same questions?

> **Out of date. Do not approve this version.** The first check is complete except for its sampled episodes, which stopped at 84 of 100 questions, and the GRPO update. The model repeated a failed query in 76% of the cases and repaired 1.2% of its episodes, so RL would have trained almost nothing about the tool.
> - **Supervised training alone gained nothing over three examples.** On the same 100 held-out questions, 32 updates gave 44 right and the untrained 2B-Base with 3 examples 43. 18 questions were right only after training, 17 only with the examples. So a gain over the untrained base without examples is no evidence for training, and the base with 3 examples must stand beside every result.
> - **The answer is now the last query that ran.** The old rule wanted the query again in the last reply. It gave the official 2B 3% where 53% of its episodes ended with the right query, so every trained model would have seemed far better. The official model and 2B-Base are both scored with the same text, with 0 and with 3 examples, and both are always reported.
> - **Proposed (option B):** half of the last 8 supervised updates, and `same`, show the model's own failed query, the real error and then the public correct query. This **needs the owner's explicit yes**, because the model writes the failed queries. No question and no database is generated.
> - **First a second check:** [SQL_REPAIR_CHECK.md](SQL_REPAIR_CHECK.md). Its numbers replace those marked **[check]**, and this page is then written again.
> - **With a no (option C):** `python sql_repair_check.py switch off`. The same experiment without corrections, and nothing is claimed about the tool.
> - **100 to 300 of the held-out questions shaped this change.** The second test now has only the 528 that nobody had scored a trained model on.

25 December 2026. **Proposal. Nothing was started.** **[check]** marks estimates that tonight's check replaces. Sizes: [`sql_main_plan.json`](sql_main_plan.json). Environment and reward: [SQL_AGENT.md](SQL_AGENT.md).

- **Five seeds with three runs each, about 26 T4 hours [check].** Three seeds are the minimum.
- **Only a large gain can be proven on Spider dev:** about 9 points with five seeds, in the middle case. Published gains of RL after SFT are often 0 to 2 points, so **"inconclusive" is a likely result.**
- **A gain here is a gain for the same questions, not for equal compute,** because `same` trains for less time than `grpo`.

## Arms

| Arm | Training, float32 on a T4 | T4 hours per seed [check] |
|---|---|---:|
| `sft` | 16 updates of 32 public Spider traces, learning rate 1e-4. With B, half of the last 8 show a correction | 0.4 |
| `grpo` | From `sft`: **64 [check]** updates of 8 questions with 4 episodes each, 1e-5 | 3.1 |
| `same` (control) | From `sft`: supervised training on exactly the questions of `grpo`, once, in the same order, 1e-4. With B, `sft` tries each question first, and its failed attempts are shown | 1.0 |
| `more` (optional) | From `sft`: supervised training for the T4 time of `grpo`, on more questions | 1.8 |
| Scored only | 2B-Base and the official 2B without thinking, each with 0 and with 3 examples | 0 |

**Why 8 x 4:** the same 32 episodes as in the check, but 512 different questions instead of 256. In E14 variety helped and quantity did not. **Not measured:** the check trains with groups of 8. The verdict is about these settings only.

**Size rule, written before the numbers of the check were seen** (`sized` in `sql_main_stats.py`):
1. The most GRPO updates from 64 to 128, in steps of 16, for which five seeds fit in 25 hours.
2. If not even 64 fit: 64 updates, and as many seeds as fit in 28 hours, at least three. So five seeds may take up to 28 hours. Otherwise the owner decides.
3. `same` always gets the questions of `grpo`. `more` runs only in case 1, on the first seeds, if the hours left are enough for three or more.

The share of questions with both right and wrong answers in groups of 4 is computed from the check's groups of 8. Below 20% the code stops.

## Rules, fixed now

- **Main test:** all 1,034 questions of Spider dev by the official test suites, `grpo` minus `same`, one greedy episode each.
- **Second test:** 528 of the 1,057 held-out Spider train questions, 29 databases that no arm trains on. The same comparison and rule, always reported separately, and it never changes the first verdict. **Its scorer is weaker:** our comparison on one database, which accepted about 14% of simple wrong edits in [SPIDER_CHECK.md](SPIDER_CHECK.md).
- **What was already seen of the second test:** no trained model was scored on these 528. The other 529 are the 300 of the first check and other wordings of the same queries. The baselines score all 1,057 with untrained models. After the approval nothing is chosen by them: the code shows no accuracy before `lock`.
- **Verdict:** better or worse if the 95% interval over databases and seeds excludes 0. Otherwise practically equal if the 90% interval is inside ±3 points. Otherwise inconclusive, which does not mean equal.
- **Without a verdict:** `grpo` minus `sft` and minus `more`, the gaps to the untrained base and the official 2B, BIRD, tool use, repaired, broken and copied results, error types and T4 time.
- **Exclusions on dev:** none. An episode is wrong if it does not end with a reply, or if its last query fails or reads no table. So is a query that the official parser cannot read, and the report counts these.
- **Failed runs:** after a crash a run continues. If the training itself fails, its last saved weights count, and the report names it.
- **Seeds** 201 to 205 in this order. Those before the first gap count.
- **Dev opens once,** after `lock` has fixed models, plan, evaluator, questions and suites. Every report checks them again.
- The code refuses a check that is not "go", or that has more than 5% copied results. Then a further reward rule comes first.

## What it can detect

Chance to find a true gain, 4,000 simulated trials each ([`sql_main_simulation.json`](sql_main_simulation.json)). Accuracies stay between 0 and 1.

| Test | Seeds | Half-width, narrow / middle | +3 | +5 | +8 | +12 | Found in 80% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spider dev | 3 | 3.4 / 8.1 | 45% / 10% | 84% / 23% | 99% / 52% | 100% / 83% | 5 / 12 |
| **Spider dev** | **5** | **2.4 / 6.0** | **71% / 16%** | **98% / 38%** | **100% / 74%** | **100% / 96%** | **3.5 / 9** |
| Spider dev | 8 | 2.0 / 5.3 | 82% / 20% | 100% / 46% | 100% / 82% | 100% / 99% | 3 / 8 |
| Held-out, 528 | 3 | 4.0 / 7.2 | 35% / 13% | 73% / 29% | 96% / 62% | 100% / 88% | 6 / 10.5 |
| **Held-out, 528** | **5** | **2.6 / 5.3** | **63% / 20%** | **98% / 46%** | **100% / 86%** | **100% / 100%** | **4 / 8** |

**The spreads are assumptions**, nobody has measured them on Spider. Narrow: seeds as on the fresh questions of E10 (0.5 points, but 1.25 on its official test), databases 3 points. Middle: half the spreads of GRPO minus traces in E12. With the full spreads of E12, five seeds give ±15 points on dev. **More than five seeds help little.**

The interval covers the true value in 94% to 98% of the simulated cases. Without a true gain, a false verdict comes up in 2% to 6% of trials.

## Scoring

All models are scored on the local RTX 5060 in bfloat16, in the setting of the [baselines](SQL_BASELINES.md). About 30 hours, assumed.

**Is bfloat16 fair to both arms?** `grpo` and `same` of seed 201 are also scored in float32 on a T4, on the 300 questions of the check (1.4 hours [check]). If their difference shifts by more than 3 points, the report warns. One pair with 300 questions finds only a large shift.

**BIRD, no verdict:** Mini-Dev of 25 October 2026, 500 SQLite questions, commit `5b256b5`, CC BY-SA 4.0. [Jin et al.](https://arxiv.org/abs/2601.08778) found errors in 52.8% of an older version. **Open:** the hash of its database package.

**Before `lock`:** the official evaluator needs the package `sqlparse`, which can be installed only after the baselines have finished.

## Compute

With 64 updates and without `more`, three, five and eight seeds need **16, 26 and 40 T4 hours [check]**.

Modal gives **6 to 8 hours [check]** this week, up to $10 with the check. Colab guarantees none. Kaggle gives 60 a week with two T4s, but only after E13. **So three seeds need Colab or Kaggle too.** If the check is much faster than assumed, the size rule makes RL longer first.

## Moving a run

After every update a run is copied to its store: a Modal volume, the Kaggle output, or for Colab this computer. A stop loses at most one or two updates. Another card, code, plan or package version is refused. Of two sessions with the same store the older one stops. Never start one run in two places.

**Tolerance:** every resumed session first repeats the last update, and stops if the weights differ by more than 2% of that update's length (and by more than a rounding limit of 1e-6). If the state before is lost, it cannot, and the report says so.

**Tested on free Colab T4s, 25 December:** the pinned packages install in about 1.5 minutes and match. A tiny model that stopped twice and moved to a second runtime gave identical weights. 2B-Base in float32 needs 7.6 to 9.6 of 12.7 GiB main memory while it loads, then 7.0 GiB on the card. `sql_main_colab.py` copies every update to this computer, about 40 seconds for 150 MB, so **this computer must stay awake.** The session ends if no answer comes for 10 minutes or no new update for 45. Google Drive is not needed. **Not tested:** a real update on a T4, a session of many hours, and Drive.

## Next

`python sql_main.py numbers FOLDER_OF_THE_CHECK` applies the size rule, then `show` prints the hash to approve. **The owner decides:** the design, wait for Kaggle or pay, and whether a likely "inconclusive" is acceptable.

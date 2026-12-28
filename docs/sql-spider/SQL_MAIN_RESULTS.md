# Main SQL experiment, results | GRPO was not better than more supervised training

27 December 2026. Five seeds, following [SQL_MAIN_PLAN.md](SQL_MAIN_PLAN.md) at commit `e3fabd4`, plan hash `4a04d111…`. Every trained model starts from Qwen3.5-**2B-Base**, which was only pre-trained. Questions and databases are the public Spider data. Numbers: [`sql_main_results.json`](../../reports/sql_main_results.json) (Spider dev), [`sql_main_held_out_results.json`](../../reports/sql_main_held_out_results.json) (second test), [`sql_main_training.json`](../../reports/sql_main_training.json) and [`sql_main_retries.json`](../../reports/sql_main_retries.json).

## Answer

**On Spider dev, `grpo` minus `same` is -2.6 points, with a 95% interval of -5.8 to +0.7. By the rule fixed before the runs this is inconclusive.** `grpo` got 51.0% of the questions right and `same`, the control with more supervised training, 53.5% (means of five seeds).

- **GRPO was not better than more supervised training here, although it used 5.0 times the T4 time.** All five seeds are below their control. The estimate is below zero, but the interval does not exclude zero. This does not show that the two are equal, and it does not show that GRPO hurt.
- **Training beats prompting with examples.** `grpo` is 10.3 points above the untrained 2B-Base with 3 examples (+6.3 to +14.4). This is not a gain of RL, because `same` scored higher still.
- **On Spider with this prompt and tool, `grpo` reaches the official Qwen3.5-2B:** 6.1 points above it with 3 examples (+2.0 to +10.2). The official model was used without thinking. This does not make ours a generally better model.
- The second test is inconclusive too: +0.3 points (-3.0 to +3.7). It uses other questions and a weaker scorer.

| Arm | Training |
|---|---|
| `sft` | 16 supervised updates of 32 questions. The common start of the other two |
| `grpo` | `sft`, then 128 GRPO updates of 8 questions with 4 sampled episodes each |
| `same`, the control | `sft`, then 32 supervised updates on exactly the questions of `grpo` |

In an episode the model may call `execute_sql` up to three times. It sees the rows or the error, and its last query is the answer ([design](SQL_AGENT.md)).

## Main test: Spider dev

All 1,034 questions in 20 databases, scored with the official test suites, one greedy episode each. This test alone decides the verdict.

| Model | Correct | Lowest and highest seed |
|---|---:|---:|
| **`grpo`** | 51.0% | 48.5 to 53.4 |
| **`same`**, the control | 53.5% | 52.4 to 54.6 |
| `sft` | 42.4% | 41.7 to 42.8 |
| 2B-Base, untrained, 0 examples | 24.3% | one model |
| 2B-Base, untrained, 3 examples | 40.6% | one model |
| Official 2B, 0 examples | 39.6% | one model |
| Official 2B, 3 examples | 44.9% | one model |

| Seed | `sft` | `grpo` | `same` | `grpo` − `same` |
|---|---:|---:|---:|---:|
| 201 | 41.7% | 49.8% | 53.5% | -3.7 |
| 202 | 42.6% | 48.5% | 54.6% | -6.2 |
| 203 | 42.5% | 52.1% | 52.8% | -0.7 |
| 204 | 42.8% | 51.1% | 52.4% | -1.4 |
| 205 | 42.6% | 53.4% | 54.3% | -0.9 |

| Difference in points | Mean | 95% interval |
|---|---:|---:|
| **`grpo` − `same`** | -2.6 | -5.8 to +0.7 |
| `grpo` − `sft` | +8.5 | +4.0 to +13.1 |
| `same` − `sft` | +11.1 | +7.0 to +15.1 |
| `grpo` − 2B-Base, 0 examples | +26.7 | +20.9 to +32.5 |
| `grpo` − 2B-Base, 3 examples | +10.3 | +6.3 to +14.4 |
| `grpo` − official 2B, 0 examples | +11.4 | +6.9 to +15.9 |
| `grpo` − official 2B, 3 examples | +6.1 | +2.0 to +10.2 |

![Correct answers on Spider dev: GRPO 51.0%, the control 53.5%, SFT 42.4%, and four untrained references from 24.3% to 44.9%](../../reports/sql_main_results.svg)

- **Verdict: inconclusive.** The 95% interval includes zero. The 90% interval, -5.2 to +0.1, passes -3 points, so the rule does not call the arms practically equal.
- Only this comparison has a verdict. The other rows were planned with intervals, but without a verdict.
- **The gap to the official 2B is closed and passed:** `grpo` gained 1.7 times the gap between the two untrained models with 0 examples, and 2.4 times the gap with 3 examples.
- **`same` against the references,** as plain differences outside the plan and without an interval: 12.9 points above 2B-Base with 3 examples, 8.6 above the official 2B with 3 examples.
- **Noticed after the scores were known, so exploratory:** on average 97 answers per `grpo` seed (66 to 127) were right by the one-database check that also gives the reward, but wrong by the official score. For `same` it was 67 (63 to 77). In seed 203 it is the other way round, 66 against 77. This fits a reward that accepts wrong queries, but it is not a tested reason for the result.

## Second test: held-out train questions

528 questions in 29 databases of Spider's **training** set that no model was trained on. The scorer is weaker: one database for each question and the project's own comparison. **This test never changes the verdict, and its scores must not be compared with those on dev.**

| Model | Correct | Lowest and highest seed |
|---|---:|---:|
| **`grpo`** | 62.0% | 60.0 to 63.8 |
| **`same`**, the control | 61.7% | 58.9 to 63.1 |
| `sft` | 48.3% | 45.1 to 52.3 |
| 2B-Base, untrained, 0 examples | 30.7% | one model |
| 2B-Base, untrained, 3 examples | 49.6% | one model |
| Official 2B, 0 examples | 51.3% | one model |
| Official 2B, 3 examples | 55.3% | one model |

| Seed | `sft` | `grpo` | `same` | `grpo` − `same` |
|---|---:|---:|---:|---:|
| 201 | 45.1% | 62.7% | 63.1% | -0.4 |
| 202 | 47.9% | 60.0% | 62.3% | -2.3 |
| 203 | 47.5% | 60.4% | 58.9% | +1.5 |
| 204 | 48.7% | 63.8% | 61.7% | +2.1 |
| 205 | 52.3% | 63.3% | 62.5% | +0.8 |

| Difference in points | Mean | 95% interval |
|---|---:|---:|
| **`grpo` − `same`** | +0.3 | -3.0 to +3.7 |
| `grpo` − `sft` | +13.8 | +8.0 to +19.5 |
| `same` − `sft` | +13.4 | +8.4 to +18.4 |
| `grpo` − 2B-Base, 0 examples | +31.4 | +24.8 to +38.0 |
| `grpo` − 2B-Base, 3 examples | +12.4 | +7.3 to +17.6 |
| `grpo` − official 2B, 0 examples | +10.7 | +4.9 to +16.6 |
| `grpo` − official 2B, 3 examples | +6.7 | +1.7 to +11.8 |

- **`grpo` minus `same` is inconclusive here too.** The interval allows a loss of 3.0 points and a gain of 3.7. The 90% interval passes 3 points, so the rule does not call the arms equal.
- `grpo` is above 2B-Base and above the official 2B, with 0 and with 3 examples. `same` has almost the same score, so this is not evidence for RL.

## Compute

| Arm | T4 hours, five seeds | Peak memory reserved |
|---|---:|---:|
| `sft`, shared by both | 1.9 | 9.0 GiB |
| `grpo` | **20.4** | 12.6 GiB |
| `same` | 4.1 | 9.1 GiB |

**GRPO used 5.0 times the T4 time of the control.** Both got the same questions, not the same compute. The plan had no arm with equal compute, so nothing is claimed about it. The hours count the updates, not starts and saving.

## Tool use

"Then tried another" means a later query with a **different** text. "Then right" means that the episode ended right after a first query with an error. All numbers are shares of all questions.

On the main test:

| Share of all questions | First query failed | Then tried another | Then right |
|---|---:|---:|---:|
| `sft` | 28.0% | 0.0% | 0.0% |
| `grpo` | 19.0% | 2.6% | 0.5% |
| `same` | 18.2% | 0.2% | 0.1% |
| 2B-Base, 0 examples | 16.1% | 4.0% | 0.2% |
| 2B-Base, 3 examples | 22.2% | 4.6% | 1.3% |
| Official 2B, 0 examples | 15.4% | 8.0% | 0.9% |
| Official 2B, 3 examples | 17.4% | 8.2% | 1.0% |

On the second test:

| Share of all questions | First query failed | Then tried another | Then right |
|---|---:|---:|---:|
| `sft` | 25.0% | 0.0% | 0.0% |
| `grpo` | 15.8% | 2.0% | 0.5% |
| `same` | 17.3% | 0.1% | 0.0% |
| 2B-Base, 0 examples | 17.4% | 4.9% | 0.2% |
| 2B-Base, 3 examples | 19.5% | 4.7% | 0.6% |
| Official 2B, 0 examples | 13.8% | 6.8% | 2.3% |
| Official 2B, 3 examples | 13.3% | 4.9% | 0.8% |

- **The first query of `grpo` failed less often** than that of `sft` on both tests, and so did that of `same`.
- **A different second query is rare in every model.** In four of five seeds `grpo` never made one on either test. The 2.6% and the 2.0% come from seed 205 alone.
- **The planned comparison of `grpo` and `same` in "then right"** on dev: +0.4 points (-0.7 to +1.5), no clear difference.
- The untrained models do it more often, but it seldom ends right.

## Why the models do not try again (exploratory)

**This analysis is exploratory.** It was made after the second test and before the main result was known. It uses saved answers of the second test and of the training, nothing from Spider dev, and it changes no verdict.

- **After SFT the habit was gone.** All 7,680 supervised examples show one correct query and then "Done." The untrained models, with the same instructions, made another call after 337 of 338 errors, but only 113 of them tried a different query. After SFT any second call came after 1 of 659. This compares before and after. It is not a controlled test of the cause.
- **GRPO could not bring it back in four of five seeds.** Seeds 201 to 204 sampled 4,651 episodes with a failed first query and one second call. A reward cannot strengthen what is almost never sampled.
- **Seed 205 is the exception.** It made another call after 102 of 102 errors on the second test, and 48 of these only repeated the failed query. It repaired only 12 of them, which adds 2.3 points to its own score. In training it made one such call in the first update and 44 in the first eight, after 99 errors, so GRPO had some to reward. Its total is inside the range of the other seeds.
- **Many failures were visible.** Repairing every answer of `grpo` that ended in an error or an empty result would add 20.4 points. That is a ceiling, not an expected gain.
- **Most first errors are wrong column names:** 291 of 416 in `grpo`, although the prompt lists every column.

**Retry training on this task is not recommended as the next step.** The one model that tries again repairs little, and the prompt already holds what the error message says. The [roadmap](../../ROADMAP.md#next-a-tool-use-task-with-several-steps-on-public-data) has the proposal for the next task. The repair rate comes from one seed and 102 errors, so training aimed at repair could still do better.

## Deviations and checks

- **The first start stopped in its memory test,** before any GRPO update. A sampling batch reserved more than the limit of 14.0 GiB. The split of the batches was changed, but no limit, question, seed or rule of the plan ([cause and fix](SQL_MAIN_MEMORY.md)). All runs then started again from the beginning.
- **Seed 205 was planned for Colab and ran on Kaggle,** in a second session. The plan names Kaggle as the way out. All runs used T4s in float32.
- **The first test passed:** 12.4 GiB reserved, 119 seconds for an update (175 assumed), 44% of the groups with right and wrong episodes (limit 20%), no right answer that copies a shown value. So every seed got the full 128 updates.
- **No run failed, and none moved to another card.** All five planned seeds count.
- **Number format:** the scores are in bfloat16. On 300 other questions with seed 201, `grpo` minus `same` was -0.7 points in float32 and -1.7 in bfloat16. The shift of 1.0 point is inside the limit of 3.
- **BIRD was not scored.** Its databases were never pinned. It was optional and had no verdict.
- **No trained model was scored on dev before all adapters were locked.** The official suites left out no database, and the official parser could read every query.

## Limits

- One model, one recipe, one public benchmark and one prompt. The five seeds share the model, the data and the settings.
- "Inconclusive" does not mean that the arms are equal. The interval reaches 3.3 points to each side, so an effect of one or two points is too small for this test.
- **The reward accepts some wrong queries.** Training questions have one database each. In a check on dev, one database accepted 14% of the simple wrong changes that the official suites reject ([data check](SPIDER_CHECK.md)).
- The official 2B was scored without thinking, with this prompt and tool. Nothing is shown about its best setting or about general ability.
- Spider is public since 2018. The base model may have seen its questions in pre-training.
- The scores must not be compared with published ones. The prompt, the tool and the limit of three calls are our own.

## Reproduce

The saved answers are not public, so the scores cannot be rebuilt from a clean clone. The adapters of [`grpo`](https://huggingface.co/G1lollipop/Qwen3.5-2B-Base-Spider-SQL-GRPO-LoRA) and [`same`](https://huggingface.co/G1lollipop/Qwen3.5-2B-Base-Spider-SQL-SFT-LoRA) are on Hugging Face, all five seeds, but no ready command scores them. The chart can be made again:

```powershell
python src/plot_sql_main.py
```

The commands of the runs are in [SQL_MAIN_RUN.md](SQL_MAIN_RUN.md). Spider: Yu et al., EMNLP 2018, CC BY-SA 4.0.

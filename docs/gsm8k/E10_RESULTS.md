# E10 results | Does the GRPO gain replicate?

[Experiment log](../EXPERIMENTS.md) · [Plan](E10_PLAN.md) · Next: [official test](OFFICIAL_TEST_RESULTS.md), run after this page was written, and [why the answers got longer](E11_ANALYSIS.md)

E8 took SFT-3000 from 86 to 93 of 192 in one training run (p = .248). E10 repeated the recipe with five new training seeds and scored step 64 on 2,048 questions that no compared model had used. The [plan](E10_PLAN.md) fixed the seeds, questions and decision rule before any run. The aggregate results are in [e10_results.json](../../reports/e10_results.json).

## Primary result

**Verdict: replicated.** The mean change in accuracy is +6.09 percentage points, 95% interval +4.56 to +7.62. The rule asked for an interval entirely above zero.

| Model | Correct (of 2,048) | Change | Gains / losses | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT-3000 | 928 (45.3%) | reference | | 1,977 | 69 | 99.1 | 4.57 |
| GRPO, seed 43 | 1,056 (51.6%) | +6.25 | 256 / 128 | 1,986 | 61 | 110.0 | 4.69 |
| GRPO, seed 44 | 1,063 (51.9%) | +6.59 | 240 / 105 | 1,993 | 52 | 106.3 | 4.88 |
| GRPO, seed 45 | 1,048 (51.2%) | +5.86 | 234 / 114 | 1,981 | 66 | 109.2 | 4.69 |
| GRPO, seed 46 | 1,039 (50.7%) | +5.42 | 238 / 127 | 1,953 | 94 | 116.0 | 4.38 |
| GRPO, seed 47 | 1,058 (51.7%) | +6.35 | 257 / 127 | 1,965 | 82 | 109.5 | 4.72 |
| **Mean of five runs** | **1,052.8 (51.4%)** | **+6.09** | | 1,975.6 | 71.0 | 110.2 | 4.67 |

Change is in percentage points. The mean row divides total correct answers by total tokens. The standard error is 0.75 points from questions and 0.21 points from training seeds. The five changes have a standard deviation of 0.46 points.

**Longer answers.** Every run generated more tokens than SFT-3000, by 7% to 17% and 11% on average. Seeds 46 and 47 had more capped answers and fewer valid final lines than SFT-3000. Seeds 43, 44 and 45 had fewer capped answers and more valid lines. Seed 46 solved fewer questions per token than SFT-3000. The mean number of valid final lines is almost unchanged (1,975.6 against 1,977), so more valid lines do not explain the net gain. Correct answers per token were slightly higher on average.

## Secondary sets

These are the old development questions. They are descriptive and cannot change the verdict.

| Set | SFT-3000 | Seeds 43 / 44 / 45 / 46 / 47 | Mean change (95% interval) | Valid, SFT / mean GRPO | Capped, SFT / mean GRPO | Mean tokens, SFT / GRPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 questions | 85 | 96 / 87 / 90 / 94 / 92 | +3.54 (-1.37 to +8.46) | 181 / 181.6 | 11 / 9.4 | 109.3 / 117.4 |
| 64 questions | 27 | 32 / 32 / 32 / 30 / 30 | +6.56 (-1.04 to +14.16) | 61 / 59.6 | 3 / 3.6 | 102.2 / 121.0 |

Both intervals include zero, so neither old set would have settled the question. SFT-3000 scored 86 and 32 on the laptop, against 85 and 27 here with the same weights. The plan expected such differences and scores the reference again on the A10 for that reason.

## Training, time and cost

| Seed | Sampled tokens | Mixed groups (of 1,024) | Mean reward | Final KL to SFT-3000 | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 429,054 | 499 | 0.363 | 0.0094 | 31 min |
| 44 | 423,549 | 507 | 0.359 | 0.0098 | 31 min |
| 45 | 426,183 | 526 | 0.355 | 0.0077 | 31 min |
| 46 | 447,291 | 521 | 0.349 | 0.0081 | 31 min |
| 47 | 412,313 | 507 | 0.352 | 0.0091 | 31 min |

Peak allocated memory was 5.2 GB in training and 5.5 GB in scoring. The six jobs used 4.1 hours of A10 job time and took 2 h 21 min with two jobs at once. The run cost $4.78, against an estimate of about $5 and an approved ceiling of $13.72. The earlier smoke run and data preparation cost $0.10.

## Checks and deviations

- **No early looks.** Only job states and timings were read until all six jobs had finished. All six finished on the first attempt, without a restart after a failure.
- **Independent check.** Separate code that imports nothing from this repository rescored every answer from the raw text. It found no score differences and the same estimate, interval and verdict. It also confirmed the question lists, their order, the seeds and the adapter hashes.
- **The seeds, questions, recipe and decision rule did not change.** The job time and cost limits were lowered after the smoke run and before this run, as the [plan](E10_PLAN.md#spending-limits) records.
- **Seed 46 made 63 weight updates, not 64.** At step 44 all 16 groups had four equal rewards, so there was no gradient. The E8 code skips the weight update in that case. `updates` in the result file counts steps.
- **Predictions changed more than the plan assumed.** Each run changed the outcome of 17% to 19% of questions, against 14% in the power simulation. Two runs disagreed on 14% to 16%, against 12%. This makes the simulated detection rates somewhat too optimistic. The interval uses the measured variation, so it is not affected.

## Limits

The verdict covers this recipe and this one SFT-3000 checkpoint. All questions come from the GSM8K train file, and the base model may have seen them during pretraining. The official test split stays unread. The original model was not scored on the fresh questions, so E10 does not measure the SFT gain. The five new adapters are not published.

The [plan](E10_PLAN.md#full-run) has the commands. The run needs the original SFT-3000 adapter and a paid Modal account. The report step needs the raw predictions, which stay local:

```powershell
.\.venv\Scripts\python.exe src/e10_report.py results/e10-1 --output reports/e10_results.json
```

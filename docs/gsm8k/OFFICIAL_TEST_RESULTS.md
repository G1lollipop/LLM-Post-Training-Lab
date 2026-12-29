# Official GSM8K test split | Results

[Experiment log](../EXPERIMENTS.md) · [Plan](OFFICIAL_TEST_PLAN.md) · Before: [E10](E10_RESULTS.md)

This evaluation asked whether the five E10 models still beat SFT-3000 on the official test questions. The [plan](OFFICIAL_TEST_PLAN.md) fixed the models, data, scoring and decision rule before anyone opened the test file. It ran once, on 21 December 2026, with no new training. The aggregate results are in [official_test_results.json](../../reports/official_test_results.json).

## Results

**Verdict: replicated.** The mean change is +6.34 percentage points, 95% interval +4.12 to +8.55.

| Model | Correct (of 1,319) | Change | Gains / losses | Lenient score | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 426 (32.3%) | -11.52 | 139 / 291 | 446 | 1,063 | 220 | 146.8 | 2.20 |
| SFT-3000 | 578 (43.8%) | reference |  | 579 | 1,263 | 51 | 101.4 | 4.32 |
| GRPO, seed 43 | 657 (49.8%) | +5.99 | 166 / 87 | 658 | 1,278 | 40 | 111.5 | 4.47 |
| GRPO, seed 44 | 689 (52.2%) | +8.42 | 181 / 70 | 689 | 1,283 | 34 | 108.0 | 4.84 |
| GRPO, seed 45 | 647 (49.1%) | +5.23 | 151 / 82 | 647 | 1,280 | 36 | 109.0 | 4.50 |
| GRPO, seed 46 | 652 (49.4%) | +5.61 | 165 / 91 | 653 | 1,271 | 47 | 114.2 | 4.33 |
| GRPO, seed 47 | 663 (50.3%) | +6.44 | 162 / 77 | 666 | 1,264 | 51 | 109.2 | 4.60 |
| **Mean of the five E10 runs** | **661.6 (50.2%)** | **+6.34** | | 662.6 | 1,275.2 | 41.6 | 110.4 | 4.54 |
| Published GRPO adapter (E8, seed 42) | 641 (48.6%) | +4.78 | 147 / 84 | 643 | 1,276 | 38 | 107.5 | 4.52 |

Change is in percentage points against SFT-3000. The lenient score accepts the last number anywhere in the answer. The mean row divides total correct answers by total tokens. The published adapter is descriptive and is not in the mean.

| Comparison | Strict change (interval) | Reading | Lenient change (95% interval, descriptive) |
| --- | ---: | --- | ---: |
| **Primary:** mean of five GRPO runs minus SFT-3000 | **+6.34** (95%: +4.12 to +8.55) | Replicated | +6.34 (+4.13 to +8.55) |
| Secondary: SFT-3000 minus original | +11.52 (97.5%: +8.07 to +14.98) | Higher | +10.08 (+7.04 to +13.13) |
| Secondary: mean of five GRPO runs minus original | +17.86 (97.5%: +14.51 to +21.22) | Higher | +16.42 (+13.49 to +19.35) |

The interval for one comparison decides the verdict. The two secondary intervals are 97.5% each, a Bonferroni correction. The interval for SFT-3000 against the original covers questions only, because SFT was trained once. Everything else is descriptive.

**Close to E10, with more spread between runs.** The gain is +6.34 points here and +6.09 in E10. The five changes range from +5.23 to +8.42, with a standard deviation of 1.25 points against 0.46 in E10. That makes the interval ±2.2 points wide instead of the expected ±1.9.

**Format.** The GRPO gain is +6.34 points under both scores, so it does not come from cleaner final lines. The SFT gain falls from 11.52 to 10.08 points under the lenient score, so a small part of it is format.

**Length.** GRPO answers were 7% to 13% longer than SFT-3000 answers, 9% on average. All five runs still solved slightly more questions per token. The original model wrote the longest answers and hit the cap on 220 questions. A longer cap could raise its score and narrow the SFT gain. This was not tested.

## Overlap with the train file

No test question matches a train question exactly. Two closely reword a train question that these models trained on (word-trigram similarity of at least 0.5, ignoring numbers). SFT-3000 solved both, and each GRPO model solved one. All rows count in the scores. Without these two rows the primary change is +6.42 points.

## Checks

- **Data.** The file matched its pinned Git blob hash. It has 1,319 rows, all different, and every reference answer was readable.
- **No early looks.** Jobs stored answers without scores. One report scored all eight models after the last one finished. Nobody has read the test questions or the model answers.
- **Independent check.** Separate code that imports nothing from this repository recomputed every count, interval and McNemar test and the verdict from the per-question flags. It found no differences beyond rounding. It did not rescore the answer texts, because they stay on the private cloud volume.
- **Time and cost.** The run took 33 minutes with two A10 jobs at once, 1.06 hours of job time in total. All eight models finished on the first attempt. It cost $1.26, with a $4.80 approved ceiling. The two rehearsals cost $0.34 together.

## Deviations

The machine-readable plan did not change. Its hash is the same in both rehearsals and the final run. Four things did not go as first planned, all before the test file was opened:

1. **Two rehearsals instead of one.** Both used 128 old training questions. All 1,024 answers were identical between them, and the SFT-3000 answers were identical to those of the E10 smoke run.
2. **Packaging bug.** In the first rehearsal all models finished, but the report could not start because the container lacked four Python files. The fix added the files and a test.
3. **Rounding bug.** In the second rehearsal the report finished, but the local check rejected it because Linux and Windows rounded two values differently, by less than 1e-16. The check now allows rounding differences. The code that generates, scores and writes the report did not change.
4. **Launch command.** The first documented command ran in an environment without PyTorch and could not start. The plan now has the command that was used.

## Limits

- The base model may have seen GSM8K test questions during pretraining. This could raise every score, and the overlap check cannot detect it.
- The scores use one prompt, a strict final line, a 384-token cap and greedy decoding without worked examples. They are not directly comparable with published GSM8K numbers.
- The verdict covers this recipe and one SFT-3000 checkpoint. These are the E10 models, so this is a second set of questions, not a second set of training runs.
- The test split will not be used again in this project. Nothing was trained, selected or changed because of these results.

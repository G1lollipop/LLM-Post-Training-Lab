# E11, offline part | Why are answers longer after GRPO?

**Answer.** The GRPO models write more calculation steps. They do not loop or repeat themselves more, on average. Answers are 11.1 tokens (11.2%) longer than SFT-3000's on the same 2,048 questions, 95% interval +6.7 to +15.5 tokens. About 95% of that comes from answers that finish normally in both models. In those, extra steps account for 79% of the added tokens and repeated steps for 1%.

**Recommendation: drop the length and repetition penalties.** Do not spend a training run on either. A repetition penalty would target something that did not increase on average. A length penalty would push against extra working that goes along with the accuracy gain, although this analysis cannot show that the working causes the gain.

This is exploratory. It uses the saved E10 predictions, whose questions have already been used once. Nothing was trained or generated, and the official test split was not read. All results are associations. The numbers are in [e11_results.json](../../reports/e11_results.json).

## How to read the numbers

- A **pair** is one question answered by SFT-3000 and by one GRPO run: 5 runs × 2,048 questions = 10,240 pairs.
- An answer **ran away** if it hit the 384-token cap or was flagged as a loop. All but one of these hit the cap.
- Brackets are 95% intervals. They account for new questions and new training seeds, with the [E10 method](E10_PLAN.md#decision-rule) for means and shares and a bootstrap over both for quantiles. They are not adjusted for the number of comparisons here.

## 1. A general shift, not a longer tail

Up to the 95th percentile, the whole distribution moved up by roughly 12% to 16%:

| Percentile of answer length | 10 | 25 | 50 | 75 | 90 | 95 | 99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT-3000 | 47 | 61 | 83 | 113 | 152 | 202 | 384 |
| GRPO, five runs pooled | 53 | 69 | 93 | 126 | 175 | 235 | 384 |
| Gap | +6 [5, 8] | +8 [6, 10] | +10 [8, 13] | +13 [9, 17] | +23 [15, 33] | +33 [3, 65] | 0 |

The change is uneven from question to question. 56% of pairs got longer, 20% kept the same length and 24% got shorter. The median paired change is only +3 tokens [1, 4], and the 90th percentile is +51 [44, 58].

Runaway answers nearly cancel out. The table splits the mean change of 11.1 tokens:

| Pairs | Share of pairs | Contribution to the mean change (tokens) |
|---|---:|---:|
| Neither answer ran away | 94.3% | **+10.6 [8.3, 12.8]** |
| Only the GRPO answer ran away | 2.3% | +6.0 [3.6, 8.4] |
| Only the SFT answer ran away | 2.2% | -5.4 [-7.0, -3.9] |
| Both ran away | 1.2% | 0 |
| Net effect of runaway answers | | +0.6 [-2.6, +3.7] |

The net interval is wide because the seeds differ (section 4).

## 2. The extra text is mostly new calculation steps

This section uses only the pairs where neither answer ran away. Their mean change is +11.2 tokens [8.8, 13.6].

| Source | Tokens per answer |
|---|---:|
| More steps | +8.9 [6.5, 11.2] |
| Longer steps | +2.3 [-0.4, +5.1] |
| Final line | 0.0 |
| Included above: steps that only repeat an earlier step or calculation | +0.1 [-0.1, +0.3] |

| Per answer | SFT-3000 | GRPO | Change |
|---|---:|---:|---:|
| Steps | 3.29 | 3.64 | +0.35 [0.26, 0.44] |
| Different calculations | 3.10 | 3.39 | +0.28 [0.21, 0.35] |
| Repeated calculations | 0.028 | 0.031 | +0.003 [-0.005, +0.011] |

27% of pairs gained steps, 66% kept the same number and 7% lost some. SFT-3000 wrote fewer different calculations than the reference solution in 26% of these pairs, and the GRPO models in 17%.

Loops and missing final lines did not increase on average:

| Of 2,048 answers | SFT-3000 | Seeds 43 / 44 / 45 / 46 / 47 | Mean |
|---|---:|---:|---:|
| Flagged as a loop | 58 | 42 / 35 / 48 / 69 / 54 | 49.6 |
| Hit the cap | 69 | 61 / 52 / 66 / 94 / 82 | 71.0 |
| No valid final line | 71 | 62 / 55 / 67 / 95 / 83 | 72.4 |
| No valid final line, though not capped | 2 | 1 / 4 / 1 / 1 / 1 | 1.6 |

### Detectors and their errors

[e11_detectors.py](../../gsm8k/e11_detectors.py) was committed before any counting and not changed afterwards.

- **Step:** a line, or a sentence if a line holds several. The final line does not count.
- **Calculation:** an equals sign with a number after it and, before it, an operator joining two operands.
- **Repeated calculation:** the same operands and result as earlier in the answer.
- **Loop:** three identical copies in a row covering at least 60 characters, or four sentences that each reuse, for at least the third time, the same wording with any numbers.
- **Missing final line:** the E10 scorer finds no valid `#### number` line.

I checked them on a random sample of 100 answers, split across four strata and shuffled. One reader, who also wrote the detectors, labelled all of them before seeing any detector output. The labels are in [e11_labels.json](../../reports/e11_labels.json), and there was no second reader. Steps and calculations were counted on the 74 answers that were not loops and could be counted in full.

| Detector | Result of the check |
|---|---|
| Loop | 20 of 20 flagged answers were loops. It missed 5 of 40 in the unflagged long or repeating strata, and 0 of 40 in the rest. Weighted by stratum, it finds about 77% of loops |
| Missing final line | 0 errors in 100 |
| Steps | 1 disagreement in 74, which was my miscount |
| Calculations | 6 disagreements in 74, all in answers with algebra. The detector counted 348 against 323 by hand (+8%) |
| Repeated calculation | 18 flagged and none missed. 5 recomputed the same quantity, 9 were legitimate repeats for a different quantity, and 4 disagreed with the hand label. Of those 4, 3 involved algebra and 1 was my oversight |

All five missed loops had hit the cap, so the runaway category includes them. Leaving out answers that define variables barely changes the result: +10.9 tokens and +0.32 steps.

## 3. Longer answers go along with the gain, but most extra tokens do not land on it

| Outcome, SFT to GRPO | Pairs | Mean change | Median change | Share of all extra tokens | Mean change, no runaway answers |
|---|---:|---:|---:|---:|---:|
| Wrong to correct | 1,225 | +4.2 [-3.1, +11.6] | +16 | 5% | +17.7 [13.4, 22.0] |
| Correct to wrong | 601 | +30.8 [15.6, 45.9] | +13 | 16% | +13.3 [4.9, 21.7] |
| Both correct | 4,039 | +4.2 [2.4, 6.0] | 0 | 15% | +4.2 [2.4, 6.0] |
| Both wrong | 4,375 | +16.7 [9.4, 24.1] | +5 | 64% | +16.2 [13.3, 19.1] |

The all-pairs means for changed outcomes are partly automatic. A capped answer is almost always wrong, so an answer that turns correct often stops running away. The last column avoids this.

**For the gain:** pairs with more different calculations than SFT-3000 make up 23% of all pairs and hold 3.6 of the 6.1 points gained. Their accuracy rose from 19% to 35%. Where the number of calculations stayed the same, it rose from 60% to 63%.

**Against a simple "longer is better" story:**

- Answers that stayed wrong grew about as much as answers that became correct.
- When GRPO runs disagree on the same question, the correct answers are not longer than the wrong ones: -1.8 tokens [-4.6, +1.0] over 607 questions. This comparison removes question difficulty. Its interval covers questions only.

**By difficulty,** the added tokens grow with the number of steps in the reference solution, but the gain does not keep growing:

| Reference steps | Questions | SFT accuracy | Extra tokens | Relative length | Accuracy gain (points) |
|---|---:|---:|---:|---:|---:|
| 1-2 | 552 | 66% | +7.7 [2.9, 12.6] | +11% | +2.4 [-0.4, +5.3] |
| 3 | 572 | 46% | +7.0 [1.0, 12.9] | +8% | +8.9 [6.0, 11.9] |
| 4 | 460 | 38% | +11.4 [6.1, 16.6] | +10% | +6.5 [3.2, 9.8] |
| 5 | 260 | 32% | +18.7 [10.7, 26.8] | +16% | +6.3 [1.8, 10.8] |
| 6 or more | 204 | 20% | +21.6 [10.7, 32.6] | +15% | +6.9 [2.8, 10.9] |

## 4. Seeds 46 and 47 run away more often, and I do not know why

The difference is unlikely to be chance in which questions got capped. If all five runs had the same cap rate on each question, counts this uneven would be very rare (p = .0001). Without seed 46, p is .01. Seeds 43 to 45 are consistent with one rate (p = .28). I looked at the counts before choosing these tests. The old development questions show the same order: 15 and 13 caps of 192 for seeds 46 and 47, against 9, 7 and 3 for seeds 43 to 45.

- **More new loops, not fewer fixed ones.** Seeds 46 and 47 newly capped 69 and 53 answers, against 41, 31 and 40. All five stopped 40 to 49 of SFT-3000's 69 capped answers.
- **Only seed 46 clearly exceeds SFT-3000** (69 new against 44 fixed, p = .02). Seed 47 does not (53 against 40, p = .21).
- **The capped answers look alike.** The loop rule flags 66% to 73% of them in every run. The newly capped questions have similar reference step counts (3.9 to 4.4).
- **The affected questions vary.** Of the 200 questions that any run capped, 116 were capped by only one.
- **Training gives only a hint.** Seed 46 had more capped training samples during its first 48 updates (119, against 63 to 79 in the other runs), but not in the last 16. Seed 47 had no such excess.

This fits ordinary variation between training runs, but five runs cannot identify a cause. Runaway answers explain 4.1 of seed 46's 16.9 extra tokens and 1.9 of seed 47's 10.4. In the other three they lowered the mean.

## 5. Decision

| Option | What the evidence says | Decision |
|---|---|---|
| Repetition penalty in training | Repeated steps add 0.1 tokens per answer, and loops did not increase on average. Half of the flagged repeats checked by hand were legitimate | Drop |
| Length penalty in training | It would mostly press on new calculation steps, and pairs that gained calculations hold over half of the accuracy gain. The benefit is uncertain, since 64% of the extra tokens are on answers that are wrong both times | Drop |
| Stop at a detected loop when generating | No training needed. Replaying the loop rule on the saved answers saves 2.7% to 4.6% of tokens per GRPO run and 4.8% for SFT-3000. It would cut off 1 correct answer among 306 stopped | Optional, only if token cost matters |

GRPO is no less efficient overall. E10 measured 4.67 correct answers per 1,000 tokens, against 4.57 for SFT-3000. Runaway answers are an older problem: they already use 13% of SFT-3000's tokens, and 9% to 15% in the GRPO runs.

## What remains unknown

- **Whether the extra steps cause the gain.** That would need an intervention, such as training or decoding with length held fixed.
- **Whether the extra working on still-wrong answers has any value.** I did not check the arithmetic or the reasoning of individual steps.
- **Whether capped answers would recover with a larger budget.** Most are loops, so I expect few to. Testing it needs new generation.
- **Why seed 46 differs.** I used only counts from the training samples and did not read their text.
- **Whether this holds elsewhere.** It covers one recipe, one SFT-3000 checkpoint and greedy decoding.

## Reproduce

CPU only, about 15 seconds. It needs the local E10 predictions, the pinned train file and the model's tokenizer file.

```powershell
.\.venv\Scripts\python.exe gsm8k/e11_analysis.py results/e10-1 --output reports/e11_results.json
.\.venv\Scripts\python.exe -m unittest tests.test_e11 -v
```

The script checks the E10 file hashes and rebuilds the published E10 counts before it analyses anything. Finished answers were counted in E10 with three tokens that the saved text does not show. This is the same for every model, so it does not affect the changes. With that allowance, my recount of the saved text is within one token for all but 6 of 12,288 answers.

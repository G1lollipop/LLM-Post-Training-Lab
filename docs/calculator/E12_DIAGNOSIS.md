# E12 diagnosis | Which templates and seeds moved the result

**This analysis is post hoc and exploratory.** I chose the questions after seeing the E12 scores, so nothing here changes the E12 verdict. It uses saved records only: no training, model run or GPU. The 22 evaluation templates are used up and must not guide the choice of new tasks.

Numbers are in [`e12_diagnosis.json`](../../reports/e12_diagnosis.json), from [`e12_diagnosis.py`](../../src/e12_diagnosis.py). Hard tasks unless stated: 528 per seed, 24 per template.

## Main findings

1. **Both contrasts reproduce exactly.** GRPO minus traces is +13.6 points (+0.5 to +26.6). GRPO minus more traces is +3.1 (-16.4 to +22.6).
2. **Seeds change whole templates, not single tasks.** The seed-by-template interaction is 14 to 21 times what task noise alone would give. More tasks per template would therefore help very little.
3. **The small average against more traces hides large opposite effects.** GRPO gains 158 tasks over 10 templates and loses 109 over 6. One template, the choir story, went from 43 of 72 correct with more traces to 0 with GRPO.
4. **Most remaining failures were not fixed by swapping in one number from the story.** In 457 of 465 GRPO failures, no single replacement that the heuristic tried (story values or percentage shares derived from them) corrected the answer. I label these "wrong structure". Another replacement might still work, so this is a residual class, not a proven root cause. No answer in any trained arm had the right expression and a wrong final line.
5. **GRPO's scores were closer together across seeds, but three seeds cannot establish a difference in stability.** The spread was 2.2 points, against 8.3 for more traces. GRPO took about 10 times the training time.

## 1. Where the uncertainty comes from

The E12 interval adds a template term and a seed term. The interaction enters both, so it is counted twice. The right half of the table separates it.

| Contrast, hard | Rule: template / seed | Template | Seed | Interaction | Task noise |
|---|---:|---:|---:|---:|---:|
| GRPO minus traces | 61% / 39% | 50% | 21% | 27% | 2% |
| GRPO minus more traces | 48% / 52% | 38% | 43% | 18% | 1% |
| More traces minus traces | 34% / 66% | 27% | 62% | 10% | 1% |

Shares are of the variance of the mean change. The earlier "about half each" for GRPO minus more traces is right for the rule's two terms. After separating the interaction, neither part reaches half.

- **Interaction is clear in all three contrasts** (permutation p = 0.001, the smallest value 999 shuffles can give; approximate, because it assumes exchangeable residuals). The test subtracts each seed's overall mean, then shuffles the results of each task between seeds, so seed and template main effects cannot cause it.
- **The seed shares are weak estimates.** They rest on two degrees of freedom. For GRPO minus traces, a seed part of zero also fits (F = 1.7).
- **One seed sets the sign against more traces.** Without seed 51 the mean is -2.4 points; without seed 52 it is +7.8. Removing any single template leaves it between +0.9 and +6.1.
- **GRPO minus traces stays positive** without any one seed (+10.2 to +16.6) or any one template (+11.3 to +15.2).

## 2. The per-seed changes against more traces

| Seed | Net | Gained / lost | Main gains | Main losses |
|---|---:|---:|---|---|
| 51 | +74 | 99 / 25 | cyclist +24, reserve border +22, coins +21 | lake ice -19 |
| 52 | -33 | 47 / 80 | hotel +12, cyclist +10 | choir -24, coats -20, lake ice -14 |
| 53 | +8 | 43 / 35 | hotel +16, reserve border +11 | choir -18, lake ice -10 |

**What failed.** Labels compare the written expression with the story's numbers. "Wrong operand" means one story number stands where another belongs; "wrong number" means a number that is not in the story. Both require that replacing that one number with a story value, or with a percentage share derived from one, gives the right answer. "Wrong structure" is every other valid expression with a wrong value. It means that no replacement tried worked, not that none could, and it does not say why the model failed. For example, GRPO seed 52 wrote `(47544 * 636 - 15468 * 892) / 1000` for the two companies story. Replacing 1000 with 1 gives the correct 16440528, but 1 was not among the candidates, so it is counted here.

| Failures, three seeds | Traces | More traces | GRPO |
|---|---:|---:|---:|
| Wrong structure | 607 | 494 | 457 |
| Wrong operand | 18 | 12 | 7 |
| Wrong number | 0 | 4 | 1 |
| Invalid, repeated or forged call | 37 | 1 | 0 |
| No call | 13 | 3 | 0 |
| Wrong final line | 0 | 0 | 0 |
| Token cap | 5 | 0 | 0 |
| **All** | **680** | **514** | **465** |

Real examples:

| Story | Arm, seed | Written | Correct |
|---|---|---|---|
| Cyclist | More traces, 51 (24 of 24 tasks) | `86930 - 56570 / 15` | `(86930 - 56570) / 15` |
| Coins | More traces, 51 (18 of 24) | `44484 + 61689 + 72147 / 80` | `(44484 + 61689 + 72147) / 80` |
| Hotel | More traces, 53 (24 of 24) | `664 * 326 + 779` | `664 * 326 * 794 + 664 * 779` |
| Choir | GRPO, all seeds (72 of 72) | `(136 * 760 + 676 * 428)` | `(136 + 676) * (760 + 428)` |
| Lake ice | GRPO, 51 (14 of 24) | `(68235 - 632 * 552 - 52079)` | `68235 + 632 * 552 - 52079` |
| Coats | GRPO, 53 (12 of 24) | `19340 * 10 / 100` | `19340 - 19340 * 10 / 100` |
| Coins, invalid call | Traces, 52 | `44484 + 61689 + 72147 = 198320` | `(44484 + 61689 + 72147) / 80` |

Seed 51 is so positive mainly because its extra traces *broke* two things that the starting model could do. It stopped writing brackets for the cyclist (24 to 0) and coins (13 to 3) stories.

## 3. Which templates gain and lose

Hard tasks correct out of 72, three seeds together. "New" means that no training template has the same structure.

| Story | Structure | New | Traces | More traces | GRPO |
|---|---|---|---:|---:|---:|
| Cyclist (19) | `(a-b)/c` | Yes | 72 | 36 | 72 |
| Hotel (35) | `a*b*c+a*e` | Yes | 50 | 0 | 35 |
| Reserve border (46) | `2*(a+b)` | Yes | 18 | 21 | 46 |
| Coins (36) | `(a+b+c)/e` | Yes | 49 | 51 | 72 |
| Jeweller (25) | `(a+b)*c/d` | Yes | 32 | 63 | 72 |
| Orchard (23) | `a*b+c*e-f` | Yes | 40 | 64 | 72 |
| Two companies (53) | `a*b-c*e` | No | 21 | 69 | 65 |
| Coats (8) | `a-a*p/100` | Yes | 24 | 33 | 21 |
| Lake ice (50) | `a+b*e-c` | Yes | 28 | 70 | 27 |
| Choir (20) | `(a+b)*(c+e)` | Yes | 0 | 43 | 0 |
| Beekeeper (30), car debt (44) | `a*b-(a+c)`, `a-b/d` | Yes | 0 | 0 | 0 |

The other ten templates are in the JSON file.

- **Against the starting traces, GRPO gains broadly.** 11 templates rise, 3 fall and 8 stay level. The largest gains are two companies (+44) and jeweller (+40). The only large loss is hotel (-15), where GRPO often forgets to multiply the storeroom towels by the number of floors.
- **Against more traces, results split.** GRPO wins clearly on cyclist, hotel, reserve border and coins. It loses clearly on choir, lake ice and coats.
- **A pattern, not a proven cause:** GRPO mostly strengthened what the starting model already did sometimes. No hard template at 0 of 72 after the traces rose above 0. More traces could introduce a missing structure (choir), but also erased existing ones (hotel, cyclist).

| Mean change | Hard, GRPO minus traces | Hard, GRPO minus more | Easy, GRPO minus traces | Easy, GRPO minus more |
|---|---:|---:|---:|---:|
| New structure (18) | +11.3 (-7.1 to +29.6) | +3.5 (-20.3 to +27.4) | +10.0 (-2.5 to +22.4) | +26.6 (+9.1 to +44.1) |
| Seen structure (4) | +24.0 (-19.4 to +67.3) | +1.0 (-8.0 to +10.1) | +4.2 (-26.9 to +35.2) | +15.6 (-49.8 to +81.0) |

- **New or seen:** the intervals overlap widely, and four seen templates are too few to compare. One "new" template, the hikers' `a*(b+c)`, is also algebraically the same as a training one.
- **Easy tasks tell a different story.** More traces never called the calculator there, so all 242 of its easy failures are the model's own arithmetic or reasoning. GRPO called every time and led by 24.6 points (+9.7 to +39.5). Its hard loss on lake ice even reverses: 19 of 24 on easy, against 0.

## 4. Why did more traces vary so much?

More traces scored 58.3%, 74.4% and 69.9%. GRPO scored 72.3%, 68.2% and 71.4%.

| Possible cause | What the records show |
|---|---|
| Starting checkpoint | No simple link. Seed 51 started best (64.8%) and ended worst after more traces. By template, a better start did not predict a better end (correlation -0.08; GRPO +0.13) |
| Different later examples | Unlikely to be the mix. Each seed used 1,024 of 1,032 generated tasks, 41 to 43 per template, with 222 or 223 bracketed hard examples. Only the numbers and the order differed |
| Different first examples | Possible. The 128 starting traces were uneven: 1 to 10 per template |
| Template flips | This is where the spread sits. Choir (1, 24, 18), cyclist (0, 14, 22), coins (3, 24, 24), coats (5, 24, 4) and reserve border (0, 19, 2) moved by at least half their tasks. No template did under GRPO |
| Training fit | It gave no warning. The loss over the last eight updates was near zero in every seed (0.0004 to 0.002) |

Without those five templates, more traces scored 73.3%, 70.6% and 73.3%. I picked them for their spread, so a smaller range is expected; this locates the variation and does not explain it.

**Three seeds cannot establish:**

- whether GRPO is really more stable. The two arms also share seeds, starting checkpoints and tasks, so their scores are not independent samples;
- which cause matters. Seed, first examples, order and starting checkpoint all changed together;
- whether the method or the step size explains the difference. More traces used a learning rate 10 times higher than GRPO.

## 5. Cost, and what a larger run could resolve

| Mean per seed, after the shared start | Updates | Training time | Tokens in the loss |
|---|---:|---:|---:|
| Starting traces | 8 | 0.8 min | 6,207 |
| More traces | 64 | 8.3 min (8.2 to 8.3) | 48,803 |
| GRPO | 64 | 81.4 min (76.4 to 89.8) | 208,323 |

GRPO used 9.9 times the time and 4.3 times the tokens of more traces. About half its time went to sampling. Its tokens are sampled by the model, while the trace tokens are written examples. Prompts, loading, gates and evaluation are excluded. Most GRPO tokens carried no learning signal, because only 97 to 171 of 1,024 groups per seed had both outcomes.

**Projected half-width of the 95% interval**, in points, for hard tasks:

| Seeds x templates | GRPO minus traces | GRPO minus more traces |
|---|---:|---:|
| 3 x 22 (this run) | 13.1 | 19.5 |
| 5 x 22 | 10.7 | 14.8 |
| 5 x 44 | 8.0 | 12.3 |
| 10 x 44 | 6.6 | 9.4 |
| 10 x 88 | 5.0 | 7.8 |
| 20 x 88 | 4.4 | 6.3 |

**Assumptions:** the E12 interval formula, 24 tasks per template, variance parts exactly as estimated here, and new seeds and templates that behave like these. The seed part is the weak point. With no true seed spread, 5 x 44 would give 6.9 and 8.4. At the upper end of its 95% range, 5 x 44 would give 49 and 80 points, so these projections are rough.

If the true gap between GRPO and more traces is +3 points, the expected half-width is at least twice the gap in every design above. The chance that the interval lies entirely above zero is then low: about 1% for 3 x 22, 4% for 5 x 44 and 15% for 20 x 88. These are fixed-width normal approximations under the same assumptions, not calibrated power. For this contrast, both more seeds and more templates help.

## Compared with E12_RESULTS.md

No reported score is wrong. Three statements need context:

- **"A typical failure forgets a multiplier."** This is the hotel story. The pattern `a*b*c+e` covers 26 of 465 GRPO failures. The three templates at zero cover 216.
- **"Three stay at 0% in every seed."** True for GRPO, but more traces solved one of them, choir, on 43 of 72 tasks. The calculation is within this model's reach.
- **"The gain comes mostly from writing the right expression."** Supported. Of the net gain of 215 tasks, 160 come from fewer wrong expressions and 55 from fewer missing, invalid or cut-off calls.

## Reproduce

```powershell
python src/e12_diagnosis.py results/e12/pilot-1 --output reports/e12_diagnosis.json
python src/e12_diagnosis.py results/e12/pilot-1 --template 19
python -m unittest tests.test_e12_diagnosis
```

The first command takes under a minute. It replays every trained-arm evaluation episode and stops if a contrast differs from `e12_results.json`. The second prints the expressions written for one template. The tests do not need the raw records.

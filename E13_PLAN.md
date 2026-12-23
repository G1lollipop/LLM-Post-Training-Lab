# E13 plan | Is online GRPO better than learning only from correct samples?

Proposal of 22 December 2026, revised after review. Nothing has run and nothing is approved. [`e13_plan.json`](e13_plan.json) holds the same choices for the later runner.

**Question.** When only the final answer can be checked, is online GRPO better than `positive`, which learns only from the correct samples, with the same tasks, sampling and number of updates?

## The main points

1. **Ten pairs of runs, fixed now:** five in December, five in January, and one scoring of the final tasks after all ten.
2. **Even ten pairs may end inconclusive.** I expect a 95% interval of about ±5 points, with ±3 to ±7 plausible. A true gain of 5 points would be found 46% of the time, and 8 points 87%.
3. **Both arms use one shared learning rate,** chosen on a separate seed. The verdict is about the two arms at that rate, not about each method at its best. If the arms prefer different rates, the two can differ a lot.
4. **The start is high, so large differences are unlikely.** Only about 11 points can be gained without solving structures that the model never solves today.
5. **Expected cost: $8.60 in December and $6.18 in January,** $14.78 together. The hard limit is $11.50 for each phase.

## Decisions for the owner

| Decision | Expected | Hard limit | Note |
|---|---:|---:|---|
| 1. December: tuning and pairs 61 to 65 | $8.60 | $11.50 | Gives no result on its own |
| 2. January: pairs 66 to 70 and the final answers of all 30 models | $6.18 | $11.50 | A separate approval, from the January credit |
| Alternative: stop at five pairs and score them in December | $9.16 | About $12 | Finds 5 points only 31% of the time. Needs a changed plan before the first run, and more than the agreed $11.50 |

Please approve December only if January is likely.

## Design

| Choice | Value |
|---|---|
| Model | Qwen3.5-2B on a Modal A10 |
| Arms | `grpo` and `positive`. They differ only in the weight of each sample |
| Seeds | Tuning 60. Main 61 to 65 in December and 66 to 70 in January. None has been used before |
| Per seed | One warm-up of 16 updates at 1e-4, then 64 online updates per arm from that checkpoint |
| Learning rate | One for both arms, chosen on seed 60 and then frozen |
| Online update | 8 tasks with 8 samples each, temperature 0.8, at most 160 tokens, as in the probe |
| Primary outcome | GRPO minus `positive` on `final_new`: 35 structures, 12 tasks each, greedy, every structure with equal weight |
| Scoring that decides | Correct on all 8 databases, 4 visible and 4 hidden. The visible score is reported next to it |
| Secondary | All final tasks, `final_seen`, and each arm minus the warm-up of the same seed on the same tasks |
| Averaging, for every result | Within a seed: tasks within a structure, then structures equally. Then seeds equally. All final tasks therefore weigh 35/81 new and 46/81 seen |
| Diagnostic | The 16 near, 12 composition and 7 departure structures |
| Recorded for every update | All-correct, mixed and all-wrong groups, tokens, time, real step size, gradient norm and clipping |

- **Why the hidden databases decide.** Training rewards only the visible ones, so an arm could learn a query that is right by luck. In the probe this happened in 2 of 1,312 sampled answers.
- **Only the primary outcome gives a verdict.** Everything else is reported with intervals.
- **Final tasks.** The cloud gets only the questions and table definitions, once, after all ten pairs have finished. The answers are scored on the owner's computer. The correct queries and databases never leave it.

## Decision rule

**The verdict covers the two arms at the frozen shared rate, this model and these tasks. It does not say which method is better when each has its own best rate.** The report repeats this next to the verdict.

The interval is the one from E10 and E12. It combines the variation between structures and between seeds. In the simulation it is slightly too wide: it covers the true value in 96% to 98% of trials.

**Smallest useful difference: 5 points**, fixed now. It equals fewer than two of 35 structures, or about a fifth of the errors left on new development structures. Both arms cost the same to run, so a smaller difference would rarely change what we use. E12 used 3 points, which this design cannot resolve.

| Result | Verdict |
|---|---|
| 95% interval above 0 | **Better.** If it also ends below +5, "better, but less than useful" |
| 95% interval below 0 | **Worse** |
| Otherwise, 90% interval inside -5 to +5 | **Practically equal** |
| Anything else | **Inconclusive** |

Means and limits are rounded to 12 decimals before every comparison, so rounding noise cannot decide a verdict. If all seed means are equal and all structure means are equal, the formula sees no variation. The interval is then the mean alone, and the table applies as usual. The report flags the case, because it more likely means a fault than a finding. Missing values stop the analysis.

The 90% interval is the standard test for equivalence. It limits a false "practically equal" to about 5% when the true difference is 5 points.

## What to expect

**The variance of this comparison is unknown.** No one has run these two arms twice. The probe has one warm-up and three online updates per arm. I use the E12 variance parts as a range:

| Case | Source |
|---|---|
| Narrow | GRPO minus traces in E12, with all spreads halved. An assumption, because these two arms are more alike |
| Middle | GRPO minus traces in E12 |
| Wide | GRPO minus more traces in E12 |

The simulation starts each structure at a success rate seen in the probe and keeps every rate between 0% and 100%. Chance of the correct "better" verdict for a true gain:

| Seeds | Case | Half-width | False verdict at 0 | +3 | +5 | +8 | +12 | "Equal" at 0 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **10** | **Middle** | **5.2** | **3.3%** | **18%** | **46%** | **87%** | **100%** | **23%** |
| 10 | Narrow | 3.1 | 2.4% | 48% | 92% | 100% | 100% | 91% |
| 10 | Wide | 6.8 | 3.5% | 12% | 28% | 63% | 95% | 2% |
| 5, alternative | Middle | 6.4 | 2.7% | 12% | 31% | 71% | 97% | 7% |
| 5, alternative | Narrow | 3.9 | 1.9% | 29% | 73% | 99% | 100% | 71% |
| 5, alternative | Wide | 8.7 | 3.6% | 8% | 19% | 43% | 79% | 0% |

- **Without the 0% and 100% limits the picture is worse.** The ten-seed half-widths are then 3.9, 7.4 and 10.1 points, and the middle case finds 5 points in 25% of trials.
- **With no true difference, ten seeds still end inconclusive 74% of the time** in the middle case. Inconclusive does not mean equal.
- **More tasks per structure would not help.** The variation sits between structures and seeds.
- **The 35 structures set a floor.** Even 20 seeds would give ±4.6 points in the middle case.

### The ceiling

After the warm-up, 2B solved 72% of the 72 new-structure development tasks. Of the 12 structures, 6 were always right, 2 always wrong and 4 in between. Going from 72% to 100% on those four alone adds 11 points. In E12, GRPO never raised a hard template that started at zero.

A 12-point lead is therefore only likely if one arm gets worse. If both arms reach the ceiling, a small difference will not mean that the methods are equal in general, only that these tasks cannot separate them. The report must show how many structures are at 0% or 100% in both arms.

## Choosing the shared learning rate

1. Seed 60 gets one warm-up. Both arms then run the full 64 updates at 1e-5, 3e-5 and 1e-4 from it.
2. **Score:** 8 samples on each of the 164 development tasks. A sample counts only if it is correct on all 8 databases, as in the primary outcome. Average over samples, then over the tasks of a structure, then over the 58 structures. The sampling error in the probe was 1.1 points.
3. **Choice:** the rate with the highest mean score of the two arms, among the rates where neither arm diverged. All six runs must be finished.
4. **Ties:** only an exact tie is decided by chance, with a random draw whose seed (20261225) is fixed in the plan.
5. **Divergence:** a run diverges if it hits a non-finite value, or if its score ends at least 10 points below the warm-up checkpoint. That rate is then out for both arms. If no rate is left, the plan stops and the owner decides.
6. **Edges:** no further rate is added. If 1e-4 wins, the report says that a higher rate might be better. If 1e-5 wins, it says the same for a lower one.
7. **Report:** the full table for both arms, with greedy scores and the 12 new structures separately.
8. **Freeze:** before seed 61, the runner writes `e13_selection.json` once, with the rate, all scores, the plan hash and the hashes of the score files. The plan file is never edited after approval.

If a main run diverges at the frozen rate, the pair stays in the analysis and is reported. After a non-finite value, the last finite checkpoint is scored. The run is not repeated with another rate.

### Where the shared rate is worse

I simulated this exact procedure next to tuning each arm on its own, with ten pairs and the same divergence and stop rules. The response curves are invented, because nobody knows the real ones, and the warm-up is assumed to be 5 points below the best score. "Best gap" is GRPO minus `positive` when each arm has its own best rate. "Off by" is the average distance between that and the true gap of the runs we train. "Wrong" is the chance of a better or worse verdict that contradicts the best gap. Middle case:

| True curves | Best gap | Shared: off by | Shared: wrong | Per arm: off by | Per arm: wrong |
|---|---:|---:|---:|---:|---:|
| Identical, one clear best rate | 0 | **0.0** | **4%** | 2.0 | 21% |
| Identical and flat | 0 | 0.0 | 4% | 0.0 | 4% |
| Crossing, in either direction | +5 | 3.9 | 6% | **1.5** | **0%** |
| Equal best scores, at 1e-5 and 1e-4 | 0 | 4.4 | 45% | **1.4** | **12%** |
| Equal best scores, at 1e-5 and 3e-5 | 0 | 5.0 | 46% | **1.9** | **20%** |
| Equal best scores, but GRPO diverges at 1e-4 | 0 | 1.7 | **9%** | 1.6 | 14% |

- **The choice itself is noisy.** One seed finds a shared best rate that leads by 5 points in 84% of trials. With crossing curves it picks 1e-5 and 3e-5 about 44% of the time each, and 1e-4 in the other 12%, or the mirror image of that. Another tuning seed could easily give another rate.
- **The shared rate wins if both arms respond alike.** Per-arm tuning then gives them different rates by chance in 44% of trials, and a real gap in 40%.
- **Per-arm tuning is closer to the best case when the arms prefer different rates.** With equal best scores, the shared rate contradicts the best case almost half the time. More seeds would make that worse.
- **Both are sound for the runs that were trained.** The chance of a better or worse verdict that is wrong about the chosen settings stays below 4% in every simulated case.
- **The stop rule works on average, not always.** If every rate costs at least 10 points, the plan stops in 73% of trials.

I still support the shared rate, because it makes the claim simple: same settings, one difference. The price is the narrow claim. If the tuning table suggests that the arms prefer different rates, the report must say so beside the verdict. One seed cannot prove it.

## Fixed number of pairs

- **All ten pairs are planned now.** No width check, no early exit and no extra seeds after them.
- **Nobody compares the arms before the final scoring.** Main runs are not scored on development tasks. The job output shows only time, cost and errors. Training rewards are saved, but not opened until then.
- **If the January money or credit does not come, the plan pauses.** The final tasks stay unread and finished work is kept. There is no early or incomplete final scoring unless Herbert decides so, without knowing which arm leads.
- **If Herbert decides so,** the finished pairs are scored only once. The result is labelled as a departure from the plan, and later pairs cannot be added to it.

## What each result would mean

| Result | Meaning for the project |
|---|---|
| Better | Wrong answers carry useful signal here. GRPO becomes the default here when only the final answer can be checked, at this rate |
| Better, but less than useful | Both work. Choose by simplicity |
| Worse | Pushing wrong answers down hurts, or it learns from too few groups. Check the all-correct groups and the step size first. Use `positive` |
| Practically equal | Use `positive`, which is simpler. Valid for these tasks and this start only |
| Inconclusive | No claim about which is better. Report the interval, and which differences it excludes. No further seeds to rescue it |
| Neither arm above its warm-up | Practice itself did not help. The comparison then says little, whatever its verdict. Next step: harder tasks or a shorter warm-up |
| Both above the warm-up, no difference | Practice with a checkable answer works, and learning from correct samples is enough at this scale |

"Above its warm-up" means that the 95% interval for that change lies above zero.

## Cost and time

Measured in the probe on an A10, at $1.15 per hour:

| Item | Seconds | Source |
|---|---:|---|
| One online update of **one arm** | 22.6 | Measured: 21 to 25 in each of the six probe updates, on the longest prompts |
| One warm-up update | 2.8 | Measured |
| Development tasks, 8 samples / greedy | 178 / 24 | Measured |
| 64 greedy answers | 9.3 | Slowest measured batch |
| Start of a process with the model | 20 | About 16 to 18 measured |
| Saving after each update, start of a container | 1, 60 | Assumed |

| Part | Jobs | Hours | Expected | Time cap per job | Most one job can cost |
|---|---:|---:|---:|---:|---:|
| Seed 60: warm-up and its development score | 1 | 0.1 | $0.11 | 15 min | $0.54 |
| Tuning: both arms at one rate per job | 3 | 3.0 | $3.41 | 85 min | $2.07 |
| Pairs 61 to 65: warm-up and both arms per job | 5 | 4.4 | $5.08 | 75 min | $1.85 |
| **December** | **9** | **7.5** | **$8.60** | | |
| Pairs 66 to 70 | 5 | 4.4 | $5.08 | 75 min | $1.85 |
| Final answers of all 30 models | 1 | 1.0 | $1.10 | 80 min | $1.96 |
| **January** | **6** | **5.4** | **$6.18** | | |

Every time cap is at least 39% above the expected time. The main seeds are never scored on development tasks, which saves about $0.30 and keeps it hidden which arm leads.

If the monthly credit is $30, December leaves about $3.90 of the $12.49 for Fitcore, or about $1.00 if the hard limit is reached. Building the image, the CPU job that checks the inputs, and storage are not included. They should cost a few cents.

### Hard stops

- **Rolling guard.** Before each job, the runner adds everything used so far and the most this job can still cost. Above the hard limit it does not start. In January it also keeps $1.96 free for the final answers. **If the next job does not fit, the plan stops.** No later or smaller job runs instead.
- **One formula for the most a job can cost:** its time cap, plus two attempts with two start-ups of 120 s and 60 s of slack each, at the upper price for CPU and memory. This is the formula of the probe. The runner uses `ceiling` from `e13_stats.py`.
- **The guard charges used time at the upper price,** 14% above the expected bill, because the real CPU and memory use is not known in advance.
- **All December jobs at their full caps would come to $16.00.** The limit does not cover that. The guard then pauses the plan instead.
- **Too slow:** if the first tuning job or the first January pair takes more than 1.25 times the expected time, the plan stops for a decision. In December that is after about $1.60.
- Each job has two attempts and no automatic retry. One job runs at a time. A Modal workspace budget at the hard limit is the independent stop.

| Speed | December | January |
|---|---|---|
| As expected, or 10% slower | Completes, $8.60 to $9.46 | Completes, $6.18 to $6.80 |
| 15% slower | Pair 65 is paused, $8.72 | Completes, also with pair 65, at $8.28 |
| 30% slower | Stops after the first tuning job, $1.62 | Stops after the first pair, $1.32 |

### If the money runs out halfway

- **Both arms of a seed share one job,** so at most one pair is incomplete. The arm that goes first alternates by seed.
- An incomplete pair is resumed with the same seed, in January if necessary. It is never replaced or scored alone.
- **If the limit stops a pair,** that pair and all later ones wait for January. Nothing finished is repeated. The January limit has room for one postponed pair, also if everything is 25% slower. At $10.50 the last pair would have fitted with only $0.04 to spare at 15% slower.
- If the ten pairs are never completed, the final tasks stay unread, as described above.

## Threats to validity

| Threat | What it can do | What we do |
|---|---|---|
| One shared rate from one tuning seed | May suit one arm better, which shifts all main seeds the same way | Whole table reported, the verdict names the rate and claims nothing beyond it |
| Clipping at norm 1 | It was active in one of three probe updates in each arm. It may hit one arm more often and change its real step | Record norm, clipping and step size. Report the share of clipped updates per arm. Do not correct |
| One warm-up per seed | Its luck is part of the seed, and both arms share it | Compare within pairs. Do not claim anything about other warm-ups |
| Recombined structures | 28 of the 35 are near variants or compositions, so this is not a test of new skills | Say so next to the result. Show the 7 departures, too few for a conclusion |
| Templated English | One wording per structure. Real questions may behave differently | Limit the claim to these tasks |
| Reuse of development tasks | They chose the model and warm-up, and now choose the rate, so their scores are too optimistic | Never use them as evidence for the comparison |
| Unequal signal | GRPO learns nothing from all-correct groups, which will become common. `positive` does | This is part of the method. Report it with the result |
| Two dates, one platform | GPU or driver may change between December and January | Same image and versions. Both arms of a seed always run in the same job |

## Where I still disagree

The rate grid and the conflict between extra seeds and a single final scoring are settled. Four points remain:

1. **The original question is wider than what this design answers.** "Is GRPO better?" becomes "is GRPO better at the same learning rate?". The README should use the second form.
2. **Ten pairs are better, not enough.** A 5-point gain is still missed more often than found in the middle case.
3. **December alone buys nothing that can be reported.** If January is doubtful, the five-pair alternative should be chosen now, not later.
4. **The December limit is tight.** If the runs are more than about 11% slower than expected, the fifth pair moves to January.

## Before the first run

- Add seeds 60 to 70 to `SEEDS` in `sql_tasks.py` and save their hashes.
- Write the runner, with a rehearsal on the CPU and a separate review.
- Freeze this plan. Its hash and those of the code go into every result.

## Reproduce

```powershell
python e13_stats.py --output e13_simulation.json   # About a minute with two processes, longer on a busy computer
python -m unittest test_e13_plan
```

[`e13_simulation.json`](e13_simulation.json) has every number above. Each chance comes from 20,000 trials, or 8,000 for 20 seeds and for the verdicts in the learning-rate table, so it is accurate to about one point.

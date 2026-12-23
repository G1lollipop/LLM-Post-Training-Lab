# E13 plan | Is online GRPO better than learning only from correct samples?

Proposal of 22 December 2026. Nothing has run and nothing is approved. [`e13_plan.json`](e13_plan.json) holds the same choices for the later runner.

**Question.** When only the final answer can be checked, is online GRPO better than `positive`, which learns only from the correct samples, with the same tasks, sampling and number of updates?

## The main points

1. **Five seeds will probably end inconclusive for a realistic difference.** I expect a 95% interval of about ±6 points, with ±4 to ±9 plausible. A true gain of 5 points would then be found about 31% of the time, and 8 points 71%.
2. **The start is high, so large differences are unlikely.** Only about 11 points can be gained without solving structures that the model never solves today.
3. **Recommendation: five pairs in December and five more in January, with the final tasks scored once after that.** This gives about ±5 points, 46% for a 5-point gain and 87% for 8 points. It is better, not decisive.
4. **Tuning on one seed is the weakest part of the design.** A wrong rate shifts every main seed in the same direction, and the interval does not show it.
5. **Cost:** $9.21 for December as agreed, or $10.35 if the extra rate runs. If the final scoring waits for January, December costs $8.65 and January $6.32, and the January money needs a new approval.

## Decisions for the owner

| | My proposal |
|---|---|
| Approve December: tuning and five pairs | At most $11.50, expected $9.21 |
| Wait for January if the blind width check says so | Yes. The check almost always will, so please decide now whether January is acceptable |
| Learning rates | As agreed, 3e-6, 1e-5 and 3e-5, plus 1e-4 for both arms if 3e-5 wins for either |

## Design

| Choice | Value |
|---|---|
| Model | Qwen3.5-2B on a Modal A10 |
| Arms | `grpo` and `positive`. They differ only in the weight of each sample |
| Seeds | Tuning 60. Main 61 to 65. January 66 to 70. None has been used before |
| Per seed | One warm-up of 16 updates at 1e-4, then 64 online updates per arm from that checkpoint |
| Online update | 8 tasks with 8 samples each, temperature 0.8, at most 160 tokens, as in the probe |
| Primary outcome | GRPO minus `positive` on `final_new`: 35 structures, 12 tasks each, greedy, every structure with equal weight |
| Scoring that decides | Correct on all 8 databases, 4 visible and 4 hidden. The visible score is reported next to it |
| Secondary | All final tasks, `final_seen`, and each arm minus its warm-up checkpoint |
| Diagnostic | The 16 near, 12 composition and 7 departure structures |
| Recorded for every update | All-correct, mixed and all-wrong groups, tokens, time, real step size, gradient norm and clipping |

- **Why the hidden databases decide.** Training rewards only the visible ones, so an arm could learn a query that is right by luck. In the probe this happened in 2 of 1,312 sampled answers.
- **Only the primary outcome gives a verdict.** Everything else is reported with intervals.
- **Final tasks.** The cloud gets only the questions and table definitions, after all training has ended. The answers are scored on the owner's computer. The correct queries and databases never leave it.

## Decision rule

The interval is the one from E10 and E12. It combines the variation between structures and between seeds. In the simulation it is slightly too wide: it covers the true value in 96% to 98% of trials.

**Smallest useful difference: 5 points**, fixed now. It equals fewer than two of 35 structures, or about a fifth of the errors left on new development structures. Both arms cost the same to run, so a smaller difference would rarely change what we use. E12 used 3 points, which this design cannot resolve.

| Result | Verdict |
|---|---|
| 95% interval above 0 | **Better.** If it also ends below +5, "better, but less than useful" |
| 95% interval below 0 | **Worse** |
| Otherwise, 90% interval inside -5 to +5 | **Practically equal** |
| Anything else | **Inconclusive** |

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
| 5 | Narrow | 3.9 | 1.9% | 29% | 73% | 99% | 100% | 71% |
| **5** | **Middle** | **6.4** | **2.7%** | **12%** | **31%** | **71%** | **97%** | **7%** |
| 5 | Wide | 8.7 | 3.6% | 8% | 19% | 43% | 79% | 0% |
| 10 | Narrow | 3.1 | 2.4% | 48% | 92% | 100% | 100% | 91% |
| **10** | **Middle** | **5.2** | **3.3%** | **18%** | **46%** | **87%** | **100%** | **23%** |
| 10 | Wide | 6.8 | 3.5% | 12% | 28% | 63% | 95% | 2% |

- **Without the 0% and 100% limits the picture is worse.** The five-seed half-widths are then 4.7, 8.8 and 12.8 points, and the middle case finds 5 points in 18% of trials.
- **With no true difference, five seeds end inconclusive 90% of the time** in the middle case.
- **More tasks per structure would not help.** The variation sits between structures and seeds.
- **The 35 structures set a floor.** Even 20 seeds would give ±4.6 points in the middle case.

### The ceiling

After the warm-up, 2B solved 72% of the 72 new-structure development tasks. Of the 12 structures, 6 were always right, 2 always wrong and 4 in between. Going from 72% to 100% on those four alone adds 11 points. In E12, GRPO never raised a hard template that started at zero.

A 12-point lead is therefore only likely if one arm gets worse. If both arms reach the ceiling, a small difference will not mean that the methods are equal in general, only that these tasks cannot separate them. The report must show how many structures are at 0% or 100% in both arms.

## Alternatives

Middle case. "Cost" is the expected total.

| Design | Seeds | Cost | Half-width | +5 found | +8 found | Problem |
|---|---:|---:|---:|---:|---:|---|
| Agreed | 5 | $9.21 | 6.4 | 31% | 71% | Probably inconclusive |
| One more pair | 6 | $10.36 | 6.0 | 36% | 77% | Uses the reserve for a small gain |
| Two rates per arm | 7 | $10.38 | 5.7 | 39% | 81% | More likely to miss the best rate |
| Half-length tuning | 7 | $10.07 | 5.7 | 39% | 81% | Favours rates that are fast early, not best at 64 updates |
| No tuning | 9 | $10.39 | 5.3 | 45% | 86% | A difference may only show that one rate suits one arm |
| **December and January** | **10** | **$14.97** | **5.2** | **46%** | **87%** | Needs new money and a wait of about ten days |

Inside $11.50, no option changes the answer much. Weaker tuning buys two to four seeds, but adds a bias that no number of seeds removes. I recommend the last row. If January is not wanted, I would run the agreed design and accept that it can only show large effects.

## Picking the learning rates

1. **Metric:** mean success over 8 samples per task on all 164 development tasks, with equal weight for the 58 structures. Its sampling error in the probe was 1.1 points. One sampled answer per task gives 3.2 points.
2. **Pick** the highest score for each arm. Every rate within 2 points of the best counts as tied. In a tie 1e-5 wins, then the lower rate.
3. **Upper edge.** If 3e-5 wins for either arm, both arms also run 1e-4, so the effort stays equal. This happens once, and only if the projected total stays below $10.60. If the best rate is still at the edge, the report says that the arm may be under-tuned.
4. **Lower edge.** If 3e-6 wins, nothing is added. A lower rate would mean almost no training.
5. **Report** the whole table, with greedy scores and the 12 new structures separately. Then freeze both rates in the plan file, before seed 61 starts.

**Sampled success is not the primary outcome.** An arm can raise it by becoming more certain, without a better greedy answer. If greedy and sampled scores rank the rates differently, the report says so. The pick does not change.

**What one tuning seed can show:** a rate that fails, or one that is about 10 points better. **What it cannot show:** which of two similar rates is best. The simulation assumes that two rates differ from run to run as much as two E12 arms did:

| True lead of the best rate, 3e-5 (middle case) | Best rate found | Arms get different rates although their true curves are equal | False verdict, 5 seeds | 10 seeds |
|---:|---:|---:|---:|---:|
| 2 points | 33% | 45% | 5% | 6% |
| 5 points | 58% | 50% | 17% | 25% |
| 10 points | 89% | 20% | 20% | 22% |

If 1e-5 is the best rate, the false verdict chance is 5% to 10% with five seeds. A verdict therefore covers each arm **with its chosen rate**, not each method at its best. More main seeds make this problem worse, because they make the interval narrower around a biased value.

## Extra seeds

Two agreed points conflict. Extra seeds should depend on the interval width, but the final tasks may be scored only once, after all training. So the width has to come from development tasks:

1. After five pairs, a script computes the half-width of GRPO minus `positive` on the 12 new development structures and projects it to 35. **It prints only the width**, not the difference or which arm leads.
2. If the width is at most 5 points, the final tasks are scored now, with five seeds.
3. If it is larger and the owner approves January, the scoring waits until all ten pairs are done.
4. If January is refused, the final tasks are scored with five seeds. That decision is also made without knowing any result.

| Rule, middle case | Adds seeds | False verdict at 0 | +5 found |
|---|---:|---:|---:|
| Always five | 0% | 2.7% | 31% |
| **Width on development tasks (proposed)** | 97% | 3.2% | 45% |
| Always ten | 100% | 3.2% | 46% |
| Add seeds when the result is inconclusive (not allowed) | 90% | 4.5% | 49% |

The proposed rule stays below 4.4% in all six simulated settings. The last rule reaches 6.5%. In the narrow case the proposed rule still adds seeds in 68% to 84% of trials, because 12 structures give a rough estimate. In practice this is a plan for ten seeds with an early exit.

Until the final scoring, nobody compares the arms on the development scores of seeds 61 to 65.

## What each result would mean

| Result | Meaning for the project |
|---|---|
| Better | Wrong answers carry useful signal here. GRPO becomes the default when only the final answer can be checked |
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
| One online update, both arms | 22.6 | Measured on the longest prompts, so probably a little high |
| One warm-up update | 2.8 | Measured |
| Development tasks, 8 samples / greedy | 178 / 24 | Measured |
| 64 greedy answers | 9.3 | Slowest measured batch |
| Start of a process with the model | 20 | About 16 to 18 measured |
| Saving after each update, start of a container | 1, 60 | Assumed |

| Part | Jobs | Hours | Expected | Time cap per job |
|---|---:|---:|---:|---:|
| Tuning: warm-up, then both arms at one rate per job | 3 | 3.0 | $3.43 | 70 min |
| Main: warm-up and both arms of one seed per job | 5 | 4.5 | $5.22 | 65 min |
| Final answers of 15 models | 1 | 0.5 | $0.56 | 37 min |
| **December, as agreed** | **9** | **8.0** | **$9.21** | |
| Extra rate for both arms, only at the upper edge | 1 | 1.0 | $1.14 | 70 min |
| January: five pairs, then the final answers of all 30 models | 6 | 5.5 | $6.32 | Set at approval |

January replaces the $0.56 in December, so ten seeds cost $14.97 together. December leaves about $3.30 of the $12.49 for Fitcore, or $2.10 with the extra rate. Both assume that the credit is $30.

### Hard stops

- **Before each job,** the runner adds the money spent, the most this job can cost and the most the final scoring can cost. Above $11.50 it does not start.
- **After the first tuning job,** about $1.50 in, it stops for a decision if the projected December total is above $10.60. That allows runs 15% slower than expected with five pairs complete.
- Each job has a time cap, two attempts and no automatic retry, with the ledger from the probe. One job runs at a time.
- A Modal workspace budget of $11.50 above the amount already used is the independent stop.

### If the money runs out halfway

- **Both arms of a seed share one job,** so at most one pair is incomplete. The arm that goes first alternates by seed.
- An incomplete pair is resumed with the same seed, in January if necessary. It is never replaced or scored alone.
- **Fewer than five complete pairs give no verdict in December.** The final tasks stay unread and the remaining pairs wait for the new credit.
- If they never run, the final tasks are scored once with the complete pairs and the result is labelled incomplete, without a verdict.

## Threats to validity

| Threat | What it can do | What we do |
|---|---|---|
| One tuning seed | Shifts all main seeds the same way | Tie band towards 1e-5, whole table reported, the verdict names the rates |
| Clipping at norm 1 | It was active in one of three probe updates in each arm. It may hit one arm more often and change its real step | Record norm, clipping and step size. Report the share of clipped updates per arm. Do not correct |
| One warm-up per seed | Its luck is part of the seed, and both arms share it | Compare within pairs. Do not claim anything about other warm-ups |
| Recombined structures | 28 of the 35 are near variants or compositions, so this is not a test of new skills | Say so next to the result. Show the 7 departures, too few for a conclusion |
| Templated English | One wording per structure. Real questions may behave differently | Limit the claim to these tasks |
| Reuse of development tasks | They chose the model and warm-up, and now choose the rates, so their scores are too optimistic | Never use them as evidence for the comparison |
| Unequal signal | GRPO learns nothing from all-correct groups, which will become common. `positive` does | This is part of the method. Report it with the result |
| Two dates, one platform | GPU or driver may change between December and January | Same image and versions. Both arms of a seed always run in the same job |

## Where I disagree with the agreed points

1. **The rate grid is probably too low.** Three probe updates at 1e-5 moved the model by 0.06. The warm-up moved it by 1.66. The 3e-6 runs will hardly change anything, and they cost $1.14. I would test 1e-5, 3e-5 and 1e-4 instead, at the same price and without the extra rate.
2. **The width rule and the single final scoring conflict.** The development width solves this, but it means that the final tasks stay unread until January.
3. **Five seeds are not enough for this question,** unless the variance is far lower than in E12.
4. **"Practically equal" is almost out of reach** with five seeds. If no difference is a likely answer, that is a reason for ten.

## Before the first run

- Add seeds 60 to 70 to `SEEDS` in `sql_tasks.py` and save their hashes.
- Write the runner, with a rehearsal on the CPU and a separate review.
- Freeze this plan. Its hash and those of the code go into every result.

## Reproduce

```powershell
python e13_stats.py --output e13_simulation.json   # About 40 s with two processes
python -m unittest test_e13_plan
```

[`e13_simulation.json`](e13_simulation.json) has every number above. Each chance comes from 20,000 trials, or 8,000 for 6, 7, 9 and 20 seeds, so it is accurate to about one point.

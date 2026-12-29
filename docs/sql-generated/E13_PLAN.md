# E13 plan | Is online GRPO better than learning only from correct samples?

> **Done.** Results: [E13_RESULTS.md](E13_RESULTS.md). The text below is unchanged from before the run.

Proposal of 22 December 2026, revised for Kaggle on 23 December. Nothing has run and nothing is approved. [`e13_plan.json`](../../src/e13_plan.json) holds the same choices for the later runner.

**Question.** When only the final answer can be checked, is online GRPO better than `positive`, which learns only from the correct samples, with the same tasks, sampling and number of updates?

## The main points

1. **Ten pairs of runs, fixed now,** and one scoring of the final tasks after all ten.
2. **Even ten pairs may end inconclusive.** I expect a 95% interval of about ±5 points, with ±3 to ±7 plausible. A true gain of 5 points would be found 46% of the time, and 8 points 87%.
3. **Both arms use one shared learning rate,** chosen on a separate seed. The verdict is about the two arms at that rate, not about each method at its best. If the arms prefer different rates, the two can differ a lot.
4. **The start is high, so large differences are unlikely.** Only about 11 points can be gained without solving structures that the model never solves today.
5. **It runs on the free Kaggle quota, in float32.** I calculate about 34 session hours with the old update (30 to 40) or 15 with the fast one (12.5 to 21). The limits are 45 and 24 hours.

## Decisions for the owner

| Decision | What it means |
|---|---|
| 1. Float32 on Kaggle for all of E13 | Earlier runs used bfloat16 on other GPUs. They no longer count as evidence for E13 |
| 2. Up to 45 session hours with the old update, or 24 with the fast one | Most of the quota of one to two weeks. No money |
| 3. Quota for the second check and the restart rehearsal | Comes on top. The rehearsal takes about 0.5 hours, assumed |

## Design

| Choice | Value |
|---|---|
| Model | Qwen3.5-2B in float32, on one Kaggle T4 per pair |
| Arms | `grpo` and `positive`. They differ only in the weight of each sample |
| Seeds | Tuning 60. Main 61 to 70. None has been used before |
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
- **Final tasks.** The cloud gets only the questions and table definitions, once, after all ten pairs have finished or after a [reduced scoring](#reduced-final-scoring) is decided. The answers are scored on the owner's computer. The correct queries and databases never leave it.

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

**The variance of this comparison is unknown.** No one has run these two arms twice. The probe has one warm-up and three online updates per arm. I use the E12 variance parts as a range.

**These are planning assumptions.** The probe and E12 ran in bfloat16 on other hardware, and E12 used other tasks. They are pilot evidence only: they do not predict the float32 result, and they are not part of the analysis.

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
| 5, for comparison | Middle | 6.4 | 2.7% | 12% | 31% | 71% | 97% | 7% |
| 5, for comparison | Narrow | 3.9 | 1.9% | 29% | 73% | 99% | 100% | 71% |
| 5, for comparison | Wide | 8.7 | 3.6% | 8% | 19% | 43% | 79% | 0% |

- **Without the 0% and 100% limits the picture is worse.** The ten-seed half-widths are then 3.9, 7.4 and 10.1 points, and the middle case finds 5 points in 25% of trials.
- **With no true difference, ten seeds still end inconclusive 74% of the time** in the middle case. Inconclusive does not mean equal.
- **More tasks per structure would not help.** The variation sits between structures and seeds.
- **The 35 structures set a floor.** Even 20 seeds would give ±4.6 points in the middle case.

### The ceiling

After the warm-up in the bfloat16 probe, 2B solved 72% of the 72 new-structure development tasks. Of the 12 structures, 6 were always right, 2 always wrong and 4 in between. Going from 72% to 100% on those four alone adds 11 points. In E12, GRPO never raised a hard template that started at zero.

A 12-point lead is therefore only likely if one arm gets worse. If both arms reach the ceiling, a small difference will not mean that the methods are equal in general, only that these tasks cannot separate them. The report must show how many structures are at 0% or 100% in both arms.

## Choosing the shared learning rate

The rate is chosen from scratch in float32. No earlier bfloat16 score is used.

1. Seed 60 gets one warm-up. Both arms then run the full 64 updates at 1e-5, 3e-5 and 1e-4 from it.
2. **Score:** 8 samples on each of the 164 development tasks. A sample counts only if it is correct on all 8 databases, as in the primary outcome. Average over samples, then over the tasks of a structure, then over the 58 structures. The sampling error in the bfloat16 probe was 1.1 points.
3. **Choice:** the rate with the highest mean score of the two arms, among the rates where neither arm diverged. All six runs must be finished.
4. **Ties:** only an exact tie is decided by chance, with a random draw whose seed (20261225) is fixed in the plan.
5. **Divergence:** a run diverges if it hits a non-finite value, or if its score ends at least 10 points below the warm-up checkpoint. That rate is then out for both arms. If no rate is left, the plan stops and the owner decides.
6. **Edges:** no further rate is added. Rates below 1e-5 and above 1e-4 are untested. If 1e-5 wins, the report says that a lower rate might be better. If 1e-4 wins, it says the same for a higher one.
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
- **There are no longer two blocks of five.** The split into December and January was a money limit. The pairs now run in the order of their seeds, two at a time: 61 and 62, then 63 and 64, up to 69 and 70. If the quota ends in between, that is only a pause. Nothing is scored or decided after five pairs.
- **Nobody compares the arms before the final scoring.** Main runs are not scored on development tasks. The job output shows only time, memory and errors. Training rewards are saved, but not opened until then.
- **If the hours run out, the plan pauses.** The final tasks stay unread and finished work is kept. There is no early or incomplete final scoring unless Herbert decides so, without knowing which arm leads.

### Reduced final scoring

Ten pairs stay the default. If Herbert decides to score fewer, without knowing which arm leads, these rules hold:

- **Which pairs count:** the longest unbroken run of completed pairs, starting at seed 61. If 61, 62 and 64 are complete but 63 is not, only 61 and 62 count. So the speed of a run cannot decide what is scored. The runner uses `scoring_seeds` from `e13_stats.py`.
- **Complete** means that the warm-up and both arms have ended as planned. A pair with a diverged arm also counts, as described above. Otherwise a bad result could remove a pair.
- **Fewer than two such pairs:** nothing is scored, and the plan stays paused.
- **Frozen first:** the list of seeds is written to the protocol and to the runner's state before anything opens the final tasks.
- **Once only:** the result is labelled as a departure from the plan. No pair is added later, and nothing is scored again.

## What each result would mean

| Result | Meaning for the project |
|---|---|
| Better | At this rate, GRPO is the better choice here when only the final answer can be checked. The verdict does not show why: GRPO uses wrong answers, but also skips groups that are all correct |
| Better, but less than useful | GRPO is ahead by less than 5 points. Choose by simplicity |
| Worse | Use `positive` at this rate. The cause stays open. The all-correct groups and the step sizes are the first places to look |
| Practically equal | The data speak against a difference of 5 points or more. Use `positive`, which is simpler. Valid for these tasks and this start only |
| Inconclusive | The data do not settle it. That is not evidence of equality. Report the interval, and which differences it excludes. No further seeds to rescue it |

Each arm is also compared with its own warm-up:

| Change since the warm-up | Meaning |
|---|---|
| 95% interval above zero | This arm improved during practice |
| Interval includes zero | The data do not show whether practice helped. That is not proof of no benefit |
| 95% interval below zero | This arm got worse |

If neither arm shows a gain, the report says so beside the verdict. Harder tasks or a shorter warm-up are then possible next steps.

## Hardware and number format

**Everything runs on Kaggle, with one Tesla T4 per pair and two pairs at once, in float32:** warm-up, tuning, main runs and scoring. Model, adapter, gradients and optimizer are all float32, without automatic mixed precision. The T4 has no native bfloat16. There it was about 1.5 times slower and changed the first step by 19% to 23%.

`e13_plan.json` fixes the GPU, formats, backend settings, batch sizes, versions and update method. **Nothing is mixed:** a run on another platform, in another format or with another update method is not part of E13. If memory runs out, the job stops. No batch is made smaller.

### Old or fast update

- **The old update, in batches of 16, is the default.**
- **The fast one is used only if the second Kaggle check passes all of its fixed rule:** the comparison on three batches, then eight steps in a row per arm. If anything fails or is missing, the old one stays.
- **The choice is made once,** before the warm-up of seed 60, and holds for all runs. It is saved in `e13_update.json`. There is no switch later, even if the old update turns out slow.

So far the fast update has matched the old one on one batch only, and it leaves less than 1 GiB of memory free.

## Time and quota

A session hour uses both T4s and counts once. Seconds in float32, measured on 23 December in one session:

| Item | Low | Middle | High |
|---|---:|---:|---:|
| Sampling and scoring 64 answers in one update | 31 | 37 | 53 |
| Training part of one update, old | 83 | 93 | 101 |
| Training part, fast, `grpo` / `positive` | 11 / 5 | 15 / 9 | 21 / 12 |
| One warm-up update | 14 | 14.5 | 17.5 |
| 64 development or final answers | 30 | 37 | 42 |

The ends are the shortest and longest times seen, some rounded or scaled, and the middle values are estimates. Assumed: 1 s to save a state, 20 s to start a process, 3 minutes to set up a session, and 10 batches for the final answers of one model.

Session hours calculated from this:

| Part | Old | Fast |
|---|---:|---:|
| Seed 60: warm-up and its score | 0.3 | 0.3 |
| Tuning: three rates, one arm per T4 | 7.7 | 3.7 |
| Ten pairs, two at a time (one pair: 4.7 or 1.9 h) | 23.7 | 9.6 |
| Final answers of 30 models | 1.6 | 1.6 |
| **All, with session setup** | **34 (30 to 40)** | **15 (12.5 to 21)** |
| **Limit for all of E13** | **45** | **24** |
| Sessions if as expected | 5 | 3 |

- **Quota:** 28.7 hours were left after the speed test, until 26 December 2026, 00:00 UTC. The second check and the rehearsal reduce that. After that date there are 30 hours a week.
- **The old update needs two quota weeks.** The fast one fits into one.
- Waiting in the queue does not count. It took 6 to 11 minutes.

### Stop rules

- **Session:** Kaggle ends a session after 12 hours. Ours stops by itself after 11, and has half an hour to save and close.
- **Before each session,** `planned_stop` sets its length. It must fit into the week's quota and the limit for E13, with the half hour kept free. Below one hour, a training session does not start.
- **Reserve:** 3 hours of the limit are kept for the single final scoring. Training can never use them.
- **Too slow:** after the first tuning rate and after every session, the finished work is compared with the middle estimate. If training at that speed would not leave the reserve, the plan stops for a decision. This happens at about 1.29 times the expected time with the old update and 1.49 times with the fast one, after about 4 or 2.5 hours.
- **At the limit:** the plan stops, finished work is kept and the final tasks stay unread. Herbert decides whether to add hours, without knowing which arm leads.
- **End of a week's quota:** only a pause.

### Pausing and resuming

- **Every update and every answer batch is saved,** with weights, optimizer, random states and answers. At the end of a session the runner writes a list of hashes. The files are downloaded to the owner's computer and checked before the next session starts from that copy.
- **A run resumes only if everything that matters is the same:** plan, code, inputs, update method, GPU model, formats, settings, versions and driver. Otherwise it stops for a decision.
- **If a session is lost,** its work is repeated from the last checked copy with the same seeds. That can cost up to 11.5 hours, and they count toward the limit.
- **A pair may move to the other T4.** It is the same model, so the pair continues from its saved state, both arms included, and the move is recorded. Equal GPUs do not guarantee equal rounding, and a tiny difference can change later samples. The continued run is therefore valid, but not an exact copy of an uninterrupted one. An unfinished pair is never replaced or scored alone.
- A planned pause is not a failed attempt. After two failed attempts of one job, the plan stops.
- **Restart rehearsal before the first real run:** practice tasks with seed 9001, stopped in one session and continued in a second on the other T4. It passes if weights, optimizer and random states are restored exactly, all settings match, and no update is lost or done twice. The difference to an uninterrupted run is reported, but has no threshold. I assume about 0.5 hours of quota. The rehearsal and the second check do not count toward the limit of E13.

### Fallback

Modal with an A10 in bfloat16, as in version `c699256` of this plan: $14.78 expected, with a limit of $11.50 in each of two phases. It needs its own approval and a new plan, and would start again from seed 60. Runs from the two platforms are never combined.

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
| Several sessions, two T4s | GPU speed, driver or rounding may differ between sessions and GPUs | Same versions and settings. Both arms of a main pair run on the same T4, and the arm that goes first alternates by seed |
| New number format | Everything known about how these arms learn comes from bfloat16 on other GPUs | The rate is chosen again in float32. Older results are used for planning only |

## Where I still disagree

1. **The original question is wider than what this design answers.** "Is GRPO better?" becomes "is GRPO better at the same learning rate?". The README should use the second form.
2. **Ten pairs are better, not enough.** A 5-point gain is still missed more often than found in the middle case.
3. **The old update uses a lot of quota.** About 34 hours is more than a week of it. That is acceptable, but nothing else can use the Kaggle GPUs in that time.

## Before the first run

- Finish the second Kaggle check and write `e13_update.json`.
- Merge PR 20. It already adds seeds 60 to 70 to `sql_tasks.py` and saves their hashes.
- Adapt the runner to Kaggle and float32, with a CPU rehearsal and a separate review. It reads bfloat16 and the Modal costs today.
- Pass the restart rehearsal.
- Freeze this plan. Its hash and those of the code go into every result.

## Reproduce

```powershell
python src/e13_stats.py --output reports/e13_simulation.json   # About a minute with two processes, longer on a busy computer
python -m unittest tests.test_e13_plan
```

[`e13_simulation.json`](../../reports/e13_simulation.json) has every simulated number and all calculated hours. Each chance comes from 20,000 trials, or 8,000 for 20 seeds and for the verdicts in the learning-rate table, so it is accurate to about one point.

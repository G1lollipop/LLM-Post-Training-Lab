# E14 plan | More different structures, or more examples of the same ones?

> **Done.** Results: [E14_RESULTS.md](E14_RESULTS.md). The text below is unchanged from before the run.

24 December 2026. Nothing has run on a GPU. [`e14_plan.json`](../../src/e14_plan.json) holds the same choices for the runner.

**Question.** A model is trained on a fixed number of examples. For query structures it never saw, is it better to spend them on more different structures or on more examples of fewer structures?

**In short**

- **One night fits:** 48 short runs of Qwen3.5-0.8B on the local RTX 5060, 3.9 hours expected, 5.6 if slow, with a hard limit of 6. The runner stops at 5.9, so that ending the last run still fits.
- **It can find a difference of 10 points** (98% chance in the middle case), **but probably not one of 5** (43%).
- E13 and its files are not involved. The final sets are never loaded.

## Design

| Arm | Structures | Different examples of each | Times shown | Examples shown | Updates |
|---|---:|---:|---:|---:|---:|
| `base` | 10 | 8 | 4 | 320 | 20 |
| `examples` | 10 | up to 32 | 1 | 320 | 20 |
| `structures` | 40 | 8 | 1 | 320 | 20 |

- **Primary comparison:** `structures` minus `examples`, which is the question itself.
- **`base` separates the two:** `examples` minus `base` shows what quantity adds, and `structures` minus `base` what variety adds. This replaces the proposed middle step of 23 structures. That step would describe the curve, but not separate the two causes.
- **Held-out structures:** the 46 training and 12 `dev_new` structures form four folds of 14 or 15. Each fold is scored by models that never trained on it, so all 58 structures are scored unseen.
- **Same structures in all arms, on average:** in each fold, the 40 structures split into four sets of 10. Each of the four replicates gives another set to `base` and `examples`. A lucky choice of 10 structures therefore cannot decide the result.
- **Balance:** folds and sets are dealt by skeleton family and hash. Family counts differ by at most one between folds, and between the sets of a fold.
- **Pairing:** the three arms of a fold and replicate share the starting LoRA and the 80 examples of `base`.
- **Same schemas in all arms:** 8 tasks do not divide evenly over 6, 5 or 3 schemas, so each structure starts at another schema, and training and scoring start independently. In the finished file, `examples` and `structures` differ by at most 0.4 points in the share of any schema, and `base` by at most 1.9 (`python src/e14_design.py --shares <file>`). The runner refuses a task file in which two arms differ by more than 2 points, overall or for queries with one, two or three tables.
- **Training:** the warm-up update of the SQL trainer, unchanged. LoRA rank 8, bfloat16, 16 examples per update, learning rate 1e-4.
- **Data:** new questions on the six training schemas, from the existing generator. Saved task hashes stay as they are.
- **Scoring:** 8 new tasks per structure, one greedy answer of at most 160 tokens. Correct means right on all 8 databases. A capped answer scores 0. Every structure has equal weight.

**Limit of the generator:** four structures have only 18 or 30 different questions. The `examples` arm repeats random ones of those, so a run has 304 to 320 different examples, 317 on average.

## Decision rule, fixed now

The change is averaged over tasks and replicates for each structure, then over the 58 structures. **Smallest useful difference: 5 points.**

| Result | Verdict |
|---|---|
| 95% interval above 0 | Structures help more |
| 95% interval below 0 | Examples help more |
| Otherwise, 90% interval inside -5 to +5 | Practically equal |
| Anything else | Inconclusive, which does not mean equal |

**What the interval covers:** variation between structures, and between training runs (random start, order, examples, and which 10 structures were chosen), compared within each fold.

**What it does not cover:**

- Any two folds share about two thirds of their possible training structures. The four `structures` runs of a fold use the same 40. Errors shared for that reason are not in the interval, so it can be too narrow. **An independent reviewer simulated this:** with an assumed shared error of 5 points per fold, a false verdict comes up in about 12% of trials instead of 2%, and the interval covers the truth in about 88%.
- Other models, learning rates, training lengths or templates.

The two comparisons with `base` are reported with intervals, without a verdict.

**Seeds:** 14000 + 100 x replicate + fold.

**Exclusions:** none. No run is dropped or repeated with other settings. If a run crashes three times, everything stops for a decision. A failure of the training itself (a nonfinite value or a zero gradient) is not retried, because it would repeat with the same seed. It is written to `failed.json` and stops everything at once.

**No early look:** the report refuses to work until all four replicates are complete. There is one exception, fixed now: if the 6 hours run out, it uses the complete replicates in order, at least two. Time cannot favour an arm, because a replicate counts only with all 12 runs.

## Chance to detect a difference

From a simulation with 2,000 trials per row, so accurate to about 2 points. Four replicates:

| Assumed spread | Half-width | True +5 found | True +10 found | "Equal" if truly 0 | False verdict if truly 0 |
|---|---:|---:|---:|---:|---:|
| Narrow | 3.6 | 82% | 100% | 82% | 1% |
| **Middle** | **5.4** | **43%** | **98%** | **19%** | **2%** |
| Wide | 7.3 | 24% | 80% | 0% | 3% |

- **The spreads are assumptions.** Nobody has run this comparison. The standard deviations of the change, in points, are 10, 20 or 30 between structures, 3, 5 or 8 between runs, and 15, 25 or 35 for a run within one structure.
- **The starting scores** are those of the 0.8B model on the same 58 structures in the probe: 22 at zero, 24 at 100%. It had trained on 46 of them, so real unseen scores may be lower.
- **If only two replicates finish,** the middle case finds 5 points in 24% and 10 points in 83% of trials.
- **More nights help little.** Eight replicates, two nights, find 5 points in 61% of trials. The 58 structures are the limit. A reliable answer for 5 points needs more templates, not more hours.

## What each result would mean

| Result | Next step |
|---|---|
| Structures help more | Write more templates before the next training experiment |
| Examples help more | Keep the templates and generate more questions |
| Practically equal | At this size, neither matters much. Look at the model or the method |
| Inconclusive | Report the interval and what it rules out. New templates are needed to settle it |

## Time

| Seconds | Expected | Slow |
|---|---:|---:|
| Process start with model | 45 | 60 |
| One update | 7.75 | 10 |
| 32 answers, scored | 18 | 30 |
| Saving after an update | 1 | 2 |
| **48 runs** | **3.9 h** | **5.6 h** |

- **Measured on this GPU, in E12:** the update (longer prompts) and, derived from its job times, the start and the 32 answers. SQL work should be faster: on a cloud A10 one SQL update took 2.1 s.
- **Assumed:** saving, and the whole "slow" column. SQL training of this model has never been timed on this GPU.

## Running it

Only after the review has passed. Use a clean checkout of the reviewed commit.

```powershell
$lab = "D:/Workspace/LLM-Post-Training-Lab"
& "$lab/.venv/Scripts/python.exe" src/e14_run.py                                   # Shows the plan, starts nothing
& "$lab/.venv/Scripts/python.exe" src/e14_run.py --inputs $lab --owner-approved    # Start, and later resume

New-Item "$lab/results/e14-variety/night-1/STOP"                               # Stop from any window, or press Ctrl+C
Remove-Item "$lab/results/e14-variety/night-1/STOP"                            # Before resuming

& "$lab/.venv/Scripts/python.exe" src/e14_stats.py --report "$lab/results/e14-variety/night-1"
```

- **Stopping:** the worker finishes its current step and exits. After 45 seconds it is killed. If the window is closed or the runner dies, the worker notices and stops by itself.
- **Before starting,** close games and wallpaper programs. The desktop alone used 2.0 GB on 24 December. At the limit, about 5 GB stay free, and the same update reserved 3.6 GiB on an A10.
- **Resuming** repeats at most one update or answer batch. The 6 hours count over all sessions.
- **Load:** below-normal priority and two logical CPU cores, also for the scoring process.
- **Refuses to start** if 3,000 MiB or more of GPU memory is in use, on another GPU, with uncommitted or unpushed files, or with changed code, tasks or model.
- **Writes only** below `results/e14-variety`. A folder that is not from exactly this job is refused.
- **Task file:** `results/e14-variety/tasks-2.json`, built separately before the run, without the GPU and in about ten minutes on one core: `python src/e14_design.py --build <file>`. The runner never builds it. It checks the hash from the plan and stops if the file is missing. The older `tasks.json` had uneven schemas and is not used.
- **Sleep:** the runner blocks idle sleep only. Keep the lid open and the charger connected. Time asleep counts toward the 6 hours.

## Not verified

- Nothing of E14 has run on the GPU: no speed, memory or real stop of a GPU process. The tests use a tiny CPU model and stand-in processes.
- The GPU check happens before each run, not during one. A game started in the middle slows the run or makes it crash.
- The spreads in the simulation.

## Reproduce

```powershell
python src/e14_stats.py --simulate reports/e14_simulation.json   # One to two minutes on one core
python -m unittest tests.test_e14
```

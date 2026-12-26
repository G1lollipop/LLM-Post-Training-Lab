# Main SQL experiment | Does RL with a database tool beat more supervised training?

25 December 2026. **Proposal. Nothing was started.** **[check]** marks estimates that tonight's check replaces. Sizes: [`sql_main_plan.json`](sql_main_plan.json). Environment and reward: [SQL_AGENT.md](SQL_AGENT.md).

- **Five seeds with three runs each, about 35 T4 hours [check].** Three seeds are the minimum.
- **Only a large gain can be proven:** about 9.5 points with five seeds and 11.5 with three, in the middle case. Spider dev has only 20 databases, so more seeds help little. Published gains of RL after SFT are often 0 to 2 points. **"Inconclusive" is a likely result.**
- **This week's free compute is not enough.** Only 6 to 8 hours on Modal are certain.

## Arms

| Arm | Training, float32 on a T4 |
|---|---|
| `sft` | 32 updates of 32 public Spider traces, learning rate 1e-4 |
| `grpo` | From `sft`: 64 updates of 4 questions with 8 episodes each, 1e-5 |
| `more` (control) | From `sft`: **71 [check]** updates of 32 traces, 1e-4: the same T4 time as `grpo` |
| Scored only | 2B-Base with 0 and 3 examples, official 2B without thinking |

`grpo` and `more` of a seed share the start, the questions and their order. Their databases are not those of `sft`. **No tuning:** the verdict is about these settings only. **Main risk:** `grpo` sees only 256 different questions for each seed, `more` about 2,270, and variety mattered in E14. The alternative, 8 questions with 4 episodes, is not measured by the check.

## Rules, fixed now

- **Main number:** accuracy on all 1,034 questions of Spider dev by the official test suites, `grpo` minus `more`, one greedy episode each. The official comparison runs in our read-only process, because the evaluator can write to the databases.
- **Verdict:** better or worse if the 95% interval over databases and seeds excludes 0. Otherwise practically equal if the 90% interval is inside ±3 points. Otherwise inconclusive, which does not mean equal.
- **Without a verdict:** all other comparisons, the share of the gap to the official 2B that `grpo` closes, held-out and BIRD scores, tool use, whether a later query changes, repairs or breaks the result, `right_copied`, error types, and the real T4 time of both arms, with a warning above 10% difference.
- **Exclusions on dev:** none. No valid final query, or one that reads no table, is wrong.
- **Failed runs:** after a crash a run continues. If the training itself fails (nonfinite value, zero gradient), its last saved weights count. Nothing is repeated or dropped.
- **Seeds** 201 to 205 in this order. If the owner stops early, those before the first gap count, at least three, decided without seeing dev.
- **Dev opens once,** after `lock` has fixed models, seeds and plan. Until then only held-out train questions are scored, and they change no rule.
- The code refuses the numbers of a check that is not "go", or with more than 5% `right_copied`. Then a further reward rule comes first.

## What it can detect

Chance to find a true gain, 4,000 simulated trials per row ([`sql_main_simulation.json`](sql_main_simulation.json)):

| Seeds | Spread | Half-width | +3 | +5 | +8 | +12 | Found in 80% |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | Narrow / middle | 3.2 / 7.9 | 45% / 11% | 88% / 23% | 100% / 53% | 100% / 85% | 5 / 11.5 |
| **5** | **Narrow / middle** | **2.7 / 6.5** | **59% / 14%** | **96% / 33%** | **100% / 68%** | **100% / 96%** | **4 / 9.5** |
| 5 | Wide | 16.8 | 5% | 8% | 15% | 29% | 24 |
| 10 | Narrow / middle | 2.4 / 5.6 | 69% / 18% | 98% / 42% | 100% / 81% | 100% / 99% | 3.5 / 8 |

**The spreads are assumptions**, nobody has measured them on Spider. Narrow: seeds as in E10 (0.5 points), databases 3 points. Middle: half the spreads of GRPO minus traces in E12. Wide: GRPO minus more traces in E12. In E14 the spread between runs was too small to measure, and that between structures was 17 points. Without a true gain, a false verdict comes up in 3% to 5% of trials.

## Scoring

**All models are scored on the local RTX 5060 in bfloat16, in the setting of the [baselines](SQL_BASELINES.md) that run there now.** It is free, can be paused, and keeps the T4s for training. All arms change format in the same way. About 30 hours, assumed.

**BIRD: Mini-Dev of 25 October 2026**, 500 SQLite questions, commit `5b256b5`, CC BY-SA 4.0. [Jin et al.](https://arxiv.org/abs/2601.08778) found errors in 52.8% of the older Mini-Dev, an earlier review 32%. The full dev set was corrected in November 2025, Mini-Dev again after that. I know no error rate for either new version. The two databases shared with Spider train are not in our training. Questions whose correct query breaks our limits are left out before any model runs. **Open:** the hash of the database package.

**Before `lock`:** the official evaluator needs the package `sqlparse`, which the shared Python environment does not have. It can be installed only after the baselines have finished.

## Compute

One seed **[check]**: `sft` 1.1 h, `grpo` 2.7 h, `more` 2.7 h, starts 0.4 h, together **7 T4 hours** (4.5 to 10).

| Source | T4 hours this week | Use |
|---|---|---|
| Modal, at most $0.79/h | **6 to 8 [check]**, if the check costs $5 to $3 | Seed 201. Stops at $10 with the check, about $1 is left for the other project |
| Colab | 0 guaranteed, up to 12 a session | Seeds 202 and 203 |
| Kaggle, two T4s | 0 until E13 is done, then 60 a week | The rest: four seeds in about 14 session hours |
| RTX 5060 | None: another card, and 8 GB is too tight | All scoring, after the baselines |
| **Missing, 3 / 5 seeds** | **13 to 15 / 27 to 29** | On Modal about $11 / $22 |

## Moving a run

After every update a run is copied to its store: a Modal volume, Google Drive or the Kaggle output. A stop loses at most one update, about 4 minutes. To move it, copy its folder to the other store. Another card, code, plan or package version is refused, and of two sessions with the same run the older one stops.

**Tolerance:** on the CPU, a stopped and moved run gives identical weights. A GPU does not guarantee that. So every session first repeats the last update with its saved episodes, and stops if the weights differ by more than 2% of that update's length. New episodes can still differ after rounding, which adds to the variation between seeds. **Not tested:** a real T4, Google Drive, and the installation on Colab.

## Next

`sql_main.py numbers REPORT` fills in the check, then `show` prints the hash to approve. The start commands are at the top of `sql_main.py`, `sql_main_modal.py` and `sql_main_score.py`. **The owner decides:** five seeds or three, wait for Kaggle or pay, and whether a likely "inconclusive" is acceptable.

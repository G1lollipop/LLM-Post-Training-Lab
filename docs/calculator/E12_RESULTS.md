# E12 results | GRPO improved calculator use, but not clearly more than extra examples

Pilot run on 21-22 December 2026, following [`E12_PLAN.md`](E12_PLAN.md) without changes. All numbers are in [`e12_results.json`](../../reports/e12_results.json).

**Verdict under the fixed rule: GRPO improves on supervised traces.** Success on hard tasks rose by 13.6 points, 95% interval +0.5 to +26.6. All three seeds improved (+7.6, +20.3, +12.9). The lower end is barely above zero, so the size of the gain is uncertain.

**The gain is not specific to RL.** Another 64 supervised updates on the same tasks raised hard success by 10.5 points on average. GRPO minus those extra examples is +3.1 points, interval -16.4 to +22.6. This pilot cannot tell the two apart on hard tasks.

## Scores

704 tasks from 22 story templates never used in training. Trained arms are means over three seeds.

| Arm | Hard success | Easy success | Calls, hard | Calls, easy | Tokens per hard success |
|---|---:|---:|---:|---:|---:|
| Original, tool off | 1.9% | 21.0% | 0% | 0% | 2,255 |
| Original, tool on | 12.9% | 54.0% | 6.8% | 1.7% | 602 |
| + 8 updates on traces | 57.1% | 69.9% | 98.7% | 91.3% | 101 |
| **+ 64 GRPO updates** | **70.6%** | **78.8%** | 100% | 100% | 79 |
| + 64 more trace updates instead | 67.6% | 54.2% | 99.7% | 0% | 82 |
| SFT-3000, tool off | 17.8% | 72.2% | 0% | 0% | 498 |
| SFT-3000, tool on | 19.3% | 87.5% | 0% | 0% | 505 |

| Change on hard tasks | Points | 95% interval |
|---|---:|---:|
| Tool access, original model | +11.0 | -0.4 to +22.4 |
| Traces, over tool access | +44.2 | +21.9 to +66.5 |
| **GRPO, over traces (primary)** | **+13.6** | **+0.5 to +26.6** |
| More traces, over traces | +10.5 | -20.8 to +41.7 |
| GRPO, over more traces | +3.1 | -16.4 to +22.6 |

Only the primary comparison decides the verdict. The others are descriptive.

## What the three steps gave

1. **Tool access alone gave little.** The original model called the calculator on 36 of 528 hard tasks. Only 9 of its 68 correct answers used it. Most of the 11 points therefore come from the longer tool prompt, which cut missing answer lines from 195 to 20. SFT-3000 never called the tool.
2. **Supervised traces gave most of the gain.** Eight updates, 128 examples, were enough for near-certain calls on hard tasks.
3. **GRPO improved the expressions.** Every seed already called on at least 96% of hard tasks, so the gain comes mostly from writing the right expression. Invalid actions fell from 0-5% to 0%.

## Costs and side effects

- **GRPO calls the tool on every easy task.** The reward has no penalty for that. Two of the three trace models already did it. More traces ended this overuse completely, but easy success then fell by 15.7 points (interval -27.2 to -4.2), because the model went back to its own arithmetic. GRPO scored 24.6 points higher there (+9.7 to +39.5).
- **GRPO took about ten times as long.** 76 to 90 minutes per seed, against 8 minutes for the extra traces.
- **GRPO ran out of signal.** Average reward on training templates reached 98% to 99% in the last eight updates. Groups with both outcomes became rare: 97 to 171 of 1,024 per seed. Updates without one change nothing, and there were 14, 21 and 21 of those in the three seeds.
- **Generalization is the remaining problem.** Results differ greatly by template. Nine templates average at least 98% after GRPO, and three stay at 0% in every seed. A typical failure forgets a multiplier: `664 * 326 * 794 + 779` instead of `664 * 326 * 794 + 664 * 779`. On the 18 templates with a new calculation structure, the GRPO gain is +11.3 points, interval -7.1 to +29.6.

## Deviation: one interruption

The run stopped at about 05:20 on 22 December, during update 40 of seed 53, and resumed at 06:46 from the state saved after update 39. The code, plan and command were the same. The repeated update 40 sampled exactly the same episodes as the interrupted one, and no update was counted twice. No scores had been read.

The cause is not proven. Windows logged an `nvlddmkm` event 153 at that moment. The same event also appeared when I deliberately stopped GPU processes during the probe, so it fits an outside termination as well as a driver fault. The runner was attached to a session that restarted at that time. The resumed runner was detached from it.

Active time was 6 hours 14 minutes on the local RTX 5060, at no cost. Reserved memory peaked at 5.9 GB.

## Limits

- Three seeds and 22 synthetic templates. The intervals are wide.
- One calculator, one call, one small model. The result does not cover other tools or longer tasks.
- Extra traces use correct expressions written by the task generator. GRPO needs only the final answer, which matters where no expressions exist.
- "More traces" matches GRPO in tasks and number of updates, not in compute or learning rate.

## Next step

The plan allows proposing a larger run after a clear gain. The gain passed the rule, but only just, so I would not repeat this design with more seeds alone. GRPO had almost solved the 24 training templates, so the more useful change is **many more training templates**, with new evaluation templates, five seeds and a small cost for unnecessary calls. That needs a new plan and a new approval. The 22 evaluation templates are now used and should not guide its choices.

## Reproduce

```powershell
python src/e12_report.py results/e12/pilot-1
```

The report checks every hash and replays every saved episode. Raw predictions and adapters stay local, under `results/`, which Git ignores.

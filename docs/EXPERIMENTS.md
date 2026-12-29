# Experiment log

One row for each experiment, in the order they ran, with a link to its report. Each row has its own questions and setup, so scores cannot be compared between rows. The [roadmap](ROADMAP.md) has the decision after each one, and the [index](README.md) lists the plans.

| Experiment | Question | Outcome |
| --- | --- | --- |
| [E0](gsm8k/E0_E1_SFT.md#e0--development-baseline) | Which prompt and scoring rules should stay fixed? | Prompt v3 without thinking, 25/64 |
| [E1](gsm8k/E0_E1_SFT.md#e1--completion-only-supervised-fine-tuning) | How does the score change over one SFT pass? | 66 to 86 of 192 at 3,000 examples, and still 86 at 7,217 |
| [E2](gsm8k/E2_E3_DPO_GRPO.md#e2--offline-preference-optimization) | Does DPO on 65 pairs add accuracy? | No net gain: 86 of 192 |
| [E3](gsm8k/E2_E3_DPO_GRPO.md#e3--online-group-relative-policy-optimization) | Do eight GRPO updates add accuracy? | No measured gain: 83 of 192 |
| [E4](gsm8k/E4_E6_SAMPLING.md#e4--group-size-under-a-fixed-sampling-budget) | How does group size affect the reward signal? | Uniform groups fall from 51.2% at G=4 to 20.3% at G=16 |
| [E5](gsm8k/E4_E6_SAMPLING.md#e5--offline-sampling-strategies) | Can past rewards pick more useful questions? | 39.84 mixed questions versus 31.27, but it skips all 49 questions with no earlier success |
| [E6](gsm8k/E4_E6_SAMPLING.md#e6--does-sampling-improve-online-grpo) | Does better sampling improve online GRPO? | 41 mixed groups versus 33, but 85 versus 84 of 192 |
| [E7-E9](gsm8k/E7_E9_RESULTS.md) | What do a longer run and a KL penalty change? | 93 of 192 after 64 updates (p = .248), and no established KL benefit |
| [E10](gsm8k/E10_RESULTS.md) | Does the 64-update GRPO gain hold up in new runs? | Replicated: +6.09 points on 2,048 fresh questions, 95% interval +4.56 to +7.62, with 11% longer answers |
| [Official test](gsm8k/OFFICIAL_TEST_RESULTS.md) | Does the gain hold on the official test split? | Replicated: +6.34 points on 1,319 questions, 95% interval +4.12 to +8.55, with 9% longer answers |
| [E11](gsm8k/E11_ANALYSIS.md) | Why are answers longer after GRPO? | Qwen3.5-0.8B, exploratory analysis of the E10 answers: +11.1 tokens (11.2%), 95% interval +6.7 to +15.5. Mostly extra calculation steps, not repetition. No length or repetition penalty |
| [E12](calculator/E12_RESULTS.md) | What do a calculator, supervised traces and GRPO each add? | Qwen3.5-0.8B on generated word problems: GRPO improves on the traces, +13.6 points on hard tasks, 95% interval +0.5 to +26.6. Not clearly more than 64 further supervised updates: +3.1 points, -16.4 to +22.6 |
| [E13](sql-generated/E13_RESULTS.md) | Is online GRPO better than learning only from correct samples? | Qwen3.5-2B at a shared rate of 3e-5: inconclusive, +1.5 points on new SQL structures, 95% interval -3.3 to +6.2 |
| [E14](sql-generated/E14_RESULTS.md) | More query structures, or more examples of the same ones? | Qwen3.5-0.8B: structures help more, +14.4 points on unseen SQL structures, 95% interval +7.5 to +21.3 |
| [Main SQL experiment](sql-spider/SQL_MAIN_RESULTS.md) | Does GRPO with a real database tool add more than supervised training on the same questions? | Qwen3.5-2B-Base on public Spider data: inconclusive, -2.6 points on Spider dev, 95% interval -5.8 to +0.7, with about five times the T4 time |
| Hidden-schema SQL agent | Can GRPO teach a model that was only pre-trained to look up the tables itself? | In progress, no results. [Plan](sql-spider/HIDDEN_SCHEMA_PLAN.md) |

There is also a [benchmark of optimizer steps](gsm8k/BENCHMARK.md) on synthetic data.

**Data.** Scores for E0 to E10 are on questions held out from the GSM8K train file. Both development slices were reused many times. E10 adds 2,048 fresh questions from the same file. The [official test split](gsm8k/OFFICIAL_TEST_RESULTS.md) was used once, after E10.

**Reproducibility.** Raw predictions and training logs are not published, and only [some adapters](../README.md#published-models) are. Files under `results/` in the commands of the reports exist only after you generate them. See [what a clean clone can reproduce](REPRODUCE.md#what-a-clean-clone-can-reproduce).

## First runs side by side

One training run per method, all on Qwen3.5-0.8B. The pages linked above describe each run.

![Correct answers out of 192: original 66, SFT-3000 86, SFT-7217 86, DPO 86, GRPO with 8 updates 83, GRPO with 64 updates 93](../reports/results_summary.svg)

| Model | Primary slice (192) | Secondary slice (64) | Gains / losses vs SFT-3000 (192) | Exact paired p | Tokens generated (192) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 66 (34.4%) | 25 | 21 / 41 | .015 | 29,654 |
| **SFT, 3,000 examples** | **86 (44.8%)** | 32 | reference | | 20,199 |
| SFT, 7,217 examples | 86 (44.8%) | 29 | 18 / 18 | 1.0 | 20,367 |
| SFT-3000, then DPO on 65 pairs | 86 (44.8%) | 32 | 9 / 9 | 1.0 | 19,736 |
| SFT-3000, then GRPO, 8 updates | 83 (43.2%) | 28 | 6 / 9 | .607 | 21,422 |
| SFT-3000, then GRPO, 64 updates | 93 (48.4%) | 33 | 17 / 10 | .248 | 23,572 |

Scores count exactly correct final answers with greedy decoding. Gains are questions a model solves and SFT-3000 misses. The p-values are exact McNemar tests, not adjusted for multiple comparisons.

A short SFT run gave the clearest gain here: 41 questions gained and 21 lost against the original model. The 93 from GRPO (E8) was one training run, was not statistically significant, and used 16.7% more generated tokens. That is why [E10](gsm8k/E10_RESULTS.md) repeated it.

- Both slices were reused many times, and the methods saw different amounts of data and compute. The table does not rank the algorithms.
- A correct final number does not show that the reasoning is correct.
- Scores from the A10 and the laptop are not mixed. SFT-3000 scored 86 of 192 on the laptop and 85 on the A10.

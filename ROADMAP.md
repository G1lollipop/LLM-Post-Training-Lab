# Post-training research review and next experiments

21 December 2026 · E0–E10 and the official test evaluation complete · E11 onward proposed

**Next decision** — E10 and the official test split both show that 64 updates of online GRPO improve strict accuracy over SFT-3000. The answers also get longer. Do [E11](#e11--explain-the-cost-before-shaping-rewards) next to explain that cost, starting with the saved E10 predictions, which needs no GPU. Then start the [E12](#e12--first-agentic-rl-experiment) tool-use pilot. Keep the KL sweep frozen. The official GSM8K test split has been used once and is now closed: do not use it, or its results, to choose or tune anything.

## What we learned

Except for E10 and the official test, all scores below use the same 192 development questions, IDs 065–256. The first 64 questions informed earlier choices. Both slices have been reused. The starting Qwen3.5-0.8B already had post-training. Comparisons across experiments used different data and compute budgets, so they cannot rank algorithms in general.

| Question | Evidence | Decision |
|---|---|---|
| E0–E1 · What did supervised learning buy? | Original → SFT-3000 went from 66 to 86 correct, 150 to 183 valid and 38 to 9 capped. SFT-7217 also solved 86. | SFT is the clearest measured gain. Retain the smaller checkpoint and its unused training pool. |
| E2–E3 · Does a short preference or RL run add value? | DPO with 65 pairs scored 86 with 9 gains and 9 losses. Eight GRPO updates scored 83. | Net scores can hide changed predictions. Always keep paired counts. |
| E4–E6 · Can we spend rollouts better? | Larger groups reduced uniform rewards. Offline ranking missed previously unsuccessful questions. Online exploration produced 41 mixed groups versus 33 at random, yet scores were 85 versus 84. | Track mixed groups per token as a training diagnostic. Use downstream accuracy to judge learning. |
| E7 · Is there a cold-start barrier? | Original → SFT-7217 increased rewarded samples from 52 to 90 out of 256, but mixed questions only from 29 to 32 out of 64. | This model already supplies relative reward signal. A learning-speed claim would require training from both starts. |
| E8 · Does more training help? | Steps 8, 16, 32 and 64 scored 88, 85, 83 and 93. Step 64 gained 17 and lost 10 versus SFT, +3.65 percentage points, exact paired p = .248. | Replicate the fixed endpoint. Choosing the best checkpoint again would bias the estimate. |
| E9 · Can we choose a KL coefficient? | At 16 steps, β = .001, .01 and .04 scored 87, 88 and 88. Two β = 0 runs with seed 42 scored 85 and 88. Rollouts diverged at step 2, before the first restart. | A three-question difference also occurred without changing β. One repeat cannot quantify the noise or identify its cause. |
| E10 · Does the E8 gain replicate? | Yes. Five new runs gained 6.09 points on average on 2,048 fresh questions, 95% interval +4.56 to +7.62. Answers were 11% longer. On the old 192 questions the interval includes zero. | Use GRPO after SFT when accuracy matters more than answer length. Judge later changes on enough fresh questions. |
| Official test · Does the gain hold there? | Yes. The same five models gained 6.34 points on average on 1,319 questions, 95% interval +4.12 to +8.55. SFT-3000 beat the original by 11.52 points (97.5% interval +8.07 to +14.98). | The accuracy question is closed for this recipe. The split is not reused. |

Sources include the [experiment log](EXPERIMENTS.md), [overnight protocol](OVERNIGHT.md) and [aggregate results](night_results.json). Recovery of optimizer and RNG state is useful engineering evidence. It does not guarantee identical GPU trajectories.

## What changed at step 64?

The rows below follow SFT-3000 predictions into E8. They come from raw predictions that stay local and are not published. To rebuild them, match the six batch files in each of `results/validation/3000` and `results/overnight/20261218T0610Z/control/eval192-64-1` by question SHA-256. Classify strict correctness first, then a parsed wrong answer, then missing predictions by cap status.

| SFT outcome | E8 correct | E8 valid wrong | E8 capped invalid | E8 other invalid | Total |
|---|---:|---:|---:|---:|---:|
| Correct | 76 | 9 | 1 | 0 | 86 |
| Valid wrong | 17 | 71 | 9 | 0 | 97 |
| Capped invalid | 0 | 3 | 5 | 1 | 9 |
| Total | 93 | 83 | 15 | 1 | 192 |

All 17 gains came from valid wrong answers. Only one of ten losses hit the cap. Fixing formatting alone would leave nine regressions unexplained. Correct final numbers alone cannot establish better reasoning.

Summing `actual_new_tokens` gives 20,199 → 23,572 (+16.7%) at the same 384-token cap. That is 4.26 → 3.95 correct answers per 1,000 generated tokens across the slice. The higher score came with lower token efficiency. Measure both before changing rewards.

## Compute

E0–E9 all ran on the local 8 GB RTX 5060 Laptop GPU. E10 ran on Modal A10 GPUs for $4.78, and the official test evaluation for $1.26. These rules apply to every option:

- **Approval first.** Every paid run needs the owner's approval before it starts. Estimate its cost from a measured short run.
- **No credentials in the repository.** Keep keys and tokens out of code, configuration, logs and result files.
- **Same stack within a comparison.** Run every arm being compared on the same hardware and software stack. E0–E9 scores came from the local GPU and E10 scores from the A10. SFT-3000 scored 86 of 192 locally and 85 on the A10, so do not pair scores across the two.
- **Port before launch.** `run_night.py` accepts only an RTX 5060 Laptop GPU and locks files with Windows-only `msvcrt`. A run elsewhere needs a separate runner, as E10 has in `e10_modal.py`. Leave the hashed E7–E9 source files unchanged so the recorded run can still be audited.

## E10 · Replicate first

**Done on 21 December 2026. Verdict: replicated.** Five new training runs beat SFT-3000 by 6.09 percentage points on average on 2,048 fresh questions, 95% interval +4.56 to +7.62. The five changes ranged from +5.42 to +6.59.

| Measure, 2,048 questions | SFT-3000 | Mean of five GRPO runs | Range |
|---|---:|---:|---:|
| Correct | 928 | 1,052.8 | 1,039 to 1,063 |
| Valid final lines | 1,977 | 1,975.6 | 1,953 to 1,993 |
| Capped answers | 69 | 71.0 | 52 to 94 |
| Mean tokens per answer | 99.1 | 110.2 | 106.3 to 116.0 |
| Correct per 1,000 tokens | 4.57 | 4.67 | 4.38 to 4.88 |

The accuracy question is answered for this recipe and this SFT-3000 checkpoint. The open question is cost: answers are 11% longer, and runs differ in how often they hit the cap. The [experiment log](EXPERIMENTS.md#e10--does-the-grpo-gain-replicate) has every seed, the secondary sets, the cost and the deviations.

<details>
<summary>Original proposal, replaced by the <a href="E10_PLAN.md">fixed E10 plan</a> before any run</summary>

The plan used five new seeds, a fresh primary set and a stricter decision rule, because the rule below passes about 40% of the time with no true effect.

1. **Freeze the comparison.** Use the same SFT-3000 policy and frozen reference, ordered E8 training IDs, prompt v3, β = 0, G = 4, 16 prompts per update, 256 sampled tokens maximum, temperature .8, top-p 1 and learning rate 1e-5. Keep the E8 process boundaries at 8, 16, 32 and 64. Score only step 64 with the existing greedy settings on both slices.
2. **Separate random sources.** The current worker uses one seed for selection and generation. Keep selection at 42. Add independent training seeds 43, 44 and 45 with separate manifests and output directories. Verify ordered hashes against E8, test resume and seed mismatch rejection, and check that seed 42 reproduces the original configuration. Keep the historical runner and artifacts available for audit.
3. **Choose compute and budget.** Follow the [compute rules](#compute) and pick one platform for the whole comparison. Three runs require 3,072 prompt presentations and 12,288 completions. E8 took 5,244 in-step seconds on the local GPU, implying about 4.4 hours of training alone for three runs there. Other hardware needs its own timing. Measure wall time including evaluation and restarts on run one before scheduling the remainder. Preserve partial runs and document failures.
4. **Report every run.** Primary outcome is the mean paired change in strict accuracy on 192 questions across the three new runs. Show each seed, range, sample standard deviation, gains, losses, valid lines, caps, tokens, correct per 1,000 tokens and peak memory. Report the 64 separately. For question uncertainty resample question IDs jointly across runs, keeping all predictions for each ID together. Report seed variation separately. Keep the original seed 42 exploratory.

**Proposed decision rule** — Advance the accuracy hypothesis if at least two new runs beat the SFT-3000 score and the three-run mean exceeds it. That score is 86 on the local GPU. On another platform, use the score measured there. This is a screening rule with three seeds. If it fails, keep SFT as default and publish the instability. If it passes but mean caps exceed SFT-3000's (9 on the local GPU) or pooled token efficiency falls below SFT, prioritize E11. If it passes without either regression, proceed to the tool-use pilot. Defer any claim of generalization until a separate frozen evaluation.

</details>

## Published models

[SFT-3000](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA) and [E8 step 64](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-GRPO-LoRA) are published on Hugging Face as LoRA adapters. The [GRPO card](model_cards/Qwen3.5-0.8B-GSM8K-GRPO-LoRA.md) in this repository now reports E10. The copy on Hugging Face changes only when the owner approves an update. The published adapter is the E8 run with seed 42. It was not part of E10 and has no score on the fresh questions. On the official test split it scored 641 of 1,319 (48.6%), against 578 (43.8%) for SFT-3000. The repository copies of both cards now include the test scores.

The two adapters alone cannot pass `inputs()` in `night_worker.py`. It checks the weights, config and `progress.json` of all five SFT checkpoints, plus `results/sft/training.json` and `results/gsm8k-v3/manifest.json`. The published configs also name the Hugging Face base model instead of a local folder, so their hashes differ from the ones in the recorded plan.

## E11 · Explain the cost before shaping rewards

- First reuse the E10 predictions, which cover five runs and 2,048 questions. Break down changed outcomes by length and EOS. Inspect training-only examples for repeated calculations, missing final lines and arithmetic errors. Keep development examples out of training and reward construction.
- Seeds 46 and 47 hit the cap more often than SFT-3000, and seeds 43 to 45 less often. Compare SFT and the preselected seed 43 on the 192 questions at 384 and 512 greedy tokens. Count recovered correct answers, extra wrong answers and incremental tokens. A longer budget helps diagnose clipping. It cannot establish the cause of training drift.
- If repeated tails are common in training samples, pilot one bounded repetition penalty on correct EOS completions only. Freeze the detector and weight using training data, test short wrong answers and legitimate repeated calculations, then compare against the matched E10 control. Reject the change if accuracy falls or efficiency fails to improve. Report training reward separately from the unchanged evaluator.
- Reopen KL only for a specific drift question. Measure forward KL after updates on identical frozen training prefixes and compare β = 0 with .04 under matched seeds and restarts. Use .04 as a diagnostic candidate. Require replicated downstream evidence before selecting it.

- Score any new training change on questions that did not suggest it. The E10 primary set has now been used once, and reading its answers for this analysis uses it further. The plan left 1,005 fresh questions unused. They give a wider interval than 2,048, so estimate the power first.

## E12 · First agentic RL experiment

Build a two-turn arithmetic environment with one optional calculator call. Use a bounded expression parser, typed observations, explicit stop conditions and deterministic replay. Split generated tasks by template before training. Test invalid expressions, timeouts, repeated calls and attempts to forge observations.

Compare the selected checkpoint with tools disabled and enabled under the same generated-token budget. Add supervised tool traces if valid calls are rare. Start online GRPO only after replay and reward tests pass and sampled groups show both successes and failures. Mask tool observations from policy loss. Compare the trained policy with its tool-enabled starting checkpoint.

Report final task success, invalid actions, unnecessary calls on easy tasks, tokens and latency per success. Save representative traces, failure cases, configuration hashes and a reproducible evaluation command. The portfolio deliverable is an auditable comparison of tool access, supervised demonstrations and online learning.

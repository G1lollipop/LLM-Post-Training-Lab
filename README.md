# LLM Post-Training Lab

[![Tests](https://github.com/G1lollipop/LLM-Post-Training-Lab/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/G1lollipop/LLM-Post-Training-Lab/actions/workflows/tests.yml)

**How much do SFT, DPO and GRPO each improve the math reasoning of a small language model on one laptop GPU?**

This project fine-tunes Qwen3.5-0.8B on GSM8K grade-school math problems and compares the three methods on the same held-out questions. It includes LoRA training loops for all three in PyTorch, a strict answer scorer with paired statistics, a resumable overnight runner, and audit scripts that re-check recorded runs. Experiments E0 to E9 ran on one 8 GB RTX 5060 Laptop GPU. The replication (E10) and the final test evaluation ran on rented A10 GPUs.

**Main result.** On the official GSM8K test split, adding 64 GRPO updates to the SFT-3000 model raised accuracy by **6.3 percentage points** on average (95% interval +4.1 to +8.6), from 43.8% to 50.2%. The original model scored 32.3%. The split was used once, under a plan fixed in advance. An earlier replication on 2,048 fresh questions from the train file gave almost the same gain: 6.1 points (+4.6 to +7.6). GRPO answers were about 9% longer on the test split and 11% longer in the replication.

## Official test split: 1,319 questions, used once

The [plan](OFFICIAL_TEST_PLAN.md) fixed the models, scoring and decision rule before anyone opened the test file. The five GRPO models are the ones trained in E10.

| Model | Correct (of 1,319) | Change | Gains / losses | Lenient score | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 426 (32.3%) | -11.52 | 139 / 291 | 446 | 1,063 | 220 | 146.8 | 2.20 |
| SFT-3000 | 578 (43.8%) | reference |  | 579 | 1,263 | 51 | 101.4 | 4.32 |
| GRPO, seed 43 | 657 (49.8%) | +5.99 | 166 / 87 | 658 | 1,278 | 40 | 111.5 | 4.47 |
| GRPO, seed 44 | 689 (52.2%) | +8.42 | 181 / 70 | 689 | 1,283 | 34 | 108.0 | 4.84 |
| GRPO, seed 45 | 647 (49.1%) | +5.23 | 151 / 82 | 647 | 1,280 | 36 | 109.0 | 4.50 |
| GRPO, seed 46 | 652 (49.4%) | +5.61 | 165 / 91 | 653 | 1,271 | 47 | 114.2 | 4.33 |
| GRPO, seed 47 | 663 (50.3%) | +6.44 | 162 / 77 | 666 | 1,264 | 51 | 109.2 | 4.60 |
| **Mean of the five E10 runs** | **661.6 (50.2%)** | **+6.34** | | 662.6 | 1,275.2 | 41.6 | 110.4 | 4.54 |
| Published GRPO adapter (E8, seed 42) | 641 (48.6%) | +4.78 | 147 / 84 | 643 | 1,276 | 38 | 107.5 | 4.52 |

Change is in percentage points against SFT-3000. The lenient score accepts the last number anywhere in the answer. The mean row divides total correct answers by total tokens.

| Comparison | Strict change (interval) | Reading | Lenient change (95% interval, descriptive) |
| --- | ---: | --- | ---: |
| **Primary:** mean of five GRPO runs minus SFT-3000 | **+6.34** (95%: +4.12 to +8.55) | Replicated | +6.34 (+4.13 to +8.55) |
| Secondary: SFT-3000 minus original | +11.52 (97.5%: +8.07 to +14.98) | Higher | +10.08 (+7.04 to +13.13) |
| Secondary: mean of five GRPO runs minus original | +17.86 (97.5%: +14.51 to +21.22) | Higher | +16.42 (+13.49 to +19.35) |

**Verdict: replicated.** The rule asked for a primary interval entirely above zero. The two secondary intervals are wider (97.5%) to allow for two comparisons.

- **The GRPO gain is not a formatting effect.** It is the same under the lenient score. About 1.4 of the 11.5 points that SFT gains over the original model disappear under the lenient score.
- **The original model often ran out of tokens.** It hit the 384-token cap on 220 questions, against 51 for SFT-3000. A longer cap could narrow the SFT gain. This was not tested.
- **GRPO costs tokens.** Answers were 7% to 13% longer than with SFT-3000. All five runs still solved slightly more questions per token.
- **Do not compare these scores directly with published GSM8K results.** They use one prompt, a strict final line, a 384-token cap and no worked examples. The base model may have seen the test questions during pretraining, which could raise every score.

The [experiment log](EXPERIMENTS.md#official-gsm8k-test-split) has the full account, including two bugs found in rehearsals before the test file was opened.

## First runs: one per method, 192 questions

![Correct answers out of 192: original 66, SFT-3000 86, SFT-7217 86, DPO 86, GRPO with 8 updates 83, GRPO with 64 updates 93](results_summary.svg)

| Model | Primary slice (192) | Secondary slice (64) | Gains / losses vs SFT-3000 (192) | Exact paired p | Tokens generated (192) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-0.8B | 66 (34.4%) | 25 | 21 / 41 | .015 | 29,654 |
| **SFT, 3,000 examples** | **86 (44.8%)** | 32 | reference | | 20,199 |
| SFT, 7,217 examples | 86 (44.8%) | 29 | 18 / 18 | 1.0 | 20,367 |
| SFT-3000, then DPO on 65 pairs | 86 (44.8%) | 32 | 9 / 9 | 1.0 | 19,736 |
| SFT-3000, then GRPO, 8 updates | 83 (43.2%) | 28 | 6 / 9 | .607 | 21,422 |
| SFT-3000, then GRPO, 64 updates | 93 (48.4%) | 33 | 17 / 10 | .248 | 23,572 |

Scores count exactly correct final answers with greedy decoding. Gains are questions a model solves and SFT-3000 misses. The p-values are exact McNemar tests, not adjusted for multiple comparisons.

A short SFT run gave the clearest gain here: 41 questions gained and 21 lost against the original model. The 93 from GRPO (E8) was one training run, was not statistically significant, and used 16.7% more generated tokens. That is why it was repeated.

## Replication: five new GRPO runs, 2,048 fresh questions

E10 repeated the 64-update GRPO recipe with training seeds 43 to 47. It scored each run, and SFT-3000 again, on questions that none of these models had used. The [plan](E10_PLAN.md) fixed the seeds, questions and decision rule before any run.

**Verdict: replicated.** The mean change is +6.09 percentage points, 95% interval +4.56 to +7.62. The interval covers variation between questions and between training runs.

| Model | Correct (of 2,048) | Change | Gains / losses | Valid final lines | Hit the 384-token cap | Mean tokens | Correct per 1,000 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT-3000 | 928 (45.3%) | reference | | 1,977 | 69 | 99.1 | 4.57 |
| GRPO, seed 43 | 1,056 (51.6%) | +6.25 | 256 / 128 | 1,986 | 61 | 110.0 | 4.69 |
| GRPO, seed 44 | 1,063 (51.9%) | +6.59 | 240 / 105 | 1,993 | 52 | 106.3 | 4.88 |
| GRPO, seed 45 | 1,048 (51.2%) | +5.86 | 234 / 114 | 1,981 | 66 | 109.2 | 4.69 |
| GRPO, seed 46 | 1,039 (50.7%) | +5.42 | 238 / 127 | 1,953 | 94 | 116.0 | 4.38 |
| GRPO, seed 47 | 1,058 (51.7%) | +6.35 | 257 / 127 | 1,965 | 82 | 109.5 | 4.72 |
| **Mean of five runs** | **1,052.8 (51.4%)** | **+6.09** | | 1,975.6 | 71.0 | 110.2 | 4.67 |

Change is in percentage points against SFT-3000.

**The gain has a cost.** Answers were longer in every run, 11% on average. Runs differed in how cleanly they finished: seeds 46 and 47 hit the token cap more often than SFT-3000 (94 and 82 against 69) and gave fewer valid final lines. On average, capped answers and valid lines stayed close to SFT-3000. Correct answers per token were slightly higher on average, but lower for seed 46.

**The old 192 questions alone would not have settled it.** There the same five runs scored 96, 87, 90, 94 and 92 against 85 for SFT-3000 on the A10. The mean change is +3.5 points, with an interval from -1.4 to +8.5.

**How far to trust these numbers**

- The verdict covers this recipe and this one SFT-3000 checkpoint, not GRPO in general.
- All 2,048 questions come from the GSM8K train file, so do not compare these scores with published test scores. The base model may have seen GSM8K during pretraining, which affects both sides.
- The two slices in the first table were reused many times. Its methods also saw different amounts of data and compute, so it does not rank the algorithms.
- Scores from the A10 and the laptop are not mixed. SFT-3000 scored 86 of 192 on the laptop and 85 on the A10.
- A correct final number does not show that the reasoning is correct.

## What did not work

- **More SFT data.** Going from 3,000 to 7,217 examples left the primary score at 86.
- **DPO.** Training on 65 preference pairs gave 9 gains and 9 losses, so no net change.
- **Short GRPO.** Eight updates scored 83. In the first 64-update run, the checkpoints at 8, 16 and 32 updates scored 88, 85 and 83.
- **Smarter question sampling.** It produced more groups with a usable reward signal (41 versus 33), but scored 85 versus 84 for random sampling.
- **A KL penalty.** Three settings scored 87 to 88 versus 85 without it. Repeating the run without the penalty, same seed, also scored 88.

## Install

Requires Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU with BF16 support for training and evaluation. Run from the repository root in PowerShell:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

The unit tests run on the CPU and need no model or dataset:

```powershell
.\.venv\Scripts\python.exe -m unittest
```

To train or evaluate, download the pinned model and the GSM8K train file:

```powershell
.\.venv\Scripts\hf.exe download Qwen/Qwen3.5-0.8B `
  --revision 2fc06364715b967f1860aea9cf38778875588b17 `
  --local-dir .models\Qwen3.5-0.8B
.\.venv\Scripts\python.exe fetch_gsm8k.py
```

## Run

This short exercise scores the original model on 64 questions, trains SFT on 100 examples and scores the result. A 100-example adapter scored below the original model here (15 versus 25 of 64), so use it to check the pipeline.

```powershell
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe evaluate_gsm8k.py --prompt-version v3 --batch-size 32 --output results/gsm8k-v3
.\.venv\Scripts\python.exe train_gsm8k.py --until 100 --output results/sft-100
.\.venv\Scripts\python.exe evaluate_gsm8k.py --adapter results/sft-100/100 --prompt-version v3 --batch-size 32 --output results/sft-100/eval
```

The [experiment log](EXPERIMENTS.md) has the commands for the full SFT, DPO and GRPO runs. Each run needs a fresh output directory.

### What a clean clone can reproduce

Two trained adapters are [on Hugging Face](#published-models). The other adapters, raw predictions and training logs are not published. The repository has the code and the aggregate result files, so some commands cannot be reproduced from a clean clone.

| Command | From a clean clone |
| --- | --- |
| Unit tests, `plot_summary.py`, `plot_night.py` | Yes, on the CPU |
| Baseline evaluation, SFT training, `benchmark.py` | Yes, with the downloads above and a suitable GPU. Scores may differ |
| DPO, GRPO and sampling experiments (E2-E6) | Only after retraining SFT and running the earlier steps in order. Results may differ |
| Replication (E10) | No. It needs the original SFT-3000 adapter by checksum and a paid cloud GPU. Raw predictions are not published |
| Official test evaluation | No. It needs all seven original adapters by checksum and a paid cloud GPU, and the project will not use the split again |
| Overnight run (E7-E9) and its audits | No. It requires the original adapters by checksum, and the runner accepts only an RTX 5060 Laptop GPU |

### Published models

Two LoRA adapters are published on Hugging Face. Their cards explain how to load them and how far to trust the scores.

- [Qwen3.5-0.8B-GSM8K-SFT-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA): SFT-3000, the simpler default
- [Qwen3.5-0.8B-GSM8K-GRPO-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-GRPO-LoRA): the first 64-update GRPO run (E8, seed 42). The recipe replicated in E10, but this adapter was not one of the five new runs. It scored 641 of 1,319 (48.6%) on the official test split

They do not make the overnight run work from a clean clone. Its input check in `night_worker.py` also needs the other four SFT adapters and local training and evaluation records.

## Learn more

- [Experiment log](EXPERIMENTS.md): methods, results and commands for each experiment, plus GPU memory and speed measurements
- [E7-E9 report](OVERNIGHT.md): reward signal before GRPO, the 64-update run, and the KL comparison
- [E10 plan](E10_PLAN.md): the fixed replication plan, its error rates, cost and Modal commands
- [E10 results](EXPERIMENTS.md#e10--does-the-grpo-gain-replicate): the full replication results, cost and notes on the run
- [Official test plan](OFFICIAL_TEST_PLAN.md): the fixed plan for the one-time test evaluation, its precision, cost and commands
- [Official test results](EXPERIMENTS.md#official-gsm8k-test-split): all eight models, three comparisons and notes on the run
- [Roadmap](ROADMAP.md): evidence review, compute options and the next experiments
- Result files: [SFT](sft_results.json), [validation](validation_results.json), [DPO](dpo_results.json), [GRPO](grpo_results.json), [group size](group_size_results.json), [sampling](sampling_results.json), [online sampling](e6_results.json), [E7-E9](night_results.json), [E10](e10_results.json), [official test](official_test_results.json)

# LLM Post-Training Lab

[![Tests](https://github.com/G1lollipop/LLM-Post-Training-Lab/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/G1lollipop/LLM-Post-Training-Lab/actions/workflows/tests.yml)

**How much do SFT, DPO and GRPO each improve the math reasoning of a small language model on one laptop GPU?**

This project fine-tunes Qwen3.5-0.8B on GSM8K grade-school math problems and compares the three methods on the same held-out questions. It includes LoRA training loops for all three in PyTorch, a strict answer scorer with paired statistics, a resumable overnight runner, and audit scripts that re-check recorded runs. Everything ran on one 8 GB RTX 5060 Laptop GPU.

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

**Main lesson.** A short SFT run gave the clearest gain: 41 questions gained and 21 lost against the original model. Nothing trained on top of it has shown a reliable improvement. The 93 from GRPO is one training run, is not statistically significant, and used 16.7% more generated tokens. The [next experiment](ROADMAP.md#e10--replicate-first) repeats that run with new seeds before claiming anything.

**How far to trust these numbers.** All scores are on development questions held out from the GSM8K train file, and both slices were reused many times. The official test split has not been used. The methods also saw different amounts of data and compute, so the table compares these specific runs, not the algorithms in general.

## What did not work

- **More SFT data.** Going from 3,000 to 7,217 examples left the primary score at 86.
- **DPO.** Training on 65 preference pairs gave 9 gains and 9 losses, so no net change.
- **Short GRPO.** Eight updates scored 83. In the 64-update run, the checkpoints at 8, 16 and 32 updates scored 88, 85 and 83.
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
| Overnight run (E7-E9) and its audits | No. It requires the original adapters by checksum, and the runner accepts only an RTX 5060 Laptop GPU |

### Published models

Two LoRA adapters are published on Hugging Face. Their cards explain how to load them and how far to trust the scores.

- [Qwen3.5-0.8B-GSM8K-SFT-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-SFT-LoRA): SFT-3000, the simpler default
- [Qwen3.5-0.8B-GSM8K-GRPO-LoRA](https://huggingface.co/G1lollipop/Qwen3.5-0.8B-GSM8K-GRPO-LoRA): the 64-update GRPO checkpoint, whose gain over SFT-3000 is not statistically significant

They do not make the overnight run work from a clean clone. Its input check in `night_worker.py` also needs the other four SFT adapters and local training and evaluation records.

## Learn more

- [Experiment log](EXPERIMENTS.md): methods, results and commands for each experiment, plus GPU memory and speed measurements
- [E7-E9 report](OVERNIGHT.md): reward signal before GRPO, the 64-update run, and the KL comparison
- [E10 plan](E10_PLAN.md): the fixed replication plan, its error rates, cost and Modal commands. Only a short smoke run has been done
- [Roadmap](ROADMAP.md): evidence review, compute options and the next experiments
- Result files: [SFT](sft_results.json), [validation](validation_results.json), [DPO](dpo_results.json), [GRPO](grpo_results.json), [group size](group_size_results.json), [sampling](sampling_results.json), [online sampling](e6_results.json), [E7-E9](night_results.json)

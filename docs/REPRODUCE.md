# Run it again

Start with [Install](../README.md#install) and [Run](../README.md#run) in the README. This page says which recorded results can be rebuilt, and where the commands of each experiment are.

## What a clean clone can reproduce

The repository has the code, the plans and the aggregate result files. Raw answers, training logs and all adapters except the [published ones](../README.md#published-models) are not public, so some recorded results cannot be rebuilt.

| Part | From a clean clone |
| --- | --- |
| Unit tests, `plot_summary.py`, `plot_night.py`, `plot_sql_main.py` | Yes, on the CPU |
| Baseline evaluation, SFT training, `benchmark.py` | Yes, with the [downloads](../README.md#install) and a suitable GPU. Scores may differ |
| Spider data check | Yes, on the CPU, after two [downloads](sql-spider/SPIDER_CHECK.md#source-license-reproduction) |
| [Untrained SQL references](sql-spider/SQL_BASELINES.md) | Yes, but only on Windows with an RTX 5060 and 5.5 GiB of free GPU memory. It downloads about 9 GB |
| DPO, GRPO and sampling (E2 to E6) | Only after retraining SFT and running the earlier steps in order. Results may differ |
| E7 to E9 | No. The runner needs the original adapters by checksum and an RTX 5060 Laptop GPU |
| E10 and the official test | No. They need the original adapters by checksum and a paid Modal account. The project will not use the test split again |
| E11 | No. It reads the E10 answers |
| E12 | No. It needs the original SFT-3000 adapter by checksum |
| E13 | No. It ran on two Kaggle T4s, and its answers and adapters are not public |
| E14 | Not the recorded result, which needs the saved answers. The runner accepts only an RTX 5060 Laptop GPU, and needs `--inputs` with the folder that holds `.models` |
| Main SQL experiment | Not the recorded scores, which need the saved answers. The adapters are public, but no ready command scores them. New training needs a Kaggle account and about 26 T4 hours, and results may differ |

## Commands of each experiment

| Experiment | Commands |
| --- | --- |
| E0 and E1, prompt and SFT | [Baseline](gsm8k/E0_E1_SFT.md#e0--development-baseline), [SFT](gsm8k/E0_E1_SFT.md#e1--completion-only-supervised-fine-tuning) |
| E2 and E3, DPO and short GRPO | [DPO](gsm8k/E2_E3_DPO_GRPO.md#training-objective), [GRPO](gsm8k/E2_E3_DPO_GRPO.md#reproduction) |
| E4 to E6, sampling | [E4](gsm8k/E4_E6_SAMPLING.md#frozen-policy-experiment), [E5](gsm8k/E4_E6_SAMPLING.md#e5-results), [E6](gsm8k/E4_E6_SAMPLING.md#reproduce-e6) |
| E7 to E9, the overnight run | [Overnight run](gsm8k/E7_E9_RESULTS.md#reproduce-the-overnight-run) |
| E10 | [Modal, or Colab](gsm8k/E10_PLAN.md#run-it) |
| Official GSM8K test | [As it was run](gsm8k/OFFICIAL_TEST_PLAN.md#run-it) |
| E11 | [Analysis](gsm8k/E11_ANALYSIS.md#reproduce) |
| E12 | [Run](calculator/E12_PLAN.md#run-it), [report](calculator/E12_RESULTS.md#reproduce), [diagnosis](calculator/E12_DIAGNOSIS.md#reproduce) |
| E13 | [Runner on Kaggle](sql-generated/E13_RUNNER.md) |
| E14 | [Run](sql-generated/E14_PLAN.md#running-it), [report](sql-generated/E14_RESULTS.md#reproduce) |
| Main SQL experiment | [Runs](sql-spider/SQL_MAIN_RUN.md), [untrained references](sql-spider/SQL_BASELINES.md#commands), [Spider data](sql-spider/SPIDER_CHECK.md#source-license-reproduction) |
| Optimizer benchmark | [Benchmark](gsm8k/BENCHMARK.md#run-the-benchmark) |

## Older checkouts

Until commit `739e8b1` all files were in the root of the repository. In a checkout of that commit or an older one, use the commands without `src/`, `gsm8k/`, `reports/` and `tests.`. This also holds for the frozen checkouts of experiments that have started.

Experiments record the hashes of their code and plan. The hashes cover names and contents, not folders. No hashed file of E10, the official test, E12, E13, E14 or the main SQL experiment changed in the move, so the current code still passes their checks. One default did change: `e14_run.py` looks for `.models` next to itself, which is now `src/`. Pass `--inputs` with the folder that holds `.models`, as in the [E14 plan](sql-generated/E14_PLAN.md#running-it). The recorded E7 to E9 run never matched later code: `night_worker.py` and `run_night.py` had changed before the move.

## The published GSM8K adapters and the overnight runner

The two GSM8K adapters alone cannot pass `inputs()` in `night_worker.py`. It checks the weights, config and `progress.json` of all five SFT checkpoints, plus `results/sft/training.json` and `results/gsm8k-v3/manifest.json`. The published configs also name the Hugging Face base model instead of a local folder, so their hashes differ from the ones in the recorded plan.

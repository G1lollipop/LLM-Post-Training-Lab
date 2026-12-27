# LLM Post-Training Lab | Overnight handoff

> Archived instructions. E7–E9 finished in run `20261218T0610Z`. See the [results](../gsm8k/OVERNIGHT.md) and [current plan](../../ROADMAP.md). This document describes the original launch only.

Prepared 2026-12-18 after commit `4c1695a` on `main`. E1–E6 are complete. **E7–E9 are proposed work. No overnight job was launched by this handoff.** The kickoff prompt in the new session authorizes execution. Read current Git status and any later run logs before starting or resuming.

## Goal and operating boundaries

The owner is learning post-training through controlled experiments for a résumé project. Communicate in Chinese and write code, reports and shared documentation in English. Explain the research question, mechanism, evidence and limitations. Preserve negative results. Agentic RL is a later phase.

- Use the existing Windows laptop GPU only. No Modal, paid services, uploads, Git commits or pushes. Do not change power settings or install system software. Preserve all existing work and results.
- Target 6 hours, with an 8-hour hard ceiling from the new session's kickoff, including implementation, training and evaluation. Record start and deadline in UTC immediately. Reuse the original deadline on resume. Finish early if the planned work is complete. Reserve at least 30 minutes for verification and reporting. Prioritize a complete E7 and a measured E8 over partial E9 runs.
- Do not read, download or tune against the official GSM8K test split. Never train on any of the 256 development questions. Preserve both slices and the existing scorer. Do not train on model outputs from development evaluation.
- Run one CUDA job at a time. Use bounded retries, durable logs, separate output directories and a wall-clock guard in the runner. Do not rely on the chat staying open. Do not promise survival across sleep, logout, sandbox shutdown or a killed process. If a permission or runtime limit blocks a step, record it and continue independent safe work.

## Verified starting point

Workspace: `D:\Workspace\LLM-Post-Training-Lab`. Local RTX 5060 Laptop GPU, 8 GB. Python 3.12 virtual environment, CUDA PyTorch 2.11.0+cu128, Transformers 5.27.1, PEFT 0.22.0, TRL 1.20.0. The training code uses PyTorch and PEFT directly. The model is the original post-trained Qwen3.5-0.8B text path, not the Base variant. Use BF16, SDPA, `use_kernels=False`, local-only loading and the existing chat template.

```powershell
git status --short --branch
git log -1 --oneline
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
nvidia-smi --query-gpu=name,memory.free --format=csv
.\.venv\Scripts\python.exe -m unittest -q
```

The last verified suite had 55 tests. Check disk space and competing GPU jobs. At handoff, the model shard in `.models/Qwen3.5-0.8B`, `.data/gsm8k/train.jsonl`, and the five adapter weight files under `results/sft/{100,500,1000,3000,7217}` matched the SHA-256 values in `sft_results.json`. Recheck before use. These folders, the virtual environment and raw output logs are Git-ignored. A new window must open this same local workspace.

Read the relevant sections of `README.md` and the tracked aggregate JSONs. Use `evaluate_gsm8k.py`, `gsm8k_metrics.py`, `train_gsm8k.py`, `preference_data.py`, `train_grpo.py`, `run_e6.py` and their report/test counterparts as references. Keep earlier defaults and reproductions working. The current `source()` and `load_policy()` are tied to SFT-3000 and a 128-question pool. The current GRPO trainer saves final adapters, lacks optimizer/RNG resume, and computes detached KL for diagnostics only.

## Evidence and data boundaries

- `load_training_examples(DESTINATION)` verifies the pinned 7,473-row train file. `select_dev_holdout` reserves 256 by SHA-256 of UTF-8 `42:` plus the question. `training_pool` sorts the other 7,217 by SHA-256 of `sft:42:` plus the question. Check exact IDs against `results/sft/training.json` and `results/gsm8k-v3/manifest.json`.
- E0.3 protocol: v3, thinking disabled, greedy, 384 new tokens, batch 32, strict standalone final line `#### number`. Primary dev IDs 065–256 use `--offset 64 --limit 192`. Secondary IDs 001–064 use `--limit 64`. Both have already been evaluated. Use paired per-question gains/losses and exact McNemar via existing helpers. Keep slices separate. Treat further comparisons as exploratory.
- E1: one nested SFT pass. Original scored 66/192. SFT-3000 and SFT-7217 both scored 86/192. E2: 65 DPO pairs, 86/192. E3: eight GRPO steps, 83/192. E2–E6 candidate pool was training positions 3,001–3,128. SFT-7217 saw all of those during SFT.
- E4–E5 measured frozen-policy reward coverage. E6 used 64 questions × four responses per arm, four updates each. Random/history/history with 25% exploration produced 33/35/41 mixed groups but scored 84/84/85 out of 192. More mixed groups did not yield a consistent accuracy gain. One seed and few steps limit inference. See `e6_results.json`.

## Execution plan for the next session

### 0. Make unattended execution reliable

Implement and test a local sequential runner before the long jobs. Use a new directory under `results/overnight/<run-id>/` with a frozen plan, exact commands, software and checkpoint hashes, question hashes, seeds, logs, machine-readable status and a final summary. Make the latest run discoverable from the workspace. Check the remaining budget before each work unit using measured throughput. Log failures and skips explicitly.

For E8/E9, checkpoint atomically at optimizer-step boundaries. Include adapter weights, optimizer and scheduler state if used, next question cursor, completed step, configuration, sampler state and Python/NumPy if used, Torch CPU and CUDA RNG states. Keep the last good restart point and evaluation milestones. Smoke-test interruption and recovery, including no repeated or skipped questions. Existing adapter-only files are not full restart checkpoints. On OOM, reduce microbatch size without silently changing G, effective batch size or generation cap. Record any change and stop a failing arm if retries are exhausted. Stop on nonfinite updates. Never overwrite earlier experiments.

### E7. Cold-start diagnostic, inference only

Compare original, SFT-100, SFT-500, SFT-1000, SFT-3000 and SFT-7217 on the **same first 64 dev questions** as a diagnostic only. This avoids direct SFT exposure even for SFT-7217. The slice is already reused and must remain excluded from all updates and training-data generation. Do not use sampled answers from these questions as training examples. Keep the other 192 for checkpoint comparisons. Freeze E8 settings in advance.

Use seed 42, v3, thinking off, G=4, temperature 0.8, top-p 1, top-k 0, 256 new tokens and 16 prompts per batch if feasible. Apply E3's binary reward only to EOS-terminated, strictly correct responses. Measure per-model mean reward, all-zero/all-one/mixed group counts, zero-variance rate, valid format, truncation, completion length, entropy in nats, time, tokens and peak memory. Use the same probability convention across models. Report sampled metrics separately from greedy accuracy. Verify all six checkpoints and identical prompt hashes.

### E8. Extended GRPO, main training experiment

Start from **SFT-3000**, with the same frozen SFT-3000 reference. Use random sampling without replacement from `training_pool(examples)[3128:]`, seed 42. This excludes the SFT-3000 prefix, E2–E6 pool and all dev rows. Persist the ordered selection before training. Target 64 updates of 16 prompts × G=4 (1,024 distinct questions, 4,096 completions). If time is tight, use the largest affordable completed milestone and explain the deviation.

Keep E3 settings: temperature 0.8, top-p 1, top-k 0, 256-token cap, LR 1e-5, beta 0, LoRA r=8, binary outcome reward, one update per fresh batch. Track token-weighted entropy and forward KL, gradient norms, mixed-group coverage, rewards, lengths, truncation, throughput and VRAM. Distinguish zero-gradient batches from optimizer steps. Save milestones at 8/16/32/64. Prioritize paired greedy evaluation of step 32 and the final checkpoint on dev-192 against SFT-3000. Add dev-64 and intermediate evaluations as time permits. Do not select winners on the official test.

### E9. KL ablation if enough time remains

Use independent restarts from SFT-3000 with identical question order, seed, update count and evaluation protocol. Reuse the matching E8 beta=0 checkpoint as control. Aim for 16 updates per arm. Prioritize beta 0.01, then 0.04, then 0.001. Launch only arms with enough time for scoring and verification. Holding the optimizer budget fixed does not fix generated token counts.

Implement an actual differentiable KL penalty. The logged E3 KL is computed under no-grad and cannot be added as a training signal. State the estimator, direction and token normalization. Test gradients against a small independent reference, confirm beta=0 parity, and keep the reference frozen. Verify that KL-only gradients on uniform groups are handled consistently. Report partial results honestly.

### Completion and morning report

Estimate from E6's roughly 70 seconds per update and earlier evaluations taking several minutes per checkpoint, then recalibrate using live timings. Monitor until the queue finishes or the agreed deadline is reached. Do not stop after merely launching it. Re-run tests and audits, check train/dev disjointness, adapter hashes, paired prompts and score denominators. Preserve failures and negative results. Write an English experiment report with aggregate JSON and learning curves, update README with reproducible commands and limitations, and provide a Chinese morning summary with completed/skipped tasks, evidence, paths, remaining time or blockers and the exact restart command if needed. Keep raw predictions, weights and logs local. Suggest a commit message without committing.

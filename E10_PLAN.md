# E10 | Does the 64-step GRPO gain replicate?

Fixed on 21 December 2026, before any E10 run. [`e10_plan.json`](e10_plan.json) holds the same choices in machine-readable form. The code checks its hash, so changing the plan after a run starts makes that run unusable.

**Question.** E8 took SFT-3000 from 86 to 93 of 192 with 64 GRPO updates (p = .248, one training run). Does the same recipe beat SFT-3000 on average across new training seeds, on questions no compared model has used?

| Choice | Value |
|---|---|
| Training seeds | 43, 44, 45, 46, 47. Question selection stays at seed 42, so every run sees the E8 questions in the E8 order |
| Scored checkpoint | Step 64 only |
| Reference | SFT-3000, scored again in the same environment |
| Primary set | 2,048 fresh questions (`fresh` in [`e10_ids.json`](e10_ids.json)) |
| Secondary sets | The old 192 and 64 development questions, for comparison with E8 |
| Success | The 95% interval for the mean accuracy change on the primary set lies above zero |

## Primary set

The compared models are SFT-3000 and GRPO runs that start from it. Of the 7,473 GSM8K train rows, this comparison has already used:

| Used by | Rows |
|---|---:|
| Development questions | 256 |
| SFT-3000 training, positions 1-3,000 of the training order | 3,000 |
| Sampling and training in E2-E6, positions 3,001-3,128 | 128 |
| E8 training, repeated in E10 | 1,024 |
| **Never used by a compared model** | **3,065** |

I removed 12 of the 3,065 because they closely reword a used question (word-trigram Jaccard similarity of at least 0.5, ignoring numbers). The rest are sorted by the SHA-256 of `e10:42:` plus the question. The first 2,048 are the primary set. The other 1,005 stay unused for a later experiment.

I checked this by ID against the local records: the E1 training order, the E8 plan, all 64 E8 rollout files and every other JSON file under `results/`. A primary question appears in only one of them, the full E1 training order, always after position 3,128. A CI test checks that the committed ID lists do not overlap and that the E8 and development lists match the hashes published in [`night_results.json`](night_results.json).

Two limits remain. SFT-7217 trained on these rows, so it must never be scored on them. The base model may have seen GSM8K during pretraining, which affects both sides of the comparison. The official test split stays unread.

## Decision rule

For each question, take the change in correctness from SFT-3000, averaged over the five runs. The estimate is the mean of these changes. Its standard error combines two sources:

- **Questions:** the variance of the averaged change across questions, divided by 2,048
- **Training seeds:** the variance of the five per-run changes, divided by 5

The 95% interval uses a t distribution with Satterthwaite degrees of freedom. `analyze` in [`e10_stats.py`](e10_stats.py) computes it. The verdict follows from the interval alone:

| Interval | Verdict |
|---|---|
| Entirely above 0 | Replicated |
| Entirely below 0 | Worse than SFT-3000 |
| Includes 0, upper end below +2 points | A useful gain is ruled out |
| Anything else | Inconclusive |

Two points is my choice for the smallest gain worth the extra training. The verdict covers this recipe and this one SFT-3000 checkpoint. The secondary sets, McNemar tests and individual seeds are descriptive and cannot change it.

### Error rates

`python e10_stats.py` simulates the rule. [`e10_simulation.json`](e10_simulation.json) has every scenario.

| True mean gain | Spread between seeds (SD) | Chance of "replicated" |
|---:|---:|---:|
| 0 | 0 to 2 points | 1.6% to 2.6% |
| +1 point | 1 point | 20% |
| +2 points | 1 point | 62% |
| +2 points | 2 points | 34% |
| +3 points | 1 point | 94% |
| +3.65 points (the E8 result) | 1 point | 99% |
| +3.65 points | 2 points | 79% |

With no true effect, the earlier ROADMAP rule (two of three runs above SFT and a mean above it, on 192 questions) passes 41% to 43% of the time in this simulation. An earlier estimate was 32% to 38%. Either is too high.

Five seeds is a compromise. For a true gain of +2 points, three seeds would detect it 47% of the time and eight seeds 74%. With five seeds and 1,024 questions it would be 43%.

**Assumptions.** A run changes the outcome of 14% of questions relative to SFT-3000, as E8 step 64 did (27 of 192). Two runs disagree with each other on 12%, close to the 10% to 15% seen between most E8 and E9 checkpoints. The spread between seeds is unknown, because no 64-step run has been repeated, so the table varies it. SFT-3000 accuracy is 45%. A small true gain could easily be missed, and that would be reported as inconclusive.

## Reporting

[`e10_report.py`](e10_report.py) reports, for SFT-3000 and each run on each set:

- correct answers, gains and losses
- valid final lines and answers cut off at the 384-token cap
- total and mean tokens, and correct answers per 1,000 tokens

It also reports training cost, reward signal and peak memory. If accuracy improves but answers get longer or more are cut off, the summary must say so next to the accuracy result.

**No early looks.** Jobs log timing only, and the report refuses to run until all six jobs finish. Every planned seed is reported. A job that fails is resumed with the same seed, never replaced by another seed. If a seed cannot finish, E10 is reported as incomplete, with no verdict.

**If it does not replicate,** the README and experiment log will say so in the main results, with all five seeds and the interval. The 93 of 192 will be described as a result that did not hold up in new runs, SFT-3000 stays the default model, and no extra seeds, checkpoints or subsets will be added to rescue the claim. An inconclusive result will be called inconclusive, not a partial success.

## Differences from E8

The update, rollout, reward and checkpoint code is imported unchanged from the E8 files.

| Part | E8 | E10 |
|---|---|---|
| Random seeds | 42 for selection and generation | 42 for selection, 43-47 for training |
| Machine | Windows, RTX 5060 Laptop | Linux, one Modal A10 per job |
| PyTorch | 2.11.0+cu128 for Windows | 2.11.0+cu128 for Linux. The Transformers, PEFT and NumPy versions are the same |
| Out of memory | Retry with a smaller microbatch (never needed) | Fail. The microbatch stays at 8 |
| Time limit | Eight-hour window | Time cap per job, kept across restarts |
| Saved states | All 64 | The last two and steps 8, 16, 32 and 64 |
| Scored steps | 8, 16, 32 and 64 | 64 only |
| Evaluation | 192 and 64 questions in batches of 32 | The same, plus 2,048 fresh questions in batches of 64 |
| Evaluation process | One per set | One for all three sets, resumable by batch |

Training still restarts in a new process at steps 8, 16 and 32. Even seed 42 would not reproduce E8 exactly on another GPU.

## Cost and time

**Measured locally:** 5,244 s for 64 updates, 58.7 s to sample one batch of 64 sequences for 256 tokens, and 505 s plus 193 s to score the 192 and 64 questions.

**Assumed:** cloud GPUs run at the local speed, a batch of 64 answers always runs to 384 tokens, and each process start takes 25 s. That gives 2.5 h per seed, 1.0 h for SFT-3000, 13.3 GPU hours in total and 17 minutes for the smoke run. With two jobs at once, the full run takes about 7.5 hours.

Prices are from [modal.com/pricing](https://modal.com/pricing) on 21 December 2026 and include 2 CPU cores and 8 GiB of memory.

| GPU | Per hour | Smoke run | Full run | Full run at half the local speed |
|---|---:|---:|---:|---:|
| L4 | $0.90 | $0.25 | $12 | $24 |
| **A10** | **$1.15** | **$0.32** | **$15** | **$31** |
| L40S | $2.15 | $0.60 | $29 | $57 |
| A100, 40 GB | $2.35 | $0.65 | $31 | $63 |

I chose the A10. It has native BF16 and 24 GB of memory, against a local training peak of 5.2 GB. Generation at these batch sizes is probably limited by per-token overhead, so a larger GPU may not be much faster. None of these cloud speeds has been measured.

### Spending limits

- At most two GPU jobs run at once, and each container handles one job.
- Time caps are 5 h per seed, 2 h for SFT-3000 and 45 min for the smoke run. A ledger beside the results counts time across restarts and allows four attempts.
- If every limit is reached, compute costs $40.50 for the full run and $1.85 for the smoke run. Nothing starts unless `--approve-usd` covers that ceiling. A new `--run-id` starts a new ledger, so it needs a new approval.
- Image builds and the CPU download step are not in the ceiling. They should cost well under a dollar.
- These limits are in our code. Set a [workspace budget](https://modal.com/docs/guide/budgets) in the Modal dashboard as an independent stop.

## Run it

Each run needs the owner's approval first. Modal requires a payment method for GPU use. Use the main checkout, which has the SFT-3000 adapter under `results/`. `uvx` comes with uv and runs the pinned Modal client without changing the project environment.

**Uploaded to your private Modal workspace:** three files from `results/sft/3000/` (`adapter_model.safetensors`, `adapter_config.json` and `progress.json`, 22 MB), 13 Python files from the repository, `e10_plan.json`, `e10_ids.json` and `e10_requirements.txt`. The ID file holds question hashes, not text. Modal downloads the public model and train file itself. No predictions, logs or other adapters are uploaded.

### Smoke run

It trains two updates with seed 9001 across a process restart, then scores the 64 old development questions and 128 old training candidates. It never touches the primary set.

```powershell
# 1. Sign in (opens a browser), then set a workspace budget in the dashboard.
uvx --python 3.12 modal@1.7.1 setup

# 2. Upload the adapter to a private volume.
uvx --python 3.12 modal@1.7.1 volume create --version 2 llm-lab-e10-inputs
foreach ($file in 'adapter_model.safetensors', 'adapter_config.json', 'progress.json') {
    uvx --python 3.12 modal@1.7.1 volume put llm-lab-e10-inputs "results/sft/3000/$file" "/results/sft/3000/$file"
}

# 3. Download and verify the model and data on a CPU container.
uvx --python 3.12 modal@1.7.1 run e10_modal.py::prepare

# 4. Start the smoke run.
uvx --python 3.12 modal@1.7.1 run --detach e10_modal.py::main --stage smoke --run-id smoke-1 --approve-usd 1.86

# 5. Fetch the results.
uvx --python 3.12 modal@1.7.1 volume get llm-lab-e10-runs smoke-1 results/e10-smoke
```

Before approving the full run, compare `seconds` in `train/metrics.json` and `eval/timing/batch-*.json` with the local figures above. If the projected time exceeds 80% of a cap, stop and revise the plan before any full job starts.

### Full run

```powershell
uvx --python 3.12 modal@1.7.1 run --detach e10_modal.py::main --stage full --run-id e10-1 --approve-usd 40.51
uvx --python 3.12 modal@1.7.1 volume get llm-lab-e10-runs e10-1 results/e10-1
.\.venv\Scripts\python.exe e10_report.py results/e10-1 --output e10_results.json
```

Repeat the first command with the same `--run-id` to resume. Finished parts are skipped. Do not edit the plan or the code between jobs.

### Colab fallback

The training core does not import Modal. On a Linux GPU with native BF16 (L4 or A100, not T4) and Python 3.12, install `e10_requirements.txt` with `uv pip install --index-strategy unsafe-best-match`. Place the model, train file and adapter at the paths used in the [README](README.md#install), with the run directory on persistent storage, then run:

```bash
python e10_job.py --run /content/drive/MyDrive/e10-1 --job sft
python e10_job.py --run /content/drive/MyDrive/e10-1 --job seed-43   # then 44 to 47
```

All six jobs must use one platform and one GPU type. The report rejects a mixture.

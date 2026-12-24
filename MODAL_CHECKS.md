# Two small checks on Modal | Speed, and Qwen3.5-4B

Written on 24 December 2026. **Prepared only. Nothing has run on Modal, and every step needs the owner's yes.** Both can run while E13 trains on Kaggle: they use no Kaggle quota, and they add new files only.

| Part | Question | Where |
|---|---|---|
| A, `speed` | Are the fast update and the shared-prompt sampler of [`sql_shared.py`](sql_shared.py) correct and fast enough on T4s? | Modal, two T4s in one container |
| B, `4b` | Does Qwen3.5-4B fit on an A10 in bfloat16, and can it learn the SQL tasks? | Modal, one A10 at a time |

## A. Speed

[`shared_check.py`](shared_check.py) runs unchanged: the same bundle that it builds for Kaggle, with the same steps, seed, limits, float32 and verdict rules. Only the place differs:

- The pinned packages are already in the image, and the pinned 2B model is on a volume. So `e13_kernel.install` is replaced by a link to that model.
- The results go to a volume, saved about every 30 seconds.
- Of the package lock, only the versions of `torch`, `transformers`, `peft`, `accelerate`, `tokenizers`, `safetensors` and `numpy` are checked. `e13_kernel.install` compares the whole list.
- The time budget is the one of `shared_check.py`, or less if the time cap has less left.

Each T4 takes one arm, as on Kaggle. Both are in one container, because the arms share the sampled answers.

**It cannot be continued halfway.** A finished verdict is saved, and a repeated command only returns it. An attempt that measured nothing, for example because the start failed, can be repeated within the same time cap. It needs at least 3,000 s of that cap, so this works after an early failure only. A run that stopped after a warm-up had finished keeps its partial events on the volume, and the code refuses another attempt on the same run ID. A new one needs a new run ID and a new approval. Events of the last 30 seconds before a lost container may not be saved, and then a repeat is allowed.

**Kaggle and Modal are not the same machine.** A pass here is evidence about the T4 and the code. It does not measure Kaggle's speed, and the usable card memory can differ a little, which matters for the limit of 0.5 GiB free.

## B. Qwen3.5-4B

**One seed. This is a feasibility check. It is no evidence that 4B is better than 2B.**

The phases of the [SQL probe](SQL_PROBE.md) run unchanged, with 4B instead of 2B. Seed 9001, bfloat16, the same task file, the same recipes and the same gate: at least **25% of the development tasks with mixed samples**.

| Job | What it runs | What it gives |
|---|---|---|
| `fit` | 3 warm-up updates. Then sampling 64 answers and one update with every answer at the cap. Then 3 online `grpo` updates | Peak memory, seconds per update, projected time of `learnable` |
| `learnable-4b` | 16 warm-up updates, then 1 greedy and 8 sampled answers on the 164 development tasks | The gate |

- `learnable-4b` starts only if 4B fits and its projected time is within the cap.
- **Not fitting is a result.** A memory error is saved with the phase, and the job is finished. A repeat does not pay for it again. The same holds for a phase that is killed from outside, which is saved as a host memory error.
- **Host memory: at most 24 GiB.** The weight files have 8.7 GiB, so this leaves room for two copies. It is not measured. If Modal stops the whole container instead of the phase, nothing is saved, and a repeat pays again, within the hard stop.
- The update at the cap starts with the AdamW state already allocated, as every later update does.
- Finished phases, updates and evaluation batches are skipped when a command is repeated.
- The probe also ran 3 `positive` updates in `fit`. They are left out here, to save money.

**The model is pinned** in [`check_4b.json`](check_4b.json): revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` of `Qwen/Qwen3.5-4B`, with a SHA-256 for every file that is used. Its chat template differs from that of 2B, but gives the same prompt for all 1,544 tasks of the task file.

### 2B for comparison: not run again

The probe already has a complete 2B result on the same GPU type, with the same plan, tasks, seed and recipes. `sql_probe.py` and `sql_train.py` have changed since, by adding the choice of update method and number format, and checks for E13. The defaults that the probe uses compute the same.

| 2B, A10, bfloat16 | |
|---|---:|
| Peak allocated, sampling 64 answers at the cap | 6.91 GiB |
| Peak allocated, one update at the cap (old update, micro-batches of 16) | 6.57 GiB |
| Seconds, that sampling / that update | 13.0 / 22.0 |
| Seconds per warm-up update / per online `grpo` update | 3.0 / 22.5 |
| Development tasks with mixed samples: all / new structures / seen structures | 60% / 50% / 68% |
| Greedy right: all / new / seen | 80% / 72% / 87% |

The 4B reports repeat these numbers under `reference_2b`.

Two limits of this comparison:

- The 2B update was measured before its AdamW state existed, so its peak of 6.57 GiB is a little low: two values for each of the 8.4 million LoRA parameters are missing.
- The update at the cap uses the longest prompt of the online tasks. A development prompt in `dev_seen` is about 5 tokens longer. It is only used without gradients, which needs far less memory.

## Cost and time

Prices from [modal.com/pricing](https://modal.com/pricing) on 24 December 2026, per second: T4 $0.000150, A10 $0.000275, CPU core $0.0000131, GiB of memory $0.00000222. No region is selected and nothing is non-preemptible, so no multiplier applies. Volumes are free up to 1 TiB a month.

| Job | Resources | Expected time | Expected cost | Time cap, all attempts | **Hard stop** |
|---|---|---:|---:|---:|---:|
| A `prepare` | CPU | 5 min | $0.02 | 30 min | **$0.30** |
| A `speed` | 2 x T4 | 40 min | $0.87 | 60 min | **$1.78** |
| B `prepare` | CPU | 8 min | $0.02 | 45 min | **$0.38** |
| B `fit` | A10 | 10 min | $0.19 | 25 min | **$0.91** |
| B `learnable-4b` | A10 | 15 min | $0.29 | 30 min | **$1.03** |
| **A** | | **45 min** | **$0.89** | | **$2.07** |
| **B** | | **33 min** | **$0.50** | | **$2.32** |
| **A and B** | | | **$1.39** | | **$4.40** |

- **The times are estimates, not measurements.** A uses the estimate of `shared_check.py` for Kaggle. B assumes about twice the 2B times of the probe.
- A hard stop bills CPU and memory at their upper limits, and adds two start-ups of 120 s and 60 s of slack for every attempt: A 2 attempts, B 3.
- **In code:** nothing starts unless `--approve-usd` is above the hard stop of that job. All hard stops together, plus $0.50, must be at most $5. A ledger counts time over all attempts, every function has a timeout, retries are off, and each attempt is claimed once, as in the probe.
- **Not in the hard stops, at most $0.50 by this estimate:** traffic for fetching results (under 1 GiB, $0.04), building the image ($0.05 allowed), and up to 8 container starts that do no work, at most $0.05 each. Such a start comes from repeating a finished command or from an extra restart by Modal. **So do not repeat commands more than needed.** With the hard stops this is $4.90.
- The $0.50 is not enforced: no code can count these. A [workspace budget](https://modal.com/docs/guide/budgets) would be an independent stop, but it counts and stops everything in the workspace, including the owner's other apps.
- A new run ID in a plan file starts new ledgers. That needs a new approval.

## Commands

From a clean checkout of the merged commit, one at a time. Run each GPU job only after the step before it has finished. **Every `modal` command below needs the owner's yes.**

```powershell
# Free. Prints estimates and hard stops, without contacting Modal.
.\.venv\Scripts\python.exe modal_checks.py

# Free, for B only. Builds the task file on this computer in about two minutes.
.\.venv\Scripts\python.exe sql_probe.py --build results/sql-probe/tasks.json

# A. Speed
uvx --python 3.12 modal@1.7.1 run modal_checks_app.py::main --part speed --job prepare --approve-usd 0.31
uvx --python 3.12 modal@1.7.1 run --detach modal_checks_app.py::main --part speed --job speed --approve-usd 1.79
uvx --python 3.12 modal@1.7.1 volume get llm-lab-checks-runs modal-speed-1/speed results/modal-checks/speed

# B. 4B. Read the fit report before approving learnable-4b.
uvx --python 3.12 modal@1.7.1 run modal_checks_app.py::main --part 4b --job prepare --approve-usd 0.39
uvx --python 3.12 modal@1.7.1 run --detach modal_checks_app.py::main --part 4b --job fit --approve-usd 0.92
uvx --python 3.12 modal@1.7.1 volume get llm-lab-checks-runs modal-4b-1/fit/report.json results/modal-checks/4b-fit.json
uvx --python 3.12 modal@1.7.1 run --detach modal_checks_app.py::main --part 4b --job learnable-4b --approve-usd 1.04
uvx --python 3.12 modal@1.7.1 volume get llm-lab-checks-runs modal-4b-1 results/modal-checks/4b
```

Building the `speed` job runs the task generator on this computer for about a minute. Only the bundle of `shared_check.py` is sent: 80 practice tasks and the warm-up prompts.

**Uploaded to the private Modal workspace:** for A that bundle, for B the task file of the probe (warm-up, practice and development sets), and the Python files of both. **Never** a final set, the official GSM8K test or the task generator.

**Modal names:** app `llm-lab-checks`, volumes `llm-lab-checks-inputs` and `llm-lab-checks-runs`, Dict `llm-lab-checks-claims`. They are new, and nothing else in the account is touched.

## Not verified

- Nothing has run on Modal: not the image, the downloads, two T4s in one container, the model link, or the device name `Tesla T4` that the check requires.
- Every 4B figure for memory, time and learning.
- That the old 2B code and the current code give the same numbers. It follows from reading the changes, not from a new run.
- CPU tests use a tiny random model. They do not show anything about memory or speed.

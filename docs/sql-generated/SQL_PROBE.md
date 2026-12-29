# SQL probe | Can the models learn from practice, and what will it cost?

> **The probe has run.** It has no report of its own. The numbers of 2B are in [MODAL_CHECKS.md](MODAL_CHECKS.md#2b-for-comparison-not-run-again), and the [E13 plan](E13_PLAN.md#the-ceiling) uses them. The text below is unchanged from before the run.

This is a plan for a small cloud probe, not for the experiment. Nothing has run on a GPU yet. The owner approves each stage separately.

The later experiment asks: when only the final answer can be checked, is online GRPO worth more than learning only from the correct samples? The probe answers two questions first.

| Stage | Model | What it runs | What it decides |
|---|---|---|---|
| `fit` | 2B | 3 warm-up updates, then 3 online updates per arm, on the longest training examples, ranked by tokens: prompt plus query for the warm-up, prompt for online. Then sampling 64 answers and one update with every answer at the token cap, to find the memory peak | Whether 2B fits, seconds per update, projected cost of `learnable` and of a 5-seed run |
| `learnable` | 0.8B and 2B | 16 warm-up updates, then 1 greedy and 8 sampled answers for each of the 164 development tasks | Which model, if any, has enough tasks with both right and wrong samples |

**Gate, already agreed:** at least 25% of the development tasks have mixed samples, spread over several structures. "Several" is not yet a number. The code uses at least 10 of 58 structures as a proposal.

`learnable` gives one flag per model: `pass on the total`, `mixed in too few structures`, `too easy` or `too hard`. The flag uses all development tasks together, so **a pass says nothing about new and seen structures separately**. The same numbers are also reported for the 72 tasks with new structures (`dev_new`) and the 92 with training structures on new schemas (`dev_seen`), and for each structure. If either kind is below 25% on its own, the report adds a plain warning, also when the total passes. The report also shows greedy success, always right and always wrong, and how many rewarded answers fail on the hidden databases. If both models pass, the choice between them stays with the owner. It refuses to start until `fit` has finished with a projection that fits the time cap of each model and of both together. The projection uses 2B times for both models, so it is cautious for 0.8B.

## The two arms

Both arms use one training loop ([`sql_train.py`](../../src/sql_train.py)). Start, tasks, order, sampling, updates, optimiser and learning rate are the same. Only `weights()` differs. For 8 samples:

| Correct samples | `grpo`: correct / wrong, in total | `positive`: correct / wrong, in total |
|---:|---:|---:|
| 0 | 0 / 0 | 0 / 0 |
| 1 or 7 | +2.47 / -2.47 | 8 / 0 |
| 2 or 6 | +3.24 / -3.24 | 8 / 0 |
| 4 | +3.74 / -3.74 | 8 / 0 |
| 8 | 0 / 0 | 8 / 0 |

With the total of 8, `positive` minimises the temperature-scaled negative log-likelihood (temperature 0.8) of the correct samples. It is averaged over the tokens of each answer, then over the correct answers of a question. A question without a correct answer contributes zero.

**Pairing.** Runs are paired by seed and tasks. Every update has its own random seed, so update 1 has identical samples in both arms. After that the weights differ, so the samples differ too.

### Effective step size

The arms can move the model by different amounts at the same learning rate. The code measures this and does not correct it.

- **Size of the weights matters little.** AdamW divides the gradient by its own running size, so a constant factor nearly cancels. The first step should be about equally large in both arms.
- **Consistency matters more.** `positive` also learns from questions with only correct samples, and it never pushes an answer down. If its gradients point the same way more often, it moves further. This is an expectation, not a measurement.
- **Updates without a mixed question.** `grpo` skips them completely. `positive` skips only updates without any correct answer.
- **Clipping at 1** was never active in the earlier GRPO runs that I checked (largest gradient norm 0.59 in E10 seeds 43 and 44 and in E12). It could be active for `positive`.

Recorded for every update: positive and negative weight sums, gradient norm before clipping, `step_norm` (real parameter change), `moved` (distance from the start), KL from the start, mixed, all-correct and all-wrong questions, tokens, and time for sampling, scoring and training.

**Options for the later plan:** (a) keep one learning rate and report the difference, (b) tune the learning rate of each arm on development tasks with equal effort, (c) scale one arm to the step size of the other. Option (c) changes the method itself. I suggest (b), because a difference in tuning would otherwise look like a difference between methods. It costs extra runs.

## Settings

| Setting | Warm-up | Online |
|---|---|---|
| Tasks per update | 16 | 8, with 8 samples each |
| Learning rate | 1e-4 | 1e-5 |
| Updates in the probe | 3 in `fit`, 16 in `learnable` | 3 per arm |
| Other | LoRA rank 8, AdamW, clip 1 | The same, temperature 0.8, at most 160 tokens |

- Seed 9001 is only for the probe. Thinking is off. Model revisions and file hashes are in [`sql_probe.json`](../../src/sql_probe.json).
- The longest prompt has 246 tokens and the longest correct query 88, so the cap of 160 leaves room.
- **Development tasks only.** The tasks are built on the owner's computer, and the cloud gets only a file with the warm-up, practice and development sets. The code that can make the final tasks is never uploaded. A test runs the uploaded files without it.
- **Checks on the task file.** `sql_score.load_file` compares the file with the hash in the plan, and every set with its own saved hash in `sql_tasks.json`. It refuses final sets by name, and a relabelled final set fails the hash. Only tasks that pass can be scored, and only unchanged. Tests cover each case.

## Cost

Prices from [modal.com/pricing](https://modal.com/pricing) on 22 December 2026: A10 $0.000275 and L4 $0.000206 per second, plus $0.0000131 per CPU core and $0.00000222 per GiB of memory. With 2 cores and 8 GiB that is $1.15 per hour for the A10 and $0.90 for the L4. The T4 is cheaper but has no native bf16, so the L4 is the cheapest other choice.

| Job | A10 time | A10 cost | L4 time | L4 cost | Hard stop, A10 |
|---|---:|---:|---:|---:|---:|
| `prepare` (CPU) | 5 min | $0.01 | 5 min | $0.01 | $0.32 |
| `fit` | 10 min | $0.20 | 14 min | $0.21 | $0.87 |
| `learnable-0.8b` | 5 min | $0.10 | 8 min | $0.11 | $0.76 |
| `learnable-2b` | 10 min | $0.18 | 14 min | $0.21 | $0.98 |
| **All, with `prepare`** | **30 min** | **$0.49** | **41 min** | **$0.55** | **$2.93** |

**These are estimates, not measurements.** Assumptions, in seconds on the A10:

| Item | 0.8B | 2B |
|---|---:|---:|
| Container start and file checks | 23 | 35 |
| Start of each process, with model load | 30 | 45 |
| One warm-up update | 4 | 10 |
| One online update | not run | 50 |
| 64 answers, sampled and scored | 7 | 12 |

- An E10 update on an A10 (0.8B, 64 longer answers) took 29 s, of which 16 s was sampling. SQL answers are shorter. 2B has about three times as much computation in its layers, which I assume makes training up to three times slower.
- **No fast kernels.** The optional packages `flash-linear-attention` and `causal-conv1d` are not installed, as in E10. The linear attention layers use the slower PyTorch fallback, and the estimates assume that.
- Sampling computes logits only for the last position of the prompt. For the whole prompt they would need about 7 GiB with 2B. A test checks this.
- The L4 has about half the memory bandwidth of the A10. I assume 1.6 times the time for GPU work.
- **I recommend the A10:** about the same cost, faster, and used before in this project. If the L4 is less than 1.3 times slower, it would be cheaper, but only by a few cents here.
- A 5-seed run with 2B, 64 updates per arm and three scored models per seed would take roughly 10 A10 hours, about $12. `fit` replaces this guess.
- Image layers from E10 may be reused. A full rebuild takes under a minute and is not in the table.

### Spending limits

- Nothing starts unless `--approve-usd` is above the hard stop of that job. The hard stops of all jobs must add up to less than $3.
- A ledger on the volume counts time over all attempts and stops each job at its cap: 25 min for `fit`, 20 min for 0.8B, 30 min for 2B. Each job also has its own Modal function timeout, one minute above its cap.
- **No automatic retry.** Retries are off. Modal can also restart an interrupted call by itself. The code detects that and stops, and only a repeated command continues.
- **Two invocations cannot start the same attempt.** Each one reloads the ledger, then claims the attempt number with one atomic write to a shared Modal Dict, and only the first writer continues.
- **A killed attempt is never free.** It is charged from its start until now, up to its function timeout. If it was not restarted by Modal, another attempt has to wait 15 minutes, and after a longer wait the job may be over its cap. A job folder without a ledger stops the job.
- Each job may start 3 times. The hard stop includes two full start-ups of 120 s for each, because Modal may restart a call once before the code stops it. Not included: the few seconds of a container that finds nothing to do and stops.
- There is one fixed run ID. A new one needs a change to the plan file, and a new approval.
- These limits are in our code. A [workspace budget](https://modal.com/docs/guide/budgets) is an independent stop.

## Commands

Run them from a clean checkout of the merged commit, one at a time. Steps 2 to 4 spend money and need approval.

```powershell
# 0. Free. Prints the estimates and hard stops, without contacting Modal.
.\.venv\Scripts\python.exe src/sql_probe.py

# 1. Free. Builds the task file on this computer in about two minutes.
.\.venv\Scripts\python.exe src/sql_probe.py --build results/sql-probe/tasks.json

# 2. CPU only. Uploads the task file, tests the scoring on Linux, then downloads and checks both public models.
uvx --python 3.12 modal@1.7.1 run src/sql_probe_modal.py::main --job prepare --approve-usd 0.33

# 3. Fit, then read its report before approving the next jobs.
uvx --python 3.12 modal@1.7.1 run --detach src/sql_probe_modal.py::main --job fit --approve-usd 0.88
uvx --python 3.12 modal@1.7.1 volume get llm-lab-sql-probe-runs sql-probe-1/fit/report.json results/sql-probe/fit.json

# 4. Learnable, one command per model.
uvx --python 3.12 modal@1.7.1 run --detach src/sql_probe_modal.py::main --job learnable-0.8b --approve-usd 0.77
uvx --python 3.12 modal@1.7.1 run --detach src/sql_probe_modal.py::main --job learnable-2b --approve-usd 0.99
uvx --python 3.12 modal@1.7.1 volume get llm-lab-sql-probe-runs sql-probe-1 results/sql-probe/runs
```

Repeat a command to resume. Finished updates, batches and phases are skipped.

**Uploaded to the private Modal workspace:** the task file (about 13 MB), `sql_tasks.json` (names and hashes only), the Python files named in `SOURCES`, and the E10 image files.

## Open choices

1. How many structures count as "several" (proposal: at least 10), and whether the gate must also hold for new and seen structures separately. The report shows both and warns, but only the total sets the flag.
2. Group size 8 with 8 tasks per update. E12 used 4 samples and 16 tasks. Eight matches the gate, and gives fewer different tasks per update.
3. Length of the warm-up. 16 updates see 256 tasks once. A result of `too easy` or `too hard` is also about this choice, not only about the model.
4. How to treat the step size, options (a) to (c) above.
5. The total weight per question in `positive`. It matters little under AdamW, but it decides when clipping starts.
6. Whether the main model is 0.8B or 2B, if both pass.
7. Number of online updates. The projection assumes 64.

## Known limits

- The gate has sampling error. With 164 tasks, a true share of 25% has a standard error of about 3 points, and more because tasks share structures.
- Mixed samples after the warm-up show that both arms have something to learn from. They do not show that practice helps.
- 1 or 7 correct of 8 already counts as mixed, although such a question gives a weak signal.
- One seed and one warm-up per model.

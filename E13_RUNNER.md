# E13 on Kaggle

**Preparation only. The plan and GPU quota still need Herbert's approval.** See [the plan](E13_PLAN.md). The Modal entry point refuses this plan. Do not use the probe to launch it.

## Offline checks

Use Python 3.12 with the repository requirements. The old queue tests also use the client in `requirements-modal.txt` with fake calls.

```text
python -m unittest test_e13_kaggle test_e13_runner test_e13_plan test_sql_update test_sql_probe.WeightTests test_sql_probe.TinyRunTests
python -c "import e13; print(e13.file_hash(e13.PLAN), list(e13.schedule(e13.read(e13.PLAN))))"
```

The tests use synthetic SQL tasks, random tiny models, temporary folders and a fake Kaggle client. Only the commands in the next sections can use Kaggle. Use one owner account and one computer with a clean checkout. Install the Kaggle Python client with support for `quota_view`, authenticate outside this checkout and keep the credentials outside the run directories.

Back up both private directories after every download. Keep the original code and plan.

- `~/.llm-post-training-lab/e13-kaggle/PLAN_HASH` holds the choice, rehearsal, claims, verified downloads, frozen scoring roster and receipts. Keep space for a complete copy of every session, including checkpoints. Keep the numbered private kernels available as inputs until the experiment is over.
- `~/.llm-post-training-lab/e13/PLAN_HASH` binds the roster and the first scoring seal under one lock. Its `FINAL_SEAL` subdirectory holds local scoring batches and the single scoring receipt. The lock protects one computer. Restore both directories before continuing on another computer or after deleting files. If either backup is missing, stop for review. A fresh registry could permit a second scoring.

## Choose once

After the second check has finished, pull its script and output into fresh private directories. Use the downloaded Python filename for SCRIPT. The approved check is pinned in `e13_kaggle.PIN` at commit `f2ec3e305aa8b8f4e62485040d75f570843a08c0`.

```text
kaggle kernels pull hongboyu2026/llm-lab-e13-fast-check -p SCRIPT_FOLDER
kaggle kernels output hongboyu2026/llm-lab-e13-fast-check -p CHECK_FOLDER
python e13_kaggle.py choose --check CHECK_FOLDER --script SCRIPT
```

The owner verifies the normalized script hash and the embedded criteria, model, packages, settings and update code. The runner repeats both rules on the events and compares the two saved verdicts. Only two complete passes select fast. Missing or conflicting evidence keeps old. To opt for old without supplying evidence, omit both options. The first invocation fixes `e13_update.json`. For fast, keep the private `evidence` directory with the script, raw events, verdicts and `evidence.json`. The runner rechecks them before the rehearsal and each training or inference launch. Any later change stops the run.

## After approval only

Replace OWNER with the Kaggle username and SHA256 with the exact approved plan digest. Every launch submits **one private GPU script** with internet access to install the locked packages and download the pinned public model. Never push a script manually, reuse a kernel ID or run two launchers. Only the owner commands below check the local claim and quota.

### Restart rehearsal

Run these four commands in order. Wait for each submitted session to finish before downloading it.

```text
python e13_kaggle.py rehearse --owner OWNER --approve-plan SHA256
python e13_kaggle.py download --restart
python e13_kaggle.py rehearse --owner OWNER --approve-plan SHA256
python e13_kaggle.py download --restart
```

The first session saves one warm-up update on practice seed 9001 on GPU 0. The second checks exact restoration of weights, optimizer and random states on GPU 1, finishes update 2, and trains an uninterrupted two-update control on GPU 0. The download reports the largest absolute weight difference. There is no threshold. Each session gets 12 minutes and 3 minutes to close. These sessions have their own quota records outside the E13 hours limit.

### Training

```text
python e13_kaggle.py launch --owner OWNER --approve-plan SHA256
python e13_kaggle.py download
```

Repeat this pair of commands, always waiting for the kernel to finish. The first build generates the practice and development files locally. Do not open training artifacts or compare arms before the single final scoring. The script suppresses the training subprocess logs. It records GPU assignments and errors without printing rewards.

The owner checks the live quota, previous status and next kernel name. The exclusive local session directory records the claim before submission. On restart, Kaggle attaches the previous checked kernel output. The worker verifies that its file list and hashes match the downloaded copy, copies the files and checks again. The resume checks include the plan, sources, update choice, model, tasks, ordered training settings, warm-up adapter, both T4s, backend flags, driver, packages and CUDA. A pair may move between equal T4s. The two arms stay together. A different machine configuration stops the run.

- `paused` keeps saved work and consumes no failed attempt. At 11 hours or the earlier quota deadline the worker stops between updates or answer batches. It has another half hour to close.
- `failed` or `memory` counts against each affected job. Keep the settings unchanged. The runner stops after two failures of a job. An unfinished partner resumes alongside the same pair of seeds.
- `slow` or `no_rate` requires review. The speed check uses middle hours for completed stages plus partial work from saved step and batch counts, averaged across simultaneous lanes. It runs after the first tuning rate and after training downloads. The owner charges at least script time and accounts for any larger quota drop after subtracting charges already counted. Each new quota reading is checked before admission. Late debits are recorded beside the preceding receipt and replayed even when the speed or quota check blocks the next launch. The weekly balance carries from rehearsal into training, while the plan hours start at zero. A delayed reading cannot free locally charged hours. The balance resets only when the previous refresh time has passed and Kaggle reports a new period. Ambiguous readings stop submission. Do not share the quota with other work. A planned training pause stops for review when the saved work has not advanced since the previous accepted session, even if earlier sessions made progress. A lost or failed first attempt can retry under the time and failure caps. The speed check includes that time once progress is measurable.
- If a download fails or is damaged, repeat the download. Each download must verify before settlement. The runner rebuilds every receipt from the original claim, quota observation and checked files on each history read. This can take time for large runs. If Kaggle confirms a failed or cancelled session with no usable output, use `python e13_kaggle.py lost` (add `--restart` for the rehearsal). This charges the entire reservation and one failure to each unfinished job in the first pending group. The next session resumes the last verified copy. Never mark a running or uncertain submission lost. If no terminal status is available, keep the claim locked for review.
- `ready` means that all ten pairs finished. Training keeps the plan's final reserve free. A shortage of weekly quota is a pause.

### Final answers and one local scoring

```text
python e13_kaggle.py final --owner OWNER --approve-plan SHA256
python e13_kaggle.py download
python e13_kaggle.py score
```

The owner freezes the ordered seeds in `run/roster.json` before opening any final task. The final payload contains only IDs and templated questions with table definitions. Only after all answers of all included models are verified can local scoring start. A pause during generation requires another final session and download. The second script attaches the verified parent and sends no prompts. If the original prompt transfer was lost without a verified copy, stop for review. A local interruption resumes the saved scoring batches. Once the complete receipt exists, read it directly. The command refuses another scoring.

**Departure from the plan.** Only if Herbert explicitly decides to end early without seeing either arm's results, add `--approve-reduced` to the final command. It freezes the longest completed prefix starting at seed 61, with at least two pairs. A gap excludes all later pairs. No more training or additions are possible. The report lists the seeds and flags the departure.

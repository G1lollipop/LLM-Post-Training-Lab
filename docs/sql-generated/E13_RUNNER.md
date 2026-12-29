# E13 on Kaggle

> **The run is finished.** Results: [E13_RESULTS.md](E13_RESULTS.md). These are its operating instructions, unchanged from before the run.

**Preparation only. The plan and GPU quota still need Herbert's approval.** See [the plan](E13_PLAN.md). The Modal entry point refuses this plan. Do not use the probe to launch it.

## Offline checks

Use Python 3.12 with the repository requirements and `requirements-kaggle.txt`. It pins the Kaggle client, and the runner refuses other versions. The old queue tests also use the client in `requirements-modal.txt` with fake calls.

```text
python -m unittest tests.test_e13_kaggle tests.test_e13_attack tests.test_e13_runner tests.test_e13_plan tests.test_sql_update tests.test_sql_probe.WeightTests tests.test_sql_probe.TinyRunTests
python -c "import sys; sys.path.insert(0, 'src'); import e13; print(e13.file_hash(e13.PLAN), list(e13.schedule(e13.read(e13.PLAN))))"
```

The tests use synthetic SQL tasks, random tiny models and temporary folders. The real Kaggle client runs in them. Only its HTTP requests are answered by `kaggle_stub.py`. `test_e13_attack` adds random crashes and wrong answers to every owner command, for a few seconds. Set `E13_ATTACK_SECONDS=60` for a longer attack. Only the commands in the next sections can use Kaggle. Use one owner account and one computer with a clean checkout. Authenticate outside this checkout and keep the credentials outside the run directories.

The two private directories below may lie on another drive through a directory junction at `~/.llm-post-training-lab`. Create it once and never change it during the experiment. Back up both private directories after every download. Keep the original code and plan.

- `~/.llm-post-training-lab/e13-kaggle/PLAN_HASH` holds the choice, rehearsal, claims, verified downloads, frozen scoring roster and receipts. Keep space for a complete copy of every session, including checkpoints. Keep the numbered private kernels available as inputs until the experiment is over.
- `~/.llm-post-training-lab/e13/PLAN_HASH` binds the roster and the first scoring seal under one lock. Its `FINAL_SEAL` subdirectory holds local scoring batches and the single scoring receipt. The lock protects one computer. Restore both directories before continuing on another computer or after deleting files. If either backup is missing, stop for review. A fresh registry could permit a second scoring.

## Choose once

**The old update is final.** The second check ended on 23 December 2026 and the fast update failed part A. Freeze this once, before the rehearsal:

```text
python src/e13_kaggle.py choose --keep-old
```

It prints `old` and writes `e13_update.json`, which can never change afterwards. The options `--check` and `--script` are not needed.

## After approval only

Replace OWNER with the exact username of the signed-in Kaggle account and SHA256 with the exact approved plan digest. Every launch submits **one private GPU script** with internet access to install the locked packages and download the pinned public model. Never push a script manually, reuse a kernel ID or run two launchers. Only the owner commands below check the local claim and quota.

### Practice dataset

The practice files of one seed need about 1.1 MB even when compressed, so they cannot be part of the script. They go into **one private Kaggle dataset** with one archive per seed, 13.4 MB in total. It holds the practice and development tasks with their databases and correct queries. It holds no final task.

```text
python src/e13_kaggle.py pack-dataset
python src/e13_kaggle.py publish-dataset --owner OWNER --approve-plan SHA256 --approve-dataset DATASET_HASH
python src/e13_kaggle.py check-dataset
```

`pack-dataset` is local, takes about 10 minutes and prints the hash that Herbert approves. `publish-dataset` creates the dataset. The hash is part of its name, so a repeated call cannot create other content. `check-dataset` downloads version 1 and compares every byte. Before each training launch the runner checks again that the dataset is private and still at version 1. The kernel checks the hash of every file. Never add a version. If `check-dataset` says "not ready" just after the creation, wait and repeat it.

The script itself has about 160 KB, or 225 KB with 972 questions of realistic length. The runner stops above 800 KB, before it writes a claim. A script of 530 KB was accepted on 23 December. The limit of about 1 MB comes from user reports.

### Restart rehearsal

Run these four commands in order. Wait for each submitted session to finish before downloading it.

```text
python src/e13_kaggle.py rehearse --owner OWNER --approve-plan SHA256
python src/e13_kaggle.py download --restart
python src/e13_kaggle.py rehearse --owner OWNER --approve-plan SHA256
python src/e13_kaggle.py download --restart
```

The first session saves one warm-up update on practice seed 9001 on GPU 0. The second checks exact restoration of weights, optimizer and random states on GPU 1, finishes update 2, and trains an uninterrupted two-update control on GPU 0. The download reports the largest absolute weight difference. There is no threshold. Each session gets 12 minutes and 3 minutes to close. These sessions have their own quota records outside the E13 hours limit.

`paused` after the first session is the expected result. **The code is frozen from the first rehearsal push.** Any change to a source file, the plan or `e10_requirements.txt` then stops every launch.

#### Redo the rehearsal

This is needed after two failed sessions or a code change. It is possible only before the first training launch, and Herbert decides it.

1. Finish and download the last rehearsal session, or close it with `lost --restart` or `never-started --restart`. Wait until Kaggle's quota shows its hours, because the new rehearsal does not know them.
2. Check that `~/.llm-post-training-lab/e13-kaggle/PLAN_HASH/run` has no `session-*` folder. Otherwise stop for review.
3. Move the folder `restart` beside it to the backup. Do not only copy it. Keep `e13_update.json`, `dataset.json` and `dataset`.
4. Herbert deletes every old rehearsal kernel on the Kaggle website: `OWNER/e13-restart-0001`, `OWNER/e13-restart-0002` and so on. The numbers start again at 0001, and the runner stops with "Session already exists" if one is left. Do not delete other kernels. The runner needs at least one of them to prove its access.
5. Run the four commands above again.

### Training

```text
python src/e13_kaggle.py launch --owner OWNER --approve-plan SHA256
python src/e13_kaggle.py download
```

Repeat this pair of commands, always waiting for the kernel to finish. Do not open training artifacts or compare arms before the single final scoring. The script suppresses the training subprocess logs. It records GPU assignments and errors without printing rewards.

The owner checks the live quota, previous status and next kernel name. The exclusive local session directory records the claim before submission and Kaggle's answer after it. Kaggle answers 403 both for a kernel that does not exist and for a wrong login. So the runner accepts "does not exist" only if the same login lists the owner's kernels, including all earlier sessions, and can read one of them. On restart, Kaggle attaches the previous checked kernel output. The output has at most 17 files: one archive per finished job, one for open work and `session.json` with all hashes. The worker verifies the archives, extracts them to the temporary disk and checks every file. It stops before the output could reach 20 GB. Ten pairs need about 9 GB with tuning. The resume checks include the plan, sources, update choice, model, tasks, ordered training settings, warm-up adapter, both T4s, backend flags, driver, packages and CUDA. A pair may move between equal T4s. The two arms stay together. A different machine configuration stops the run.

- `paused` keeps saved work and consumes no failed attempt. At 11 hours or the earlier quota deadline the worker stops between updates or answer batches. It has another half hour to close.
- Each finished job is checked, sealed and saved on its own. If one check fails, only that job counts as failed. `session.json` is written even after an error, and its error list names the job, the type and the place in the code. A message appears only if its text is fixed, so no reward or answer gets out. The download prints the list.
- If the packages, the model or the restored state fail before any job starts, the session is `failed`, costs only its real time and counts one attempt. The next session continues from the last good copy.
- The two arms of a job must have the same start adapter, model, seed, task order, prompts and settings, always checked by hash or value. Their first rollouts must also be identical if both arms sampled them in the same session on the same T4. The arms of a tuning rate always use both T4s, and a pause can move one arm of a main pair. Equal T4s can round differently, so then a difference is recorded in `first_rollout.json`, appears in the final report and does not stop the plan.
- If a bug appears during the experiment, the plan stops and Herbert decides. The history accepts no changed code.
- `failed` or `memory` counts against each affected job. Keep the settings unchanged. The runner stops after two failures of a job. An unfinished partner resumes alongside the same pair of seeds.
- `slow` or `no_rate` requires review. The speed check uses middle hours for completed stages plus partial work from saved step and batch counts, averaged across simultaneous lanes. It runs after the first tuning rate and after training downloads. The owner charges at least script time and accounts for any larger quota drop after subtracting charges already counted. Each new quota reading is checked before admission. Late debits are recorded beside the preceding receipt and replayed even when the speed or quota check blocks the next launch. The weekly balance carries from rehearsal into training, while the plan hours start at zero. A delayed reading cannot free locally charged hours. The balance resets only when the previous refresh time has passed and Kaggle reports a new period. Ambiguous readings stop submission. Do not share the quota with other work. A planned training pause stops for review when the saved work has not advanced since the previous accepted session, even if earlier sessions made progress. A lost or failed first attempt can retry under the time and failure caps. The speed check includes that time once progress is measurable.
- If the push fails or its answer is lost, the claim stays locked. Run `python src/e13_kaggle.py never-started` (add `--restart` for the rehearsal). It closes the claim without hours or an attempt only if Kaggle has no such session and no unexplained quota was used. After a clear refusal this works at once, otherwise one hour after the claim. The proof is saved as `never-started.json`, the kernel name is never used again, and every later launch checks that the session has not appeared after all. If anything is unclear, or if the quota week changed after a push without an answer, the claim stays locked for review. If the session does exist, wait for it and download it.
- If a download fails or is damaged, repeat the download. Good files are kept. Each session keeps a full extracted copy, so allow about 50 GB for five sessions, plus the backup. Each download must verify before settlement. The runner rebuilds every receipt from the original claim, quota observation and checked files on each history read. This can take time for large runs. If Kaggle confirms a failed or cancelled session with no usable output, use `python src/e13_kaggle.py lost` (add `--restart` for the rehearsal). This charges the entire reservation and one failure to each unfinished job in the first pending group. The next session resumes the last verified copy. Never mark a running or uncertain submission lost. If no terminal status is available, keep the claim locked for review.
- `ready` means that all ten pairs finished. Training keeps the plan's final reserve free. A shortage of weekly quota is a pause.

### Final answers and one local scoring

```text
python src/e13_kaggle.py final --owner OWNER --approve-plan SHA256
python src/e13_kaggle.py download
python src/e13_kaggle.py score
```

The owner freezes the ordered seeds in `run/roster.json` before opening any final task. The final payload contains only IDs and templated questions with table definitions. Only after all answers of all included models are verified can local scoring start. A pause during generation requires another final session and download. The second script attaches the verified parent and sends no prompts. If the original prompt transfer was lost without a verified copy, stop for review. A local interruption resumes the saved scoring batches. Once the complete receipt exists, read it directly. The command refuses another scoring.

**Departure from the plan.** Only if Herbert explicitly decides to end early without seeing either arm's results, add `--approve-reduced` to the final command. It freezes the longest completed prefix starting at seed 61, with at least two pairs. A gap excludes all later pairs. No more training or additions are possible. The report lists the seeds and flags the departure.

## Recovery

[`e13_recover.py`](../../src/e13_recover.py) is for two dead ends of the final scoring. **Use it only if one of them really happened and Herbert approved it.** It is not part of the frozen experiment.

| Case | What you see | What the tool does |
|---|---|---|
| `f1` | The first final session failed in setup or was lost, and `final` says `Missing or changed final prompts` | Sends the same frozen roster and prompts again, both checked by hash |
| `f2` | All ten pairs are finished, and `final` says `Speed limit reached` | Starts the final session for all ten seeds |

Run the tool from its own checkout, the one that holds `e13_recover.py`, with the experiment's Python environment. Point `--checkout` at the frozen checkout. Never copy the tool into the frozen checkout, and never pull or switch branches there. For example, for `f2`:

```text
cd RECOVERY_CHECKOUT
python src/e13_recover.py f2 --checkout FROZEN --owner OWNER --approve-plan SHA256 --reason "all ten pairs done, final refused as too slow"
```

For the other case, write `f1` instead of `f2`. This is a dry run: it checks the state, reads Kaggle and shows the session it would start. Add `--apply` to submit it. Then continue in the frozen checkout with `download` and `score` as usual. Every call is recorded with its reason in `e13-kaggle/PLAN_HASH/recovery/`. Back that folder up with the rest.

The tool refuses any code other than the frozen one (commit 599513c) and any other state. It never scores twice, changes a roster or raises the 45 hour limit, and two failed final sessions remain the end. `f1` therefore gives one more attempt, not more. Run it only after the failed session is settled. It replaces up to three checks in a private copy of the frozen functions; the files stay as they are.

### Avoid these cases

- **Before `final`:** check that the network works and that enough quota is left, both this week (at least 3 hours) and under the 45 hour limit.
- **A final session shown as `ERROR` (F1):** first wait until it has ended. Then check its Output tab on Kaggle and try `download`. Use `lost` only if there is really no output, because `lost` throws away usable answers and an attempt. A session marked lost cannot be downloaded later.
- **Speed limit (F2) and hours:** run no other GPU work on the account until the final answers are downloaded. A drop in the quota counts as hours of E13.
- **A lost final session (F3)** is charged the whole reservation, up to 11.5 hours. With about 34 hours used, that can end the limit, and the tool cannot help.
- **Scoring (F5):** score on an idle, plugged-in computer that does not sleep. A query that runs out of wall-clock time scores 0 for good.

### F3 is not solved

No rule was changed for it. The choices, for Herbert:

| Option | Effect | Cost |
|---|---|---|
| Keep the rules | If the week has only 3 to 4 quota hours left at launch, the frozen code already reserves only that. 34 hours used plus a lost 3.2 hour session still allows a retry | Depends on timing. Do not use up quota on purpose: it counts as E13 hours |
| Reserve about 3 hours for a final session | One lost session no longer ends the limit | `reserve` changes, and history recomputes it. Every later command, `score` included, would need the replacement |
| Charge a lost final session with Kaggle's measured quota | Only real hours count | `receipt` changes, with the same effect on later commands. Kaggle can post hours late, so it can undercharge |
| Raise the 45 hour limit | Not possible here | The limit is part of the hashed plan |

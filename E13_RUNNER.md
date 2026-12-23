# E13 runner

Nothing here authorizes a cloud run. Get Herbert's approval for the exact plan hash and this month's spending limit. Set the independent workspace budget before submitting anything. Use a clean checkout on one revision. The existing SQL probe input volume must still hold the pinned 2B files. The runner mounts it read-only and checks those files. It never launches the probe or downloads a model.

## Offline checks

On Python 3.12 with the repository dependencies and the pinned client in `requirements-modal.txt`, run `python -m unittest test_e13_runner test_e13_plan test_sql_probe.WeightTests test_sql_probe.TinyRunTests`. Without the client, the queue tests are skipped. The rehearsal uses a random two-layer model, synthetic tasks and synthetic rewards. It interrupts a pair after a saved update and final inference after a saved batch. It uses neither real evaluation tasks nor Modal.

`python sql_tasks.py --append-practice` adds missing training hashes only. All E13 training hashes are already saved. The older `--write` and `--check` commands also build evaluation tasks and are unnecessary here.

Print the plan digest and job order offline with `python -c "import e13; print(e13.file_hash(e13.PLAN), list(e13.schedule(e13.read(e13.PLAN))))"`. The digest uses LF line endings.

## After approval only

Use the pinned client in requirements-modal.txt. Replace the placeholders below. Initialize once, before the first submission, with the approved plan digest. Initialization requires empty run and journal volumes and an empty lock table. If initialization stopped after saving only the pending plan, repeat the initialization command. Never initialize to recover a previous experiment.

```text
python -c "import e13_modal as m; m.initialize('SHA256')"
```

Run one command per job. For the first job, replace JOB with `start` and MONTH with `december`.

```text
modal run --detach e13_modal.py --job JOB --month MONTH --approve-plan SHA256 --approve-usd LIMIT --spent-usd SPENT
```

- Use `december` or `january` with its separately approved limit. SPENT is the current cumulative E13 charge this month, including startup, image, storage and other costs outside the ledger. Reconcile it with billing before each command. The runner also charges elapsed time at the upper price and takes the higher total. A workspace budget remains necessary because billing can lag.
- Run `start`, then the numbered tuning jobs in plan order. The last writes the immutable selection with the development scores and hashes. If no rate qualifies, stop for review. No extra rate is allowed. The first tuning job and first January pair have a speed gate.
- Run the numbered pairs in order. If funding pauses, continue with the same unfinished job. The January reserve covers all final answers. The queue and job ledgers persist across months. Each attempt charges time from submission, including startup and checks. The retry timeout is the remaining whole seconds. The speed gate includes failures. Never clear the queue, reset a ledger or start a second run to bypass a stop.
- Leave training logs and artifacts unopened. Main jobs have no development evaluation. Each arm keeps its own training records. Finite failures keep the preceding policy. An infrastructure failure stops the job.
- Only after every pair is sealed, submit `final`. The local exporter regenerates verified tasks and sends IDs and templated questions with table definitions. The cloud generates greedy answers only. A retry skips committed batches.

## Recover an unsettled slot

The `llm-lab-e13-journal` Volume stores one append-only snapshot at initialization and after each claim, owner assignment and result. It includes the final seal. Back up this Volume alongside the runs. Each operation checks the sequence and compares the journal with the lock table. [Modal Dict entries expire after seven inactive days](https://modal.com/docs/sdk/py/latest/Dict). Each writer saves a pending snapshot, locks its digest, then publishes the numbered snapshot. After an interruption or lock expiry, pause submissions and run the following command before continuing or scoring. For a restored backup, first verify the latest numbered filename against an independent record of the last journal snapshot. Stop if you cannot confirm the backup is current.

```text
python -c "import e13_modal as m; m.read_queue(restore=True)"
```

Repair never submits a job. It fills expired locks from published history and can publish the next pending snapshot only if its digest matches the winning lock and it extends the verified history by exactly one entry. A candidate saved before locking gives no authority to publish. If the lock expired before publication, the data conflicts, or submission is uncertain, preserve both stores and the reservation for review. Never discard an entry or mark an uncertain submission as unstarted to force a retry.

Use the pinned client. The first command finds the unsettled slot even if submission failed before printing its number. Both commands run locally and submit no job.

```text
python -c "import e13_modal as m; m.inspect_slot()"
python -c "import e13_modal as m; m.reconcile(SLOT, 'OWNER')"
```

Inspect first. If the slot is already settled, leave it alone. Use the displayed call ID as OWNER. Recovery polls that exact call even for a finished ledger, then checks the owner, ledger and queue again. A successful call requires a matching completed seal. The worker wraps remote exceptions, including a rejected restart, in FunctionCallError before returning them to the client. Only [FunctionCallError or FunctionTimeoutError](https://modal.com/docs/sdk/py/latest/exception) can confirm remote failure. A live call, expired output, client error or conflicting evidence keeps the reservation locked. A confirmed failure with a missing or running ledger costs one attempt and time through reconciliation, up to the remaining cap. If the journal has no owner, confirm the launch was abandoned and use `unstarted`. This consumes the slot and blocks a late container from starting. Reconcile billing before retrying.

## One local result

After final completion, run `modal volume get llm-lab-e13-runs / DIRECTORY` with a new private destination path that does not yet exist. Preserve every file and its bytes. Run `python e13_final.py DIRECTORY` on the same revision and owner account. It reads the settled seal from the journal and verifies all files and ordered answers before local scoring.

**The scoring registry protects one computer and one home directory.** Back up `~/.llm-post-training-lab/e13/PLAN_HASH/FINAL_SEAL` privately. After changing computers, accounts or home directories, or if the registry was deleted, restore its saved state before any scoring. If the backup is unavailable, stop. A fresh registry would allow another evaluation.

Every download on that computer shares the lock, saved batches and receipt. Repeat the command after interruption. The batch in progress at a crash can run again if its scores had not been committed. No report appears until all scores are committed. Leave partial batches unopened.

The primary verdict uses all eight databases on new structures. Visible scores, seen structures, all structures and novelty classes are descriptive. Each structure gets equal weight within its set. Warm-up comparisons and per-seed differences are in the result. Training diagnostics count applied and clipped steps. The conclusions concern the shared selected rate.

## Update method

The old update of E12 is the default. A revised plan can choose the faster one in `sql_update.py` by adding `online.update` and removing `online.micro`:

```json
"update": {"method": "shared_prompt", "dtype": "bfloat16", "max_tokens": 700, "diagnosed": [1, 16, 32, 48, 64]}
```

- Method, number format, token limit and diagnosed updates are saved in `settings.json` and in every state. A resume with other values stops. `micro` is saved only for updates that use it.
- `max_tokens` limits one pass: the prompt once, plus all answers with padding. The run stops at the start if the longest prompt with a full answer does not fit.
- Use one method, number format and hardware for all runs, including tuning.
- **Nonfinite values.** Every update checks the loss, gradient and new weights. Between diagnosed updates these go unnoticed: a nonfinite value in the reference model, in an answer without weight, or in the entropy or KL of an answer with a weight. An update without any weight checks nothing. The old update stops in all of these cases.

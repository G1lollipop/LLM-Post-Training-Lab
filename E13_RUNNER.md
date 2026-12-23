# E13 runner

Nothing here authorizes a cloud run. Get Herbert's approval for the exact plan hash and this month's spending limit. Set the independent workspace budget before submitting anything. Use a clean checkout on one revision. The existing SQL probe input volume must still hold the pinned 2B files. The runner mounts it read-only and checks those files. It never launches the probe or downloads a model.

## Offline checks

On Python 3.12 with the repository dependencies, run `python -m unittest test_e13_runner test_e13_plan test_sql_probe`. The rehearsal uses a random two-layer model, synthetic tasks and synthetic rewards. It interrupts a pair after a saved update and final inference after a saved batch. It uses neither real evaluation tasks nor Modal.

`python sql_tasks.py --append-practice` adds missing training hashes only. All E13 training hashes are already saved. The older `--write` and `--check` commands also build evaluation tasks and are unnecessary here.

Print the plan digest and job order offline with `python -c "import e13; print(e13.file_hash(e13.PLAN), list(e13.schedule(e13.read(e13.PLAN))))"`. The digest uses LF line endings.

## After approval only

Use the pinned client in requirements-modal.txt. Replace the placeholders in this example. Run one command for one job.

```text
modal run --detach e13_modal.py --job JOB --month MONTH --approve-plan SHA256 --approve-usd LIMIT --spent-usd SPENT
```

- Use `december` or `january` with its separately approved limit. SPENT is the current cumulative E13 charge this month, including startup, image, storage and other costs outside the ledger. Reconcile it with billing before each command. The runner also charges elapsed time at the upper price and takes the higher total. A workspace budget remains necessary because billing can lag.
- Run `start`, then the numbered tuning jobs in plan order. The last writes the immutable selection with the development scores and hashes. If no rate qualifies, stop for review. No extra rate is allowed. The first tuning job and first January pair have a speed gate.
- Run the numbered pairs in order. If funding pauses, continue with the same unfinished job. The January reserve covers all final answers. The queue and job ledgers persist across months. Each attempt charges time from submission, including startup and checks. The retry timeout is the remaining whole seconds. The speed gate includes failures. Never clear the queue, reset a ledger or start a second run to bypass a stop.
- Leave training logs and artifacts unopened. Main jobs have no development evaluation. Each arm keeps its own training records. Finite failures keep the preceding policy. An infrastructure failure stops the job.
- Only after every pair is sealed, submit `final`. The local exporter regenerates verified tasks and sends IDs and templated questions with table definitions. The cloud generates greedy answers only. A retry skips committed batches.

## Recover an unsettled slot

Use the pinned client. The first command finds the unsettled slot even if submission failed before printing its number. Both commands run locally and submit no job.

```text
python -c "import e13_modal as m; m.inspect_slot()"
python -c "import e13_modal as m; m.reconcile(SLOT, 'OWNER')"
```

Inspect first. If the slot is already settled, leave it alone. For a finished ledger, use the displayed call ID as OWNER. Settlement checks the owner's seal and restores the result without rerunning the job. For an interrupted call, wait for terminal failure. A missing or running ledger then costs one attempt and time through reconciliation, up to the remaining cap. If there is no owner, confirm the launch was abandoned and use `unstarted`. This consumes the slot and blocks a late container from starting. Reconcile actual billing before retrying. A live call, conflicting owner or changed seal must stay locked for review.

## One local result

After final completion, download the entire `llm-lab-e13-runs` volume to a fresh private directory. Preserve every file and its bytes. Run `python e13_final.py DIRECTORY` on the same revision and owner account. It reads the settled seal from the queue and verifies all files and ordered answers before local scoring. Keep the private registry at `~/.llm-post-training-lab/e13/PLAN_HASH/FINAL_SEAL` on that one machine. Every copy of the download shares its lock, saved batches and atomic receipt. Repeat the same command after interruption. Only batches without committed scores run again. No report appears until all scores are committed. Preserve the registry and do not inspect its partial batches.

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

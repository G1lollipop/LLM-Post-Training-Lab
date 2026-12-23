"""Modal app for the SQL probe. Importing it, or `python sql_probe.py`, contacts nothing. See SQL_PROBE.md for the commands."""
import os
from pathlib import Path
import shutil

import modal

from e10_data import HERE, check, checksum, read
from e10_modal import git_revision, image as e10_image
from sql_probe import PLAN, SOURCES, STAGES, approve, open_ledger, run_job, verify_model
from sql_data import build

LIMITS, RUN_ID = read(PLAN)["limits"], read(PLAN)["run_id"]
INPUTS, RUNS = "/sql-inputs", "/sql-runs"

# sql_tasks.json holds only names and hashes. The scoring checks the task file against it.
image = (e10_image.add_local_python_source("sql_probe_modal", *SOURCES).add_local_file(PLAN, "/root/sql_probe.json")
         .add_local_file(HERE / "sql_tasks.json", "/root/sql_tasks.json"))
app = modal.App("llm-lab-sql-probe", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-probe-inputs", create_if_missing=True, version=2)
runs = modal.Volume.from_name("llm-lab-sql-probe-runs", create_if_missing=True, version=2)
COMMON = dict(cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]), startup_timeout=LIMITS["startup_seconds"],
              retries=0, single_use_containers=True)


@app.function(volumes={INPUTS: inputs, RUNS: runs}, timeout=LIMITS["prepare_seconds"], max_containers=1, **COMMON)
def prepare(tasks, approve_usd):
    """CPU only. Save the task file and download the two pinned public models."""
    from huggingface_hub import snapshot_download
    approve("prepare", approve_usd)
    folder = Path(RUNS) / RUN_ID / "prepare"
    folder.mkdir(parents=True, exist_ok=True)
    ledger, state = open_ledger(folder, modal.current_function_call_id(), 3 * LIMITS["prepare_seconds"], runs.commit), "failed"
    try:
        path = Path(INPUTS) / "tasks.json"
        path.write_bytes(tasks)
        check(checksum(path) == read(PLAN)["tasks_sha256"], "Task file differs from the plan")
        for name, model in read(PLAN)["models"].items():
            # Download to local disk first, because the Hugging Face client relies on file locks.
            snapshot_download(model["repository"], revision=model["revision"], local_dir=f"/tmp/{name}", allow_patterns=list(model["files"]))
            target = Path(INPUTS) / ".models" / name
            target.mkdir(parents=True, exist_ok=True)
            for file in model["files"]:
                shutil.copyfile(f"/tmp/{name}/{file}", target / file)
            verify_model(target, name)
        inputs.commit()
        state = "done"
    finally:
        ledger.close(state)
    return "Inputs verified"


# The ledger enforces the time caps. The function timeout is a second stop if the ledger fails.
@app.function(gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs},
              timeout=max(LIMITS["seconds"].values()) + LIMITS["slack_seconds"], max_containers=2, **COMMON)
def job(name, approve_usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    report = run_job(Path(RUNS) / RUN_ID, name, approve_usd=approve_usd, inputs=INPUTS, owner=modal.current_function_call_id(),
                     commit=runs.commit)
    runs.commit()
    print(name, {k: v for k, v in report.items() if k not in ("structures", "updates")})


@app.local_entrypoint()
def main(stage: str, approve_usd: float = 0.0):
    approve(stage, approve_usd)
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    if stage == "prepare":
        plan = read(PLAN)
        path = HERE / "results/sql-probe/tasks.json"
        check(path.exists(), "Not started. Build the task file first with sql_probe.py --build")
        build(path, plan["seed"], plan["tasks_sha256"])  # Only checks the existing file.
        print(prepare.remote(path.read_bytes(), approve_usd))
        return
    names = STAGES[stage]
    job.spawn_map(names, [approve_usd] * len(names))  # One call, so every job survives a disconnect with --detach.
    print(f"Submitted {', '.join(names)}. Repeat the same command to resume. Finished parts are skipped.")

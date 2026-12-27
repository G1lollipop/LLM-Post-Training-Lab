"""Modal app for the SQL probe. Importing it, or `python sql_probe.py`, contacts nothing. See SQL_PROBE.md for the commands."""
import os
from pathlib import Path
import shutil

import modal

from e10_data import HERE, check, checksum, read
from e10_modal import git_revision, image as e10_image
from sql_probe import PLAN, SOURCES, approve, finished, function_timeout, open_ledger, run_job, verify_model
from sql_data import build, check_scoring, tasks_from

LIMITS, RUN_ID = read(PLAN)["limits"], read(PLAN)["run_id"]
INPUTS, RUNS = "/sql-inputs", "/sql-runs"

# sql_tasks.json holds only names and hashes. The scoring checks the task file against it.
image = (e10_image.add_local_python_source("sql_probe_modal", *SOURCES).add_local_file(PLAN, "/root/sql_probe.json")
         .add_local_file(HERE / "sql_tasks.json", "/root/sql_tasks.json"))
app = modal.App("llm-lab-sql-probe", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-probe-inputs", create_if_missing=True, version=2)
runs = modal.Volume.from_name("llm-lab-sql-probe-runs", create_if_missing=True, version=2)
# One entry per started attempt. put(skip_if_exists=True) is atomic, so two invocations can never start the same attempt.
claims = modal.Dict.from_name("llm-lab-sql-probe-claims", create_if_missing=True)
COMMON = dict(cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]), startup_timeout=LIMITS["startup_seconds"],
              retries=0, single_use_containers=True, max_containers=1)


def attempt():
    """Owner, commit and claim for the ledger. Reads the newest committed ledger first."""
    runs.reload()
    owner = modal.current_function_call_id()
    return dict(owner=owner, commit=runs.commit, claim=lambda key: claims.put(f"{RUN_ID}:{key}", owner, skip_if_exists=True))


@app.function(volumes={INPUTS: inputs, RUNS: runs}, timeout=function_timeout("prepare"), **COMMON)
def prepare(tasks, approve_usd):
    """CPU only. Save the task file, test the scoring and download the two pinned public models. Runs once."""
    from huggingface_hub import snapshot_download
    approve("prepare", approve_usd)
    options, folder = attempt(), Path(RUNS) / RUN_ID / "prepare"
    if finished(folder):
        return "Already finished"
    ledger, state = open_ledger(folder, "prepare", **options), "failed"
    try:
        path = save_tasks(Path(INPUTS) / "tasks.json", tasks)
        check_scoring(tasks_from(path, "dev_new", read(PLAN)["tasks_sha256"])[0])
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
    return "Inputs verified, scoring works"


def save_tasks(path, content):
    """Check a temporary copy before it replaces the task file."""
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    check(checksum(temporary) == read(PLAN)["tasks_sha256"], "Task file differs from the plan")
    return temporary.replace(path)


def execute(name, approve_usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    report = run_job(Path(RUNS) / RUN_ID, name, approve_usd=approve_usd, inputs=INPUTS, **attempt())
    runs.commit()
    print(name, {k: v for k, v in report.items() if k not in ("structures", "updates")})


def gpu_job(name):
    """The ledger enforces the time cap. The function timeout is a second stop, one minute above it."""
    return app.function(name=name.replace(".", "-"), gpu=LIMITS["gpu"], timeout=function_timeout(name),
                        volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs}, **COMMON)


@gpu_job("fit")
def fit(approve_usd):
    execute("fit", approve_usd)


@gpu_job("learnable-0.8b")
def learnable_small(approve_usd):
    execute("learnable-0.8b", approve_usd)


@gpu_job("learnable-2b")
def learnable_large(approve_usd):
    execute("learnable-2b", approve_usd)


GPU_JOBS = {"fit": fit, "learnable-0.8b": learnable_small, "learnable-2b": learnable_large}


@app.local_entrypoint()
def main(job: str, approve_usd: float = 0.0):
    approve(job, approve_usd)
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    if job == "prepare":
        plan = read(PLAN)
        path = HERE.parent / "results/sql-probe/tasks.json"
        check(path.exists(), "Not started. Build the task file first with sql_probe.py --build")
        build(path, plan["seed"], plan["tasks_sha256"])  # Only checks the existing file.
        print(prepare.remote(path.read_bytes(), approve_usd))
        return
    GPU_JOBS[job].spawn(approve_usd)  # One call per command, because a detached app keeps only its last call alive.
    print(f"Submitted {job}. Repeat the same command to resume. Finished parts are skipped.")

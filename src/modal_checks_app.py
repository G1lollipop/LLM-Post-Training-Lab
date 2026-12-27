"""Modal app for the two checks of MODAL_CHECKS.md. Importing it contacts nothing. Every run needs the owner's yes."""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import modal

from e10_data import HERE, check, checksum, read
from e10_modal import git_revision, image as e10_image
from modal_checks import PLANS, approve, plan_of, run_4b, run_speed
import shared_check
import sql_probe
from sql_data import build, check_scoring, tasks_from

SPEED, LARGE = (read(PLANS[p]) for p in ("speed", "4b"))
INPUTS, RUNS = "/check-inputs", "/check-runs"

# sql_tasks.json holds only names and hashes. The generator is never added.
image = (e10_image.add_local_python_source("modal_checks_app", "modal_checks", "shared_check", *sql_probe.SOURCES)
         .add_local_file(PLANS["speed"], "/root/check_speed.json").add_local_file(PLANS["4b"], "/root/check_4b.json")
         .add_local_file(HERE / "sql_probe.json", "/root/sql_probe.json")
         .add_local_file(HERE / "sql_tasks.json", "/root/sql_tasks.json"))
app = modal.App("llm-lab-checks", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-checks-inputs", create_if_missing=True, version=2)
runs = modal.Volume.from_name("llm-lab-checks-runs", create_if_missing=True, version=2)
claims = modal.Dict.from_name("llm-lab-checks-claims", create_if_missing=True)


def size(plan):
    """What the hard stop assumes. No retry, one container, and a new one for every call."""
    limits = plan["limits"]
    return dict(cpu=tuple(limits["cpu"]), memory=tuple(limits["memory_mib"]), startup_timeout=limits["startup_seconds"],
                retries=0, single_use_containers=True, max_containers=1)


def timeout(part, job):
    with plan_of(part):
        return sql_probe.function_timeout(job)


def attempt(plan):
    """Owner, commit and claim for the ledger. Reads the newest committed ledger first."""
    runs.reload()
    owner = modal.current_function_call_id()
    return dict(owner=owner, commit=runs.commit,
                claim=lambda key: claims.put(f"{plan['run_id']}:{key}", owner, skip_if_exists=True))


def prepare(part, approve_usd, tasks=None):
    """CPU only. Download and check the pinned public model of this part. For 4b also save and check the task file."""
    from huggingface_hub import snapshot_download
    approve(part, "prepare", approve_usd)
    with plan_of(part) as plan:
        options, folder = attempt(plan), Path(RUNS) / plan["run_id"] / "prepare"
        if sql_probe.finished(folder):
            return "Already finished"
        ledger, state = sql_probe.open_ledger(folder, "prepare", **options), "failed"
        try:
            if tasks is not None:
                path, temporary = Path(INPUTS) / "tasks.json", Path(INPUTS) / "tasks.tmp"
                temporary.write_bytes(tasks)
                check(checksum(temporary) == plan["tasks_sha256"], "Task file differs from the plan")
                temporary.replace(path)
                check_scoring(tasks_from(path, "dev_new", plan["tasks_sha256"])[0])
            for name, model in plan["models"].items():
                snapshot_download(model["repository"], revision=model["revision"], local_dir=f"/tmp/{name}",
                                  allow_patterns=list(model["files"]))
                target = Path(INPUTS) / ".models" / name
                target.mkdir(parents=True, exist_ok=True)
                for file in model["files"]:
                    shutil.copyfile(f"/tmp/{name}/{file}", target / file)
                sql_probe.verify_model(target, name)
            inputs.commit()
            state = "done"
        finally:
            ledger.close(state)
    return "Inputs verified"


@app.function(volumes={INPUTS: inputs, RUNS: runs}, timeout=timeout("speed", "prepare"), **size(SPEED))
def prepare_speed(approve_usd):
    return prepare("speed", approve_usd)


@app.function(volumes={INPUTS: inputs, RUNS: runs}, timeout=timeout("4b", "prepare"), **size(LARGE))
def prepare_large(approve_usd, tasks):
    return prepare("4b", approve_usd, tasks)


def gpu(part, job, plan, cards):
    """The ledger enforces the time cap. The function timeout is a second stop, one minute above it."""
    return app.function(name=job, gpu=cards, timeout=timeout(part, job),
                        volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs}, **size(plan))


@gpu("speed", "speed", SPEED, "T4:2")
def speed(approve_usd, script):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    report = run_speed(Path(RUNS) / SPEED["run_id"], script, approve_usd=approve_usd, inputs=INPUTS, **attempt(SPEED))
    runs.commit()
    print("RESULT", report)


def execute(job, approve_usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    report = run_4b(Path(RUNS) / LARGE["run_id"], job, approve_usd=approve_usd, inputs=INPUTS, **attempt(LARGE))
    runs.commit()
    print(job, {k: v for k, v in report.items() if k != "structures"})


@gpu("4b", "fit", LARGE, LARGE["limits"]["gpu"])
def fit(approve_usd):
    execute("fit", approve_usd)


@gpu("4b", "learnable-4b", LARGE, LARGE["limits"]["gpu"])
def learnable(approve_usd):
    execute("learnable-4b", approve_usd)


@app.local_entrypoint()
def main(part: str, job: str, approve_usd: float = 0.0):
    approve(part, job, approve_usd)
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    if (part, job) == ("speed", "prepare"):
        print(prepare_speed.remote(approve_usd))
    elif (part, job) == ("speed", "speed"):
        with TemporaryDirectory() as folder:
            shared_check.build(folder, "modal")        # The same bundle as for Kaggle, built here. Uploads nothing.
            script = (Path(folder) / "kernel.py").read_text(encoding="utf-8")
        speed.spawn(approve_usd, script)
        print("Submitted. A repeated command returns a finished result without running again.")
    elif job == "prepare":
        path = HERE.parent / "results/sql-probe/tasks.json"
        check(path.exists(), "Not started. Build the task file first with sql_probe.py --build")
        build(path, LARGE["seed"], LARGE["tasks_sha256"])      # Only checks the existing file.
        print(prepare_large.remote(approve_usd, path.read_bytes()))
    else:
        {"fit": fit, "learnable-4b": learnable}[job].spawn(approve_usd)
        print(f"Submitted {job}. Repeat the same command to resume. Finished parts are skipped.")

"""Modal app for the SQL agent check. Importing it contacts nothing. Every run needs the owner's yes. See SQL_AGENT.md.

    modal run --detach sql_agent_modal_app.py::main --approve PLAN_HASH --approve-usd 5
"""
import json
import os

import modal

from e10_data import check, read
from e10_modal import git_revision, image as e10_image
import sql_agent_modal as work

LIMITS = read(work.CONFIG)["limits"]
INPUTS, RUNS = "/agent-inputs", "/agent-runs"

image = (e10_image.add_local_python_source("sql_agent_modal_app", "sql_agent_modal")
         .add_local_file(work.CONFIG, "/root/sql_agent_modal.json").add_local_file(work.HERE / "sql_agent_plan.json", "/root/sql_agent_plan.json"))
app = modal.App("llm-lab-sql-agent", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-agent-inputs", create_if_missing=True, version=2)
runs = modal.Volume.from_name("llm-lab-sql-agent-runs", create_if_missing=True, version=2)
claims = modal.Dict.from_name("llm-lab-sql-agent-claims", create_if_missing=True)
COMMON = dict(startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True, max_containers=1)


def attempt(usd, commit):
    """Reads the newest saved ledgers first."""
    runs.reload()
    owner = modal.current_function_call_id()
    return dict(usd=usd, owner=owner, commit=commit, release=claims.pop,
                claim=lambda key: claims.put(key, owner, skip_if_exists=True) or claims.get(key) == owner)


@app.function(volumes={INPUTS: inputs, RUNS: runs}, timeout=work.function_timeout("prepare"), cpu=tuple(LIMITS["cpu"]),
              memory=tuple(LIMITS["memory_mib"]), **COMMON)
def prepare(files, usd):
    from huggingface_hub import snapshot_download

    def download(repository, revision, names, kind):
        # To local disk first, because the Hugging Face client relies on file locks.
        return snapshot_download(repository, revision=revision, repo_type=kind, allow_patterns=names, local_dir=f"/tmp/{repository}")

    def commit():                                      # The files first, so that a finished ledger always has them.
        inputs.commit()
        runs.commit()
    return work.prepare(RUNS, INPUTS, files, download, **attempt(usd, commit))


@app.function(name="check", gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs},
              timeout=work.function_timeout("check"), cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]), **COMMON)
def run(files, usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    report = work.run_check(RUNS, INPUTS, files, **attempt(usd, runs.commit))
    print("RESULT", json.dumps({k: report[k] for k in ("verdict", "rules")}))


def saved_ledgers():
    """The ledgers on the volume, read from the owner's computer."""
    found = {}
    for entry in runs.listdir("/"):
        for job in work.JOBS:
            try:
                found[entry.path.strip("/"), job] = json.loads(b"".join(runs.read_file(f"{entry.path.strip('/')}/{job}/ledger.json")))["attempts"]
            except FileNotFoundError:
                pass
    return found


@app.local_entrypoint()
def main(approve: str = "", approve_usd: float = 0.0):
    import sql_agent_check as program
    work.show_cost()
    check(approve == program.plan_hash(), f"Not started. Needs the owner's yes: --approve {program.plan_hash()} --approve-usd {LIMITS['total_usd']:.0f}")
    program.same_prompt()
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    ledgers, run_id = saved_ledgers(), read(work.CONFIG)["run_id"]
    if work.finished(ledgers.get((run_id, "check"))):
        print("Already finished. Fetch the results with modal volume get")
        return
    # A running attempt counts with its whole time, so this also refuses a second start next to it.
    work.approve(ledgers, "check", approve_usd)
    files = program.bundle("sql_agent_modal")
    if not work.finished(ledgers.get((run_id, "prepare"))):
        work.approve(ledgers, "prepare", approve_usd)
        program.check_pins()                           # A wrong pin must not cost an attempt.
        print(prepare.remote(files, approve_usd))
    run.spawn(files, approve_usd)                      # The last call. A detached app keeps only that one alive.
    print("Submitted. This computer may now sleep. Repeat the same command to continue a stopped run.")

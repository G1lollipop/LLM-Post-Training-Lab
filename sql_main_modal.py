"""Modal start of the main SQL experiment, on one T4 at a time. Importing it contacts nothing. Every run needs the owner's yes.

    modal run --detach sql_main_modal.py::main --approve PLAN_HASH --approve-usd USD --runs s204-sft,s204-grpo,s204-same --size STORE/size.json

`--size` is the result of the first test, if it ran on another machine.

The money limit, the ledgers and the claims are those of the check, on the same volume. So `total_usd` in sql_main_modal.json counts
the check too. The training is sql_main.py, from the same bundle as on Colab and Kaggle.
"""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import zipfile

import modal

from e10_data import HERE, check, read
from e10_modal import git_revision, image as e10_image


def ledger_module():
    """A private copy of sql_agent_modal with the limits of this experiment. The module of the check stays as it is."""
    spec = importlib.util.spec_from_file_location("sql_main_ledger", HERE / "sql_agent_modal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG = HERE / "sql_main_modal.json"
    module.JOBS = ("prepare", "check", "main")
    module.hard_seconds = lambda job: read(module.CONFIG)["limits"][f"{job}_seconds"]
    return module


ledger = ledger_module()
LIMITS = read(ledger.CONFIG)["limits"]
INPUTS, RUNS = "/agent-inputs", "/agent-runs"

image = (e10_image.add_local_python_source("sql_main_modal").add_local_file(HERE / "sql_agent_modal.py", "/root/sql_agent_modal.py")
         .add_local_file(ledger.CONFIG, "/root/sql_main_modal.json"))
app = modal.App("llm-lab-sql-main", image=image, include_source=False)
# Those of the check: the pinned files are already there, and its cost is in its ledgers.
inputs = modal.Volume.from_name("llm-lab-sql-agent-inputs", create_if_missing=False, version=2)
runs = modal.Volume.from_name("llm-lab-sql-agent-runs", create_if_missing=False, version=2)
claims = modal.Dict.from_name("llm-lab-sql-agent-claims", create_if_missing=False)


def refuse_other_code(store, files):
    """Runs that were started with another bundle must go on with that one."""
    seen, ours = store / "code.json", zipfile.ZipFile(io.BytesIO(files))
    if seen.exists():
        code = {n: hashlib.sha256(ours.read(n)).hexdigest() for n in sorted(ours.namelist()) if n.endswith((".py", ".json"))}
        check(read(seen) == code or not any(store.glob("s*/manifest*.json")), "Not started. The runs on the volume belong to another code or plan")


def run_main(root, files, lane, inputs_folder, *, usd, owner, size=None, commit=lambda: None, claim=lambda key: True, release=lambda key: None):
    """One paid attempt. It works on the lane until it is finished, or until the money or the time ends."""
    folder = Path(root) / read(ledger.CONFIG)["run_id"] / "main"
    refuse_other_code(folder / "store", files)         # Before it uses an attempt.
    with ledger.Watchdog(commit) as watchdog:
        entry, state = ledger.open_ledger(root, "main", usd, owner, ledger.firm(commit), claim, release), "failed"
        entry.commit, watchdog.saved = watchdog.save, time.time()
        end = time.time() + entry.cap - entry.used()
        watchdog.until = end + LIMITS["slack_seconds"]
        try:
            with TemporaryDirectory() as tmp, TemporaryDirectory() as outside:
                ledger.unpack(files, tmp)
                options = Path(outside) / "options.json"                       # Not next to the code, whose hashes are compared.
                options.write_text(json.dumps(dict(lanes=[lane], store=str(folder / "store"), inputs=str(inputs_folder), hours=24, until=end, size=size)))
                code = ledger.supervise([sys.executable, "-u", str(Path(tmp) / "sql_main.py"), "session", str(options)], entry, folder / "job.log")
            if code:
                raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            state = "stopped"                          # Never `done`: the next lane is another attempt of the same job.
        finally:
            entry.commit = ledger.firm(commit)
            entry.close(state)


@app.function(name="main-lane", gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs},
              timeout=ledger.function_timeout("main"), cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]),
              startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True, max_containers=1)
def run(files, lane, usd, size=None):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    runs.reload()
    owner = modal.current_function_call_id()
    run_main(RUNS, files, lane, INPUTS, usd=usd, owner=owner, size=size, commit=runs.commit, release=claims.pop,
             claim=lambda key: claims.put(key, owner, skip_if_exists=True) or claims.get(key) == owner)


def saved_ledgers():
    found = {}
    for entry in runs.listdir("/"):
        for job in ledger.JOBS:
            try:
                found[entry.path.strip("/"), job] = json.loads(b"".join(runs.read_file(f"{entry.path.strip('/')}/{job}/ledger.json")))["attempts"]
            except FileNotFoundError:
                pass
    return found


@app.local_entrypoint()
def main(runs: str, approve: str = "", approve_usd: float = 0.0, size: str = ""):
    import sql_main
    sql_main.approved(approve)
    lane, = sql_main.lanes_of([runs], read(sql_main.PLAN))
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    ledgers = saved_ledgers()
    # A silent one is dead. open_ledger closes it and charges it, and `approve` counts it until then.
    alive = [name for name, e in ledgers.items() if e and e[-1]["state"] == "running" and time.time() - e[-1]["beat"] <= ledger.STALE]
    check(not alive, "Not started. An attempt is still running")
    left = ledger.approve(ledgers, "main", approve_usd)
    print(f"${ledger.charged(ledgers):.2f} are charged so far, the check included. This attempt may run {left / 3600:.1f} h")
    run.spawn(sql_main.bundle(), lane, approve_usd, read(size) if size else None)
    print("Submitted. This computer may now sleep. Repeat the command to go on after a stop.")

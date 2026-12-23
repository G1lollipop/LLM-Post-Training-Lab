"""One E13 job per submission. See E13_RUNNER.md. Importing this module does not submit a job."""
import hashlib
import json
import os
from pathlib import Path
import time

import modal

import e13
import e13_stats as stats
from e10_data import HERE, check, checksum, environment, freeze, read
from e10_modal import git_revision, image as base
from sql_probe import file_hash, verify_model
from sql_score import task_hash

COST = stats.COST
LIMITS = COST["limits"]
INPUTS, ROOT = "/inputs", "/runs"
image = base.add_local_python_source(*e13.CLOUD)
for file in ("sql_probe.json", "sql_tasks.json", "e13_plan.json"):
    image = image.add_local_file(HERE / file, "/root/" + file)
app = modal.App("llm-lab-e13", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-probe-inputs")
runs = modal.Volume.from_name("llm-lab-e13-runs", create_if_missing=True, version=2)
queue = modal.Dict.from_name("llm-lab-e13-queue", create_if_missing=True)


def gpu(kind):
    return app.function(gpu="A10", cpu=tuple(COST["cpu"]), memory=tuple(x*1024 for x in COST["memory_gib"]),
                        timeout=LIMITS["seconds"][kind]+LIMITS["slack_seconds"],
                        startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True,
                        max_containers=1, volumes={INPUTS: inputs.with_mount_options(read_only=True), ROOT: runs})


def reconcile(index, owner):
    """Record a killed container only after the call has a terminal error. A live or ambiguous call stays locked."""
    ticket = queue.get(f"claim-{index}")
    check(ticket and queue.get(f"started-{index}") == owner and not queue.get(f"result-{index}"),
          "Not an unsettled started call")
    try:
        modal.FunctionCall.from_id(owner).get(timeout=0)
    except (modal.exception.FunctionTimeoutError, modal.exception.FunctionCallError):
        pass
    except ValueError as error:
        check(str(error) == "Automatic retry refused", "Unrecognized failure")
    else:
        raise ValueError("Call succeeded. Reconcile its artifacts instead")
    ledger = json.loads(b"".join(runs.read_file(f"{ticket['job']}/ledger.json")))
    last = ledger["attempts"][-1]
    check(last["owner"] == owner and last["state"] == "running", "No matching interrupted ledger")
    now = time.time()
    used = max(last["beat"]-last["start"], min(ticket["remaining"], now-last["start"]))
    result = dict(ticket=task_hash(ticket), done=False, seconds=used, elapsed=max(used, now-ticket["submitted"]),
                  lost=dict(owner=owner, beat=last["start"]+used))
    check(queue.put(f"result-{index}", result, skip_if_exists=True), "Already settled")


def execute(ticket, payload, kind):
    os.environ.update(HF_HUB_OFFLINE="1", PYTHONPATH="/root", HF_HUB_DISABLE_PROGRESS_BARS="1")
    index = ticket["index"]
    check(kind == ticket["kind"] and queue.get(f"claim-{index}") == ticket, "Unclaimed job")
    owner = modal.current_function_call_id()
    check(queue.put(f"started-{index}", owner, skip_if_exists=True), "Automatic retry refused")
    runs.reload()
    root = Path(ROOT)
    folder = root / ticket["job"]
    model = Path(INPUTS) / ".models" / stats.PLAN["model"]["name"]
    for name in (*e13.CLOUD, *e13.BASE, "e10_modal"):
        path = HERE / (name + ".py")
        check(file_hash(path) == ticket["sources"][path.name], "Image code changed")
    for name in ("sql_probe.json", "sql_tasks.json", "e13_plan.json"):
        check(file_hash(HERE / name) == ticket["sources"][name], "Image configuration changed")
    env = environment()
    check("A10" in env["gpu"], "Unexpected hardware")
    freeze(root / "environment.json", env)
    try:
        e13.run_job(stats, root, model, ticket, payload, owner, runs.commit, verify_model)
    finally:
        # Publish only after the ledger and the sealed outputs are durable.
        runs.commit()
        entries = read(folder / "ledger.json")["attempts"]
        last = entries[-1]
        check(last["owner"] == owner and last["state"] in ("done", "failed"), "Unresolved attempt")
        done = last["state"] == "done"
        result = dict(ticket=task_hash(ticket), done=done, seconds=last["beat"]-last["start"],
                      elapsed=max(time.time()-ticket["submitted"], last["beat"]-last["start"]),
                      total=sum(e["beat"]-e["start"] for e in entries),
                      seal=checksum(folder / "seal.json") if done else None)
        check(queue.put(f"result-{index}", result, skip_if_exists=True), "Duplicate result")
    return result["seconds"]


@gpu("start")
def start(ticket, payload):
    return execute(ticket, payload, "start")


@gpu("tune")
def tune(ticket, payload):
    return execute(ticket, payload, "tune")


@gpu("pair")
def pair(ticket, payload):
    return execute(ticket, payload, "pair")


@gpu("final")
def final(ticket, payload):
    return execute(ticket, payload, "final")


@app.local_entrypoint()
def main(job: str, month: str, approve_plan: str, approve_usd: float, spent_usd: float):
    sources = e13.manifest()
    revision = git_revision()
    check(not revision.endswith("-dirty") and approve_plan == sources["e13_plan.json"],
          "Use a clean checkout and the approved plan hash")
    model = stats.PLAN["model"]
    pinned = e13.PROBE["models"]["2b"]
    check(model["name"] == "2b" and all(model[k] == pinned[k] for k in ("repository", "revision")), "Wrong model")
    rows = e13.history(queue)
    ticket = e13.preflight(stats, rows, job, month, approve_usd, spent_usd, sources)
    if job == "final":
        from e13_final import export
        payload = export(rows, sources)
    else:
        payload = e13.practice(stats.PLAN, ticket["seed"])
    ticket.update(revision=revision, payload=hashlib.sha256(payload).hexdigest(), submitted=time.time())
    e13.reserve(queue, ticket)
    functions = dict(start=start, tune=tune, pair=pair, final=final)
    call = functions[ticket["kind"]].spawn(ticket, payload)
    print(f"Submitted {job} in slot {ticket['index']} as {call.object_id}. Reserved up to ${ticket['reserved']:.2f}.")

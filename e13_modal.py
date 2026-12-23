"""One E13 job per submission. See E13_RUNNER.md. Importing this module does not submit a job."""
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import modal

import e13
import e13_stats as stats
from e10_data import HERE, check, environment, freeze, read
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


def slot(index):
    ticket = queue.get(f"claim-{index}")
    check(ticket and ticket["index"] == index, "Unknown slot")
    try:
        entries = json.loads(b"".join(runs.read_file(f"{ticket['job']}/ledger.json")))["attempts"]
    except FileNotFoundError:
        entries = []
    return ticket, queue.get(f"started-{index}"), entries


def inspect_slot(index=None):
    if index is None:
        index = 0
        while queue.get(f"result-{index}") is not None:
            index += 1
        check(queue.get(f"claim-{index}"), "No unsettled slot")
    ticket, owner, entries = slot(index)
    print(dict(slot=index, job=ticket["job"], attempt=ticket["attempt"], owner=owner, ledger=entries,
               settled=queue.get(f"result-{index}") is not None))


def settle(ticket, entries, lost=None):
    last = entries[-1]
    used = last["beat"] - last["start"]
    overhead = LIMITS["startups_per_attempt"] * LIMITS["startup_seconds"] + LIMITS["slack_seconds"]
    elapsed = min(time.time()-ticket["submitted"], used+overhead)
    result = dict(ticket=task_hash(ticket), done=last["state"] == "done", seconds=used, lost=lost,
                  elapsed=max(elapsed, used), seal=last.get("seal"),
                  total=sum(e["beat"]-e["start"] for e in entries))
    check(queue.put(f"result-{ticket['index']}", result, skip_if_exists=True), "Already settled")
    return used


def reconcile(index, owner):
    """Fence an unstarted slot, recover a durable result, or charge a confirmed interruption."""
    ticket, started, entries = slot(index)
    check(not queue.get(f"result-{index}") and owner == (started or "unstarted"), "Wrong owner or settled slot")
    if owner == "unstarted":
        check(len(entries) == ticket["attempt"]-1, "Unexpected ledger for unstarted call")
        check(started or queue.put(f"started-{index}", owner, skip_if_exists=True), "Call already started")
    elif len(entries) == ticket["attempt"]:
        last = entries[-1]
        check(last["owner"] == owner, "Ledger owner changed")
        if last["state"] == "done":
            content = b"".join(runs.read_file(f"{ticket['job']}/seal.json"))
            check(hashlib.sha256(content).hexdigest() == last["seal"], "Completed seal changed")
            return settle(ticket, entries)
        if last["state"] == "failed":
            return settle(ticket, entries)
    if owner != "unstarted":
        require_terminal_error(owner)
        check(slot(index) == (ticket, started, entries), "Ledger changed during recovery. Inspect again")
    now = time.time()
    if len(entries) == ticket["attempt"]-1:
        start = ticket["submitted"]
        used = min(ticket["remaining"], max(0, now-start)) if owner != "unstarted" else 0
        missing = dict(owner=owner, state="lost", start=start, beat=start+used)
        return settle(ticket, entries+[missing], lost=missing)
    last = entries[-1]
    check(len(entries) == ticket["attempt"] and last["state"] == "running" and last["owner"] == owner,
          "Inconsistent interrupted ledger")
    last["beat"] = max(last["beat"], min(now, last["start"]+ticket["remaining"]))
    return settle(ticket, entries, lost=dict(owner=owner, beat=last["beat"]))


def require_terminal_error(owner):
    call = modal.FunctionCall.from_id(owner)
    try:
        call.get(timeout=0)
    except (modal.exception.FunctionTimeoutError, modal.exception.FunctionCallError, FileNotFoundError):
        pass
    except ValueError:
        pass  # A remote check raised. A live poll raises TimeoutError, which must propagate.
    else:
        raise ValueError("Call succeeded. Reconcile its artifacts instead")


def execute(ticket, payload, kind):
    # Modal starts the function timeout after startup. Count startup against the same deadline as well.
    def expired(*_):
        raise ValueError("Attempt deadline reached")
    left = ticket["submitted"] + ticket["remaining"] - time.time()
    check(left > 0, "Attempt expired before startup")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        return execute_claim(ticket, payload, kind)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def execute_claim(ticket, payload, kind):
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
        seconds = settle(ticket, entries)
    return seconds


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
    call = functions[ticket["kind"]].with_options(timeout=int(ticket["remaining"])).spawn(ticket, payload)
    print(f"Submitted {job} in slot {ticket['index']} as {call.object_id}. Reserved up to ${ticket['reserved']:.2f}.")

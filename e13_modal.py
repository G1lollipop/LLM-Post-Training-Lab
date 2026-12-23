"""One E13 job per submission. See E13_RUNNER.md. Importing this module does not submit a job."""
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time

import e13
import e13_stats as stats
from e10_data import HERE, check, environment, freeze, read
from sql_probe import file_hash, verify_model
from sql_score import task_hash

check("cost" in stats.PLAN, "This plan requires Kaggle. Modal is disabled.")
import modal
from e10_modal import git_revision, image as base

COST = stats.COST
LIMITS = COST["limits"]
INPUTS, ROOT = "/inputs", "/runs"
image = base.add_local_python_source(*e13.CLOUD)
for file in ("sql_probe.json", "sql_tasks.json", "e13_plan.json"):
    image = image.add_local_file(HERE / file, "/root/" + file)
app = modal.App("llm-lab-e13", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-probe-inputs")
runs = modal.Volume.from_name("llm-lab-e13-runs", create_if_missing=True, version=2)
journal = modal.Volume.from_name("llm-lab-e13-journal", create_if_missing=True, version=2)
queue = modal.Dict.from_name("llm-lab-e13-queue", create_if_missing=True)


def next_key(i):
    return "plan" if not i else f"{('claim', 'started', 'result')[(i-1)%3]}-{(i-1)//3}"


def save_snapshot(name, data):
    with journal.batch_upload() as batch:
        batch.put_file(io.BytesIO(json.dumps(data).encode()), "/" + name)


def checkpoint(records, key, value):
    """Persist the candidate before electing a writer. Only the winner may publish."""
    if records:
        check(read_queue() == records, "Queue changed before publication")
    check(key == next_key(len(records)), "Slot already claimed")
    updated = {**records, key: value}
    digest = task_hash(updated)
    name = f"{len(records):04}-{digest}.json"
    try:
        save_snapshot("pending-" + name, updated)
    except FileExistsError:
        check(json.loads(b"".join(journal.read_file("pending-" + name))) == updated, "Changed candidate")
    check(queue.put(key, digest, skip_if_exists=True), "Slot already claimed")
    save_snapshot(name, updated)
    check(read_queue() == updated, "Queue changed during publication")


def initialize(approve_plan):
    check(approve_plan == file_hash(e13.PLAN), "Wrong plan")
    check(all(Path(f.path).name.startswith("pending-0000-") for f in journal.listdir("/"))
          and not runs.listdir("/") and not dict(queue.items()), "Existing experiment. Restore its history instead")
    checkpoint({}, "plan", approve_plan)


def read_queue(*, restore=False):
    files = {Path(f.path).name for f in journal.listdir("/")}
    names = sorted(name for name in files if not name.startswith("pending-"))
    check(all(name.startswith(f"{i:04}-") for i, name in enumerate(names)),
          "Missing queue history. Restore the journal")
    data = json.loads(b"".join(journal.read_file(names[-1]))) if names else {}
    check(len(data) == len(names) and (not names or data.get("plan") == file_hash(e13.PLAN)),
          "Wrong plan or queue length")
    prefix, want = {}, {}
    for i, (key, value) in enumerate(data.items()):
        prefix[key] = value
        want[key] = task_hash(prefix)
        check(key == next_key(i) and names[i] == f"{i:04}-{want[key]}.json", "Broken queue history")
    locks = dict(queue.items())
    i = len(names)
    key = next_key(i)
    if restore and key in locks:
        name = f"{i:04}-{locks[key]}.json"
        check(locks.items() - want.items() == {(key, locks[key])}
              and "pending-" + name in files, "Queue locks conflict with the journal. Stop for review")
        candidate = json.loads(b"".join(journal.read_file("pending-" + name)))
        check(list(candidate) == [*data, key] and task_hash({k: candidate[k] for k in data}) == task_hash(data)
              and candidate["plan"] == file_hash(e13.PLAN) and task_hash(candidate) == locks[key],
              "Pending snapshot does not match the locked transition")
        check(dict(queue.items()) == locks, "Concurrent lock change")
        save_snapshot(name, candidate)
        return read_queue(restore=True)
    check(names, "Missing queue history. Restore the journal or initialize a new experiment explicitly")
    check(locks.items() <= want.items(), "Queue locks conflict with the journal. Stop for review")
    if restore and locks != want:
        check(not any(f.startswith(f"pending-{i:04}-") for f in files), "Uncertain pending lock. Stop for review")
        for key in want.keys() - locks.keys():
            check(queue.put(key, want[key], skip_if_exists=True), "Concurrent lock change")
        locks = dict(queue.items())
    check(locks == want, "Missing queue locks. Inspect the journal and restore expired locks before continuing")
    return data


def gpu(kind):
    return app.function(gpu="A10", cpu=tuple(COST["cpu"]), memory=tuple(x*1024 for x in COST["memory_gib"]),
                        timeout=LIMITS["seconds"][kind]+LIMITS["slack_seconds"],
                        startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True,
                        max_containers=1, volumes={INPUTS: inputs.with_mount_options(read_only=True), ROOT: runs})


def slot(index):
    records = read_queue()
    ticket = records.get(f"claim-{index}")
    check(ticket and ticket["index"] == index, "Unknown slot")
    try:
        entries = json.loads(b"".join(runs.read_file(f"{ticket['job']}/ledger.json")))["attempts"]
    except FileNotFoundError:
        entries = []
    return ticket, records.get(f"started-{index}"), entries, records


def inspect_slot(index=None):
    if index is None:
        records = read_queue()
        index = (len(records)-1)//3
        check(records.get(f"claim-{index}"), "No unsettled slot")
    ticket, owner, entries, records = slot(index)
    print(dict(slot=index, job=ticket["job"], attempt=ticket["attempt"], owner=owner, ledger=entries,
               settled=f"result-{index}" in records))


def settle(ticket, entries, lost=None):
    last = entries[-1]
    used = last["beat"] - last["start"]
    overhead = LIMITS["startups_per_attempt"] * LIMITS["startup_seconds"] + LIMITS["slack_seconds"]
    elapsed = min(time.time()-ticket["submitted"], used+overhead)
    result = dict(ticket=task_hash(ticket), done=last["state"] == "done", seconds=used, lost=lost,
                  elapsed=max(elapsed, used), seal=last.get("seal"),
                  total=sum(e["beat"]-e["start"] for e in entries))
    if last.get("no_rate"):
        result["no_rate"] = True
    records = read_queue()
    index = ticket["index"]
    check(records.get(f"claim-{index}") == ticket and records.get(f"started-{index}") == last["owner"],
          "Claim or owner changed")
    checkpoint(records, f"result-{index}", result)
    return used


def reconcile(index, owner):
    """Fence an unstarted slot, recover a durable result, or charge a confirmed interruption."""
    raw = slot(index)
    ticket, started, entries, records = raw
    if not entries and ticket["lost"] and "start" in ticket["lost"]:
        entries = [ticket["lost"]]
    check(f"result-{index}" not in records and owner == (started or "unstarted"), "Wrong owner or settled slot")
    if owner == "unstarted":
        check(len(entries) == ticket["attempt"]-1, "Unexpected ledger for unstarted call")
        if not started:
            checkpoint(records, f"started-{index}", owner)
    else:
        call = modal.FunctionCall.from_id(owner)
        check(call.object_id == owner, "Wrong call")
        try:
            call.get(timeout=0)
        except (modal.exception.FunctionTimeoutError, modal.exception.FunctionCallError):
            pass
        else:
            check(len(entries) == ticket["attempt"] and entries[-1]["state"] == "done",
                  "Successful call without a completed ledger")
        check(slot(index) == raw, "Slot changed during recovery. Inspect again")
    if len(entries) == ticket["attempt"]:
        last = entries[-1]
        check(last["owner"] == owner, "Ledger owner changed")
        if last["state"] == "done":
            content = b"".join(runs.read_file(f"{ticket['job']}/seal.json"))
            check(hashlib.sha256(content).hexdigest() == last["seal"], "Completed seal changed")
            return settle(ticket, entries)
        if last["state"] == "failed":
            return settle(ticket, entries)
    now = time.time()
    if len(entries) == ticket["attempt"]-1:
        start = ticket["submitted"]
        used = min(ticket["remaining"], max(0, now-start)) if owner != "unstarted" else 0
        missing = dict(owner=owner, state="lost", start=start, beat=start+used)
        return settle(ticket, entries+[missing], lost=missing)
    check(len(entries) == ticket["attempt"], "Inconsistent interrupted ledger")
    last = entries[-1]
    check(last["state"] == "running" and last["owner"] == owner,
          "Inconsistent interrupted ledger")
    last["beat"] = max(last["beat"], min(now, last["start"]+ticket["remaining"]))
    return settle(ticket, entries, lost=dict(owner=owner, beat=last["beat"]))


def execute(ticket, payload, kind):
    # Disabling pickle also disables Dict.items() in the worker. Type failures here
    # so recovery can distinguish a remote exception from a local client error.
    try:
        return timed_attempt(ticket, payload, kind)
    except Exception as error:
        raise modal.exception.FunctionCallError(repr(error)) from error


def timed_attempt(ticket, payload, kind):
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
    records = read_queue()
    check(kind == ticket["kind"] and records.get(f"claim-{index}") == ticket, "Unclaimed job")
    owner = modal.current_function_call_id()
    check(owner, "Missing call ID")
    checkpoint(records, f"started-{index}", owner)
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
    records = read_queue()
    rows = e13.history(records)
    ticket = e13.preflight(stats, rows, job, month, approve_usd, spent_usd, sources)
    if job == "final":
        from e13_final import export
        payload = export(rows, sources)
    else:
        payload = e13.practice(stats.PLAN, ticket["seed"])
    ticket.update(revision=revision, payload=hashlib.sha256(payload).hexdigest(), submitted=time.time())
    checkpoint(records, f"claim-{ticket['index']}", ticket)
    functions = dict(start=start, tune=tune, pair=pair, final=final)
    call = functions[ticket["kind"]].with_options(timeout=int(ticket["remaining"])).spawn(ticket, payload)
    print(f"Submitted {job} in slot {ticket['index']} as {call.object_id}. Reserved up to ${ticket['reserved']:.2f}.")

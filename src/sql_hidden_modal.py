"""One seed of the hidden-schema experiment on Modal: both arms at the same time, each in its own container with one T4.

    python sql_hidden_modal.py                                                                          Expected and largest cost. Contacts nothing
    modal run --detach src/sql_hidden_modal.py::main --runs RUNS --seed N --approve HASH --approve-usd 6.75     Starts it, or goes on
    modal run src/sql_hidden_modal.py::status --seed N                                                  Attempts, their cost and the bill. Never a score
    modal run src/sql_hidden_modal.py::fetch --runs RUNS --seed N                                       Copies what is finished

Two containers cost the same as one with two T4s, but none waits for the other, and a restart by Modal costs one arm only.
Money: all attempts of both arms of a seed together never cost more than `total_usd` of sql_hidden_modal.json. Every arm has a ledger with half of it, and what a
finished arm has left is for the other one. The ledger is that of sql_agent_modal.py. It bills every second at the upper rate, and a container without money
ends itself. If it hangs, Modal ends it after `attempt_seconds`, which two containers can pay too. Before a start the bill of the month is read, and the free credit must have room for the rest of the seed.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import modal

from e10_data import HERE, check, read
from e10_modal import git_revision, image as e10_image


def ledger_module():
    """A private copy of sql_agent_modal with the limits of one arm. The module of the check stays as it is."""
    spec = importlib.util.spec_from_file_location("sql_hidden_ledger", HERE / "sql_agent_modal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG = HERE / "sql_hidden_modal.json"
    module.hard_seconds = lambda job: read(module.CONFIG)["limits"]["arm_seconds"]           # The money ends an arm earlier.
    end_of = module.end_of
    module.end_of = lambda entry, job, now, gone: end_of(entry, "check", now, gone)          # A container that cannot save ends itself, as that of the check.
    return module


ledger = ledger_module()
LIMITS = read(ledger.CONFIG)["limits"]
ARMS, RUN_ID, PLACE = tuple(LIMITS["attempts"]), read(ledger.CONFIG)["run_id"], "Modal"
INPUTS, RUNS = "/agent-inputs", "/hidden-runs"
TIMEOUT = LIMITS["attempt_seconds"] + LIMITS["slack_seconds"]                # Modal ends a container after it, whatever happens inside.

image = (e10_image.add_local_python_source("sql_hidden_modal").add_local_file(HERE / "sql_agent_modal.py", "/root/sql_agent_modal.py")
         .add_local_file(ledger.CONFIG, "/root/sql_hidden_modal.json"))
app = modal.App("llm-lab-sql-hidden", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-agent-inputs", create_if_missing=False, version=2)             # The check has left the pinned files there. Only read.
volume = modal.Volume.from_name("llm-lab-sql-hidden-runs", create_if_missing=True, version=2)
claims = modal.Dict.from_name("llm-lab-sql-hidden-claims", create_if_missing=True)


# ---- Money ----

def cap_of(arm, found, usd):
    """USD for all attempts of this arm: half, or everything that the other arm has left if it is finished. found: {arm: its ledgers}."""
    total, (other,) = min(usd, LIMITS["total_usd"]), [a for a in ARMS if a != arm]
    return total - LIMITS["outside_usd"] - ledger.charged(found[other]) if ledger.finished(found[other].get((RUN_ID, other))) else total / 2


def room(bill, first, found):
    """Refuse if the free credit of this month has no room for what this seed may still cost. The bill comes late. So it counts at least as much as at the
    first start of the seed, plus its own ledgers. first: dict(month, usd), or None."""
    spent = sum(map(ledger.charged, found.values()))
    known = max(bill["usd"], first["usd"] + spent) if first and first["month"] == bill["month"] else bill["usd"]
    left, needed = LIMITS["free_usd_per_month"] - known, LIMITS["total_usd"] - spent
    check(left >= needed, f"Not started. This seed may still cost ${needed:.2f}, and the free credit of {bill['month']} has ${left:.2f} left")
    return left


def bill_now():
    """What the whole workspace has used in this month, before the credit."""
    try:
        return dict(month=time.strftime("%Y-%m", time.gmtime()), usd=float(modal.Workspace.from_context().billing.summary(cycle="this month").metered_cost))
    except Exception as error:
        raise ValueError(f"Not started. The bill could not be read ({type(error).__name__})") from None


def show_cost():
    config = read(ledger.CONFIG)
    low, high = (ledger.job_rate("grpo", upper=u) for u in (False, True))
    seconds = sum(config["expected_seconds"][a] + config["expected_seconds"]["rest"] + LIMITS["startup_seconds"] for a in ARMS)
    one = ledger.allowed({}, "grpo", LIMITS["total_usd"] / 2)
    print(f"One seed: {seconds / 3600:.1f} T4 hours, ${seconds * low:.2f} to ${seconds * high:.2f} (${low * 3600:.3f} to ${high * 3600:.3f} per hour). "
          f"Never more than ${LIMITS['total_usd']:.2f} for all attempts. An arm may first run {one / 3600:.2f} hours")


# ---- In the container ----

def run_arm(root, files, seed, arm, approval, inputs_folder, *, usd, owner, commit=lambda: None, claim=lambda key: True, release=lambda key: None):
    """One paid attempt at one arm. It goes on after the last saved batch or update, and ends when the arm is finished or the money is used up."""
    began, base = time.time(), Path(root) / f"seed-{seed}"
    found = {a: ledger.ledgers_of(base / a) for a in ARMS}
    if ledger.finished(found[arm].get((RUN_ID, arm))):
        return "Already finished"
    folder, cap = base / arm / RUN_ID / arm, cap_of(arm, found, usd)
    with ledger.Watchdog(commit) as watchdog:
        entry, state = ledger.open_ledger(base / arm, arm, cap, owner, ledger.firm(commit), claim, release), "failed"
        entry.commit, watchdog.saved = watchdog.save, time.time()
        end = min(time.time() + entry.cap - entry.used(), began + LIMITS["attempt_seconds"])
        watchdog.until = end + LIMITS["slack_seconds"]
        try:
            with TemporaryDirectory() as tmp, TemporaryDirectory() as outside:
                ledger.unpack(files, tmp)
                options = Path(outside) / "options.json"                       # Not next to the code, whose hashes are compared.
                options.write_text(json.dumps(dict(seed=seed, arms=[arm], store=str(folder / "store"), approval=approval, machine=PLACE, after="none",
                                                   inputs=str(inputs_folder), hours=24, until=end)))
                code = ledger.supervise([sys.executable, "-u", str(Path(tmp) / "sql_hidden_other.py"), "session", str(options)], entry, folder / "job.log")
            if code not in (0, 75):
                raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            state = "stopped" if code else "done"
            return state
        finally:
            entry.commit = ledger.firm(commit)
            entry.close(state)


@app.function(name="arm", gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: volume}, timeout=TIMEOUT,
              cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]), startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True,
              max_containers=len(ARMS))
def run(files, seed, arm, approval, usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    volume.reload()
    owner, name = modal.current_function_call_id(), f"s{seed}-{arm}-"
    return run_arm(RUNS, files, seed, arm, approval, INPUTS, usd=usd, owner=owner, commit=volume.commit, release=lambda key: claims.pop(name + key),
                   claim=lambda key: claims.put(name + key, owner, skip_if_exists=True) or claims.get(name + key) == owner)


# ---- On the owner's computer ----

def saved_ledgers(seed):
    """{arm: {(run ID, arm): attempts}} from the volume."""
    found = {}
    for arm in ARMS:
        try:
            found[arm] = {(RUN_ID, arm): json.loads(b"".join(volume.read_file(f"seed-{seed}/{arm}/{RUN_ID}/{arm}/ledger.json")))["attempts"]}
        except (FileNotFoundError, modal.exception.NotFoundError):
            found[arm] = {}
    return found


def alive(found):
    return [arm for arm in ARMS for entries in found[arm].values() if entries and entries[-1]["state"] == "running" and time.time() - entries[-1]["beat"] <= ledger.STALE]


@app.local_entrypoint()
def main(runs: str, seed: int, approve: str = "", approve_usd: float = 0.0):
    import sql_hidden_full as full
    import sql_hidden_other as other
    check(approve == full.approval(), f"Not started. Needs the owner's yes: --approve {full.approval()}")
    check(approve_usd >= LIMITS["total_usd"], f"Not started. Pass --approve-usd {LIMITS['total_usd']:.2f} to accept this limit for one seed")
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    found = saved_ledgers(seed)
    check(not alive(found), f"Not started. {' and '.join(alive(found))} may still be running")
    open_arms = [a for a in ARMS if not ledger.finished(found[a].get((RUN_ID, a)))]
    check(open_arms, "Both arms are finished. Use fetch")
    first = full.elsewhere(runs, seed) / "bill.json"
    bill = bill_now()
    left = room(bill, read(first) if first.exists() else None, found)
    hours = {a: ledger.approve(found[a], a, cap_of(a, found, approve_usd)) / 3600 for a in open_arms}
    other.claim_seed(runs, seed, PLACE)                # Last, so that a refused start claims nothing.
    if not first.exists():
        other.freeze(first, bill)
    files = other.bundle()
    for arm in open_arms:
        run.spawn(files, seed, arm, approve, approve_usd)
    print(f"Submitted {', '.join(f'{a} for at most {h:.1f} h' for a, h in hours.items())}. ${sum(map(ledger.charged, found.values())):.2f} are charged for this seed so far. "
          f"${left:.2f} of the free credit were left. This computer may now sleep. Repeat the command to go on after a stop.")


@app.local_entrypoint()
def status(seed: int):
    found, bill = saved_ledgers(seed), bill_now()
    print(json.dumps({a: dict(attempts=[e["state"] for es in found[a].values() for e in es], usd=round(ledger.charged(found[a]), 2)) for a in ARMS}, indent=1))
    print(f"The whole workspace has used ${bill['usd']:.2f} in {bill['month']}")


@app.local_entrypoint()
def fetch(runs: str, seed: int):
    """Only what is finished. The hashes in files.json are checked when both arms are put together."""
    import sql_hidden_other as other
    found = saved_ledgers(seed)
    done = [a for a in ARMS if ledger.finished(found[a].get((RUN_ID, a)))]
    print("Finished:", ", ".join(done) or "nothing yet")
    for arm in done:
        store, target = f"seed-{seed}/{arm}/{RUN_ID}/{arm}/store", other.arm_store(runs, seed, arm)
        for entry in volume.listdir(store, recursive=True):
            name = Path(entry.path.strip("/")).relative_to(store)
            if entry.type == modal.volume.FileEntryType.FILE:
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                (target / name).write_bytes(b"".join(volume.read_file(entry.path)))
    if len(done) == len(ARMS):
        other.merge(runs, seed)


if __name__ == "__main__":
    show_cost()

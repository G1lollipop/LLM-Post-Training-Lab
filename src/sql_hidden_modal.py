"""One seed of the hidden-schema experiment on Modal: both arms at the same time, each in its own container with one T4.

    python sql_hidden_modal.py                                                                     Expected and largest cost. Contacts nothing
    modal run src/sql_hidden_modal.py::selfcheck --approve-usd 0.1                                 Builds the image and checks everything without a GPU
    modal run --detach src/sql_hidden_modal.py::main --runs RUNS --seed N --approve HASH --approve-usd 6.75     Starts the seed, or goes on
    modal run src/sql_hidden_modal.py::status --seed N                                             Attempts and their cost. Never a score
    modal run src/sql_hidden_modal.py::fetch --runs RUNS --seed N [--unfinished]                   Copies what is finished, or what was saved so far
    modal run src/sql_hidden_modal.py::release --runs RUNS --seed N                                Gives up a seed that has trained nothing

Two containers cost the same as one with two T4s, but none waits for the other, and a restart by Modal costs one arm only.
Python, SQLite and the packages are installed as on Kaggle. The Python of the image itself only runs this file.
Money: all attempts of both arms of a seed together never cost more than `total_usd` of sql_hidden_modal.json. Every arm has a ledger with half of it, and what a
finished arm has left is for the other one. The ledger is that of sql_agent_modal.py. It bills every second at the upper rate, and a container without money
ends itself. Every container is counted before it does anything, so one that dies without a ledger entry is charged too.
"""
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import uuid

import modal

from e10_data import HERE, SOURCES, check, freeze, read
from e10_modal import BASE, git_revision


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
LIMITS, CHECK = (read(ledger.CONFIG)[k] for k in ("limits", "check"))
ARMS, RUN_ID, PLACE = tuple(LIMITS["attempts"]), read(ledger.CONFIG)["run_id"], "Modal"
INPUTS, RUNS, PYTHON = "/agent-inputs", "/hidden-runs", "/env/bin/python"
TIMEOUT = LIMITS["attempt_seconds"] + LIMITS["slack_seconds"]                # Modal ends a container after it, whatever happens inside.

# The commands of e13_kernel.install(), which Kaggle and Colab use. Its uv was 0.14.0 on 28 December 2026. The image has a Python 3.12.16 too, with an older
# SQLite, so uv must be told to take its own.
image = (modal.Image.from_registry(BASE)
         .run_commands("python -m pip install -q uv==0.14.0", "UV_PYTHON_INSTALL_DIR=/opt/python uv venv -q --managed-python --python 3.12.16 /env")
         .add_local_file(HERE / "e10_requirements.txt", "/root/e10_requirements.txt", copy=True)
         .run_commands(f"uv pip install -q --python {PYTHON} --index-strategy unsafe-best-match -r /root/e10_requirements.txt")
         .add_local_python_source("sql_hidden_modal", "e10_modal", *SOURCES)
         .add_local_file(HERE / "e10_plan.json", "/root/e10_plan.json").add_local_file(HERE / "e10_ids.json", "/root/e10_ids.json")
         .add_local_file(HERE / "sql_agent_modal.py", "/root/sql_agent_modal.py").add_local_file(ledger.CONFIG, "/root/sql_hidden_modal.json"))
app = modal.App("llm-lab-sql-hidden", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-sql-agent-inputs", create_if_missing=False, version=2)             # The check has left the pinned files there. Only read.
volume = modal.Volume.from_name("llm-lab-sql-hidden-runs", create_if_missing=True, version=2)
claims = modal.Dict.from_name("llm-lab-sql-hidden-claims", create_if_missing=True)


# ---- Money ----

def spent(arm, found, boots):
    """USD of one arm: its ledger, and every container that is not in it. found: {arm: its ledgers}, boots: {arm: containers that have begun}."""
    unseen = max(0, boots[arm] - sum(map(len, found[arm].values())))
    return ledger.charged(found[arm]) + unseen * (LIMITS["startup_seconds"] + LIMITS["boot_seconds"]) * ledger.job_rate(arm, upper=True)


def cap_of(arm, found, boots, usd):
    """USD for the ledger of this arm: half, or everything that the other arm has left if it is finished."""
    total, (other,) = min(usd, LIMITS["total_usd"]), [a for a in ARMS if a != arm]
    share = total - LIMITS["outside_usd"] - spent(other, found, boots) if ledger.finished(found[other].get((RUN_ID, other))) else total / 2
    return share - (spent(arm, found, boots) - ledger.charged(found[arm]))


def startable(found, boots, usd):
    """({arm: seconds it may run}, {arm: why it cannot}) of the unfinished arms. One without money does not stop the other, which may leave it some."""
    ready, refused = {}, {}
    for arm in ARMS:
        if not ledger.finished(found[arm].get((RUN_ID, arm))):
            try:
                check(boots[arm] < LIMITS["boots"], f"Not started. {boots[arm]} containers of {arm} have begun. Look for the cause first")
                ready[arm] = ledger.approve(found[arm], arm, cap_of(arm, found, boots, usd))
            except ValueError as error:
                refused[arm] = str(error)
    return ready, refused


def timeout_of(ready, found, boots, usd):
    """Seconds after which Modal ends every container of this start. Even if all of them hang until then, the seed keeps its limit."""
    money = min(usd, LIMITS["total_usd"]) - sum(spent(a, found, boots) + LIMITS["outside_usd"] for a in ARMS)
    each = money / len(ready) / ledger.job_rate("grpo", upper=True) - LIMITS["startup_seconds"]
    return int(min(TIMEOUT, max(ready.values()) + LIMITS["slack_seconds"], each))


def credit_used(summary):
    """What counts against the free credit: the cost after all other adjustments, as free storage. `Credits` is negative."""
    check("Credits" in summary.adjustments, "Not started. The bill does not say how much credit is used")
    return float(summary.billed_cost - summary.adjustments["Credits"])


def bill_now():
    """The whole workspace in this month."""
    try:
        summary = modal.Workspace.from_context().billing.summary(cycle="this month")
        return dict(month=summary.start.strftime("%Y-%m"), usd=credit_used(summary))
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Not started. The bill could not be read ({type(error).__name__})") from None


def room(bill, first, known, needed):
    """Refuse if the free credit of this month has no room for `needed`. The bill comes late. So it counts at least as much as at the first start of the seed,
    plus what this seed has used since (`known`). first: the bill of that start, or None."""
    used = max(bill["usd"], first["usd"] + known) if first and first["month"] == bill["month"] else bill["usd"]
    left = LIMITS["free_usd_per_month"] - used
    check(left >= needed, f"Not started. This may still cost ${needed:.2f}, and the free credit of {bill['month']} has ${left:.2f} left")
    return left


def show_cost():
    config = read(ledger.CONFIG)
    low, high = (ledger.job_rate("grpo", upper=u) for u in (False, True))
    seconds = sum(config["expected_seconds"][a] + config["expected_seconds"]["rest"] + LIMITS["startup_seconds"] for a in ARMS)
    print(f"One seed: {seconds / 3600:.1f} T4 hours, ${seconds * low:.2f} to ${seconds * high:.2f} (${low * 3600:.3f} to ${high * 3600:.3f} per hour). "
          f"Never more than ${LIMITS['total_usd']:.2f} for all attempts. An arm may first run {LIMITS['attempt_seconds'] / 3600:.2f} hours")
    print(f"The check without a GPU: at most ${check_usd():.2f}, and the building of the image, which should cost some cents")


def check_usd():
    rate = ledger.rate(dict(CHECK, gpu="none"), read(ledger.CONFIG)["prices_usd_per_second"], upper=True)
    return (CHECK["seconds"] + LIMITS["startup_seconds"]) * rate


# ---- In the container ----

def run_arm(root, files, seed, arm, approval, inputs_folder, *, usd, seconds, owner, began=None, boots=None, python=sys.executable, opened=lambda: None,
            commit=lambda: None, claim=lambda key: True, release=lambda key: None):
    """One paid attempt at one arm. It goes on after the last saved batch or update, and ends when the arm is finished or the money or its `seconds` are used up.
    began: when the container began. boots: the containers before this one."""
    began, base = began or time.time(), Path(root) / f"seed-{seed}"
    found = {a: ledger.ledgers_of(base / a) for a in ARMS}
    if ledger.finished(found[arm].get((RUN_ID, arm))):
        return "Already finished"
    folder, cap = base / arm / RUN_ID / arm, cap_of(arm, found, boots or dict.fromkeys(ARMS, 0), usd)
    with ledger.Watchdog(commit) as watchdog:
        entry, state = ledger.open_ledger(base / arm, arm, cap, owner, ledger.firm(commit), claim, release), "failed"
        opened()
        entry.entries[-1]["start"] = began             # The time before the ledger is paid as well.
        entry.commit, watchdog.saved = watchdog.save, time.time()
        end = min(time.time() + entry.cap - entry.used(), began + seconds)
        watchdog.until = end + LIMITS["slack_seconds"]
        try:
            with TemporaryDirectory() as tmp, TemporaryDirectory() as outside:
                ledger.unpack(files, tmp)
                options = Path(outside) / "options.json"                       # Not next to the code, whose hashes are compared.
                options.write_text(json.dumps(dict(seed=seed, arms=[arm], store=str(folder / "store"), approval=approval, machine=PLACE, after="none",
                                                   inputs=str(inputs_folder), hours=24, until=end)))
                code = ledger.supervise([python, "-u", str(Path(tmp) / "sql_hidden_other.py"), "session", str(options)], entry, folder / "job.log")
            if code not in (0, 75):
                raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            state = "stopped" if code else "done"
            return state
        finally:
            entry.commit = ledger.firm(commit)
            entry.close(state)


def boots_of(seed):
    """{arm: how many containers have begun}. Each one takes the next free number before it does anything else."""
    return {arm: next(n for n in itertools.count() if claims.get(f"s{seed}-{arm}-boot-{n + 1}") is None) for arm in ARMS}


@app.function(name="arm", gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: volume}, timeout=TIMEOUT,
              cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]), startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True,
              max_containers=len(ARMS))
def run(files, seed, arm, approval, usd, seconds, start):
    began, owner, name = time.time(), modal.current_function_call_id(), f"s{seed}-{arm}-"
    clock = threading.Timer(LIMITS["boot_seconds"], os._exit, (1,))            # No container waits longer than it is charged for.
    clock.daemon = True
    clock.start()
    number = next(n for n in itertools.count(1) if claims.put(f"{name}boot-{n}", began, skip_if_exists=True))
    try:
        check(number <= LIMITS["boots"], f"{number - 1} containers of {arm} have begun. Look for the cause first")
        check(claims.get(f"s{seed}-start") == start, "A later start or a release has taken the place of this one, which waited for a T4")
        os.environ.pop("PYTHONPATH", None)             # The packages of the Modal client are not for the job.
        os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
        volume.reload()
        return run_arm(RUNS, files, seed, arm, approval, INPUTS, usd=usd, seconds=seconds, owner=owner, began=began, boots=dict(boots_of(seed), **{arm: number - 1}), python=PYTHON,
                       opened=clock.cancel, commit=volume.commit, release=lambda key: claims.pop(name + key),
                       claim=lambda key: claims.put(name + key, owner, skip_if_exists=True) or claims.get(name + key) == owner)
    finally:
        clock.cancel()


@app.function(name="selfcheck", volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: volume}, timeout=CHECK["seconds"], cpu=tuple(CHECK["cpu"]),
              memory=tuple(CHECK["memory_mib"]), startup_timeout=LIMITS["startup_seconds"], retries=0, single_use_containers=True, max_containers=1)
def look(files, key):
    return checked(files, key, RUNS, INPUTS, PYTHON, volume.commit)


def checked(files, key, root, inputs_folder, python, commit):
    """The self-checks of the job in its own Python. The volume keeps the result for exactly this code and image."""
    with TemporaryDirectory() as tmp:
        ledger.unpack(files, tmp)
        done = subprocess.run([python, "-u", str(Path(tmp) / "sql_hidden_other.py"), "selfcheck", str(inputs_folder)], capture_output=True, text=True,
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    check(done.returncode == 0, f"The check failed: {done.stderr[-1500:]}")
    found = json.loads(done.stdout.splitlines()[-1])
    (Path(root) / "checks").mkdir(parents=True, exist_ok=True)
    freeze(Path(root) / "checks" / f"{key}.json", found)
    commit()
    return found


# ---- On the owner's computer ----

def key_of(files):
    """The code of the job, and everything that this launcher puts into the image."""
    names = [f"{n}.py" for n in ("sql_hidden_modal", "sql_agent_modal", "e10_modal", *SOURCES)] + [ledger.CONFIG.name, "e10_requirements.txt"]
    parts = [files] + [(HERE / n).read_bytes().replace(b"\r\n", b"\n") for n in names]
    return hashlib.sha256(b"".join(hashlib.sha256(p).digest() for p in parts)).hexdigest()


def saved(path):
    """A small file of the volume, or None."""
    try:
        return json.loads(b"".join(volume.read_file(path)))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None


def saved_ledgers(seed):
    """{arm: {(run ID, arm): attempts}} from the volume."""
    found = {arm: saved(f"seed-{seed}/{arm}/{RUN_ID}/{arm}/ledger.json") for arm in ARMS}
    return {arm: {(RUN_ID, arm): value["attempts"]} if value else {} for arm, value in found.items()}


def alive(seed, found, boots):
    """Arms with a container that may still run: a ledger with a late sign of life, or a container that has begun just now and is not in a ledger yet."""
    def recent(when, seconds):
        return time.time() - when <= seconds
    return [arm for arm in ARMS if any(e[-1]["state"] == "running" and recent(e[-1]["beat"], ledger.STALE) for e in found[arm].values() if e)
            or boots[arm] > sum(map(len, found[arm].values())) and recent(claims.get(f"s{seed}-{arm}-boot-{boots[arm]}"), LIMITS["boot_seconds"])]


@app.local_entrypoint()
def selfcheck(approve_usd: float = 0.0):
    import sql_hidden_other as other
    check(approve_usd >= CHECK["usd"], f"Not started. Pass --approve-usd {CHECK['usd']:.2f} to accept this cost")
    room(bill_now(), None, 0, CHECK["usd"])
    files = other.bundle()
    print("Passed:", json.dumps(look.remote(files, key_of(files))))


@app.local_entrypoint()
def main(runs: str, seed: int, approve: str = "", approve_usd: float = 0.0):
    import sql_hidden_full as full
    import sql_hidden_other as other
    check(approve == full.approval(), f"Not started. Needs the owner's yes: --approve {full.approval()}")
    check(approve_usd >= LIMITS["total_usd"], f"Not started. Pass --approve-usd {LIMITS['total_usd']:.2f} to accept this limit for one seed")
    check(not git_revision().endswith("-dirty"), "Not started. Commit or discard local changes first")
    files = other.bundle()
    check((saved(f"checks/{key_of(files)}.json") or {}).get("passed"), "Not started. Run `selfcheck` first. It has not passed with this code")
    found, boots = saved_ledgers(seed), boots_of(seed)
    running = alive(seed, found, boots)
    check(not running, f"Not started. {' and '.join(running)} may still be running")
    ready, refused = startable(found, boots, approve_usd)
    check(ready or refused, "Both arms are finished. Use fetch")
    check(ready, " ".join(refused.values()))
    timeout = timeout_of(ready, found, boots, approve_usd)
    check(timeout - LIMITS["slack_seconds"] >= min(LIMITS["least_seconds"].values()), "Not started. The money that is left is not enough for another attempt")
    first, known = full.elsewhere(runs, seed) / "bill.json", sum(spent(a, found, boots) for a in ARMS)
    bill = bill_now()
    left = room(bill, read(first) if first.exists() else None, known, LIMITS["total_usd"] - known)
    other.claim_seed(runs, seed, PLACE)                # Last, so that a refused start claims nothing.
    if not first.exists():
        freeze(first, bill)
    start = uuid.uuid4().hex
    claims.put(f"s{seed}-start", start)                # Containers of an earlier start that still wait for a T4 now end at once.
    seconds = timeout - LIMITS["slack_seconds"]
    jobs = [(files, seed, arm, approve, approve_usd, seconds, start) for arm in ready]
    # One spawn_map for all arms: a detached app stays until all of its jobs have ended, but of several `spawn` only the last one is kept alive.
    (run if timeout == TIMEOUT else run.with_options(timeout=timeout)).spawn_map(*zip(*jobs))
    for text in refused.values():
        print(text)
    print(f"Submitted {' and '.join(ready)} for at most {seconds / 3600:.1f} h. ${known:.2f} are charged for this seed so far. ${left:.2f} of the free credit were left. "
          "This computer may now sleep. Repeat the command to go on after a stop.")


@app.local_entrypoint()
def status(seed: int):
    found, boots = saved_ledgers(seed), boots_of(seed)
    print(json.dumps({a: dict(attempts=[e["state"] for es in found[a].values() for e in es], containers=boots[a], usd=round(spent(a, found, boots), 2)) for a in ARMS}, indent=1))
    print(f"${LIMITS['free_usd_per_month'] - bill_now()['usd']:.2f} of the free credit are left in this month")


def files_in(folder):
    try:
        return [e.path.strip("/") for e in volume.listdir(folder, recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    except (FileNotFoundError, modal.exception.NotFoundError):
        return []


@app.local_entrypoint()
def fetch(runs: str, seed: int, unfinished: bool = False):
    """The hashes in files.json are checked when both arms are put together. `unfinished`: also an arm that has stopped, to look at it and decide."""
    import sql_hidden_full as full
    import sql_hidden_other as other
    check((folder := full.elsewhere(runs, seed) / "machine.json").exists() and read(folder)["place"] == PLACE, f"Seed {seed} is not claimed for Modal in {runs}")
    found = saved_ledgers(seed)
    running, done = alive(seed, found, boots_of(seed)), [a for a in ARMS if ledger.finished(found[a].get((RUN_ID, a)))]
    print("Finished:", ", ".join(done) or "nothing yet")
    if unfinished and running:
        print("May still be running, so not copied:", ", ".join(running))
    for arm in [a for a in ARMS if a in done or unfinished and a not in running]:
        folder, target = f"seed-{seed}/{arm}/{RUN_ID}/{arm}", other.arm_store(runs, seed, arm)
        new = target.with_suffix(".new")
        shutil.rmtree(new, ignore_errors=True)
        names = files_in(f"{folder}/store")
        for name in names:
            path = new / Path(name).relative_to(f"{folder}/store")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(volume.read_file(name)))
        if names:                                      # Files of an older copy must not stay.
            shutil.rmtree(target, ignore_errors=True)
            new.rename(target)
            print("Copied", arm, "" if arm in done else "(not finished)")
    if len(done) == len(ARMS):
        other.merge(runs, seed)


@app.local_entrypoint()
def release(runs: str, seed: int):
    import sql_hidden_other as other
    before = claims.get(f"s{seed}-start")
    claims.put(f"s{seed}-start", "released")           # First, so that no container begins during the look. One that waits for a T4 ends at once.
    try:
        running = alive(seed, saved_ledgers(seed), boots_of(seed))
        check(not running, f"{' and '.join(running)} may still be running. Seed {seed} is not released")
        work = [n for a in ARMS for n in files_in(f"seed-{seed}/{a}/{RUN_ID}/{a}/store") if any(Path(n).match(p) for p in ("rollouts/batch-*.json", "train/state-*.pt", "train/adapter/*"))]
        check(not work, f"Seed {seed} has saved work on Modal. It is not released")
        other.release(runs, seed, PLACE)
    except BaseException:
        claims.put(f"s{seed}-start", before)
        raise


if __name__ == "__main__":
    show_cost()

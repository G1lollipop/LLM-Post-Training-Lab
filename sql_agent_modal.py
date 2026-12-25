"""The SQL agent check on one Modal T4: the money limit, the ledgers and the work inside the container. Does not import Modal.

    python sql_agent_modal.py       Rates, expected cost and the largest cost. Contacts nothing

sql_agent_modal_app.py starts it. The steps are those of sql_agent_check.py, from the same bundle as on Kaggle.
"""
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from e10_job import STALE, Ledger, rate, supervise
from evaluate_gsm8k import _atomic_json

CONFIG = HERE / "sql_agent_modal.json"
JOBS = ("prepare", "check")
STEPS = 9                      # Of sql_agent_check.py.
PACKAGES = ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "numpy")
UNSAVED = 600                  # The check ends itself after this many seconds without a saved volume.


# ---- Money ----

def job_rate(job, *, upper):
    """USD per second. The upper rate bills CPU and memory at their hard limits."""
    config = read(CONFIG)
    return rate(dict(config["limits"], gpu="none" if job == "prepare" else config["limits"]["gpu"]), config["prices_usd_per_second"], upper=upper)


def hard_seconds(job):
    """What all attempts of a job may use together. For the check it is the hard stop of the plan."""
    return read(CONFIG)["limits"]["prepare_seconds"] if job == "prepare" else read(HERE / "sql_agent_plan.json")["limits"]["seconds"]


def function_timeout(job):
    return hard_seconds(job) + read(CONFIG)["limits"]["slack_seconds"]


def overhead():
    limits = read(CONFIG)["limits"]
    return limits["startup_seconds"] + limits["slack_seconds"]


def end_of(entry, job, now, gone):
    """When an attempt ended. If it left no end, the latest moment that is possible. `gone` means that it cannot run any more."""
    if entry["state"] != "running":
        return entry["beat"]
    latest = entry["start"] + function_timeout(job)
    if not gone and now - entry["beat"] <= STALE:
        return latest                                  # It may use all of its time.
    # The watchdog ends a check that is not saved. `prepare` saves only between its downloads.
    return max(entry["beat"], min(now, latest, *([entry["beat"] + STALE] if job == "check" else [])))


def used(entries, job):
    """Seconds of all attempts."""
    return sum(end_of(e, job, time.time(), False) - e["start"] for e in entries)


def charged(ledgers):
    """USD of all attempts of all runs at the upper rate, each with a full start-up and the slack at its end."""
    return sum((used(entries, job) + len(entries) * overhead()) * job_rate(job, upper=True) for (_, job), entries in ledgers.items())


def allowed(ledgers, job, usd):
    """Seconds that the next attempt may run. Neither the money nor the hours start again with a new run ID."""
    limits = read(CONFIG)["limits"]
    money = min(usd, limits["total_usd"]) - limits["outside_usd"] - charged(ledgers)
    hours = hard_seconds(job) - sum(used(entries, j) for (_, j), entries in ledgers.items() if j == job)
    return min(hours, money / job_rate(job, upper=True) - overhead())


def approve(ledgers, job, usd):
    """Refuse a start that has too little money, time or attempts left. Returns the seconds it may run."""
    limits, left = read(CONFIG)["limits"], allowed(ledgers, job, usd)
    entries = ledgers.get((read(CONFIG)["run_id"], job), [])
    check(len(entries) < limits["attempts"][job], f"Not started. {job} has used its {limits['attempts'][job]} attempts")
    check(left >= limits["least_seconds"][job], f"Not started. {job} may run only {max(left, 0):.0f} more seconds. ${charged(ledgers):.2f} are charged, "
          f"${limits['outside_usd']:.2f} are kept free, and the limit is ${min(usd, limits['total_usd']):.2f} for everything")
    return left


def show_cost():
    limits, expected = read(CONFIG)["limits"], read(CONFIG)["expected_seconds"]
    before = {("", "prepare"): [dict(start=0, beat=expected["prepare"], state="done")]}
    for job in JOBS:
        low, high = (job_rate(job, upper=u) for u in (False, True))
        most = allowed(before if job == "check" else {}, job, limits["total_usd"])
        print(f"{job}: {expected[job] / 3600:.2f} h expected, ${expected[job] * low:.2f} to ${expected[job] * high:.2f}. At most {most / 3600:.2f} h, "
              f"${(most + overhead()) * high:.2f}. ${low * 3600:.3f} to ${high * 3600:.3f} per hour")
    print(f"All attempts together: at most ${limits['total_usd']:.2f}, with ${limits['outside_usd']:.2f} of it kept free for the image and refused starts")


# ---- Ledger ----

def ledgers_of(root):
    return {(p.parts[-3], p.parts[-2]): read(p)["attempts"] for p in sorted(Path(root).glob("*/*/ledger.json"))}


def finished(entries):
    return bool(entries) and entries[-1]["state"] == "done"


def firm(commit, tries=3, pause=10):
    """For the start and the end of an attempt: try a few times, then fail."""
    def save():
        for left in reversed(range(tries)):
            try:
                return commit()
            except Exception:
                if not left:
                    raise
                time.sleep(pause)
    return save


class Watchdog:
    """For the time between them. Saves the volume. Ends the whole process at `until`, or when nothing was saved for a long time, also if saving hangs."""

    def __init__(self, commit):
        self.commit, self.saved, self.until, self.stop = commit, time.time(), float("inf"), threading.Event()

    def save(self):
        try:
            self.commit()
            self.saved = time.time()
        except Exception as error:                     # One failure must not end a run of hours.
            print("The volume was not saved:", type(error).__name__, flush=True)

    def late(self):
        return time.time() > min(self.until, self.saved + UNSAVED)

    def watch(self):
        while not self.stop.wait(5):
            if self.late():
                os._exit(1)

    def __enter__(self):
        threading.Thread(target=self.watch, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.stop.set()


def open_ledger(root, job, usd, owner, commit, claim, release=lambda key: None):
    """Start one attempt, or stop. Returns only after `commit` has saved the attempt, so no work starts without it.

    Modal may move a call to another container and start it again. It has the same owner, takes over at once as a new
    attempt, and pays for the lost one. `claim(key)` returns True only for the first owner of a key. The key is the number of
    the attempt over all jobs and run IDs, so of two calls that do not see each other in the ledgers yet, only one can start.
    """
    run_id, limits = read(CONFIG)["run_id"], read(CONFIG)["limits"]
    folder, ledgers = Path(root) / run_id / job, ledgers_of(root)
    entries = ledgers.get((run_id, job), [])
    check(entries or not folder.exists(), f"{job} has a folder but no ledger, so its cost is unknown. Not started")
    if entries and entries[-1]["state"] == "running":
        last, now = entries[-1], time.time()
        check(last["owner"] == owner or now - last["beat"] > STALE, "Another attempt of this job may still be running")
        last.update(beat=end_of(last, job, now, True), state="lost")
        _atomic_json(folder / "ledger.json", dict(attempts=entries))
        commit()
    left = approve(ledgers, job, usd)
    key = f"attempt-{sum(map(len, ledgers.values())) + 1}"
    check(claim(key), f"Another call has just claimed {key}. If nothing of this app is running, see SQL_AGENT.md")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        return Ledger(folder / "ledger.json", owner, used(entries, job) + left, limits["attempts"][job], commit)
    except Exception:
        release(key)                                   # Not started, so the next call may have this number.
        raise


# ---- Work inside the containers ----

def unpack(files, folder):
    with zipfile.ZipFile(io.BytesIO(files)) as archive:
        check(all(Path(n).name == n for n in archive.namelist()), "Unexpected path in the bundle")
        archive.extractall(folder)


def prepare(root, inputs, files, download, *, usd, owner, commit, claim, release=lambda key: None):
    """CPU only: the pinned files of both models and the Spider archive. `download(repository, revision, names, kind)` returns a folder."""
    if finished(ledgers_of(root).get((read(CONFIG)["run_id"], "prepare"))):
        return "Already finished"
    ledger, state = open_ledger(root, "prepare", usd, owner, firm(commit), claim, release), "failed"
    try:
        with zipfile.ZipFile(io.BytesIO(files)) as archive:
            plan = json.loads(archive.read("sql_agent_plan.json"))
        repository, rest = plan["data"]["url"].removeprefix("https://huggingface.co/datasets/").split("/resolve/")
        revision, name = rest.split("/")
        wanted = [(f"models/{key}", m["repository"], m["revision"], m["files"], "model") for key, m in plan["models"].items()]
        for target, source, commit_id, hashes, kind in wanted + [("data", repository, revision, {name: plan["data"]["sha256"]}, "dataset")]:
            folder, target = Path(download(source, commit_id, list(hashes), kind)), Path(inputs) / target
            target.mkdir(parents=True, exist_ok=True)
            for file, sha256 in hashes.items():
                check(checksum(folder / file) == sha256, f"{file} is not the pinned file")
                shutil.copyfile(folder / file, target / file)
            ledger.beat()
        state = "done"
    finally:
        ledger.close(state)
    return "Both models and the Spider archive are ready"


def session(tmp, out, inputs, until):
    """sql_agent_check.session() on Modal. Only the installation, the downloads and the start of the clock differ."""
    import sql_agent_check as program
    tmp, out, inputs, until = Path(tmp).resolve(), Path(out).resolve(), Path(inputs).resolve(), float(until)

    def install(tmp, claim, began):
        """The image has the packages of the lock file."""
        pins = dict(line.split("==") for line in (tmp / "e10_requirements.txt").read_text(encoding="utf-8").splitlines() if "==" in line)
        found = {name: metadata.version(name) for name in PACKAGES}
        check(found == {name: pins[name] for name in PACKAGES}, f"Package versions differ from the lock: {found}")
        os.symlink(inputs / "models/official", tmp / "model", target_is_directory=True)
        return sys.executable

    def fetch(tmp, plan, deadline):
        os.symlink(inputs / "models/base", tmp / "models/base", target_is_directory=True)
        files = {tmp / "models" / key / name: sha256 for key, m in plan["models"].items() for name, sha256 in m["files"].items()}
        archive = inputs / "data" / Path(plan["data"]["url"]).name
        for path, sha256 in {**files, archive: plan["data"]["sha256"]}.items():
            check(checksum(path) == sha256, f"{path.name} is not the pinned file")
        program.unpack_spider(archive, tmp / "spider")
    sys.modules["e13_kernel"], program.fetch = SimpleNamespace(install=install), fetch
    # The session counts its own hours, but not those of a lost container. The ledger does, so its end counts.
    log = out / program.NAME / "sessions.json"
    logged = sum(s["seconds"] for s in read(log)) if log.exists() else 0
    program.session(tmp, until - read(tmp / program.PLAN.name)["limits"]["seconds"] + logged, out, out / "none")


def machine():
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        gpu = None
    return dict(place="Modal", system=" ".join(os.uname()) if hasattr(os, "uname") else sys.platform, gpu=gpu)


def run_check(root, inputs, files, *, usd, owner, commit=lambda: None, claim=lambda key: True, release=lambda key: None):
    """The whole check in one ledger. Repeating it continues after the last saved batch or update."""
    run_id = read(CONFIG)["run_id"]
    folder, record = Path(root) / run_id / "check", dict(bundle_sha256=hashlib.sha256(files).hexdigest())
    report, ledgers = folder / "sql-agent-check/report.json", ledgers_of(root)
    if finished(ledgers.get((run_id, "check"))):
        return read(report)
    check(finished(ledgers.get((run_id, "prepare"))), "Not started. The prepare job is not finished")
    if (folder / "job.json").exists():
        freeze(folder / "job.json", record)            # Changed code stops here, before it uses an attempt.
    with Watchdog(commit) as watchdog:
        ledger, state = open_ledger(root, "check", usd, owner, firm(commit), claim, release), "failed"
        ledger.commit, watchdog.saved = watchdog.save, time.time()
        end = time.time() + ledger.cap - ledger.used()
        watchdog.until = end + read(CONFIG)["limits"]["slack_seconds"]
        try:
            freeze(folder / "job.json", record)
            _atomic_json(folder / f"machine-{len(ledger.entries)}.json", machine())
            with TemporaryDirectory() as tmp:
                unpack(files, tmp)
                code = supervise([sys.executable, "-u", str(Path(tmp) / "sql_agent_modal.py"), "session", tmp, str(folder), str(inputs), str(end)],
                                 ledger, folder / "job.log")
            if code:
                raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            steps = read(folder / "sql-agent-check/sessions.json")[-1]["steps"]
            state = "done" if len(steps) == STEPS and set(steps.values()) == {"done"} else "stopped"
            return read(report)
        finally:
            ledger.commit = firm(commit)               # Without a saved end there is no result either.
            ledger.close(state)


if __name__ == "__main__":
    if sys.argv[1:2] == ["session"]:
        session(*sys.argv[2:])
    else:
        show_cost()

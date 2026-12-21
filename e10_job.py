"""Run one E10 job under a time cap that survives restarts. Works on Modal, Colab or any CUDA machine."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from e10_data import HERE, PLAN, check, plan_hash, read, source_hashes, verify_model
from evaluate_gsm8k import DEFAULT_MODEL, _atomic_json
from preference_data import SFT

BEAT = 30      # Seconds between ledger updates.
STALE = 900    # A silent attempt older than this is treated as dead.


def job_names(stage):
    return ["smoke"] if stage == "smoke" else ["sft"] + [f"seed-{s}" for s in read(PLAN)["training"]["seeds"]]


def kind(job):
    return job.split("-")[0]


def rate(limits, prices, *, upper):
    """USD per container second. The upper rate bills CPU and memory at their hard limits."""
    i = 1 if upper else 0
    return (prices["gpu"][limits["gpu"]] + limits["cpu"][i] * prices["cpu_core"]
            + limits["memory_mib"][i] / 1024 * prices["memory_gib"])


def worst_case(jobs):
    """USD if every job uses its whole time cap and every attempt its whole startup allowance."""
    plan = read(PLAN)
    limits = plan["limits"]
    seconds = sum(limits["seconds"][kind(j)] + limits["attempts_per_job"] * limits["startup_seconds"] for j in jobs)
    return seconds * rate(limits, plan["prices_usd_per_second"], upper=True)


def commands(job, folder):
    """(finished marker, command) pairs. Each training segment is a new process, as in E8."""
    plan = read(PLAN)
    python = [sys.executable, "-u"]
    steps = []

    def score(name, adapter, sets):
        steps.append((folder / name / sets[-1] / "summary.json",
                      python + [str(HERE / "e10_eval.py"), "--adapter", str(adapter),
                                "--output", str(folder / name), "--sets", *sets]))

    training = plan["smoke"] if job == "smoke" else plan["training"]
    sets = plan["smoke"]["sets"] if job == "smoke" else [plan["evaluation"]["primary"], *plan["evaluation"]["secondary"]]
    if job != "sft":
        seed = training["seed"] if job == "smoke" else int(job.split("-")[1])
        for end in training["milestones"]:
            steps.append((folder / "train" / f"step-{end}" / "progress.json",
                          python + [str(HERE / "e10_train.py"), "--output", str(folder / "train"),
                                    "--training-seed", str(seed), "--until", str(end)]))
        score("eval", folder / "train" / f"step-{training['milestones'][-1]}", sets)
    if job in ("sft", "smoke"):
        score("eval" if job == "sft" else "eval-sft", SFT, sets)
    return steps


class Ledger:
    """Time and attempts used by one job, kept beside its results."""
    def __init__(self, path, owner, cap, attempts, commit=lambda: None, clock=time.time):
        self.path, self.clock, self.commit, self.cap = path, clock, commit, cap
        self.entries = read(path)["attempts"] if path.exists() else []
        now = clock()
        if self.entries:
            last = self.entries[-1]
            # A preempted Modal input restarts under the same call ID, so it may take over at once.
            check(last["state"] != "running" or last["owner"] == owner or now - last["beat"] > STALE,
                  "Another attempt of this job is still running")
            if last["state"] == "running":
                last["state"] = "lost"
        check(len(self.entries) < attempts, "Attempt limit reached")
        check(self.used() < cap, "Time cap reached")
        self.entries.append(dict(owner=owner, start=now, beat=now, state="running"))
        self.save()

    def used(self):
        return sum(e["beat"] - e["start"] for e in self.entries)

    def beat(self):
        self.entries[-1]["beat"] = self.clock()
        self.save()
        check(self.used() < self.cap, "Time cap reached")

    def save(self):
        _atomic_json(self.path, dict(cap=self.cap, attempts=self.entries))
        self.commit()

    def close(self, state):
        self.entries[-1].update(beat=self.clock(), state=state)
        self.save()


def supervise(command, ledger, log):
    with log.open("ab") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        last = time.monotonic()
        try:
            while process.poll() is None:
                time.sleep(0.2)
                if time.monotonic() - last >= BEAT:
                    last = time.monotonic()
                    ledger.beat()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return process.returncode


def run_job(root, job, *, owner="local", revision=None, commit=lambda: None):
    """Finish one job, skipping completed parts. Returns timings only, so scores stay unread until the report."""
    root = Path(root)
    check(job in job_names("full") + job_names("smoke"), "Unknown job")
    limits = read(PLAN)["limits"]
    folder = root / job
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(job=job, plan_sha256=plan_hash(), sources=source_hashes())
    path = folder / "job.json"
    if path.exists():
        check({k: read(path)[k] for k in record} == record, "Plan or code changed. Use a new run directory")
    else:
        _atomic_json(path, dict(record, revision=revision))
    path = folder / "ledger.json"
    if path.exists() and read(path)["attempts"][-1]["state"] == "done":
        entries = read(path)["attempts"]
        return dict(job=job, state="done", attempts=len(entries),
                    seconds=round(sum(e["beat"] - e["start"] for e in entries)))
    ledger = Ledger(path, owner, limits["seconds"][kind(job)], limits["attempts_per_job"], commit)
    state = "failed"
    try:
        verify_model(DEFAULT_MODEL, SFT)
        for marker, command in commands(job, folder):
            if marker.exists():
                continue
            print("Starting", Path(command[2]).name, *command[3:], flush=True)
            code = supervise(command, ledger, folder / "job.log")
            if code:
                tail = (folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"Exit code {code}\n{tail}")
            ledger.beat()
        state = "done"
    finally:
        ledger.close(state)
    return dict(job=job, state=state, seconds=round(ledger.used()), attempts=len(ledger.entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run directory. Repeat the command to resume")
    parser.add_argument("--job", required=True, help="smoke, sft, or seed-43 to seed-47")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    print(run_job(args.run, args.job))

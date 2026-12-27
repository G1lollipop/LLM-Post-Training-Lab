"""Run the E12 pilot, or its smoke test, on the local GPU. Repeat the same command to resume.

Each phase is its own process and saves after every update or evaluation batch. At the stop time, or when
another program starts using the GPU, the phase exits at its next checkpoint. The runner waits for the GPU
to be free again, but never works past the stop time.
"""
import argparse
import ctypes
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from e12_data import (GATE_FAILED, HERE, PAUSED, PLAN, SFT, check, freeze, gpu_free, plan_hash, read,
                      source_hashes, verify_model, verify_tasks)
from evaluate_gsm8k import _atomic_json

ATTEMPTS = 3           # Tries per phase after a crash. Pauses are not counted.


def phases(root, inputs, stage):
    """(name, finished marker, command). Every seed is prepared before the long runs start."""
    plan, python = read(PLAN), [sys.executable, "-u"]
    sft = inputs / SFT

    def job(script, *args):
        return python + [str(HERE / script), *map(str, args), "--inputs", str(inputs)]

    def train(name, phase, seed, adapter, *extra):
        return name, root / name / "adapter/progress.json", job(
            "e12_train.py", "--output", root / name, "--phase", phase, "--seed", seed, *extra,
            *(["--start", adapter] if adapter else []))

    def score(name, adapter, tools, tasks="final"):
        folder = root / "eval" / name
        return "eval/" + name, folder / "summary.json", job(
            "e12_eval.py", "--output", folder, "--tools", tools, "--tasks", tasks,
            *(["--adapter", adapter] if adapter else []))

    if stage == "smoke":
        seed, result = plan["smoke_seed"], []
        for phase in ("traces", "online"):
            for until in (1, 2):  # Two processes, so the second one must resume.
                name = f"smoke/{phase}"
                command = train(name, phase, seed, sft if phase == "online" else None, "--until", until)[2]
                result.append((f"{name}-{until}", root / name / f"state-{until:03}.pt", command))
        return result + [score("smoke", sft, "on", "gate_calls")]
    seeds = plan["seeds"]
    result = [train(f"seed-{s}/traces", "traces", s, None) for s in seeds]
    result += [score("original-off", None, "off"), score("original-on", None, "on"),
               score("sft3000-off", sft, "off"), score("sft3000-on", sft, "on")]
    for s in seeds:
        traced = root / f"seed-{s}/traces/adapter"
        result.append(score(f"seed-{s}-traces", traced, "on"))
        result.append(train(f"seed-{s}/online", "online", s, traced))
        result.append(score(f"seed-{s}-online", root / f"seed-{s}/online/adapter", "on"))
        result.append(train(f"seed-{s}/more", "more", s, traced))
        result.append(score(f"seed-{s}-more", root / f"seed-{s}/more/adapter", "on"))
    return result


def stop_time(text, now=None):
    """The next local HH:MM."""
    now = now or datetime.now()
    hour, minute = map(int, text.split(":"))
    stop = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return stop if stop > now else stop + timedelta(days=1)


def keep_awake(on):
    """Ask Windows not to sleep while this process runs. No system setting changes."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


class Runner:
    def __init__(self, root, stop, *, free=gpu_free, sleep=time.sleep, clock=time.time):
        self.root, self.stop, self.free, self.sleep, self.clock = root, stop, free, sleep, clock
        self.path = root / "status.json"
        self.jobs = read(self.path)["jobs"] if self.path.exists() else {}

    def record(self, name, state, **details):
        entry = self.jobs.setdefault(name, dict(attempts=0, seconds=0.0))
        entry.update(state=state, at=datetime.now().isoformat(timespec="seconds"), **details)
        _atomic_json(self.path, dict(state=state, phase=name, jobs=self.jobs))
        print(entry["at"], name, state, flush=True)

    def wait_for_gpu(self, name):
        waiting = False
        while not self.free():
            if self.clock() >= self.stop:
                return False
            if not waiting:
                self.record(name, "waiting for the GPU")
                waiting = True
            self.sleep(10)
        return self.clock() < self.stop

    def run(self, items):
        """Return done, paused, gate failed or failed."""
        for name, marker, command in items:
            if marker.exists():
                continue
            self.jobs.setdefault(name, dict(attempts=0, seconds=0.0))["attempts"] = 0
            while not marker.exists():
                if not self.wait_for_gpu(name):
                    self.record(name, "paused")
                    return "paused"
                self.record(name, "running")
                began = self.clock()
                with (self.root / "run.log").open("ab") as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE,
                                          env=dict(os.environ, E12_STOP_AT=str(self.stop), HF_HUB_OFFLINE="1",
                                                   HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")).returncode
                entry = self.jobs[name]
                entry["seconds"] = round(entry["seconds"] + self.clock() - began, 1)
                if code == GATE_FAILED:
                    self.record(name, "gate failed")
                    return "gate failed"
                if code == PAUSED:
                    continue
                if code or not marker.exists():
                    entry["attempts"] += 1
                    self.record(name, "crashed", code=code)
                    if entry["attempts"] >= ATTEMPTS:
                        return "failed"
            # A gate that failed before a restart still stops the run.
            gate = marker.parents[1] / "gate.json"
            if gate.exists() and not read(gate)["passed"]:
                self.record(name, "gate failed")
                return "gate failed"
            self.record(name, "done")
        return "done"


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "pilot"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("."), help="Folder with .models and results/sft/3000")
    parser.add_argument("--stop-at", default="09:00", help="Local time to stop cleanly")
    args = parser.parse_args()
    import msvcrt
    root, inputs = args.output.resolve(), args.inputs.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.stage == "pilot":
            check(not git("status", "--porcelain"), "Commit every file before the pilot")
            check(git("branch", "-r", "--contains", "HEAD"), "Push the plan before the pilot")
        verify_model(inputs)
        verify_tasks()
        freeze(root / "job.json", dict(stage=args.stage, plan_sha256=plan_hash(), sources=source_hashes()))
        runner = Runner(root, stop_time(args.stop_at).timestamp())
        with (root / "launches.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(dict(at=datetime.now().isoformat(timespec="seconds"), revision=git("rev-parse", "HEAD"),
                                  stop=datetime.fromtimestamp(runner.stop).isoformat())), file=log)
        keep_awake(True)
        try:
            result = runner.run(phases(root, inputs, args.stage))
        finally:
            keep_awake(False)
        print("Finished:", result, flush=True)
        raise SystemExit(0 if result == "done" else PAUSED if result == "paused" else 1)


if __name__ == "__main__":
    main()

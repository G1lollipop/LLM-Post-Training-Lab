"""Run E14 on the local GPU. Repeat the same command to resume. Without --owner-approved it only shows the plan.

Stop with Ctrl+C, or by creating a file named STOP in the output folder. Both free the GPU within a minute.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

import e14_design as design
from e10_data import HERE, check, checksum, freeze, read
from e12_data import smi
from e12_run import git, keep_awake
from evaluate_gsm8k import _atomic_json

SOURCES = ("e14_design", "e14_worker", "e14_run", "e14_stats", "sql_train", "sql_data", "sql_score", "sql_verifier", "sql_tasks",
           "sql_structures", "sql_mutations", "sql_method", "e10_data", "e10_train", "e12_data", "e12_env", "e12_rollout",
           "e12_run", "e12_tasks", "e12_train", "e10_stats", "night_worker", "train_grpo", "train_gsm8k", "preference_data",
           "evaluate_gsm8k", "fetch_gsm8k", "gsm8k_metrics")


def be_polite(cores, idle=False):
    """Low priority and few logical cores for this process and everything it starts."""
    me = psutil.Process()
    if os.name == "nt":
        me.nice(psutil.IDLE_PRIORITY_CLASS if idle else psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        me.nice(19)
    if hasattr(me, "cpu_affinity"):
        usable = me.cpu_affinity()
        me.cpu_affinity(usable[-2 * cores::2] or usable[-cores:])
    os.environ.update(OMP_NUM_THREADS=str(cores), MKL_NUM_THREADS=str(cores))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def model_files():
    return read(HERE / read(design.PLAN)["model"]["record"])["models"]["0.8b"]["files"]


def identity():
    """What must stay the same from the first run to the report."""
    plan = read(design.PLAN)
    return dict(experiment="E14", plan_sha256=file_hash(design.PLAN), tasks_sha256=plan["tasks_sha256"], model=model_files(),
                sources={n: file_hash(HERE / f"{n}.py") for n in SOURCES})


def verify_model(inputs):
    folder = Path(inputs) / read(design.PLAN)["model"]["path"]
    for name, sha in model_files().items():
        check(checksum(folder / name) == sha, f"The base model differs: {name}")


def claim(root):
    """Create the output folder, or accept one that belongs to exactly this job. Nothing else may be written to."""
    root = Path(root).resolve()
    parts = [p.lower() for p in root.parts]
    check("results" in parts and parts[parts.index("results") + 1:][:1] == ["e14-variety"] and len(parts) > parts.index("results") + 2,
          "The output must be a folder below results/e14-variety")
    if root.exists() and any(root.iterdir()):
        check((root / "job.json").exists(), "The output folder exists and is not from E14")
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "job.json", identity())
    return root


def gpu_used():
    return int(smi("--query-gpu=memory.used")[0])


class Runner:
    def __init__(self, root, command, *, used=gpu_used, clock=time.time, sleep=time.sleep):
        self.root, self.command, self.used, self.clock, self.sleep = Path(root), command, used, clock, sleep
        self.limits = read(design.PLAN)["limits"]
        saved = read(self.root / "status.json") if (self.root / "status.json").exists() else {}
        self.before, self.began, self.saved = saved.get("active_seconds", 0.0), clock(), 0.0

    def active(self):
        """Seconds of all sessions together. The limit holds for the whole experiment, not for each start."""
        return self.before + self.clock() - self.began

    def record(self, state, name=None):
        done = sum((self.root / design.run_name(r) / "done.json").exists() for r in design.runs())
        _atomic_json(self.root / "status.json", dict(state=state, run=name, done=done, runs=len(design.runs()),
                                                     active_seconds=round(self.active(), 1),
                                                     at=datetime.now().isoformat(timespec="seconds")))
        self.saved = self.clock()
        return state

    def log(self, *text):
        print(datetime.now().strftime("%H:%M:%S"), *text, flush=True)

    def reason(self):
        if (self.root / "STOP").exists():
            return "stopped"
        return "time limit" if self.active() >= self.limits["active_hours"] * 3600 else None

    def gpu_is_free(self, patience):
        """A finished process needs a moment to give its memory back, so later checks wait a little."""
        until = self.clock() + patience
        while (used := self.used()) >= self.limits["gpu_used_mib"]:
            if self.clock() >= until or self.reason():
                self.log(f"Another program holds GPU memory: {used} MiB in use, the limit is {self.limits['gpu_used_mib']} MiB")
                return False
            self.sleep(5)
        return True

    def end(self, process):
        """Ask the worker to stop at its next save, then kill it. The GPU is free when this returns."""
        (self.root / "stop.request").touch()
        until = self.clock() + self.limits["stop_seconds"]
        try:
            while process.poll() is None and self.clock() < until:
                self.sleep(0.5)
        except KeyboardInterrupt:           # A second Ctrl+C does not wait.
            pass
        if process.poll() is None:
            try:
                children = psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:    # It ended by itself just now.
                children = []
            for child in children + [process]:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        process.wait()

    def one(self, index, name):
        """Run one worker. Returns its exit code, or the reason for a stop."""
        with (self.root / f"{name}.log").open("ab") as log:
            process = subprocess.Popen(self.command(index), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=HERE,
                                       creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                                       env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1"))
            reason = None
            try:
                while process.poll() is None and not (reason := self.reason()):
                    if self.clock() - self.saved >= 10:
                        self.record("running", name)
                    self.sleep(0.5)
            except KeyboardInterrupt:
                reason = "stopped"
            finally:
                if process.poll() is None:
                    self.log("Stopping, please wait up to a minute")
                    self.end(process)
        return reason or process.returncode

    def run(self):
        """done, stopped, time limit, GPU in use, or failed."""
        (self.root / "stop.request").unlink(missing_ok=True)
        try:
            for index, run in enumerate(design.runs()):
                name, crashes, first = design.run_name(run), 0, True
                while not (self.root / name / "done.json").exists():
                    if (self.root / name / "failed.json").exists():
                        self.log(f"{name} cannot be trained: {read(self.root / name / 'failed.json')['error']}. No further attempt")
                        return self.record("failed", name)
                    if reason := self.reason():
                        return self.record(reason, name)
                    if not self.gpu_is_free(60 if index or not first else 0):
                        return self.record(self.reason() or "GPU in use", name)
                    self.log(f"{index + 1}/{len(design.runs())} {name}, {self.active() / 3600:.2f} h used")
                    self.record("running", name)
                    first, code = False, self.one(index, name)
                    if isinstance(code, str):
                        return self.record(code, name)
                    if not any((self.root / name / f).exists() for f in ("done.json", "failed.json")):
                        crashes += 1
                        self.log(f"{name} ended with code {code}. See {name}.log")
                        if crashes >= self.limits["attempts"]:
                            return self.record("failed", name)
            return self.record("done")
        except KeyboardInterrupt:           # Between two workers.
            return self.record("stopped")


def show():
    from e14_stats import hours
    print(f"E14: {len(design.runs())} runs, {hours('expected'):.1f} hours expected, {hours('slow'):.1f} if slow, "
          f"at most {read(design.PLAN)['limits']['active_hours']:.0f}. Nothing was started. Read E14_PLAN.md first.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE, help="Folder with .models")
    parser.add_argument("--output", type=Path, help="Default: results/e14-variety/night-1 in the inputs folder")
    parser.add_argument("--owner-approved", action="store_true", help="Only after the owner has said yes")
    args = parser.parse_args()
    if not args.owner_approved:
        return show()
    plan, inputs = read(design.PLAN), args.inputs.resolve()
    be_polite(plan["limits"]["cpu_cores"])
    check(not git("status", "--porcelain"), "Commit every file first")
    check(git("branch", "-r", "--contains", "HEAD"), "Push the plan first")
    root = (args.output or inputs / "results/e14-variety/night-1").resolve()
    check(not (root / "STOP").exists(), f"Delete {root / 'STOP'} to start again")
    check(plan["limits"]["gpu"] in smi("--query-gpu=name")[0], "E14 runs only on the local RTX 5060 Laptop GPU")
    check(gpu_used() < plan["limits"]["gpu_used_mib"], "Another program holds GPU memory. Close it and start again")
    tasks = root.parent / plan["tasks_file"]
    check(tasks.exists(), f"Build the task file first: python e14_design.py --build {tasks}")
    root = claim(root)
    import msvcrt
    with (root / "run.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        verify_model(inputs)
        design.load(tasks)
        runner = Runner(root, lambda index: [
            sys.executable, "-u", str(HERE / "e14_worker.py"), "--root", str(root), "--run", str(index), "--inputs", str(inputs),
            "--tasks", str(tasks), "--parent", str(os.getpid())])
        keep_awake(True)
        try:
            result = runner.run()
        finally:
            keep_awake(False)
    print("Finished:", result, flush=True)
    raise SystemExit(0 if result == "done" else 75 if result in ("stopped", "time limit", "GPU in use") else 1)


if __name__ == "__main__":
    main()

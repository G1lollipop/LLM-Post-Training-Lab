"""E12 plan, hashes, fixed task sets and safe local-GPU helpers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch

import e10_data
from e10_data import check, checksum, freeze, read
from e12_tasks import generate, set_hash

HERE = Path(__file__).resolve().parent
PLAN = HERE / "e12_plan.json"
SFT = Path("results/sft/3000")
SOURCES = ("e12_env", "e12_tasks", "e12_rollout", "e12_data", "e12_train", "e12_eval", "e12_run", "e12_report",
           "e12_stats", "e10_data", "e10_stats", "night_worker", "train_grpo", "train_gsm8k", "gsm8k_metrics",
           "evaluate_gsm8k", "preference_data", "fetch_gsm8k")
PAUSED = 75            # Exit code: stopped cleanly at a checkpoint.
GATE_FAILED = 76       # Exit code: a gate in the plan said stop.


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def plan_hash():
    return _digest(PLAN)


def source_hashes():
    return {name: _digest(HERE / f"{name}.py") for name in SOURCES}


def environment():
    return dict(e10_data.environment(), sources=source_hashes(), plan_sha256=plan_hash())


def tasks_for(name, seed=0):
    """Named task sets. `traces` and `online` use train templates, `gate` dev, and only `final` uses eval."""
    spec = read(PLAN)["tasks"][name]
    tasks = generate(spec["split"], spec["per_template"], seed=seed, stream=name)
    if name in ("traces", "online"):
        size = spec["count"]
        check(len(tasks) >= size, "Not enough tasks")
        tasks = tasks[:size]
    return tasks


def verify_tasks():
    expected = read(PLAN)["tasks"]
    for name in ("gate_calls", "gate_groups", "final"):
        check(set_hash(tasks_for(name)) == expected[name]["sha256"], f"Task set {name} changed")


def verify_model(inputs):
    e10_data.verify_model(Path(inputs) / ".models/Qwen3.5-0.8B", Path(inputs) / SFT)


def smi(query):
    return subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
                          check=True, timeout=30).stdout.strip().splitlines()


def gpu_free(limit_mib=1500):
    """No compute process and little memory in use. Only meaningful while no E12 worker is running."""
    return int(smi("--query-gpu=memory.used")[0]) < limit_mib and not smi("--query-compute-apps=pid")


def ancestors_and_self():
    # The Windows venv launcher starts a second python.exe, so accept this process and its parent.
    return {os.getpid(), os.getppid()}


def pause_reason():
    """Why a worker should stop at this checkpoint, or None."""
    stop = float(os.environ.get("E12_STOP_AT", "inf"))
    if time.time() >= stop:
        return "deadline"
    if torch.cuda.is_available():
        others = {int(p) for p in smi("--query-compute-apps=pid") if p.strip().isdigit()} - ancestors_and_self()
        if others:
            return f"GPU in use by process {sorted(others)}"
    return None


def pause_if_needed():
    reason = pause_reason()
    if reason:
        print(json.dumps(dict(paused=reason)), flush=True)
        raise SystemExit(PAUSED)

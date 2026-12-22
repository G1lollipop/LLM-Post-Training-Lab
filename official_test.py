"""One-time evaluation on the official GSM8K test split: inputs, generation and the job runner.

Generation never scores an answer. official_test_report.py scores all models together, once every model
has finished. The test file is held in memory only, and only inside an approved run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

import torch

from e10_data import HERE, check, checksum, environment, freeze, load, order_hash, read, source_hashes, verify_model
from e10_eval import CAP, SEED, generate, load_model
from e10_job import Ledger, rate, supervise
from evaluate_gsm8k import DEFAULT_MODEL, _atomic_json, _question_hash
from preference_data import SFT

PLAN = HERE / "official_test_plan.json"
# Everything the container needs beyond the E10 image, plus the E10 launcher that defines that image.
SOURCES = ("official_test", "official_test_report", "official_test_modal", "e10_modal", "e10_report",
           "report_validation", "report_sft", "audit_gsm8k")
APPROVED = "OFFICIAL_TEST_APPROVED_PLAN"  # Set to the plan hash by run_job after it checks the approval.
TRAIN = Path(".data/gsm8k/train.jsonl")
STAGES = ("rehearsal", "final")


def normalized_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def plan_hash():
    return normalized_hash(PLAN)


def sources():
    """Hash the code. The part shared with E10 must be the code that produced the E10 results."""
    shared = source_hashes()
    check(shared == read(PLAN)["e10_sources"], "The E10 code differs from the recorded E10 run")
    return dict(shared, **{name: normalized_hash(HERE / f"{name}.py") for name in SOURCES})


def ceiling(stage):
    """USD if every model uses its whole time cap, every attempt and the whole report allowance."""
    plan = read(PLAN)
    limits = plan["limits"]
    per_model = (limits["seconds"][stage] + limits["report_seconds"]
                 + limits["attempts_per_job"] * (limits["startup_seconds"] + limits["heartbeat_seconds"]))
    return len(plan["models"]) * per_model * rate(limits, plan["prices_usd_per_second"], upper=True)


def approve(stage, approve_usd):
    check(stage in STAGES, f"Choose a stage from {STAGES}")
    cost = ceiling(stage)
    check(approve_usd >= cost, f"Not started. The {stage} ceiling is ${cost:.2f}. "
                               f"Pass --approve-usd {cost + 0.005:.2f} to accept it")


def fetch_test():
    """Download the pinned test file into memory. Refuses to run outside an approved final run."""
    check(os.environ.get(APPROVED) == plan_hash(), "The test file may be opened only inside an approved final run")
    pin = read(PLAN)["test_file"]
    for attempt in range(3):
        try:
            with urlopen(pin["url"], timeout=60) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(5)
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    check(len(data) == pin["bytes"] and blob == pin["git_blob_sha1"], "The test file does not match the pinned blob")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def questions(stage):
    """Every test row in file order, or the 128 old training candidates for a rehearsal."""
    return fetch_test() if stage == "final" else load(TRAIN)["seen"][-128:]


def adapter_path(name):
    # The original model is loaded through the same code as the others, then the adapter is removed.
    return Path(read(PLAN)["models"][name].get("path", SFT))


def verify_inputs(name):
    verify_model(DEFAULT_MODEL, SFT)
    for file, sha in read(PLAN)["models"][name].get("files", {}).items():
        check(checksum(adapter_path(name) / file) == sha, f"Adapter mismatch: {name}/{file}")


def run_model(output, name, rows, *, device="cuda", cap=CAP):
    """Generate answers in resumable batches. Prints timing only and stores no score."""
    plan, output = read(PLAN), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    here = environment()
    if device == "cuda":
        check({k: here[k] for k in plan["environment"]} == plan["environment"], "Unplanned hardware or software")
    freeze(output / "environment.json", here)
    tok, model, sha = load_model(adapter_path(name), device)
    if name == "original":
        model, sha = model.unload(), None
    width, ids = plan["generation"]["batch"], [_question_hash(r["question"]) for r in rows]
    freeze(output / "settings.json", dict(
        plan["generation"], model=name, cap=cap, seed=SEED, questions=len(rows), order_sha256=order_hash(ids),
        adapter_sha256=sha, plan_sha256=plan_hash()))
    files = {}
    for start in range(0, len(rows), width):
        path = output / f"batch-{start // width + 1:03}.json"
        if not path.exists():
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            # generate() wants a gold answer. Give it a dummy and drop the resulting score.
            batch = [dict(question=r["question"], answer="#### 0") for r in rows[start:start + width]]
            records = generate(model, tok, batch, device, cap)
            for record in records:
                del record["valid"], record["correct"]
            _atomic_json(path, dict(seconds=time.perf_counter() - began, rows=records,
                                    peak=torch.cuda.max_memory_allocated() if device == "cuda" else 0))
        saved = read(path)
        check([r["question_sha256"] for r in saved["rows"]] == ids[start:start + width], "Batch order mismatch")
        files[path.name] = checksum(path)
        print(json.dumps(dict(batch=len(files), seconds=saved["seconds"])), flush=True)
    _atomic_json(output / "summary.json", dict(files=files, settings_sha256=checksum(output / "settings.json")))


def unfinished(root):
    def done(name):
        path = Path(root) / name / "ledger.json"
        return path.exists() and read(path)["attempts"][-1]["state"] == "done"
    return [name for name in read(PLAN)["models"] if not done(name)]


def run_job(root, stage, name, *, approve_usd, owner="local", revision=None, commit=lambda: None):
    """Finish one model under a time cap that survives restarts. Repeat the call to resume."""
    approve(stage, approve_usd)
    limits = read(PLAN)["limits"]
    check(name in read(PLAN)["models"], "Unknown model")
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(model=name, stage=stage, plan_sha256=plan_hash(), sources=sources())
    if (folder / "job.json").exists():
        saved = read(folder / "job.json")
        check({k: saved[k] for k in record} == record, "The plan or code changed after this run started")
    else:
        _atomic_json(folder / "job.json", dict(record, revision=revision))
    if name in unfinished(root):
        ledger, state = Ledger(folder / "ledger.json", owner, limits["seconds"][stage],
                               limits["attempts_per_job"], commit), "failed"
        try:
            verify_inputs(name)
            if not (folder / "summary.json").exists():
                command = [sys.executable, "-u", str(HERE / "official_test.py"), "--stage", stage,
                           "--model", name, "--output", str(folder)]
                with_approval(stage, lambda: check(supervise(command, ledger, folder / "job.log") == 0,
                                                   f"{name} failed. See job.log in the run directory"))
            ledger.beat()
            state = "done"
        finally:
            ledger.close(state)
    return dict(model=name, state="done")


def with_approval(stage, action):
    """Let child processes open the test file, but only for an approved final run."""
    if stage == "final":
        os.environ[APPROVED] = plan_hash()
    try:
        return action()
    finally:
        os.environ.pop(APPROVED, None)


def finish(root, stage, *, commit=lambda: None):
    """Write the report once every model is done. Until then, say only how many are left."""
    root, left = Path(root), unfinished(root)
    if left:
        return f"{len(left)} models unfinished. No scores computed"
    if not (root / "report.json").exists():
        command = [sys.executable, str(HERE / "official_test_report.py"), "write", str(root), "--stage", stage]
        with (root / "report.log").open("ab") as log:
            result = with_approval(stage, lambda: subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=read(PLAN)["limits"]["report_seconds"]))
        commit()
        check(result.returncode == 0, "The report failed. See report.log in the run directory")
    return "All models finished. report.json is ready"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate answers for one model. Started by run_job")
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_model(args.output, args.model, questions(args.stage))

"""Modal app for E10. `python e10_modal.py` prints the jobs and the cost ceiling without contacting Modal.

The training code lives in e10_job.py and does not import Modal.
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import modal

from e10_data import HERE, PLAN, SOURCES, check, read, verify_model
from e10_job import job_names, run_job, worst_case

LIMITS = read(PLAN)["limits"]
# Python 3.12.16 on Debian bookworm, pinned by digest.
BASE = "python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
INPUTS, RUNS = "/inputs", "/runs"

image = (
    modal.Image.from_registry(BASE)
    .uv_pip_install(requirements=[str(HERE / "e10_requirements.txt")],
                    extra_options="--index-strategy unsafe-best-match", uv_version="0.13.16")
    .add_local_python_source("e10_modal", *SOURCES)
    .add_local_file(PLAN, "/root/e10_plan.json")
    .add_local_file(HERE / "e10_ids.json", "/root/e10_ids.json")
)
app = modal.App("llm-lab-e10", image=image, include_source=False)
inputs = modal.Volume.from_name("llm-lab-e10-inputs", create_if_missing=True, version=2)
runs = modal.Volume.from_name("llm-lab-e10-runs", create_if_missing=True, version=2)


@app.function(volumes={INPUTS: inputs}, cpu=(1.0, 2.0), memory=(4096, 8192), timeout=1800,
              max_containers=1, retries=0, single_use_containers=True)
def prepare():
    """Download the pinned public model and train file, then check them and the uploaded adapter."""
    from huggingface_hub import snapshot_download
    model = read(PLAN)["model"]
    os.chdir(INPUTS)
    subprocess.run([sys.executable, "/root/fetch_gsm8k.py"], check=True)
    # Download to local disk first, because the Hugging Face client relies on file locks.
    snapshot_download(model["repository"], revision=model["revision"], local_dir="/tmp/model",
                      allow_patterns=list(model["files"]))
    target = Path(".models/Qwen3.5-0.8B")
    target.mkdir(parents=True, exist_ok=True)
    for name in model["files"]:
        shutil.copyfile(f"/tmp/model/{name}", target / name)
    verify_model(".models/Qwen3.5-0.8B", "results/sft/3000")
    inputs.commit()
    return "Inputs verified"


@app.function(gpu=LIMITS["gpu"], volumes={INPUTS: inputs.with_mount_options(read_only=True), RUNS: runs},
              cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]),
              timeout=max(LIMITS["seconds"].values()) + 300, startup_timeout=LIMITS["startup_seconds"],
              max_containers=LIMITS["parallel_jobs"], retries=0, single_use_containers=True)
def job(run_id, name, revision):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    os.chdir(INPUTS)  # The existing modules use paths relative to the working directory.
    return run_job(Path(RUNS) / run_id, name, owner=modal.current_function_call_id(),
                   revision=revision, commit=runs.commit)


def select(stage, jobs):
    check(stage in ("smoke", "full"), "stage must be smoke or full")
    names = jobs.split(",") if jobs else job_names(stage)
    check(len(set(names)) == len(names) and set(names) <= set(job_names(stage)), f"Choose from {job_names(stage)}")
    return names


def approve(names, approve_usd):
    ceiling = worst_case(names)
    print(f"Jobs: {', '.join(names)}\nCost ceiling: ${ceiling:.2f} on {LIMITS['gpu']}")
    check(approve_usd >= ceiling, f"Not started. Pass --approve-usd {ceiling + 0.005:.2f} to accept this ceiling")


def git_revision():
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def launch(run_id, names, revision):
    """Wait for a single job. Submit several as one call, so that all of them survive a disconnect."""
    if len(names) == 1:
        print(job.spawn(run_id, names[0], revision).get())
        return
    # A detached app keeps only the last triggered call alive. Separate spawns would lose the others.
    job.spawn_map([run_id] * len(names), names, [revision] * len(names))
    print("Submitted. This needs `modal run --detach`: without it, the jobs stop when this command exits.\n"
          "Each job records its state in ledger.json on the llm-lab-e10-runs volume. "
          "Repeat the command with the same --run-id to resume unfinished jobs.")


@app.local_entrypoint()
def main(run_id: str, stage: str = "smoke", jobs: str = "", approve_usd: float = 0.0):
    check(run_id and all(c.isalnum() or c in "-_" for c in run_id), "Use letters, digits, - and _ in --run-id")
    names = select(stage, jobs)
    approve(names, approve_usd)
    launch(run_id, names, git_revision())


if __name__ == "__main__":
    for stage in ("smoke", "full"):
        names = job_names(stage)
        print(f"{stage}: {', '.join(names)}. Cost ceiling ${worst_case(names):.2f} on {LIMITS['gpu']}, "
              f"at most {LIMITS['parallel_jobs']} at once")

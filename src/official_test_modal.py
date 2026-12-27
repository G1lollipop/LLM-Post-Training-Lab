"""Modal app for the official test split. `python official_test_modal.py` prints the ceilings offline.

Uses the E10 image, so every package version is the one E10 used.
"""
import os
from pathlib import Path

import modal

from e10_data import HERE, check, read
from e10_modal import INPUTS, git_revision, image as e10_image, inputs, runs as e10_runs
from official_test import PLAN, SOURCES, STAGES, approve, ceiling, finish, run_job
import official_test_report  # noqa: F401. A container that cannot write the report must fail at startup.

LIMITS = read(PLAN)["limits"]
RUNS = "/official-runs"

image = (e10_image.add_local_python_source(*(name for name in SOURCES if name != "e10_modal"))
         .add_local_file(PLAN, "/root/official_test_plan.json"))
app = modal.App("llm-lab-official-test", image=image, include_source=False)
runs = modal.Volume.from_name("llm-lab-official-test-runs", create_if_missing=True, version=2)


@app.function(gpu=LIMITS["gpu"], cpu=tuple(LIMITS["cpu"]), memory=tuple(LIMITS["memory_mib"]),
              volumes={INPUTS: inputs.with_mount_options(read_only=True),
                       "/e10-runs": e10_runs.with_mount_options(read_only=True), RUNS: runs},
              timeout=max(LIMITS["seconds"].values()) + LIMITS["report_seconds"],
              startup_timeout=LIMITS["startup_seconds"], max_containers=LIMITS["parallel_jobs"],
              retries=0, single_use_containers=True)
def job(run_id, stage, name, revision, approve_usd):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH="/root")
    os.chdir(INPUTS)  # The existing modules use paths relative to the working directory.
    root = Path(RUNS) / run_id
    result = run_job(root, stage, name, approve_usd=approve_usd, owner=modal.current_function_call_id(),
                     revision=revision, commit=runs.commit)
    # Each job commits "done" before it reloads, so the last job always sees that all are finished.
    runs.commit()
    runs.reload()
    print(result, finish(root, stage, commit=runs.commit))


def launch(stage, run_id, revision, approve_usd):
    """Submit every model in one call, so that all of them survive a disconnect."""
    names = list(read(PLAN)["models"])
    count = len(names)
    job.spawn_map([run_id] * count, [stage] * count, names, [revision] * count, [approve_usd] * count)
    print(f"Submitted {count} models as {run_id}. This needs `modal run --detach`.\n"
          "Repeat the same command to resume. Finished models are skipped.")


@app.local_entrypoint()
def main(stage: str, approve_usd: float = 0.0, rehearsal_id: str = "rehearsal-1"):
    approve(stage, approve_usd)
    check(rehearsal_id.startswith("rehearsal-") and rehearsal_id.replace("-", "").isalnum(), "Bad rehearsal ID")
    revision = git_revision()
    check(not revision.endswith("-dirty"), "Not started. Commit or discard local changes first")
    # The final run has one fixed ID, so a second final run cannot be started by accident.
    launch(stage, read(PLAN)["run_id"] if stage == "final" else rehearsal_id, revision, approve_usd)


if __name__ == "__main__":
    for stage in STAGES:
        print(f"{stage}: {len(read(PLAN)['models'])} models. Cost ceiling ${ceiling(stage):.2f} on {LIMITS['gpu']}, "
              f"at most {LIMITS['parallel_jobs']} at once")

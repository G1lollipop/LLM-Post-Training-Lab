"""Two small checks on Modal. See MODAL_CHECKS.md. 4b is finished, speed is prepared a second time. Every run needs the owner's yes.

speed  shared_check.py as written, on two T4s in one container, one per arm. Only the place changes.
4b     Does Qwen3.5-4B fit on an A10 in bfloat16, and can it learn the SQL tasks? Uses the probe's phases unchanged.

`python modal_checks.py` prints the estimates and hard stops without contacting Modal. This file does not import Modal.
The ledger, claims and cost rules are those of sql_probe.py, read with the plan of the part.
"""
import argparse
import base64
from contextlib import contextmanager
import hashlib
from importlib import metadata
import io
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import uuid
import zipfile

from e10_data import HERE, check, freeze, read
from e10_job import supervise
from evaluate_gsm8k import _atomic_json
import sql_probe

PLANS = {"speed": HERE / "check_speed.json", "4b": HERE / "check_4b.json"}
JOBS = {"speed": ("prepare", "speed"), "4b": ("prepare", "fit", "learnable-4b")}
# Stress comes before the online updates, so a model that does not fit stops early.
PHASES = {"fit": ("warmup", "stress", "grpo"), "learnable-4b": ("warmup", "evaluate")}
# Kept free for what no timeout can stop: image build, traffic, and containers that start and do no work.
OUTSIDE_USD = 0.50
PACKAGES = ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "numpy")


@contextmanager
def plan_of(part):
    """The helpers of sql_probe read their plan from a module variable. Point it at the plan of this part."""
    previous, sql_probe.PLAN = sql_probe.PLAN, PLANS[part]
    try:
        yield read(PLANS[part])
    finally:
        sql_probe.PLAN = previous


# ---- Cost ----

def ceiling(part, job):
    with plan_of(part):
        return sql_probe.ceiling(job)


def spent():
    """What earlier runs have cost, and the parts that are finished. approve refuses those, so they can cost no more."""
    return read(PLANS["speed"])["spent"]


def total_ceiling():
    """The hard stops of everything that can still start."""
    return sum(ceiling(part, job) for part, jobs in JOBS.items() if part not in spent()["finished_parts"] for job in jobs)


def approve(part, job, approve_usd):
    """Money spent and all remaining hard stops must fit the total together, and the approval must cover the one of this job."""
    check(part in JOBS and job in JOBS[part], f"Choose from {JOBS}")
    check(part not in spent()["finished_parts"], f"Not started. Part {part} is finished, and its cost is in the money already spent")
    total = min(read(path)["limits"]["total_usd"] for path in PLANS.values())
    check(spent()["usd"] + total_ceiling() + OUTSIDE_USD <= total, f"The two checks together could cost more than ${total:.2f}")
    hard = ceiling(part, job)
    check(hard < approve_usd <= total,
          f"Not started. {part} {job} can cost up to ${hard:.2f}. Approve more than that, and at most ${total:.2f}")


def estimate(part, job):
    """(seconds, USD) expected. An estimate, not a measurement."""
    with plan_of(part) as plan:
        seconds = plan["estimate_seconds"][job]
        return seconds, seconds * sql_probe.job_rate(job, upper=False)


def show_cost():
    for part, jobs in JOBS.items():
        if part in spent()["finished_parts"]:
            print(f"{part}: finished. It cannot start again")
            continue
        for job in jobs:
            seconds, usd = estimate(part, job)
            with plan_of(part) as plan:
                attempts = plan["limits"]["attempts_per_job"]
                print(f"{part} {job}: expected {seconds / 60:.0f} min ${usd:.2f}. Hard stop ${sql_probe.ceiling(job):.2f}, "
                      f"{sql_probe.time_cap(job) / 60:.0f} min over at most {attempts} attempts")
        print(f"{part}: expected ${sum(estimate(part, j)[1] for j in jobs):.2f}, at most ${sum(ceiling(part, j) for j in jobs):.2f}")
    print(f"Together: ${spent()['usd']:.2f} spent, hard stops ${total_ceiling():.2f}, and ${OUTSIDE_USD:.2f} kept free for what they "
          f"cannot stop. At most ${spent()['usd'] + total_ceiling() + OUTSIDE_USD:.2f}")


# ---- speed ----

def bundle_files(script):
    """The files inside a kernel.py that shared_check.build wrote, after checking the digest."""
    found = re.search(r'BEGAN, BUNDLE, DIGEST = time\.time\(\), "([^"]*)", "([0-9a-f]{64})"', script)
    check(found, "Not a script of shared_check.py")
    packed = base64.b85decode(found[1])
    check(hashlib.sha256(packed).hexdigest() == found[2], "Changed bundle")
    with zipfile.ZipFile(io.BytesIO(packed)) as z:
        return {name: z.read(name) for name in z.namelist()}


def check_packages(requirements, version=metadata.version):
    """The packages that decide the numbers must have the versions of the lock file, as e13_kernel.install checks."""
    pins = dict(line.split("==") for line in Path(requirements).read_text(encoding="utf-8").splitlines() if "==" in line)
    found = {name: version(name) for name in PACKAGES}
    check(found == {name: pins[name] for name in PACKAGES}, f"Package versions differ from the lock: {found}")


def session(tmp, out, inputs):
    """What shared_check.KERNEL does, in its own process. Only the output folder and the installation differ."""
    began = time.time()
    tmp, out, inputs = Path(tmp).resolve(), Path(out).resolve(), Path(inputs).resolve()
    sys.path.insert(0, str(tmp))
    import shared_check
    shared_check.OUT = out
    os.environ["SHARED_OUT"] = str(out)                # For a rehearsal.
    # Never longer than the ledger still allows, with a minute to write the verdict.
    shared_check.BUDGET = min(shared_check.BUDGET, float(os.environ["CHECK_SECONDS_LEFT"]) - 60)

    def install(folder, claim, began):
        """The image already has the packages of e10_requirements.txt, and the volume has the pinned model."""
        check_packages(folder / "e10_requirements.txt")
        os.symlink(inputs / ".models/2b", folder / "model", target_is_directory=True)
        return sys.executable
    sys.modules["e13_kernel"] = SimpleNamespace(install=install)
    shared_check.session(tmp, began)


def run_speed(root, script, *, approve_usd, inputs, owner=None, commit=lambda: None, claim=lambda key: True):
    """The whole measurement is one attempt: its two arms share samples, so a stopped one cannot be continued.

    A finished measurement only returns its report. One that measured nothing, for example because a start failed, can be
    repeated within the same time cap.
    """
    approve("speed", "speed", approve_usd)
    with plan_of("speed") as plan:
        folder = Path(root) / "speed"
        if sql_probe.finished(folder):
            return read(folder / "report.json")
        files = bundle_files(script)
        record = dict(plan_sha256=sql_probe.file_hash(PLANS["speed"]),
                      files={n: hashlib.sha256(v).hexdigest() for n, v in sorted(files.items())})
        if (folder / "job.json").exists():
            freeze(folder / "job.json", record)
        check(all((Path(inputs) / ".models/2b" / n).is_file() for n in plan["models"]["2b"]["files"]),
              "Not started. Run the prepare job of this part first")
        check(not any('"kind": "warmup"' in p.read_text(encoding="utf-8") for p in folder.glob("attempt-*/events-*.jsonl")),
              "Not started. An earlier attempt has measured something. A new one needs a new run ID and approval")
        ledger, state = sql_probe.open_ledger(folder, "speed", owner or uuid.uuid4().hex, commit, claim), "failed"
        try:
            left = ledger.cap - ledger.used()      # open_ledger has charged a lost attempt by now.
            check(left >= plan["limits"]["least_seconds_left"],
                  f"Not started. Only {left:.0f} s of the time cap are left, too few for the measurement")
            freeze(folder / "job.json", record)
            out = folder / f"attempt-{len(ledger.entries)}"
            out.mkdir()
            with TemporaryDirectory() as tmp:
                for name, content in files.items():
                    check(Path(name).name == name, "Unexpected path in the bundle")
                    (Path(tmp) / name).write_bytes(content)
                previous = os.environ.get("CHECK_SECONDS_LEFT")
                os.environ["CHECK_SECONDS_LEFT"] = str(left)
                try:
                    code = supervise([sys.executable, "-u", str(HERE / "modal_checks.py"), "session", tmp, str(out),
                                      str(inputs)], ledger, folder / "job.log")
                finally:
                    os.environ.pop("CHECK_SECONDS_LEFT") if previous is None else os.environ.update(CHECK_SECONDS_LEFT=previous)
            if code:
                raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            report = read(out / "result.json")
            events = "".join(p.read_text(encoding="utf-8") for p in out.glob("events-*.jsonl"))
            check('"kind": "warmup"' in events, f"Nothing was measured: {report['errors']}")
            _atomic_json(folder / "report.json", report)
            state = "done"
        finally:
            ledger.close(state)
        return report


# ---- 4b ----

def phase(job, name, folder, inputs):
    """One phase of the probe in its own process. Running out of memory is a result, not a failure."""
    import torch
    import sql_train
    folder = Path(folder)
    with plan_of("4b"):
        reached = ["load"]                             # Of `stress`: load, then sampling, then update.
        sample, update = sql_train.sample_to_cap, sql_train.grpo_update

        def sampling(*args, **kwargs):
            reached.append("sampling")
            return sample(*args, **kwargs)

        def updating(model, opt, params, *args, **kwargs):
            if name == "stress":
                reached.append("update")
                # `stress` makes a new AdamW, which allocates its state only in the first step, after the peak. A step
                # with zero gradients allocates it before and changes no weight.
                for p in params:
                    p.grad = torch.zeros_like(p)
                opt.step()
                opt.zero_grad(set_to_none=True)
            return update(model, opt, params, *args, **kwargs)
        sql_train.sample_to_cap, sql_train.grpo_update = sampling, updating
        try:
            sql_probe.run_phase(folder, job, name, inputs)
        except (torch.OutOfMemoryError, MemoryError) as error:
            part = "host" if isinstance(error, MemoryError) else reached[-1] if name == "stress" else None
            _atomic_json(folder / "memory_error.json", dict(phase=name, part=part))
        finally:
            sql_train.sample_to_cap, sql_train.grpo_update = sample, update


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def fit_report(folder, plan):
    """Memory and seconds per update, and whether `learnable` is projected to fit its time cap."""
    failed = folder / "memory_error.json"
    if failed.exists():
        return dict(fits=False, memory_error=read(failed), reference_2b=plan["reference_2b"])
    stress = read(folder / "stress/summary.json")
    warmup, online = (read(folder / p / "metrics.json")["steps"] for p in ("warmup", "grpo"))
    batch = max(s["sample_s"] + s["score_s"] for s in online)      # 64 answers.
    evaluation, future = plan["evaluation"], plan["projection"]
    batches = sum(-(-future["dev_tasks"] * n // evaluation["sequences"]) for n in (1, evaluation["group"]))
    seconds = (2 * future["process_seconds"] + plan["warmup"]["updates"] * mean(s["seconds"] for s in warmup)
               + batches * batch)
    gib = 2 ** 30
    return dict(fits=True, sampling_peak_gib=stress["sampling"]["peak"] / gib, update_peak_gib=stress["update"]["peak"] / gib,
                reserved_gib=stress["reserved"] / gib, sampling_seconds=stress["sampling"]["seconds"],
                update_seconds=stress["update"]["seconds"], warmup_update_seconds=mean(s["seconds"] for s in warmup),
                online_grpo_update_seconds=mean(s["seconds"] for s in online),
                learnable_seconds=seconds, learnable_within_cap=seconds < plan["limits"]["seconds"]["learnable-4b"],
                reference_2b=plan["reference_2b"])


def run_4b(root, job, *, approve_usd, inputs, owner=None, commit=lambda: None, claim=lambda key: True):
    """sql_probe.run_job for the 4B plan: skip finished phases and resume inside them. A finished job returns its report."""
    check(job in PHASES, "Unknown GPU job")
    approve("4b", job, approve_usd)
    with plan_of("4b") as plan:
        root = Path(root)
        if job == "learnable-4b":
            path = root / "fit/report.json"
            check(path.exists() and read(path)["fits"] and read(path)["learnable_within_cap"],
                  "Run fit first. 4B must fit, and the projection must fit the time cap")
        folder = root / job
        if sql_probe.finished(folder):
            return read(folder / "report.json")
        record = dict(job=job, plan_sha256=sql_probe.file_hash(PLANS["4b"]),
                      sources={n: sql_probe.file_hash(HERE / f"{n}.py") for n in (*sql_probe.SOURCES, "modal_checks")})
        if (folder / "job.json").exists():
            freeze(folder / "job.json", record)
        ledger, state = sql_probe.open_ledger(folder, job, owner or uuid.uuid4().hex, commit, claim), "failed"
        try:
            freeze(folder / "job.json", record)
            sql_probe.verify_model(Path(inputs) / ".models/4b", "4b")
            for name in PHASES[job]:
                if (folder / "memory_error.json").exists():
                    break
                if not sql_probe.marker(folder, name).exists():
                    command = [sys.executable, "-u", str(HERE / "modal_checks.py"), "phase", job, name, str(folder), str(inputs)]
                    code = supervise(command, ledger, folder / "job.log")
                    # Killed from outside, most likely for using too much host memory. A repeat would only pay again.
                    # A kill at the time cap does not come here: ledger.beat raises.
                    if code == -9:
                        _atomic_json(folder / "memory_error.json", dict(phase=name, part="host"))
                    elif code:
                        raise RuntimeError((folder / "job.log").read_text(encoding="utf-8", errors="replace")[-3000:])
                    ledger.beat()
            if job == "fit":
                report = fit_report(folder, plan)
            elif (folder / "memory_error.json").exists():
                report = dict(fits=False, memory_error=read(folder / "memory_error.json"), reference_2b=plan["reference_2b"])
            else:
                report = dict(read(folder / "evaluate/summary.json"), reference_2b=plan["reference_2b"])
            _atomic_json(folder / "report.json", report)
            state = "done"
        finally:
            ledger.close(state)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    for command, names in (("session", ("tmp", "out", "inputs")), ("phase", ("job", "name", "folder", "inputs"))):
        sub = commands.add_parser(command, help="Used inside a job")
        for name in names:
            sub.add_argument(name)
    args = parser.parse_args()
    if args.command == "session":
        session(args.tmp, args.out, args.inputs)
    elif args.command == "phase":
        phase(args.job, args.name, args.folder, args.inputs)
    else:
        show_cost()

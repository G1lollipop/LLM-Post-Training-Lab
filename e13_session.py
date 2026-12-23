"""One Kaggle session. The owner and the kernel use the same state checks.

The run folder lives on the temporary disk. Kaggle's output gets one archive per finished job as soon as it is sealed, one
archive for everything else, and session.json with all hashes. That is at most 17 files.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

import e13
import e13_stats as stats
from e10_data import HERE, check, checksum, environment, freeze, read
from sql_probe import verify_model
from evaluate_gsm8k import _atomic_json
from sql_score import task_hash

PLAN, TIME = stats.PLAN, stats.TIME
PLATFORM = PLAN["platform"]
OUTPUT_BYTES = 19e9    # Kaggle keeps 20 GB of output.
JOB_BYTES = 8e8        # Upper size of one pair: six states of 101 MB, three adapters and the records.
CLOSE_SECONDS = 300    # From the last forced stop of a job to the hard limit. For hashing and the last archive.


def batches():
    jobs = list(e13.schedule(PLAN))
    pairs = [j for j in jobs if j.startswith("pair-")]
    return [[j] for j in jobs[:jobs.index(pairs[0])]] + [pairs[i:i+2] for i in range(0, len(pairs), 2)]


def lanes(plan, group, swap):
    """A pair never changes GPU between its arms within a session."""
    first = group[0]
    if first.startswith("tune-"):
        offset = (int(first.split("-")[1])-1) % 2
        return [(i ^ offset, first, [arm, "dev-"+arm]) for i, arm in enumerate(e13.ARMS)]
    if first == "final":
        phases = e13.phases(plan, first)
        return [(i, first, phases[i::2]) for i in range(2)]
    return [(i ^ swap if first != "start" else 0, job, e13.phases(plan, job)) for i, job in enumerate(group)]


def files(root):
    paths = list(root.rglob("*"))
    check(not any(p.is_symlink() for p in paths), "Unexpected link in state")
    return {p.relative_to(root).as_posix(): checksum(p) for p in sorted(paths) if p.is_file()}


def pack(path, root, names):
    """Uncompressed, because states and adapters are random numbers. The name is not .tar, so that nothing unpacks it."""
    staging = path.with_suffix(".tmp")
    with tarfile.open(staging, "w") as archive:
        for name in names:
            archive.add(root/name, name, recursive=False)
    staging.replace(path)


def publish(root, out, job):
    pack(out/f"job-{job}.pack", root, [f"{job}/{name}" for name in files(root/job)])


def unpack(directory, root):
    """Check every archive before anything is extracted."""
    archives = read(directory/"session.json")["archives"]
    check({p.name for p in directory.glob("*.pack")} == archives.keys()
          and all(checksum(directory/name) == digest for name, digest in archives.items()), "Incomplete or damaged archives")
    root.mkdir()
    for name in sorted(archives):
        with tarfile.open(directory/name) as archive:
            archive.extractall(root, filter="data")


def describe(error):
    """What failed and where. A message only from check(), whose texts are fixed. So no reward or answer gets out."""
    frames = traceback.extract_tb(error.__traceback__)
    here = [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in frames if Path(f.filename).parent == HERE]
    fixed = type(error) is ValueError and frames and frames[-1].name == "check" and Path(frames[-1].filename).name == "e10_data.py"
    return dict(type=type(error).__name__, at=here[-6:], message=str(error) if fixed else None)


def record_error(root, name, error):
    """Outside the run folder, so an error never changes a sealed job."""
    folder = root.parent/"errors"
    folder.mkdir(exist_ok=True)
    _atomic_json(folder/f"{len(list(folder.glob('*.json'))):03}-{name.replace('/', '-')}.json", dict(job=name, **error))


def verify(directory, digest, root=None):
    path = directory / "session.json"
    check(checksum(path) == digest, "Stale session")
    state = read(path)
    root = root or directory / "runs"
    check(files(root) == state["files"], "Incomplete or damaged session")
    jobs = e13.schedule(PLAN)
    for job, seal in state["done"].items():
        check(job in jobs, "Unknown job")
        e13.verify_seal(root / job, seal)
        ticket = read(root/job/"ticket.json")
        check(ticket["job"] == job and ticket["seed"] == jobs[job][1], "Wrong completed job")
    return state


def fingerprint(model):
    import torch
    verify_model(model, PLAN["model"]["name"])
    env = environment()
    check(all(PLAN["model"][k] == e13.PROBE["models"]["2b"][k] for k in ("repository", "revision")),
          "Model differs from plan")
    sizes = PLATFORM["batch_sizes"]
    check(PLAN["warmup"]["micro"] == sizes["warmup_micro"] and PLAN["online"]["micro"] == sizes["old_update_micro"]
          and PLAN["online"]["group"]*PLAN["online"]["batch"] == sizes["sampling_sequences"]
          and e13.PROBE["evaluation"]["sequences"] == sizes["development_sequences"] == sizes["greedy_sequences"],
          "Batch sizes differ from plan")
    check(torch.cuda.device_count() == PLATFORM["gpus"] == 2, "Two T4s required")
    for i in range(2):
        gpu = torch.cuda.get_device_properties(i)
        check((gpu.name, gpu.total_memory) == (PLATFORM["gpu_name"], PLATFORM["gpu_memory_bytes"]), "Wrong GPU")
    for key, expected in PLATFORM["flags"].items():
        if key.startswith("torch."):
            value = torch
            for name in key.split(".")[1:]:
                value = getattr(value, name)
            check((value() if callable(value) else value) == expected, "Backend setting changed: "+key)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     text=True).splitlines()
    check(len(set(driver)) == 1, "Inconsistent driver")
    return dict(env, driver=driver[0], platform=PLATFORM, model=e13.PROBE["models"]["2b"])


def progress(root, done, method):
    """Middle hours earned by finished phases and durable partial work, counting simultaneous lanes once."""
    parts = stats.parts(method)
    online = PLAN["online"]["updates"]
    t = {k: v[1] for k, v in TIME["seconds"].items()}
    total = 0.
    for group in batches():
        name = group[0]
        whole = (parts["start"] if name == "start" else parts["tuning"]/len(PLAN["tuning"]["rates"])
                 if name.startswith("tune-") else parts["one_pair"])
        if all(j in done for j in group):
            total += whole
            continue
        partial = []
        for _, job, phases in lanes(PLAN, group, 0):
            work = duration = 0.
            for phase in phases:
                folder = root / job / phase
                if phase.startswith("dev-"):
                    cost = t["answer_batch"] * TIME["dev_batches"]
                    count = sum(len(list(folder.glob(mode+"-*.json"))) for mode in ("greedy", "sampled"))
                    fraction = min(1, count / TIME["dev_batches"])
                else:
                    warm = phase == "warmup"
                    n = PLAN["warmup"]["updates"] if warm else online
                    train = "train_old" if method == "old" else "train_fast_"+phase
                    cost = n * (t["warmup_update"] if warm else t["sample_and_score"] + t[train])
                    fraction = max([0]+[int(p.stem.split("-")[1]) for p in folder.glob("state-*.pt")])/n
                duration += cost
                work += cost * fraction
            partial.append(work/duration)
        total += whole * sum(partial)/len(partial)
        break
    return total


def slow(method, used, finished):
    return finished > 0 and stats.projected(method, used, finished) > TIME["limit_hours"][method]


def pending_group(claim, done):
    """The jobs that a session without a usable result was working on."""
    if claim["rehearsal"]:
        return ["restart"]
    if claim["roster"]:
        return [j for j in ["final"] if j not in done]
    return next(([j for j in group if j not in done] for group in batches() if any(j not in done for j in group)), [])


def run_lane(root, model, gpu, job, phases, deadline, hard):
    cause = root.parent/f"cause-{gpu}.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), E13_STOP_AT=str(deadline), E13_CAUSE=str(cause))
    for phase in phases:
        if time.time() >= deadline:
            return "paused"
        try:
            rc = subprocess.run([sys.executable, HERE / "e13_session.py", "phase", root/job, model, phase],
                                env=env, timeout=max(.1, hard-time.time()), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL).returncode
        except subprocess.TimeoutExpired:
            record_error(root, f"{job}/{phase}", dict(type="Stopped at the hard limit"))
            return "failed"
        if rc and rc != 75:
            record_error(root, f"{job}/{phase}", dict(read(cause) if cause.exists() else {}, code=rc))
            cause.unlink(missing_ok=True)
        if rc:
            return {75: "paused", 76: "memory"}.get(rc, "failed")
    return "done"


def prepare(root, job, claim, done):
    folder = root / job
    folder.mkdir(exist_ok=True)
    _, seed, rate = e13.schedule(PLAN)[job]
    key = "final" if seed is None else str(seed)
    ticket = dict(job=job, kind=job.split("-")[0], seed=seed, rate=rate, sources=claim["sources"],
                  payload=claim["payloads"][key], method=claim["method"])
    if job.startswith("pair-") or job == "final":
        choice = read(root / PLAN["tuning"]["selection_file"])
        ticket.update(rate=choice["rate"], selection=task_hash(choice))
    if job == "final":
        ticket.update(previous={j: done[j] for j in e13.schedule(PLAN) if j in done and
                                (not j.startswith("pair-") or int(j[5:]) in claim["roster"])}, roster=claim["roster"])
    freeze(folder/"ticket.json", ticket)
    path = folder/"tasks.json"
    if not path.exists():
        shutil.copyfile(HERE / (key+".json"), path)
    check(checksum(path) == ticket["payload"], "Changed prompts")
    return ticket


def complete(root, job, ticket, plan, session):
    """Check and seal one finished job. It does not depend on its neighbour."""
    folder = root / job
    if job == "final":
        e13.collect(folder, plan, ticket)
    else:
        e13.verify_training(folder, ticket, plan)
    if job == f"tune-{len(plan['tuning']['rates'])}":
        freeze(root / plan["tuning"]["selection_file"], e13.selection(stats, root))
    _atomic_json(folder/"ledger.json", dict(attempts=[dict(state="done", session=session)]))
    _atomic_json(folder/"seal.json", e13.seal(folder))
    return checksum(folder/"seal.json")


def execute(root, model, claim, state, began, sealed=lambda job=None: None):
    method, done = claim["method"], state["done"]
    plan = dict(PLAN, roster=claim["roster"]) if claim["roster"] else PLAN
    deadline = began + claim["stop"]*3600
    hard = began + claim["hard"] - CLOSE_SECONDS
    groups = [["final"]] if claim["roster"] else batches()
    if f"tune-{len(plan['tuning']['rates'])}" in done:
        check(read(root/plan["tuning"]["selection_file"]) == e13.selection(stats, root), "Selection changed")
    for group in groups:
        pending = [job for job in group if job not in done]
        if not pending:
            continue
        if time.time() >= deadline:
            return "paused"
        if sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) + JOB_BYTES*len(pending) > OUTPUT_BYTES:
            record_error(root, pending[0], dict(type="Output folder nearly full"))
            return "paused"                        # Without progress the owner stops for review.
        tickets = {j: prepare(root, j, claim, done) for j in pending}
        work = [lane for lane in lanes(plan, group, claim["number"] % 2) if lane[1] in pending]
        state["lanes"].extend([gpu, job, phases] for gpu, job, phases in work)
        sealed()                                   # A rescue after a killed process needs the lanes too.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [(j, pool.submit(run_lane, root, model, gpu, j, phases, deadline, hard)) for gpu, j, phases in work]
            results = [(j, f.result()) for j, f in futures]
        for job in pending:
            codes = [code for j, code in results if j == job]
            if any(c in ("failed", "memory") for c in codes):
                state["failed"].append(job)
            if set(codes) != {"done"}:
                continue
            try:
                done[job] = complete(root, job, tickets[job], plan, claim["number"])
            except stats.NoEligibleRate:
                return "no_rate"
            except Exception as error:             # The other job of the group is still sealed.
                record_error(root, job, describe(error))
                state["failed"].append(job)
                continue
            sealed(job)
        if state["failed"]:
            return "memory" if any(c == "memory" for _, c in results) else "failed"
        if any(j not in done for j in group):
            return "paused"
        if group == ["tune-1"] and slow(method, claim["used"]+(time.time()-began)/3600, progress(root, done, method)):
            return "slow"
    return "complete" if claim["roster"] else "ready"


def setup(root, claim, model, previous):
    """Restore the verified parent and check that nothing that matters has changed."""
    check(claim["method"] == claim["update"]["method"] and claim["method"] in ("old", "fast"), "Wrong update")
    prior = claim["parent"]
    if prior:
        check(checksum(previous/"session.json") == prior["digest"], "Stale session")
        unpack(previous, root)
        before = verify(previous, prior["digest"], root)
        check(before["number"] == prior["number"] < claim["number"] and before["done"] == claim["done"],
              "Wrong previous claim")
    else:
        check(not claim["done"], "Missing history")
        root.mkdir()
    freeze(root/"fingerprint.json", dict(runtime=fingerprint(model), sources=claim["sources"], update=claim["update"]))
    if not claim["roster"]:
        freeze(root/"inputs.json", claim["payloads"])
    freeze(root/PLAN["update_choice"]["choice_file"], claim["update"])
    if claim["roster"]:
        check(claim["roster"] == stats.scoring_seeds(int(j[5:]) for j in claim["done"] if j.startswith("pair-")),
              "Wrong roster")
        freeze(root/"roster.json", claim["roster"])
        prepare(root, "final", claim, claim["done"])  # Retain prompts even if setup used the whole session.


def close(root, out, claim, state, status, began):
    """Always write session.json. Without a completed setup the parent stays the last good copy, and nothing else counts."""
    for path in out.glob("*.tmp"):
        path.unlink()
    state.update(status=status, files={}, archives={},
                 errors=[read(p) for p in sorted((root.parent/"errors").glob("*.json"))])
    if not state["setup"]:
        for job in state["done"]:
            if not (out/f"job-{job}.pack").exists():
                publish(root, out, job)
        state["files"] = files(root)
        pack(out/"open.pack", root, [n for n in state["files"] if n.split("/")[0] not in state["done"]])
        state["archives"] = {p.name: checksum(p) for p in sorted(out.glob("*.pack"))}
    state.update(hours=(time.time()-began)/3600)
    _atomic_json(out/"session.json", state)
    print(status, round(state["hours"], 3), "hours", *state["errors"], sep="\n", flush=True)


def session(claim, out, scratch, model, began, previous=None):
    root = scratch / "runs"
    os.environ["E13_SESSION"] = str(claim["number"])
    state = dict(number=claim["number"], claim=task_hash(claim), done=dict(claim["done"]), failed=[], lanes=[], setup=True)

    def save(job=None):
        if job:
            publish(root, out, job)
        _atomic_json(scratch/"state.json", state)

    try:
        save()
        setup(root, claim, model, previous)
        state["setup"] = False
        for job in state["done"]:                  # Early, because it copies up to 8 GB.
            publish(root, out, job)
        save()
        status = (rehearsal(root, model, claim, began) if claim["rehearsal"] else
                  execute(root, model, claim, state, began, sealed=save))
    except Exception as error:
        record_error(root, "session", describe(error))
        status = "failed"
        if not state["setup"]:
            state["failed"] = pending_group(claim, state["done"])
    close(root, out, claim, state, status, began)


def rescue(claim, out, scratch, began):
    """The session process died. Close with the jobs that it had sealed and published."""
    root, state = scratch/"runs", read(scratch/"state.json")
    record_error(root, "session", dict(type="Session process died"))
    if not state["setup"]:
        state["failed"] = pending_group(claim, state["done"])
    close(root, out, claim, state, "failed", began)


def verify_restore(path, params, opt):
    import random
    import torch
    import numpy as np
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for tensor, expected in zip(params, saved["weights"], strict=True):
        check(torch.equal(tensor.detach().cpu(), expected), "Restored weights differ")
    torch.testing.assert_close(opt.state_dict(), saved["optimizer"], rtol=0, atol=0, check_device=False)
    check(saved["python"] == random.getstate() and torch.equal(torch.get_rng_state(), saved["cpu"])
          and torch.equal(torch.cuda.get_rng_state(), saved["cuda"]), "Restored RNG differs")
    np.testing.assert_equal(np.random.get_state(), saved["numpy"])


def rehearsal(root, model, claim, began):
    import torch
    seed = e13.PROBE["seed"]
    ticket = dict(seed=seed, payload=claim["payloads"][str(seed)])
    path = root / "tasks.json"
    if not path.exists():
        shutil.copyfile(HERE / f"{seed}.json", path)
    freeze(root/"ticket.json", ticket)
    first = not claim["parent"]
    os.environ["E13_RESTART_CHECK"] = "pause" if first else "resume"
    deadline = began + claim["stop"]*3600
    jobs = [(0, "restart")] if first else [(1, "restart"), (0, "control")]
    for gpu, job in jobs:
        code = run_lane(root, model, gpu, job, ["check"], deadline, began+claim["hard"]-60)
        folder = root/job
        n = 1 if first else 2
        check(code == ("paused" if first else "done") and (folder/f"state-{n:03}.pt").exists(),
              "Restart rehearsal incomplete")
        if not first:
            check([x["step"] for x in read(folder/"metrics.json")["steps"]] == [1, 2], "Update skipped or repeated")
    if first:
        return "paused"
    weights = [torch.load(root/j/"state-002.pt", weights_only=False, map_location="cpu")["weights"] for _, j in jobs]
    delta = max((a-b).abs().max().item() for a,b in zip(*weights, strict=True))
    check(math.isfinite(delta), "Nonfinite rehearsal")
    freeze(root/"restart.json", dict(gpus=[0, 1], max_absolute_difference=delta))
    return "complete"


def place(folder):
    """Where an arm samples its first rollout. A first update without a saved state starts again from nothing."""
    if any(folder.glob("state-*.pt")) or (folder/"nonfinite.json").exists() or (folder/"adapter/progress.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"first_tokens.json").unlink(missing_ok=True)
    _atomic_json(folder/"placement.json", dict(session=int(os.environ["E13_SESSION"]), gpu=int(os.environ["CUDA_VISIBLE_DEVICES"])))


def phase(folder, model, name):
    import torch
    try:
        if name in e13.ARMS:
            place(folder/name)
        if name == "check":
            import sql_train
            from sql_data import tasks_from
            ticket = read(folder.parent/"ticket.json")
            tasks = tasks_from(folder.parent/"tasks.json", "warmup", ticket["payload"])
            sql_train.train(folder, "warmup", model, ticket["seed"], tasks,
                            dict(PLAN["warmup"], updates=2, dtype="float32"), keep_finite=True)
        else:
            e13.run_phase(folder, model, name)
    except Exception as error:
        _atomic_json(Path(os.environ["E13_CAUSE"]), describe(error))
        raise SystemExit(76 if isinstance(error, (MemoryError, torch.cuda.OutOfMemoryError)) else 1)


if __name__ == "__main__":
    if sys.argv[1] == "phase":
        phase(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        claim, out, began = read(HERE/"claim.json"), Path(sys.argv[2]), float(sys.argv[3])
        if sys.argv[1] == "rescue":
            rescue(claim, out, HERE, began)
        else:
            session(claim, out, HERE, HERE/"model", began, Path(sys.argv[4]) if len(sys.argv) > 4 else None)

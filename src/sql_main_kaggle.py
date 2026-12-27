"""Kaggle start of the main SQL experiment: private sessions with two T4s and one lane on each. Only `start` uses GPU hours.

    python sql_main_kaggle.py start FOLDER --approve PLAN_HASH --e13-done [--lanes LANE LANE] [--hours 11]
    python sql_main_kaggle.py status FOLDER                    The last session, and the GPU hours that are left this week
    python sql_main_kaggle.py download FOLDER                  After its end: the output, and every run in FOLDER/store

To go on after a session: `download`, then the same `start` again. It continues every run from its last update, in a new private kernel
that reads the output of the earlier ones. Runs that are further in FOLDER/store, for example from Colab, go along in a private dataset. Finished runs cost seconds. FOLDER/store is also the store of sql_main_colab.py and of
sql_main_score.py. It needs the pinned client in requirements-kaggle.txt and the login of the owner, and prints nothing about the account.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile

from e10_data import check, checksum, freeze, read
import e13_kaggle as shared
import sql_main

HARD = 12 * 3600               # Kaggle ends a session then.
SPARE = 0.25                   # Hours between the planned end of a session and the end of the weekly quota.
LEAST = 1.5                    # A shorter session trains too little for its start.
DATASET_LOOKS, DATASET_WAIT = 60, 10        # Ten minutes at most until a private dataset is ready.
PAGE = 100                     # Files of one output. We write runs.zip and two logs.


def parts_of(folder):
    return sorted(Path(folder).glob("part-*"), key=lambda p: int(p.name.split("-")[1]))


def kernel_of(part):
    return read(part / "kernel-metadata.json")["id"]


def state_of(api, part):
    """The state of a session, or None if Kaggle denies it. For about an hour, twice a day, it also denies kernels that exist. So None is
    never proof that a session does not exist."""
    try:
        return shared.status(api, kernel_of(part))
    except Exception as error:
        check(shared.answer(error)[0] in (403, 404), "Kaggle did not answer. Try again")
    return None


def discard(api, part, owner, never_started):
    """Remove the last session from the plan, but only if it cannot exist. Otherwise two copies could train the same runs."""
    state = state_of(api, part)
    check(state is None, f"Session {part.name} is {state}. Wait for its end, then use download")
    push = read(part / "push.json") if (part / "push.json").exists() else dict(refused=False, version=0)   # This computer stopped in between.
    check(not push["version"], f"Kaggle has {part.name}, but denies its status now. Try again in an hour")
    if not push["refused"]:                            # It may run. Only the owner can see on the website whether it does.
        check(never_started == part.name, f"Nobody knows whether {part.name} runs. Look at your kernels on the Kaggle website. If it is there, wait for its end and use download. "
                                          f"If it is not, repeat with --never-started {part.name}")
        check(time.time() - read(part / "claim.json")["at"] >= shared.UNCLEAR_SECONDS, "Wait until an hour after that start, then look again")
        check(shared.absent(api, kernel_of(part), owner), f"Kaggle lists {part.name}. Wait for its end, then use download")
    shutil.rmtree(part)                                # Only our own script and its records.


def saved_steps(parts):
    """The furthest update of every run in the output of earlier sessions."""
    found = {}
    for part in parts:
        for name, step in read(part / "downloaded.json")["steps"].items():
            found[name] = max(step, found.get(name, 0))
    return found


def attach(api, folder, owner, names):
    """These runs of the local store in a private dataset, ready to use. The name follows from the content, so a repeated start uses it again."""
    store = folder / "store"
    slug = "sql-main-store-" + hashlib.sha256(json.dumps({n: read(store / n / "manifest.json") for n in sorted(names)}, sort_keys=True).encode()).hexdigest()[:12]
    ref, upload = f"{owner}/{slug}", folder / "datasets" / slug
    try:
        api.dataset_status(ref)
    except Exception as error:
        check(shared.answer(error)[0] in (403, 404), "Kaggle did not say whether the dataset exists. Try again")
        upload.mkdir(parents=True, exist_ok=True)
        sql_main.pack(store, upload / "runs.zip", names)
        (upload / "dataset-metadata.json").write_text(json.dumps(dict(id=ref, title=slug, licenses=[dict(name="other")])))
        try:
            answer = api.dataset_create_new(str(upload), public=False, quiet=True)
        except Exception:
            raise ValueError("Kaggle did not take the private dataset with the local runs. No session was started. Try again later") from None
        check(answer and not answer.error, "Kaggle refused the private dataset with the local runs. No session was started")
    for left in range(DATASET_LOOKS, -1, -1):          # Kaggle needs a moment to process it.
        try:
            shared.live_data(api, ref)                 # Private, version 1 and ready.
            return slug
        except Exception as error:
            if not left:
                raise ValueError("The private dataset with the local runs is not ready. No session was started. Repeat the command in some minutes") from None
        time.sleep(DATASET_WAIT)


def start(api, folder, approve, lanes, hours=11, e13_done=False, never_started=None):
    """Submit the next session. push.json keeps what Kaggle answered. A session that may exist is never submitted again."""
    sql_main.approved(approve)
    check(e13_done, "The final answers of E13 must be downloaded first. Then repeat with --e13-done")
    folder, owner = Path(folder), api.config_values["username"]
    plan, parts = read(sql_main.PLAN), parts_of(folder)
    lanes = lanes or plan["kaggle_lanes"]
    needed = sql_main.needs(n for lane in sql_main.lanes_of(lanes, plan) for n in lane)
    if parts and not (parts[-1] / "downloaded.json").exists():
        discard(api, parts.pop(), owner, never_started)
    store = folder / "store"
    size = store / sql_main.SIZE
    check(not size.exists() or read(size)["passed"], "The first test did not pass, so this plan ends here")
    left = shared.quota(api)["left"]
    hours = min(hours, left - SPARE, HARD / 3600 - 0.5)
    check(hours >= LEAST, f"Only {left:.1f} GPU hours are left this week")
    number = int(parts[-1].name.split("-")[1]) + 1 if parts else 1
    part = folder / f"part-{number}"
    code = hashlib.sha256(sql_main.bundle()).hexdigest()
    slug = f"sql-main-{code[:8]}-{number}"             # New code gets new kernels, so an older store never stands in the way.
    check(shared.absent(api, f"{owner}/{slug}", owner), "This account has another kernel with this name")
    check(all(read(p / "claim.json")["code"] == code for p in parts), "The code or the plan changed since the first session. Go on from that commit")
    folder.mkdir(parents=True, exist_ok=True)
    local = {n: s["step"] for n, s in sql_main.status(store, plan).items() if n in needed}
    known = saved_steps(parts)
    ours = [n for n, step in local.items() if step > known.get(n, -1)]         # From Colab, or lost at Kaggle.
    datasets = [attach(api, folder, owner, ours)] if ours else []
    try:
        sql_main.build(part, "kaggle", lanes, approve, owner, [kernel_of(p).split("/")[1] for p in parts], slug, hours, datasets, local)
        freeze(part / "claim.json", dict(code=code, hours=hours, lanes=lanes, datasets=datasets, at=time.time()))
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    try:
        answer = api.kernels_push(str(part), timeout=str(HARD), acc="NvidiaTeslaT4")
    except BaseException as error:
        code, _ = shared.answer(error)
        refused = code in shared.REFUSED
        freeze(part / "push.json", dict(version=0, refused=refused, code=code))
        if not isinstance(error, Exception):
            raise
        raise ValueError(f"Kaggle refused the session ({code}). Nothing runs. Repeat the command later" if refused else
                         f"Kaggle did not confirm the session ({code or 'no answer'}). It may run. Repeat the command, and it says what to do") from None
    version = answer.version_number if answer else 0
    freeze(part / "push.json", dict(version=version or 0, refused=bool(answer and answer.error) and not version, code=200))
    check(version, "Kaggle did not confirm the session. Repeat the command, and it says what to do")
    check(version == 1, "This kernel had an earlier version. Stop, and look at it on the website")
    check(not answer.error and not answer.invalid_kernel_sources and not answer.invalid_dataset_sources,
          "Submitted, but Kaggle refused an input. If a run is missing there, the session stops by itself. Wait for its end and use download")
    print(f"Submitted session {number} for at most {hours:.1f} hours. {left:.1f} GPU hours were left. This computer may now sleep.")


def show(api, folder):
    parts, quota = parts_of(folder), shared.quota(api)
    state = state_of(api, parts[-1]) if parts else "none"
    print(f"Last session: {parts[-1].name if parts else 'none'}, {state or 'denied by Kaggle, which says nothing. Try again in an hour'}. GPU hours left: {quota['left']:.1f}, "
          f"new ones at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(quota['refresh']))}")
    return state


def download(api, folder):
    """The output of the last session. A broken download can be repeated, and never changes a run in the store."""
    folder, parts = Path(folder), parts_of(folder)
    check(parts, "No session was started from this folder")
    part = parts[-1]
    state = state_of(api, part)
    check(state in shared.TERMINAL, f"The session is {state or 'denied by Kaggle now, which says nothing'}. Nothing to download yet")
    out, store = part / "output", folder / "store"
    try:
        api.kernels_output(kernel_of(part), str(out), quiet=True, page_size=PAGE)
    except Exception as error:                         # Its text may name the account.
        raise ValueError(f"The download broke off ({shared.answer(error)[0] or type(error).__name__}). Repeat it") from None
    store.mkdir(exist_ok=True)
    packed, steps = out / "runs.zip", {}
    if not packed.exists():
        check(state != "COMPLETE", "runs.zip is missing. Repeat the download")
        print("The session ended without saved runs. The next one goes on from the session before it. Read the log in", out)
    else:
        steps = whole(packed)
        sql_main.gather(out, store)
    freeze(part / "downloaded.json", dict(state=state, runs=checksum(packed) if packed.exists() else None, steps=steps))
    print(json.dumps(sql_main.status(store), indent=1))
    size = sql_main.readable(store / sql_main.SIZE)
    print("First test:", "not finished" if size is None else f"passed, {size['updates']} GRPO updates for every seed" if size["passed"] else f"NOT passed: {', '.join(size['reasons'])}")


def whole(path):
    """Every file of the archive has the hash of its run. The states of finished runs are left out on purpose. Returns the update of each run."""
    steps = {}
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            check(archive.testzip() is None, "runs.zip is damaged")
            for name in names:
                if name.endswith("/manifest.json"):
                    run, manifest = name.split("/")[0], json.loads(archive.read(name))
                    files, steps[run] = manifest["files"], manifest["step"]
                    finished = f"{run}/adapter/progress.json" in names
                    for file, sha256 in files.items():
                        if finished and file.startswith(("state-", "episodes-")):
                            continue
                        check(f"{run}/{file}" in names and hashlib.sha256(archive.read(f"{run}/{file}")).hexdigest() == sha256, f"{run}/{file} is damaged")
    except (zipfile.BadZipFile, ValueError, KeyError, TypeError, AttributeError) as error:
        Path(path).unlink()                            # Otherwise the client would keep it.
        raise ValueError(f"{error}. Repeat the download") from error
    return steps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("start", "status", "download"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--e13-done", action="store_true", help="The final answers of E13 are on this computer")
    parser.add_argument("--lanes", nargs="+", help="Instead of those of the plan, for example to take over the seed of Colab")
    parser.add_argument("--hours", type=float, default=11)
    parser.add_argument("--never-started", metavar="PART", help="After an unclear start: you have looked at the website, and this session is not there")
    args = parser.parse_args()
    client = shared.client()
    try:
        if args.action == "start":
            start(client, args.folder, args.approve, args.lanes, args.hours, args.e13_done, args.never_started)
        else:
            (show if args.action == "status" else download)(client, args.folder)
    except ValueError as error:
        sys.exit(str(error))

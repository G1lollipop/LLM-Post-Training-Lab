"""Kaggle start of the main SQL experiment: private sessions with two T4s and one lane on each. Only `start` uses GPU hours.

    python sql_main_kaggle.py start FOLDER --approve PLAN_HASH --e13-done [--lanes LANE LANE] [--hours 11]
    python sql_main_kaggle.py status FOLDER                    The last session, and the GPU hours that are left this week
    python sql_main_kaggle.py download FOLDER                  After its end: the output, and every run in FOLDER/store

To go on after a session: `download`, then the same `start` again. It continues every run from its last update, in a new private kernel
that reads the output of the earlier ones. Finished runs cost seconds. FOLDER/store is also the store of sql_main_colab.py and of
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
PAGE = 100                     # Files of one output. We write runs.zip and two logs.


def parts_of(folder):
    return sorted(Path(folder).glob("part-*"), key=lambda p: int(p.name.split("-")[1]))


def kernel_of(part):
    return read(part / "kernel-metadata.json")["id"]


def state_of(api, part, owner):
    """The state of a session, or None if Kaggle does not know the kernel, so that its push never arrived."""
    try:
        return shared.status(api, kernel_of(part))
    except Exception as error:
        if shared.answer(error)[0] is None:
            raise ValueError("Kaggle did not answer. Try again") from None
    check(shared.absent(api, kernel_of(part), owner), "Kaggle did not say whether the session exists. Try again")
    return None


def start(api, folder, approve, lanes, hours=11, e13_done=False):
    """Submit the next session. Every end but a clear success leaves the part, and the next start asks Kaggle about it first."""
    sql_main.approved(approve)
    check(e13_done, "The final answers of E13 must be downloaded first. Then repeat with --e13-done")
    folder, owner = Path(folder), api.config_values["username"]
    parts = parts_of(folder)
    if parts and not (parts[-1] / "downloaded.json").exists():
        state = state_of(api, parts[-1], owner)
        check(state is None, f"Session {parts[-1].name} is {state}. Wait for its end, then use download")
        shutil.rmtree(parts.pop())                     # Kaggle never got it. It holds only our own script.
    size = folder / "store" / sql_main.SIZE
    check(not size.exists() or read(size)["passed"], "The first test did not pass, so this plan ends here")
    left = shared.quota(api)["left"]
    hours = min(hours, left - SPARE, HARD / 3600 - 0.5)
    check(hours >= LEAST, f"Only {left:.1f} GPU hours are left this week")
    number = int(parts[-1].name.split("-")[1]) + 1 if parts else 1
    part = folder / f"part-{number}"
    check(shared.absent(api, f"{owner}/sql-main-{number}", owner), "This account has another kernel with this name")
    code = hashlib.sha256(sql_main.bundle()).hexdigest()
    check(all(read(p / "claim.json")["code"] == code for p in parts), "The code or the plan changed since the first session. Go on from that commit")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        sql_main.build(part, "kaggle", lanes or read(sql_main.PLAN)["kaggle_lanes"], approve, owner, [kernel_of(p).split("/")[1] for p in parts], number, hours)
        freeze(part / "claim.json", dict(code=code, hours=hours, lanes=lanes, at=time.time()))
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    try:
        answer = api.kernels_push(str(part), timeout=str(HARD), acc="NvidiaTeslaT4")
    except Exception as error:
        code, _ = shared.answer(error)
        raise ValueError(f"Kaggle {'refused the session' if code in shared.REFUSED else 'did not confirm the session'} ({code or 'no answer'}). "
                         "Repeat the command. It first asks Kaggle whether the session exists") from None
    check(answer and answer.version_number and not answer.error, "Kaggle did not confirm the session. Look at `status`")
    check(not answer.invalid_kernel_sources, "Submitted, but Kaggle refused the output of an earlier session. Cancel it on the website, or its runs start again")
    print(f"Submitted session {number} for at most {hours:.1f} hours. {left:.1f} GPU hours were left. This computer may now sleep.")


def show(api, folder):
    parts, quota = parts_of(folder), shared.quota(api)
    state = state_of(api, parts[-1], api.config_values["username"]) if parts else "none"
    print(f"Last session: {parts[-1].name if parts else 'none'}, {state or 'never arrived'}. GPU hours left: {quota['left']:.1f}, "
          f"new ones at {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(quota['refresh']))}")
    return state


def download(api, folder):
    """The output of the last session. A broken download can be repeated, and never changes a run in the store."""
    folder, parts = Path(folder), parts_of(folder)
    check(parts, "No session was started from this folder")
    part = parts[-1]
    state = state_of(api, part, api.config_values["username"])
    check(state in shared.TERMINAL, f"The session is {state or 'unknown to Kaggle'}. Nothing to download yet")
    out, store = part / "output", folder / "store"
    api.kernels_output(kernel_of(part), str(out), quiet=True, page_size=PAGE)
    store.mkdir(exist_ok=True)
    packed = out / "runs.zip"
    if not packed.exists():
        check(state != "COMPLETE", "runs.zip is missing. Repeat the download")
        print("The session ended without saved runs. The next one goes on from the session before it. Read the log in", out)
    else:
        whole(packed)
        sql_main.gather(out, store)
    freeze(part / "downloaded.json", dict(state=state, runs=checksum(packed) if packed.exists() else None))
    print(json.dumps(sql_main.status(store), indent=1))
    size = sql_main.readable(store / sql_main.SIZE)
    print("First test:", "not finished" if size is None else f"passed, {size['updates']} GRPO updates for every seed" if size["passed"] else f"NOT passed: {', '.join(size['reasons'])}")


def whole(path):
    """Every file of the archive has the hash of its run. The states of finished runs are left out on purpose."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            check(archive.testzip() is None, "runs.zip is damaged. Repeat the download")
            for name in names:
                if name.endswith("/manifest.json"):
                    run, files = name.split("/")[0], json.loads(archive.read(name))["files"]
                    finished = f"{run}/adapter/progress.json" in names
                    for file, sha256 in files.items():
                        if finished and file.startswith(("state-", "episodes-")):
                            continue
                        check(f"{run}/{file}" in names and hashlib.sha256(archive.read(f"{run}/{file}")).hexdigest() == sha256, f"{run}/{file} is damaged. Repeat the download")
    except (zipfile.BadZipFile, ValueError):
        Path(path).unlink()                            # Otherwise the client would keep it.
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("start", "status", "download"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--e13-done", action="store_true", help="The final answers of E13 are on this computer")
    parser.add_argument("--lanes", nargs="+", help="Instead of those of the plan, for example to take over the seed of Colab")
    parser.add_argument("--hours", type=float, default=11)
    args = parser.parse_args()
    client = shared.client()
    try:
        if args.action == "start":
            start(client, args.folder, args.approve, args.lanes, args.hours, args.e13_done)
        else:
            (show if args.action == "status" else download)(client, args.folder)
    except ValueError as error:
        sys.exit(str(error))

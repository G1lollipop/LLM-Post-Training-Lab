"""Kaggle start of the full run of the hidden-schema experiment, from the owner's computer. Only `start` uses GPU hours.

    python sql_hidden_full_kaggle.py start FOLDER --approve HASH                 Submit the next session: the first seed that is not finished
    python sql_hidden_full_kaggle.py status FOLDER                               The last session, and the GPU hours that are left
    python sql_hidden_full_kaggle.py download FOLDER                             After its end. Checks every file, and shows the progress
    python sql_hidden_full_kaggle.py build TARGET --approve HASH --owner NAME    Write the private kernel of the first seed, to look at it. Uploads nothing

The hash is that of `python sql_hidden_full.py show`. The same `start` is used every time: it continues a seed that broke off, takes the next one after
a finished one, and refuses when all are finished, while a session may still run, or when its output is not downloaded. Every seed is one session with
both arms, and only one session exists at a time. Nothing here shows or uses a score.
Needs the pinned client in requirements-kaggle.txt and the login of the owner, and prints nothing about the account.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from e10_data import check, freeze, read
import e13_kaggle as shared
import sql_agent_check as program
from sql_hidden_full import ARMS, NAME, PLAN, approval, finished, packed, status
from sql_hidden_kaggle import fetch, seconds_of, whole
from sql_hidden_pilot import spent
import sql_main
import sql_main_kaggle as kaggle

KERNEL = program.KERNEL.replace("sql_agent_check.py", "sql_hidden_full.py").replace("import sql_agent_check\n", "import sql_hidden_full\n").replace(
    "sql_agent_check.session(Path(tmp), BEGAN)", "sql_hidden_full.session(Path(tmp), BEGAN, @OPTIONS@)")


def approved(value):
    check(value == approval(), f"Needs the owner's yes: --approve {approval()}")


def build(target, approve, owner, seed, hours, number=1, after=None, lost=0):
    """Write one private kernel. This uploads and starts nothing."""
    approved(approve)
    check(owner, "Kaggle needs --owner")
    archive, target = packed(), Path(target)
    with patch.object(sql_main, "KERNEL", KERNEL):
        script = sql_main.script_of(dict(store=f"/kaggle/working/{NAME}", seed=seed, hours=hours, goes_on=bool(after), lost=lost, approval=approval()), archive, "kaggle")
    slug = f"sql-hidden-full-{approval()[:8]}-{number}"
    target.mkdir(parents=True)
    (target / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    (target / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
        machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[], model_sources=[], kernel_sources=[after] if after else []), indent=1))
    return slug


def progress(folder):
    """{seed: dict(part: the last one with results, or None; seconds: of all its sessions; lost: seconds of sessions after that part; finished)}."""
    found = {seed: dict(part=None, seconds=0, lost=0, finished=False) for seed in read(PLAN)["seeds"]}
    for part in kaggle.parts_of(folder):
        check((part / "downloaded.json").exists(), f"{part.name} is not downloaded")
        state, of = read(part / "downloaded.json"), found[read(part / "claim.json")["seed"]]
        if state["empty"]:
            of["lost"] += state["seconds"]
            continue
        store = part / "output" / NAME                 # Holds everything of the sessions of this seed before it, and their times.
        of.update(part=part, seconds=spent(store), lost=0, finished=all(finished(store / f"s{read(part / 'claim.json')['seed']}-{arm}") for arm in ARMS))
    return found


def start(api, folder, approve, never_started=None):
    """Submit the next session. A session that may exist is never submitted again."""
    approved(approve)
    limits, folder, owner = read(PLAN)["limits"], Path(folder), api.config_values["username"]
    parts = kaggle.parts_of(folder)
    if parts and not (parts[-1] / "downloaded.json").exists():
        kaggle.discard(api, parts.pop(), owner, never_started)
    check(all(read(p / "claim.json")["approval"] == approval() for p in parts), "An earlier session ran with another plan or code")
    now = progress(folder)
    seed = next((s for s, v in now.items() if not v["finished"]), None)
    check(seed is not None, "All seeds are finished. Go on with sql_hidden_score.py")
    used = sum(v["seconds"] + v["lost"] for v in now.values()) / 3600
    margin = limits["hard_seconds"] / 3600 - limits["hours"]                   # From the planned end to the one that Kaggle forces.
    hours, left = min(limits["hours"], limits["all_hours"] - used - margin), shared.quota(api)["left"]
    check(hours > 0.5, f"The {limits['all_hours']} approved hours are used up")
    check(left >= limits["hard_seconds"] / 3600 + kaggle.SPARE, f"Only {left:.1f} GPU hours are left this week")
    number, before = len(parts) + 1, now[seed]["part"]
    part = folder / f"part-{number}"
    slug = build(part, approve, owner, seed, hours, number, kaggle.kernel_of(before) if before else None, now[seed]["lost"])
    try:
        check(shared.absent(api, f"{owner}/{slug}", owner), "This account has another kernel with this name")
        freeze(part / "claim.json", dict(approval=approval(), seed=seed, hours=hours, at=time.time()))
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)        # Nothing was submitted.
        raise
    seconds = str(round((hours + margin) * 3600))
    try:
        answer = api.kernels_push(str(part), timeout=seconds, acc="NvidiaTeslaT4")
    except BaseException as error:
        code, _ = shared.answer(error)
        refused = code in shared.REFUSED
        freeze(part / "push.json", dict(version=0, refused=refused, code=code))
        if not isinstance(error, Exception):
            raise
        raise ValueError(f"Kaggle refused the session ({code}). Nothing runs" if refused else
                         f"Kaggle did not confirm the session ({code or 'no answer'}). It may run. Repeat the command, and it says what to do") from None
    version = answer.version_number if answer else 0
    freeze(part / "push.json", dict(version=version or 0, refused=bool(answer and answer.error) and not version, code=200))
    check(version == 1 and not answer.error, "Kaggle did not confirm the session as expected. Look at it on the website")
    print(f"Submitted seed {seed}{', which goes on' if before else ''}, for at most {int(seconds) / 3600:.2f} hours. {left:.1f} GPU hours were left. This computer may now sleep.")


def download(api, folder):
    parts = kaggle.parts_of(folder)
    check(parts, "No session was started from this folder")
    part = parts[-1]
    state = kaggle.state_of(api, part)
    check(state in shared.TERMINAL, f"The session is {state or 'denied by Kaggle now, which says nothing'}. Nothing to download yet")
    try:
        fetch(api, part)
    except Exception as error:                         # Its text may name the account.
        raise ValueError(f"The download broke off ({shared.answer(error)[0] or type(error).__name__}). Repeat it") from None
    store = part / "output" / NAME
    if (store / "full.json").exists():
        check(read(store / "full.json")["approval"] == read(part / "claim.json")["approval"], "This output belongs to another plan")
        check((store / "files.json").exists() or state != "COMPLETE", "files.json is missing. Repeat the download")
        whole(store)
        freeze(part / "downloaded.json", dict(state=state, empty=False, seconds=None))
        print(json.dumps(status(store), indent=1), f"\n{spent(store) / 3600:.2f} hours for this seed. Seeds that are finished:", [s for s, v in progress(folder).items() if v["finished"]])
        return
    check(state != "COMPLETE", "full.json is missing. Repeat the download")
    seconds = seconds_of(part)                         # full.json is the first thing that a session writes, so this one hardly ran.
    freeze(part / "downloaded.json", dict(state=state, empty=True, seconds=read(PLAN)["limits"]["hard_seconds"] if seconds is None else seconds))
    print(f"The session ended without results ({state}). " + ("Kaggle does not say how long it ran, so it counts as a whole one." if seconds is None else
          f"It ran for {seconds:.0f} seconds, which count.") + f" Read its log in {part / 'output'}. After that the same start begins again")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "start", "status", "download"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--approve", metavar="HASH")
    parser.add_argument("--owner", help="Only for build")
    parser.add_argument("--never-started", metavar="PART", help="After an unclear start: you have looked at the website, and this session is not there")
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.folder, args.approve, args.owner, read(PLAN)["seeds"][0], read(PLAN)["limits"]["hours"])
            print("Nothing was uploaded.")
        elif args.action == "start":
            start(shared.client(), args.folder, args.approve, args.never_started)
        else:
            (kaggle.show if args.action == "status" else download)(shared.client(), args.folder)
    except ValueError as error:
        sys.exit(str(error))

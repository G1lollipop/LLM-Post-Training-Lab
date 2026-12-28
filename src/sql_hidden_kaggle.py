"""Kaggle start of the pilot of the hidden-schema experiment, from the owner's computer. Only `start` uses GPU hours.

    python sql_hidden_kaggle.py build FOLDER --approve HASH --owner NAME      Write the private kernel, to look at it. Uploads nothing
    python sql_hidden_kaggle.py start FOLDER --approve HASH                   Submit it
    python sql_hidden_kaggle.py status FOLDER                                 The last session, and the GPU hours that are left
    python sql_hidden_kaggle.py download FOLDER                               After its end. Then the result by the fixed rules

The hash is that of sql_hidden_pilot.json (`python sql_hidden_pilot.py show`). If a session breaks off before there is an answer, `download` and the
same `start` go on. After an answer `start` refuses, because more episodes would change a result that is known.
Needs the pinned client in requirements-kaggle.txt and the login of the owner, and prints nothing about the account.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

from e10_data import check, checksum, freeze, read
import e13_kaggle as shared
import sql_agent_check as program
from sql_hidden_pilot import FILES, NAME, PLAN, packed, plan_hash, report, spent, verdict
import sql_main
import sql_main_kaggle as kaggle

KERNEL = program.KERNEL.replace("sql_agent_check.py", "sql_hidden_pilot.py").replace("import sql_agent_check\n", "import sql_hidden_pilot\n").replace(
    "sql_agent_check.session(Path(tmp), BEGAN)", "sql_hidden_pilot.session(Path(tmp), BEGAN, @OPTIONS@)")


def approved(value):
    check(value == plan_hash(), f"Needs the owner's yes: --approve {plan_hash()}")


def build(target, approve, owner, number=1, after=(), lost=0):
    """Write one private kernel. This uploads and starts nothing."""
    approved(approve)
    check(owner, "Kaggle needs --owner")
    archive, target = packed(), Path(target)
    with patch.object(sql_main, "KERNEL", KERNEL):
        script = sql_main.script_of(dict(store=f"/kaggle/working/{NAME}", goes_on=bool(after), lost=lost), archive, "kaggle")
    slug = f"sql-hidden-pilot-{hashlib.sha256(archive).hexdigest()[:8]}-{number}"
    target.mkdir(parents=True)
    (target / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    (target / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
        machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[], model_sources=[], kernel_sources=list(after)), indent=1))
    return slug


def start(api, folder, approve, never_started=None):
    """Submit the first session, or the next one after a download. A session that may exist is never submitted again."""
    approved(approve)
    plan, folder, owner = read(PLAN), Path(folder), api.config_values["username"]
    parts = kaggle.parts_of(folder)
    if parts and not (parts[-1] / "downloaded.json").exists():
        kaggle.discard(api, parts.pop(), owner, never_started)
    states = [read(p / "downloaded.json") for p in parts]
    kept = max((i + 1 for i, s in enumerate(states) if not s["empty"]), default=0)          # The last session with results holds those of all before it.
    store, lost = parts[kept - 1] / "output" / NAME if kept else None, sum(s["seconds"] for s in states[kept:])
    check(not kept or verdict(store)["verdict"] == "incomplete", "The pilot has its answer (see report.json). A second session would change it")
    used = (spent(store) if kept else 0) + lost
    hours, left = plan["limits"]["hours"] - used / 3600, shared.quota(api)["left"]
    check(hours > 0.5, "The time of the pilot is used up")
    check(left >= plan["limits"]["hard_seconds"] / 3600 + kaggle.SPARE, f"Only {left:.1f} GPU hours are left this week")
    number = len(parts) + 1
    part = folder / f"part-{number}"
    slug = build(part, approve, owner, number, [kaggle.kernel_of(parts[kept - 1])] if kept else [], lost)
    try:
        check(shared.absent(api, f"{owner}/{slug}", owner), "This account has another kernel with this name")
        freeze(part / "claim.json", dict(plan=plan_hash(), hours=hours, at=time.time()))
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)        # Nothing was submitted.
        raise
    try:
        answer = api.kernels_push(str(part), timeout=str(plan["limits"]["hard_seconds"]), acc="NvidiaTeslaT4")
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
    print(f"Submitted for at most {plan['limits']['hard_seconds'] / 3600:.1f} hours. {left:.1f} GPU hours were left. This computer may now sleep.")


def fetch(api, part):
    """All pages of the output. The pinned client follows them by itself, but nothing here depends on that."""
    token, seen = None, set()
    while token not in seen:
        seen.add(token)
        _, token = api.kernels_output(kaggle.kernel_of(part), str(part / "output"), quiet=True, page_token=token, page_size=kaggle.PAGE)
        token = token or None


def whole(store):
    """Every file that the session listed at its end is here and unchanged. A session that broke off left no list."""
    if not (store / FILES).exists():
        print("The session broke off before its end. The result uses what it had saved")
        return
    bad = [name for name, sha256 in read(store / FILES).items() if not (store / name).exists() or checksum(store / name) != sha256]
    for name in bad:
        (store / name).unlink(missing_ok=True)         # Otherwise the client could keep it.
    check(not bad, f"{len(bad)} files are missing or damaged, for example {bad[:1]}. Repeat the download")


def seconds_of(part):
    """How long a session without results ran, from the log of Kaggle. None if that says nothing."""
    try:
        lines = json.loads((part / "output" / f"{kaggle.kernel_of(part).split('/')[1]}.log").read_text(encoding="utf-8"))
        return float(max(line["time"] for line in lines))
    except (OSError, ValueError, TypeError, KeyError):
        return None


def download(api, folder):
    parts = kaggle.parts_of(folder)
    check(parts, "No session was started from this folder")
    state = kaggle.state_of(api, parts[-1])
    check(state in shared.TERMINAL, f"The session is {state or 'denied by Kaggle now, which says nothing'}. Nothing to download yet")
    try:
        fetch(api, parts[-1])
    except Exception as error:                         # Its text may name the account.
        raise ValueError(f"The download broke off ({shared.answer(error)[0] or type(error).__name__}). Repeat it") from None
    store = parts[-1] / "output" / NAME
    if (store / "pilot.json").exists():
        whole(store)
        freeze(parts[-1] / "downloaded.json", dict(state=state, empty=False, seconds=None))
        return report(store)
    check(state != "COMPLETE", "pilot.json is missing. Repeat the download")
    seconds = seconds_of(parts[-1])                    # pilot.json is the first thing that a session writes, so this one hardly ran.
    freeze(parts[-1] / "downloaded.json", dict(state=state, empty=True, seconds=read(PLAN)["limits"]["hard_seconds"] if seconds is None else seconds))
    print(f"The session ended without results ({state}). " + (
        "Kaggle does not say how long it ran, so it counts as a whole one, and the time of this pilot is used up" if seconds is None else
        f"It ran for {seconds:.0f} seconds, which count. Read its log in {parts[-1] / 'output'}. After that the same start begins again"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "start", "status", "download"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--owner", help="Only for build")
    parser.add_argument("--never-started", metavar="PART", help="After an unclear start: you have looked at the website, and this session is not there")
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.folder, args.approve, args.owner)
            print("Nothing was uploaded.")
        elif args.action == "start":
            start(shared.client(), args.folder, args.approve, args.never_started)
        else:
            (kaggle.show if args.action == "status" else download)(shared.client(), args.folder)
    except ValueError as error:
        sys.exit(str(error))

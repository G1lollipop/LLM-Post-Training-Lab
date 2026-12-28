"""Kaggle start of the pilot of the hidden-schema experiment, from the owner's computer. Only `start` uses GPU hours.

    python sql_hidden_kaggle.py build FOLDER --approve HASH --owner NAME      Write the private kernel, to look at it. Uploads nothing
    python sql_hidden_kaggle.py start FOLDER --approve HASH                   Submit it
    python sql_hidden_kaggle.py status FOLDER                                 The last session, and the GPU hours that are left
    python sql_hidden_kaggle.py download FOLDER                               After its end. Then the result by the fixed rules

The hash is that of sql_hidden_pilot.json (`python sql_hidden_pilot.py show`). If a session breaks off, `download` and the same `start` go on.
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

from e10_data import check, freeze, read
import e13_kaggle as shared
import sql_agent_check as program
from sql_hidden_pilot import NAME, PLAN, packed, plan_hash, report, spent
import sql_main
import sql_main_kaggle as kaggle

KERNEL = program.KERNEL.replace("sql_agent_check.py", "sql_hidden_pilot.py").replace("import sql_agent_check\n", "import sql_hidden_pilot\n").replace(
    "sql_agent_check.session(Path(tmp), BEGAN)", "sql_hidden_pilot.session(Path(tmp), BEGAN, @OPTIONS@)")


def approved(value):
    check(value == plan_hash(), f"Needs the owner's yes: --approve {plan_hash()}")


def build(target, approve, owner, number=1, after=()):
    """Write one private kernel. This uploads and starts nothing."""
    approved(approve)
    check(owner, "Kaggle needs --owner")
    archive, target = packed(), Path(target)
    with patch.object(sql_main, "KERNEL", KERNEL):
        script = sql_main.script_of(dict(store=f"/kaggle/working/{NAME}", goes_on=bool(after)), archive, "kaggle")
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
    used = spent(parts[-1] / "output" / NAME) if parts else 0
    hours, left = plan["limits"]["hours"] - used / 3600, shared.quota(api)["left"]
    check(hours > 0.5, "The time of the pilot is used up")
    check(left >= plan["limits"]["hard_seconds"] / 3600 + kaggle.SPARE, f"Only {left:.1f} GPU hours are left this week")
    number = len(parts) + 1
    part = folder / f"part-{number}"
    slug = build(part, approve, owner, number, [kaggle.kernel_of(parts[-1])] if parts else [])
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


def download(api, folder):
    parts = kaggle.parts_of(folder)
    check(parts, "No session was started from this folder")
    state = kaggle.state_of(api, parts[-1])
    check(state in shared.TERMINAL, f"The session is {state or 'denied by Kaggle now, which says nothing'}. Nothing to download yet")
    try:
        api.kernels_output(kaggle.kernel_of(parts[-1]), str(parts[-1] / "output"), quiet=True, page_size=kaggle.PAGE)
    except Exception as error:                         # Its text may name the account.
        raise ValueError(f"The download broke off ({shared.answer(error)[0] or type(error).__name__}). Repeat it") from None
    store = parts[-1] / "output" / NAME
    check((store / "pilot.json").exists(), f"The session ended without results ({state}). Read its log")
    freeze(parts[-1] / "downloaded.json", dict(state=state))
    return report(store)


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

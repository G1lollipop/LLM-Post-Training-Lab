"""Kaggle start of the full run of the hidden-schema experiment, from the owner's computer. Only `start` uses GPU hours.

    python sql_hidden_full_kaggle.py start FOLDER --approve HASH                 Submit the next session: the first seed that is not finished
    python sql_hidden_full_kaggle.py status FOLDER                               The last session, and the GPU hours that are left
    python sql_hidden_full_kaggle.py download FOLDER                             After its end. Checks every file, and shows the progress
    python sql_hidden_full_kaggle.py build TARGET --approve HASH --owner NAME    Write the private kernel of the first seed, to look at it. Uploads nothing

The hash is that of `python sql_hidden_full.py show`. The same `start` is used every time: it continues a seed that broke off, takes the next one after
a finished one, and refuses when all are finished, while a session may still run, or when its output is not downloaded. After two crashes of an arm at
the same place it needs --reason. It leaves out a seed that runs on another machine, which has a folder `seed-N` here. Every seed is one session with both arms, and only one session exists at a time. Nothing here shows or uses a score.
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
from sql_hidden_full import ARMS, NAME, PLAN, approval, elsewhere, expected, packed, saved, status
from sql_hidden_kaggle import fetch, seconds_of, whole
from sql_hidden_pilot import FILES, log_of, spent
import sql_main
import sql_main_kaggle as kaggle

KERNEL = program.KERNEL.replace("sql_agent_check.py", "sql_hidden_full.py").replace("import sql_agent_check\n", "import sql_hidden_full\n").replace(
    "sql_agent_check.session(Path(tmp), BEGAN)", "sql_hidden_full.session(Path(tmp), BEGAN, @OPTIONS@)")
LINES = 15                     # Of a log, after a crash.


def approved(value):
    check(value == approval(), f"Needs the owner's yes: --approve {approval()}")


def build(target, approve, owner, seed, hours, number=1, after=None, lost=0):
    """Write one private kernel. This uploads and starts nothing."""
    approved(approve)
    check(owner, "Kaggle needs --owner")
    archive, target = packed(), Path(target)
    with patch.object(sql_main, "KERNEL", KERNEL):
        script = sql_main.script_of(dict(store=f"/kaggle/working/{NAME}", seed=seed, hours=hours, goes_on=bool(after), lost=lost, approval=approval(), machine="Kaggle"), archive, "kaggle")
    slug = f"sql-hidden-full-{approval()[:8]}-{number}"
    target.mkdir(parents=True)
    (target / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    (target / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
        machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[], model_sources=[], kernel_sources=[after] if after else []), indent=1))
    return slug


def last_of(part):
    """What the session of this part noted about itself. Nothing is there if it ended in its first moments."""
    log = log_of(part / "output" / NAME)
    return log[-1] if log else dict(seconds=seconds_of(part) or 0, codes=None)


def crashed(code):
    """None: the session was cut off, or it failed before its arms ran."""
    return code not in (0, program.PAUSED)


def progress(folder):
    """What every seed has. {seed: dict(
        part: the session that the next one goes on from, or None. Always the one with the most saved work, so a session that added nothing is not needed
        seconds, lost: of the sessions up to that part, and after it
        done: {arm: saved(run)}
        crashes, repeated: the arms that crashed in the last session, and those that had crashed at the same place in the one before
        finished)}."""
    found = {seed: dict(part=None, seconds=0, lost=0, done={arm: (0, 0, False) for arm in ARMS}, listed=False, crashes={}, repeated=[], finished=False) for seed in read(PLAN)["seeds"]}
    for part in kaggle.parts_of(folder):
        check((part / "downloaded.json").exists(), f"{part.name} is not downloaded")
        state, seed, store, codes = read(part / "downloaded.json"), read(part / "claim.json")["seed"], part / "output" / NAME, None
        of = found[seed]
        if state["empty"]:
            of["lost"] += state["seconds"]
        else:
            last, done, listed = last_of(part), {arm: saved(store / f"s{seed}-{arm}") for arm in ARMS}, (store / FILES).exists()
            codes = last["codes"]
            work = lambda done: sum(map(sum, done.values()))
            if (work(done), listed) > (work(of["done"]), of["listed"]) and work(done):         # Every session begins with a copy of the work before it.
                of.update(part=part, seconds=spent(store), lost=0, done=done, listed=listed)
            else:
                of["lost"] += last["seconds"]
        crashes = {arm: of["done"][arm] for arm, code in zip(ARMS, codes or (None, None)) if crashed(code) and not of["done"][arm][2]}
        of.update(crashes=crashes, repeated=[arm for arm in crashes if of["crashes"].get(arm) == crashes[arm]],
                  finished=of["listed"] and all(d[2] for d in of["done"].values()))            # Without the list nothing can be checked, so a short session writes it.
    return found


def start(api, folder, approve, never_started=None, reason=None):
    """Submit the next session. A session that may exist is never submitted again."""
    approved(approve)
    plan, folder, owner = read(PLAN), Path(folder), api.config_values["username"]
    limits = plan["limits"]
    parts = kaggle.parts_of(folder)
    if parts and not (parts[-1] / "downloaded.json").exists():
        kaggle.discard(api, parts.pop(), owner, never_started)
    check(all(read(p / "claim.json")["approval"] == approval() for p in parts), "An earlier session ran with another plan or code")
    now = progress(folder)
    seed = next((s for s, v in now.items() if not v["finished"] and not elsewhere(folder, s).exists()), None)
    check(seed is not None, "All seeds are finished, or run on another machine. Go on with sql_hidden_score.py")
    used = sum(v["seconds"] + v["lost"] for v in now.values()) / 3600
    margin = limits["hard_seconds"] / 3600 - limits["hours"]                   # From the planned end to the one that Kaggle forces.
    check(not now[seed]["repeated"] or (reason or "").strip(), f"Seed {seed}: {' and '.join(now[seed]['repeated'])} crashed twice at the same place. Look for the cause first. "
          "Then repeat with --reason \"why another session can work\"")
    whole_one, rest = expected(plan)["session"], expected(plan, now[seed]["done"])["session"]
    hours, left = min(limits["hours"] - whole_one + rest, limits["all_hours"] - used - margin), shared.quota(api)["left"]      # The rest, with the spare time of a whole one.
    check(hours > 0.5, f"The {limits['all_hours']} approved hours are used up")
    check(left >= hours + margin + kaggle.SPARE, f"Only {left:.1f} GPU hours are left this week, and this session needs {hours + margin + kaggle.SPARE:.1f}")
    number, before = len(parts) + 1, now[seed]["part"]
    part = folder / f"part-{number}"
    slug = build(part, approve, owner, seed, hours, number, kaggle.kernel_of(before) if before else None, now[seed]["lost"])
    try:
        check(shared.absent(api, f"{owner}/{slug}", owner), "This account has another kernel with this name")
        freeze(part / "claim.json", dict(approval=approval(), seed=seed, hours=hours, at=time.time(), reason=reason))
        check(not elsewhere(folder, seed).exists(), f"Seed {seed} was just started on another machine")         # That start looks for this claim after it made its folder.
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
    check(not answer.invalid_kernel_sources, "Submitted, but Kaggle refused the output of the session before. This one stops by itself. Wait for its end and use download")
    print(f"Submitted seed {seed}{', which goes on' if before else ''}, for at most {int(seconds) / 3600:.2f} hours. {left:.1f} GPU hours were left. This computer may now sleep.")


def endings(part):
    """How both arms ended, and the end of the log after a crash. The lines with measurements are left out."""
    codes = last_of(part)["codes"]
    if codes is None:
        print("The session was cut off, or it failed before its arms ran. Its own log is in", part / "output")
    for gpu, (arm, code) in enumerate(zip(ARMS, codes or ())):
        print(f"{arm}: exit code {code},", "crashed. The end of its log:" if crashed(code) else "stopped in time, goes on" if code else "finished")
        log = part / "output" / NAME / f"lane-{gpu}.log"
        if crashed(code) and log.exists():
            print("\n".join(f"    {line[:300]}" for line in [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if not x.startswith("{")][-LINES:]))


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
        endings(part)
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
    parser.add_argument("--reason", help="After two crashes at the same place: why another session can work")
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.folder, args.approve, args.owner, read(PLAN)["seeds"][0], read(PLAN)["limits"]["hours"])
            print("Nothing was uploaded.")
        elif args.action == "start":
            start(shared.client(), args.folder, args.approve, args.never_started, args.reason)
        else:
            (kaggle.show if args.action == "status" else download)(shared.client(), args.folder)
    except ValueError as error:
        sys.exit(str(error))

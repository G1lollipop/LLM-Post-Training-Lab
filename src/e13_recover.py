"""Recovery for two dead ends of the E13 final scoring. See "Recovery" in E13_RUNNER.md.

f1: the first final session failed in setup or was lost, and `final` now says "Missing or changed final prompts".
f2: all ten pairs are finished, and `final` says "Speed limit reached".

Use it only if that happened and the owner approved it. It runs the frozen code from --checkout and changes no file there.
Without --apply it is a dry run. It never changes a training result, the roster, the hours limit or the attempt limit.

    python e13_recover.py f1 --checkout DIR --owner OWNER --approve-plan SHA256 --reason "..." [--apply]
"""
import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import sys

from filelock import FileLock

# The digest of e13.manifest() at commit 599513c: the plan and every source file that the experiment hashes.
FROZEN = "37e7c10fd17632b89f4688d6bc3954d34a29e7df2718f72bd1da09d37dd3ed31"
# The only lines of the frozen owner code that are replaced, each in a private copy of one function.
F1_EDITS = {"launch": [(
    'sent = any(read(p)["roster"] and not p.with_name("never-started.json").exists() for p in home.glob("session-*/claim.json"))',
    "sent = False")]}
F2_EDITS = {
    "freeze_roster": [(
        'check(record.get("status") != "slow" or roster != PLAN["seeds"]["main"], "Speed limit reached. Stop for review")',
        "pass")],
    "launch": [
        ('check(record["status"] != "slow" or (final and reduced), "Speed limit reached. Stop for review")', "pass"),
        ('check(record["status"] != "slow" or (final and reduced and roster != PLAN["seeds"]["main"]),\n'
         '          "Speed limit reached. Stop for review")', "pass")]}


class Refused(ValueError):
    """The state is not exactly the case that was named. Nothing was changed."""


def require(condition, message):
    if not condition:
        raise Refused(message)


def load(checkout):
    """Import the experiment's code from the frozen checkout, or refuse."""
    checkout = Path(checkout).resolve()
    require((checkout/"e13_kaggle.py").is_file(), "No E13 code in --checkout")
    sys.dont_write_bytecode = True                  # Not even a cache file in the frozen checkout.
    sys.path.insert(0, str(checkout))
    import e13
    import e13_final
    import e13_kaggle
    require(all(Path(m.__file__).resolve().parent == checkout for m in (e13, e13_final, e13_kaggle)),
            "E13 code was loaded from another folder than --checkout")
    digest = hashlib.sha256(json.dumps(e13.manifest(), sort_keys=True).encode()).hexdigest()
    require(digest == FROZEN, "--checkout is not the frozen E13 code of commit 599513c. Nothing was read or changed")
    return e13, e13_final, e13_kaggle


def patched(owner, edits):
    """A copy of the owner module's names with the edited functions. The module itself stays as it is."""
    names = dict(vars(owner))
    for function, replacements in edits.items():
        source = inspect.getsource(getattr(owner, function))
        for old, new in replacements:
            require(source.count(old) == 1, f"The code of {function} is not the expected one")
            source = source.replace(old, new)
        exec(compile(source, f"e13_recover:{function}", "exec"), names)
    return names


def final_claims(owner, home):
    """Claims of final sessions that Kaggle may have started."""
    found = []
    for folder in sorted(home.glob("session-*")):
        claim = owner.read(folder/"claim.json")
        if claim["roster"] and not (folder/"never-started.json").exists():
            found.append((folder, claim))
    return found


def diagnose(case, e13, e13_final, owner, api, home, name):
    """Everything that must hold, read only. Returns what a launch would use."""
    stats, read = owner.stats, owner.read
    identity = read(home/"identity.json")
    require(identity["owner"] == name, "--owner is not the owner of this experiment")
    record = owner.history(home)                    # Verifies every receipt. Stops at an unsettled session.
    require(record["status"] != "complete" and "final" not in record["done"],
            "The final answers are complete. There is nothing to recover, and nothing is scored twice")
    registry = e13_final.REGISTRY/e13.file_hash(e13.PLAN)
    require(not (registry/"binding.json").exists(), "Scoring already started. There is nothing to recover")
    method = identity["update"]["method"]
    reading = owner.quota(api)
    now = owner.late_reading(home, record, reading, replay=True)      # What launch will see. Writes nothing.
    completed = [int(job[5:]) for job in record["done"] if job.startswith("pair-")]
    seeds = stats.scoring_seeds(completed)
    claims = final_claims(owner, home)
    require(record["failures"].get("final", 0) < owner.PLAN["resume"]["failed_attempts_per_job"],
            "Two final sessions have failed. The two-attempt limit stays, so this tool cannot help")
    cached = home/"inputs/final.json"

    if case == "f1":
        require(claims, "No final session was sent. Use the normal final command")
        for folder, claim in claims:
            require((folder/"receipt.json").exists(), "A final session is not settled. Use download or lost first")
            lost = read(folder/"observation.json")["lost"]
            require(lost or read(folder/"output/session.json")["setup"],
                    "A final session got past its setup. The normal final command continues it")
        parent = record["parent"]
        require(parent and not read(home/f"session-{parent['number']:04}"/"claim.json")["roster"]
                and not (home/f"session-{parent['number']:04}"/"output/runs/final/tasks.json").exists(),
                "The last good copy already holds the prompts. Use the normal final command")
        frozen = read(home/"roster.json")
        require(seeds and frozen["seeds"] == seeds == read(registry/"roster.json") and frozen["done"] == record["done"]
                and all(claim["roster"] == seeds for _, claim in claims), "The frozen roster does not match")
        reduced = claims[0][1]["reduced"]
        require(all(claim["reduced"] == reduced for _, claim in claims), "The frozen roster does not match")
        saved = read(home/"prompts.json")
        require(cached.is_file() and set(saved) == {"final"}
                and all(claim["payloads"] == saved for _, claim in claims)
                and owner.checksum(cached) == saved["final"], "The local final prompts are missing or changed")
    else:
        require(seeds == owner.PLAN["seeds"]["main"], "Not all ten pairs are finished. This tool never scores fewer")
        require(not claims, "A final session was already sent. Use the normal final command, or f1")
        require(now["status"] == "slow", "The speed status does not block. Use the normal final command")
        reduced = False

    room = owner.available(now["quota"], reading)
    stop = stats.planned_stop(method, now["used"], room, final=True)
    require(stats.planned_stop(method, now["used"], stats.TIME["week_quota_hours"], final=True) > 0,
            f"{now['used']:.2f} session hours are used. The limit of E13 leaves no room for a final session, "
            "and this tool does not change it")
    require(stop > 0, f"Only {room:.2f} quota hours are left this week. Wait for the reset")
    require(owner.status(api, record["id"]) in owner.TERMINAL, "The previous session is not terminal")
    known = owner.sessions(home)
    for closed in owner.sessions(home, closed=True):
        require(owner.absent(api, closed, name, known), f"{closed} was closed as never started, but exists now")
    kernel = f"{name}/e13-run-{record['number']+1:04}"
    require(owner.absent(api, kernel, name, known), "The next session already exists on Kaggle")
    return dict(kernel=kernel, seeds=seeds, reduced=reduced, status=now["status"], used=round(now["used"], 3),
                quota_left=round(room, 3), planned_stop_hours=stop, final_failures=now["failures"].get("final", 0),
                prompts_sha256=owner.checksum(cached) if cached.exists() else None)


def note(base, entry):
    """One new file per entry, beside the state. No history read looks here."""
    folder = base/"recovery"
    folder.mkdir(exist_ok=True)
    number = max((int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()), default=-1) + 1
    entry = dict(entry, time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 tool_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    temporary = folder/f"{number:03}.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(entry, stream, indent=1)
    temporary.replace(folder/f"{number:03}.json")       # A record is whole or absent. The owner lock is held.


def recover(case, checkout, name, approved, reason, apply=False, api=None):
    e13, e13_final, owner = load(checkout)
    digest = e13.file_hash(e13.PLAN)
    require(approved == digest and name, "Approval of this exact plan and an owner are required")
    require(reason.strip(), "Give the reason with --reason")
    base = owner.HOME/digest
    home = base/"run"
    require((home/"identity.json").is_file(), "No E13 state on this computer")
    with FileLock(base/"owner.lock", timeout=0):
        entry = dict(case=case, reason=reason, apply=apply)
        try:
            update = owner.read(base/owner.PLAN["update_choice"]["choice_file"])
            owner.verify_choice(base, update)
            require(owner.read(base/"restart/identity.json") == dict(sources=e13.manifest(), owner=name, update=update),
                    "Owner or settings differ from the restart rehearsal")
            api = api or owner.client()
            plan = diagnose(case, e13, e13_final, owner, api, home, name)
            launch = patched(owner, F1_EDITS if case == "f1" else F2_EDITS)["launch"]
        except Exception as error:
            note(base, dict(entry, outcome="refused", message=str(error)))
            raise
        print(json.dumps(plan, indent=1))
        if not apply:
            note(base, dict(entry, outcome="dry run", plan=plan))
            print("Dry run. Nothing was submitted or changed. Add --apply to start this one final session")
            return plan
        note(base, dict(entry, outcome="submitting", plan=plan))
        try:
            launch(api, home, name, update, final=True, reduced=plan["reduced"])
        except BaseException as error:
            note(base, dict(entry, outcome="stopped", error=type(error).__name__, message=str(error)[:300]))
            raise
        note(base, dict(entry, outcome="submitted", kernel=plan["kernel"]))
        print("Submitted. Continue with the normal commands of the frozen checkout: download, then score")
        return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=["f1", "f2"])
    parser.add_argument("--checkout", type=Path, required=True, help="The frozen checkout of the experiment")
    parser.add_argument("--owner", required=True)
    parser.add_argument("--approve-plan", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--apply", action="store_true", help="Submit. Without it nothing is submitted")
    args = parser.parse_args(argv)
    try:
        recover(args.case, args.checkout, args.owner, args.approve_plan, args.reason, args.apply)
    except Refused as error:
        raise SystemExit(f"Refused: {error}")
    except ValueError as error:                     # A check of the frozen code itself.
        raise SystemExit(f"Stopped: {error}")


if __name__ == "__main__":
    main()

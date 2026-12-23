"""Owner commands for E13. Only launch, final and rehearse can submit a private kernel."""
import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

from filelock import FileLock
import e13
import e13_stats as stats
from e13_session import PLAN, TIME, PLATFORM, batches, progress, slow, verify
from e10_data import HERE, check, checksum, freeze, read
from sql_score import task_hash

HOME = Path.home()/".llm-post-training-lab"/"e13-kaggle"
MODULES = (*e13.BASE, *e13.SOURCES, "sql_update", "e13", "e13_stats", "e13_session")
FILES = [n+".py" for n in MODULES] + ["e10_requirements.txt", "e13_plan.json", "sql_probe.json", "sql_tasks.json"]
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
CRITERIA = "835a011afabba73511824218106a046b6e6bd36c247849424d5d427ccec173c2"


def choose(folder, criteria):
    """Only the locked rules from the second check can authorize fast."""
    default = dict(method=PLAN["update_choice"]["default"])
    if not folder or not criteria or not criteria.is_file():
        return default
    source = criteria.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != CRITERIA:
        return default
    rules = {}
    exec(compile(source, "criteria.py", "exec"), rules)
    try:
        path = folder/"events.jsonl"
        if not path.read_bytes().endswith(b"\n"):
            return default
        events = rules["load"](path)
        for part in ("part_a", "part_b"):
            result = rules[part](events)
            if result["state"] != "passed" or json.loads(json.dumps(result)) != read(folder/(part+".json")):
                return default
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError):
        return default
    return dict(method="fast", events=checksum(path), criteria=CRITERIA)


def build(folder, claim, payloads):
    """Never copy a directory, a working tree, or an owner configuration into a kernel."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_LZMA) as z:
        for name in FILES:
            data = (HERE/name).read_bytes().replace(b"\r\n", b"\n")
            check(hashlib.sha256(data).hexdigest() == claim["sources"][name], "Source changed")
            z.writestr(name, data)
        for key, path in payloads.items():
            if key == "final":
                check(claim["roster"] and len(payloads) == 1, "Final prompts require a frozen roster")
                check(all(set(p) == {"id", "messages"} and all(set(m) == {"role", "content"} for m in p["messages"])
                          for p in read(path)), "Unexpected final data")
            else:
                check(not claim["roster"] and key.isdecimal(), "Unexpected training payload")
                e13.verify_tasks(path, claim["payloads"][key], int(key), PLAN)
            check(checksum(path) == claim["payloads"][key], "Changed input")
            z.write(path, key+".json")
        z.writestr("claim.json", json.dumps(claim))
    blob = packed.getvalue()
    source = (HERE/"e13_kernel.py").read_text(encoding="utf8")
    script = source.replace('"@BUNDLE@"', repr(base64.b85encode(blob).decode())).replace("@DIGEST@", hashlib.sha256(blob).hexdigest())
    folder.mkdir()
    (folder/"kernel.py").write_text(script, encoding="utf8", newline="\n")
    meta = dict(id=claim["id"], title=claim["id"].split("/")[-1], code_file="kernel.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape=PLATFORM["accelerator"], kernel_sources=[claim["parent"]["id"]] if claim["parent"] else [],
                dataset_sources=[], competition_sources=[], model_sources=[])
    freeze(folder/"kernel-metadata.json", meta)


def history(home):
    record = dict(number=0, used=0., parent=None, done={}, failures={}, status="new", finished=0.)
    for i, folder in enumerate(sorted(home.glob("session-*")), 1):
        check(folder.name == f"session-{i:04}", "Missing session history")
        claim = read(folder/"claim.json")
        check(claim["number"] == i and claim["prior"] == task_hash(record), "Stale claim")
        check((folder/"receipt.json").exists(), "Unsettled session. Download and verify before continuing")
        record = read(folder/"receipt.json")
        check(record["claim"] == task_hash(claim) and record["number"] == i, "Wrong receipt")
        check(record["used"] >= claim["used"] and record["id"] == claim["id"], "Invalid session accounting")
    if record["parent"]:
        parent = record["parent"]
        state = verify(home/f"session-{parent['number']:04}"/"output", parent["digest"])
        check(record["done"] == state["done"], "History differs from the verified download")
    return record


def freeze_roster(home, record, reduced):
    completed = [int(j[5:]) for j in record["done"] if j.startswith("pair-")]
    roster = stats.scoring_seeds(completed)
    check(roster and (reduced or roster == PLAN["seeds"]["main"]), "Incomplete pairs or missing reduced approval")
    check(record.get("status") != "slow" or roster != PLAN["seeds"]["main"], "Speed limit reached. Stop for review")
    freeze(home/"roster.json", dict(seeds=roster, reduced=roster != PLAN["seeds"]["main"], done=record["done"]))
    return roster


def reserve(record, method, week, final, rehearsal):
    check(record["status"] != "complete", "Already complete")
    check(record["status"] != "no_rate" and (final or record["status"] != "slow"), "Plan stopped for review")
    attempts = record["failures"].get("final", 0) if final else max(record["failures"].values(), default=0)
    check(attempts < PLAN["resume"]["failed_attempts_per_job"],
          "Failed attempt limit reached")
    if rehearsal:
        check(week >= .25, "Rehearsal quota exhausted")
        return .2, 900
    stop = stats.planned_stop(method, record["used"], week, final=final)
    check(stop > 0, "Quota or plan limit reached. Pause")
    return stop, math.floor((stop+TIME["wind_down_hours"])*3600)


def status(api, name):
    value = api.kernels_status(name).status
    return getattr(value, "name", str(value).split(".")[-1]).upper()


def launch(api, home, owner, update, *, rehearsal=False, final=False, reduced=False):
    record = history(home)
    check(not reduced or final, "Reduced approval is for final scoring only")
    check(record["status"] != "slow" or (final and reduced), "Speed limit reached. Stop for review")
    number = record["number"]+1
    slug = "e13-restart" if rehearsal else "e13-run"
    kernel = f"{owner}/{slug}-{number:04}"
    if number > 1:
        check(status(api, record["id"]) in TERMINAL, "Previous session is not terminal")
    try:
        status(api, kernel)
    except Exception as error:
        if getattr(getattr(error, "response", None), "status_code", None) != 404:
            raise
    else:
        raise ValueError("Session already exists. Restore local history")
    method = update["method"]

    def quota():
        q = api.quota_view().gpu_quota
        return min(TIME["week_quota_hours"], (q.total_time_allowed-q.time_used).total_seconds()/3600)

    reserve(record, method, quota(), final, rehearsal)
    check(final or not (home/"roster.json").exists(), "Final roster already frozen")
    check(final or record["status"] != "ready", "Training complete. Request final answers separately")
    roster = freeze_roster(home, record, reduced) if final else []
    sources = e13.manifest()
    freeze(home/"identity.json", dict(sources=sources, owner=owner, update=update))
    cache = home/"inputs"
    cache.mkdir(exist_ok=True)
    payloads = {}
    if final:
        import e13_final
        path = cache/"final.json"
        prompts = e13_final.prompts(e13_final.final_tasks())
        if not path.exists():
            path.write_bytes(prompts)
        check(path.read_bytes() == prompts, "Final prompts changed")
        payloads["final"] = path
    else:
        seeds = [e13.PROBE["seed"]] if rehearsal else [PLAN["seeds"]["tuning"], *PLAN["seeds"]["main"]]
        for seed in seeds:
            path = cache/f"{seed}.json"
            if not path.exists():
                staging = path.with_suffix(".tmp")
                staging.write_bytes(e13.practice(PLAN, seed))
                staging.replace(path)
            payloads[str(seed)] = path
    hashes = {k: checksum(v) for k, v in payloads.items()}
    freeze(home/("prompts.json" if final else "tasks.json"), hashes)
    remaining = quota()
    stop, hard = reserve(record, method, remaining, final, rehearsal)
    claim = dict(id=kernel, number=number, prior=task_hash(record), parent=record["parent"], done=record["done"],
                 sources=sources, update=update, method=method, used=record["used"], stop=stop, hard=hard,
                 rehearsal=rehearsal, roster=roster, payloads=hashes, week_left=remaining)
    folder = home/f"session-{number:04}"
    with tempfile.TemporaryDirectory(dir=home) as temp:
        bundle = Path(temp)/"kernel"
        build(bundle, claim, payloads)
        check(quota() >= hard/3600, "Quota changed during packing")
        check(e13.manifest() == sources, "Code changed during packing")
        folder.mkdir()
        freeze(folder/"claim.json", claim)
        response = api.kernels_push(str(bundle), timeout=str(hard), acc=PLATFORM["accelerator"])
        check(response and not response.error, "Submission uncertain. Keep the claim locked")
    print(kernel, "claimed", hard, "seconds")


def settle(api, home, lost=False):
    folder = sorted(home.glob("session-*"))[-1]
    claim = read(folder/"claim.json")
    check(not (folder/"receipt.json").exists(), "Already settled")
    terminal = status(api, claim["id"])
    check(terminal in TERMINAL, "Session still active or unknown")
    check(claim["sources"] == e13.manifest(), "Restore the original code before settling this session")
    i = claim["number"]
    previous = read(home/f"session-{i-1:04}"/"receipt.json") if i > 1 else dict(failures={}, finished=0.)
    parent, done, finished = claim["parent"], claim["done"], previous["finished"]
    if lost:
        check(terminal != "COMPLETE", "Recover the completed output")
        hours, outcome = claim["hard"]/3600, "lost"
        failed = (["restart"] if claim["rehearsal"] else ["final"] if claim["roster"] else
                  next([j for j in group if j not in done] for group in batches() if any(j not in done for j in group)))
    else:
        output = folder/"output"
        if not output.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path = Path(tmp)/"download"
                api.kernels_output(claim["id"], str(path), quiet=True)
                digest = checksum(path/"session.json")
                state = verify(path, digest)
                check(state["number"] == i and state["claim"] == task_hash(claim), "Wrong download")
                path.rename(output)
        digest = checksum(output/"session.json")
        state = verify(output, digest)
        check(state["number"] == i and state["claim"] == task_hash(claim) and done.items() <= state["done"].items(),
              "Stale or changed session output")
        hours, outcome, failed, done = state["hours"], state["status"], state["failed"], state["done"]
        check(0 < hours <= claim["hard"]/3600, "Unknown session time")
        q = api.quota_view().gpu_quota
        left = (q.total_time_allowed-q.time_used).total_seconds()/3600
        hours = max(hours, min(claim["hard"]/3600, claim["week_left"]-left))
        parent = dict(number=i, digest=digest, id=claim["id"])
        if not claim["roster"] and not claim["rehearsal"]:
            finished = progress(output/"runs", done, claim["method"])
    failures = previous["failures"].copy()
    for j in failed:
        failures[j] = failures.get(j, 0)+1
    used = claim["used"] + hours
    if outcome != "no_rate" and not claim["roster"] and not claim["rehearsal"] and slow(claim["method"], used, finished):
        outcome = "slow"
    receipt = dict(number=i, id=claim["id"], claim=task_hash(claim), used=used, finished=finished,
                   parent=parent, failures=failures, status=outcome, done=done)
    freeze(folder/"receipt.json", receipt)
    print(outcome, round(used, 3), "hours")
    if claim["rehearsal"] and outcome == "complete":
        print("Restart comparison", read(output/"runs/restart.json"))


def score(home):
    import e13_final
    record = history(home)
    check(record["status"] == "complete" and "final" in record["done"], "Final answers incomplete")
    roster = read(home/"roster.json")
    check(roster["done"] == {j: seal for j, seal in record["done"].items() if j != "final"}, "Roster changed")
    root = home/f"session-{record['parent']['number']:04}"/"output/runs"
    return e13_final.finish(root, record["done"], roster=roster["seeds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["choose", "rehearse", "launch", "final", "download", "lost", "score"])
    parser.add_argument("--approve-plan")
    parser.add_argument("--approve-reduced", action="store_true")
    parser.add_argument("--restart", action="store_true", help="Download or account for a rehearsal session")
    parser.add_argument("--owner")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--criteria", type=Path)
    args = parser.parse_args()
    digest = e13.file_hash(e13.PLAN)
    base = HOME/digest
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(base/"owner.lock", timeout=0):
        choice = base/PLAN["update_choice"]["choice_file"]
        if args.action == "choose":
            freeze(choice, choose(args.check, args.criteria))
            print(read(choice)["method"])
            return
        check(not args.restart or args.action in ("download", "lost"), "Use --restart with download or lost")
        rehearsal = args.restart or args.action == "rehearse"
        home = base/("restart" if rehearsal else "run")
        home.mkdir(exist_ok=True)
        if args.action == "score":
            print(json.dumps(score(home), indent=2))
            return
        submitting = args.action in ("launch", "rehearse", "final")
        if submitting:
            check(args.approve_plan == digest and args.owner, "Approval of this exact plan and an owner are required")
            update = read(choice)
            check(update == {"method":"old"} or (update["method"] == "fast" and update["criteria"] == CRITERIA
                  and len(update["events"]) == 64), "Invalid update choice")
            if not rehearsal:
                check(history(base/"restart")["status"] == "complete", "Pass the restart rehearsal first")
                freeze(base/"restart/identity.json", dict(sources=e13.manifest(), owner=args.owner, update=update))
        from kaggle import api
        if submitting:
            launch(api, home, args.owner, update, rehearsal=rehearsal, final=args.action == "final",
                   reduced=args.approve_reduced)
        else:
            settle(api, home, lost=args.action == "lost")


if __name__ == "__main__":
    main()

"""Owner commands for E13. Only launch, final and rehearse can submit a private kernel."""
import argparse
import ast
import base64
from datetime import datetime, timezone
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
PIN = dict(commit="f2ec3e305aa8b8f4e62485040d75f570843a08c0",
           script="4fb68b891f943c20bcfdab15d2b6da872f8c41e23072cfc179f10f8f084951f4",
           criteria="f66436df9c425bdade5933450bb8e183ce6632154f5894461ad4e25c3a9ee453")
RAW = ("events.jsonl", "part_a.json", "part_b.json")


def evidence(folder, script):
    """Verify the source pulled from Kaggle before loading its pinned rules."""
    text = script.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")+b"\n"
    check(hashlib.sha256(text).hexdigest() == PIN["script"], "Different speed_test.py")
    bundle, = [ast.literal_eval(n.value) for n in ast.parse(text).body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "BUNDLE"]
    with zipfile.ZipFile(io.BytesIO(base64.b85decode(bundle))) as z:
        hashes = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
        for name in ("sql_update.py", "e12_train.py", "e10_requirements.txt", "sql_probe.json"):
            check(hashes[name] == e13.file_hash(HERE/name), "Different "+name)

        def weights(code):
            return ast.dump(next(n for n in ast.parse(code).body if getattr(n, "name", "") == "weights"))

        check(weights(z.read("sql_train.py")) == weights((HERE/"sql_train.py").read_bytes()), "Different sql_train.weights")
        check(hashes["criteria.py"] == PIN["criteria"], "Different criteria.py")
        rules = {}
        exec(compile(z.read("criteria.py"), "criteria.py", "exec"), rules)
        model = json.loads(z.read("sql_probe.json"))["models"]["2b"]
        check(all(model[k] == PLAN["model"][k] for k in ("repository", "revision")), "Different model")
        # The approved script pins worker.py and its override of PROPOSED to float32.
        from sql_method import PROPOSED
        definition, = [n.value for n in ast.parse(z.read("sql_method.py")).body
                       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROPOSED"]
        settings = {k.arg: ast.literal_eval(k.value) for k in definition.keywords}
        check(settings == PROPOSED and dict(settings, dtype="float32") == PLAN["update_choice"]["fast"]
              and PLAN["update_choice"]["old"]["micro"] == 16 and rules["LR"] == max(PLAN["tuning"]["rates"]),
              "Different update settings")
    path = folder/"events.jsonl"
    check(path.read_bytes().endswith(b"\n"), "Incomplete events")
    events = rules["load"](path)
    check(not any(e["kind"] == "build" for e in events), "Unexpected build event")
    gpu, = [e for e in events if e["kind"] == "gpu"]
    torch, = [e for e in events if e["kind"] == "torch"]
    check(gpu["model"] == PLATFORM["gpu_name"] and gpu["memory"] == PLATFORM["gpu_memory_bytes"]
          and torch["available"] is True and torch["version"] == PLATFORM["packages"]["torch"], "Wrong runtime")
    for part in ("part_a", "part_b"):
        result = rules[part](events)
        check(result["state"] == "passed" and json.loads(json.dumps(result)) == read(folder/(part+".json")),
              "Missing or different "+part+" verdict")
    return dict(method="fast", pin=PIN, bundle=hashes, files={k: checksum(folder/k) for k in RAW},
                plan=e13.file_hash(e13.PLAN), settings=PLAN["update_choice"], revision=model["revision"],
                gpu=gpu["model"], memory=gpu["memory"], torch=torch["version"])


def choose(folder, script):
    if folder and script:
        try:
            return evidence(folder, script)
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
            print("Keeping old:", exc if isinstance(exc, ValueError) else type(exc).__name__)
    return dict(method=PLAN["update_choice"]["default"])


def verify_choice(base, update):
    if update != {"method": "old"}:
        folder = base/"evidence"
        check(update == read(folder/"evidence.json") == evidence(folder, folder/"speed_test.py"),
              "Fast update evidence changed")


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


def quota(api):
    view = api.quota_view()
    q, end = view.gpu_quota, view.quota_refresh_time
    check(isinstance(end, datetime), "Unknown quota period")
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return dict(refresh=end.timestamp(), seen=datetime.now(timezone.utc).timestamp(),
                left=(q.total_time_allowed-q.time_used).total_seconds()/3600)


def available(previous, reading):
    """A delayed reading cannot release hours already charged locally."""
    left = reading["left"]
    check(0 <= left <= TIME["week_quota_hours"] and reading["seen"] < reading["refresh"], "Invalid quota")
    if not previous:
        return left
    check(reading["seen"] >= previous["seen"], "Stale quota reading")
    if reading["refresh"] != previous["refresh"]:
        check(previous["refresh"] <= reading["seen"], "Unconfirmed quota reset")
        return left
    check(left <= previous["left"], "Quota increased without a reset")
    return min(left, previous["available"])


def account(record, reading, hours=0.):
    """Replay a balance change and any work since the previous observation exactly once."""
    previous = record["quota"]
    left = reading["left"]
    room = available(previous, reading)
    # Keep confirmed consumption across periods. A reset restores weekly room only.
    if previous is None or "confirmed" not in previous:
        # An opening balance can include unposted rehearsal hours. They reduce weekly
        # room but their eventual debit must not count against the training limit.
        confirmed = room - left
    else:
        same = previous["refresh"] == reading["refresh"]
        opening = previous["left"] if same else TIME["week_quota_hours"]
        confirmed = previous["confirmed"] + opening - left
        room = min(room, (previous["available"] if same else opening) - hours)
    # Round only floating-point noise from differences of hour balances.
    used = round(max(record["used"] + hours, confirmed), 12)
    balance = dict(reading, confirmed=round(confirmed, 12), available=round(max(0, room), 12))
    return dict(record, used=used, quota=balance)


def late_reading(home, record, reading, *, replay=False):
    """Keep a late debit even when it blocks the next claim or the week ends."""
    previous = record["quota"]
    available(previous, reading)
    if not record["number"] or not previous or record["status"] == "complete":
        return record
    if (previous["refresh"], previous["left"]) == (reading["refresh"], reading["left"]):
        return record
    folder = home/f"session-{record['number']:04}"
    claim = read(folder/"claim.json")
    if not replay:
        index = len(list(folder.glob("quota-*.json")))
        freeze(folder/f"quota-{index:04}.json", reading)
    updated = account(record, reading)
    if (not claim["rehearsal"] and not claim["roster"] and record["status"] != "no_rate"
            and slow(claim["method"], updated["used"], record["finished"])):
        updated["status"] = "slow"
    return updated


def history(home, *, pending=False):
    carry = None
    if home.name == "run":
        rehearsal = history(home.parent/"restart")
        check(rehearsal["status"] == "complete", "Pass the restart rehearsal first")
        carry = {k: v for k, v in rehearsal["quota"].items() if k != "confirmed"}
    record = dict(number=0, used=0., parent=None, done={}, failures={}, status="new", finished=0., quota=carry)
    folders = sorted(home.glob("session-*"))
    for i, folder in enumerate(folders, 1):
        check(folder.name == f"session-{i:04}", "Missing session history")
        claim = read(folder/"claim.json")
        identity = read(home/"identity.json")
        check(claim["number"] == i and claim["prior"] == task_hash(record)
              and all(claim[k] == record[k] for k in ("parent", "done", "used")), "Stale claim")
        check(claim["sources"] == identity["sources"] == e13.manifest() and claim["update"] == identity["update"]
              and claim["method"] == claim["update"]["method"], "Claim identity changed")
        if home.name in ("run", "restart"):
            check(claim["rehearsal"] == (home.name == "restart"), "Claim for wrong experiment")
        slug = "e13-restart" if claim["rehearsal"] else "e13-run"
        check(claim["id"] == f"{identity['owner']}/{slug}-{i:04}", "Wrong owner or session")
        verify_choice(home.parent, claim["update"])
        final = bool(claim["roster"])
        check(claim["payloads"] == read(home/("prompts.json" if final else "tasks.json")), "Claim inputs changed")
        if final:
            roster = read(home/"roster.json")
            seeds = stats.scoring_seeds(int(j[5:]) for j in claim["done"] if j.startswith("pair-"))
            check(claim["roster"] == roster["seeds"] == seeds and roster["done"] == claim["done"]
                  and (seeds == PLAN["seeds"]["main"] or claim["reduced"] is True), "Frozen roster changed")
        left = available(record["quota"], claim["quota"])
        check((claim["stop"], claim["hard"]) == reserve(record, claim["method"], left, final, claim["rehearsal"]),
              "Reservation changed")
        if pending and i == len(folders):
            return record
        check((folder/"receipt.json").exists(), "Unsettled session. Download and verify before continuing")
        record = receipt(folder, claim, record, read(folder/"observation.json"), folder/"output")
        check(record == read(folder/"receipt.json"), "Receipt differs from verified evidence")
        for n, path in enumerate(sorted(folder.glob("quota-*.json"))):
            check(path.name == f"quota-{n:04}.json", "Missing quota observation")
            record = late_reading(home, record, read(path), replay=True)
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
    verify_choice(home.parent, update)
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

    reading = quota(api)
    record = late_reading(home, record, reading)
    reserve(record, method, available(record["quota"], reading), final, rehearsal)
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
        e13_final.pin_roster(roster)
        path = cache/"final.json"
        sent = any(read(p)["roster"] for p in home.glob("session-*/claim.json"))
        if sent:
            parent = record["parent"]
            check(parent, "Missing verified final parent")
            saved = home/f"session-{parent['number']:04}"/"output/runs/final/tasks.json"
            check(saved.exists() and checksum(saved) == checksum(path) == read(home/"prompts.json")["final"],
                  "Missing or changed final prompts. Stop for review")
        else:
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
    hashes = {k: checksum(v) for k, v in payloads.items()} if payloads else read(home/"prompts.json")
    freeze(home/("prompts.json" if final else "tasks.json"), hashes)
    reading = quota(api)
    record = late_reading(home, record, reading)
    check(record["status"] != "slow" or (final and reduced and roster != PLAN["seeds"]["main"]),
          "Speed limit reached. Stop for review")
    remaining = available(record["quota"], reading)
    stop, hard = reserve(record, method, remaining, final, rehearsal)
    claim = dict(id=kernel, number=number, prior=task_hash(record), parent=record["parent"], done=record["done"],
                 sources=sources, update=update, method=method, used=record["used"], stop=stop, hard=hard,
                 rehearsal=rehearsal, roster=roster, reduced=reduced, payloads=hashes, quota=reading)
    folder = home/f"session-{number:04}"
    with tempfile.TemporaryDirectory(dir=home) as temp:
        bundle = Path(temp)/"kernel"
        build(bundle, claim, payloads)
        fresh = quota(api)
        late_reading(home, record, fresh)
        check(fresh["refresh"] == reading["refresh"] and fresh["left"] == reading["left"],
              "Quota changed during packing")
        check(e13.manifest() == sources, "Code changed during packing")
        folder.mkdir()
        freeze(folder/"claim.json", claim)
        response = api.kernels_push(str(bundle), timeout=str(hard), acc=PLATFORM["accelerator"])
        check(response and not response.error, "Submission uncertain. Keep the claim locked")
    print(kernel, "claimed", hard, "seconds")


def validate_restart(root, state, claim, home):
    seed = e13.PROBE["seed"]
    parent = claim["parent"]
    check(not state["failed"] and not state["done"] and state["status"] == ("complete" if parent else "paused"),
          "Invalid rehearsal transition")
    check(read(root/"ticket.json") == dict(seed=seed, payload=checksum(root/"tasks.json"))
          and checksum(root/"tasks.json") == claim["payloads"][str(seed)], "Wrong rehearsal input")
    if parent:
        prior = home/f"session-{parent['number']:04}"/"output"
        previous = read(prior/"session.json")
        check(previous["status"] == "paused" and previous["files"].items() <= state["files"].items(),
              "Rehearsal checkpoint changed")
        report = read(root/"restart.json")
        delta = report["max_absolute_difference"]
        check(report["gpus"] == [0, 1] and type(delta) in (float, int) and math.isfinite(delta) and delta >= 0,
              "Invalid restart result")
    else:
        check(not (root/"restart.json").exists() and not (root/"restart/state-002.pt").exists(),
              "Unexpected finished rehearsal")
    for name in (("restart", "control") if parent else ("restart",)):
        folder = root/name
        settings = read(folder/"settings.json")
        check(settings["seed"] == seed and settings["phase"] == "warmup"
              and settings["recipe"] == dict(PLAN["warmup"], updates=2, dtype="float32")
              and read(folder/"environment.json"), "Wrong restart settings")
        for step in range(1, 3 if parent else 2):
            path = folder/f"state-{step:03}.pt"
            check(path.stat().st_size and checksum(path) == read(path.with_suffix(".sha256")), "Invalid checkpoint")
        if parent:
            saved = read(folder/"adapter/progress.json")
            check(saved["updates"] == 2 and saved["settings"] == settings
                  and saved["adapter_sha256"] == checksum(folder/"adapter/adapter_model.safetensors")
                  and [x["step"] for x in read(folder/"metrics.json")["steps"]] == [1, 2],
                  "Incomplete rehearsal updates")


def validate_output(root, state, claim, home):
    check(root.is_dir() and state["files"], "Missing run artifacts")
    fingerprint = read(root/"fingerprint.json")
    runtime = fingerprint["runtime"]
    check(runtime["platform"] == PLATFORM and runtime["model"] == e13.PROBE["models"]["2b"]
          and runtime["driver"] and runtime["cuda"] and runtime["gpu"] == PLATFORM["gpu_name"]
          and runtime["gpu_memory"] == PLATFORM["gpu_memory_bytes"], "Unexpected hardware")
    check(fingerprint["sources"] == claim["sources"]
          and fingerprint["update"] == read(root/PLAN["update_choice"]["choice_file"]) == claim["update"],
          "Wrong session fingerprint")
    if claim["parent"]:
        prior = home/f"session-{claim['parent']['number']:04}"/"output/runs"
        check(read(prior/"fingerprint.json") == fingerprint, "Runtime changed")
    if not claim["roster"]:
        check(read(root/"inputs.json") == claim["payloads"], "Changed inputs")
    if claim["rehearsal"]:
        validate_restart(root, state, claim, home)
        return
    status, done, failed = state["status"], state["done"], state["failed"]
    check(status in ("complete", "ready", "paused", "failed", "memory", "no_rate", "slow")
          and bool(failed) == (status in ("failed", "memory")) and len(set(failed)) == len(failed),
          "Invalid job outcome")
    if claim["roster"]:
        check(read(root/"roster.json") == claim["roster"] and checksum(root/"final/tasks.json") == claim["payloads"]["final"]
              and done.keys()-claim["done"].keys() == ({"final"} if status == "complete" else set())
              and status in ("complete", "paused", "failed", "memory") and set(failed) <= {"final"},
              "Invalid final session")
        ticket = read(root/"final/ticket.json")
        expected = {j: seal for j, seal in claim["done"].items()
                    if not j.startswith("pair-") or int(j[5:]) in claim["roster"]}
        check(ticket["previous"] == expected and ticket["roster"] == claim["roster"]
              and ticket["sources"] == claim["sources"] and ticket["method"] == claim["method"]
              and ticket["payload"] == claim["payloads"]["final"], "Wrong final ticket")
        if status == "complete":
            e13.collect(root/"final", dict(PLAN, roster=claim["roster"]), ticket)
    else:
        groups = batches()
        pending = next((set(g)-done.keys() for g in groups if set(g)-done.keys()), set())
        check(status != "complete" and "final" not in done and (status == "ready") == (not pending)
              and set(failed) <= pending, "Invalid training completion")
        for index, group in enumerate(groups):
            if pending.intersection(group):
                check(not any(job in done for later in groups[index+1:] for job in later), "Skipped job")
                break
        for name in done.keys()-claim["done"].keys():
            ticket = read(root/name/"ticket.json")
            check(ticket["sources"] == claim["sources"] and ticket["method"] == claim["method"]
                  and ticket["payload"] == claim["payloads"][str(ticket["seed"])], "Changed training ticket")
            e13.verify_training(root/name, ticket, PLAN)
        if f"tune-{len(PLAN['tuning']['rates'])}" in done:
            check(read(root/PLAN["tuning"]["selection_file"]) == e13.selection(stats, root), "Selection changed")


def receipt(folder, claim, previous, observed, output):
    """Derive each outcome again from the frozen observation and verified artifacts."""
    check(observed["claim"] == task_hash(claim) and observed["terminal"] in TERMINAL, "Unconfirmed terminal status")
    i = claim["number"]
    parent, done, finished = claim["parent"], claim["done"], previous["finished"]
    cap = claim["hard"]/3600
    start, end = claim["quota"], observed["quota"]
    opening = account(previous, start)
    check(opening["used"] == claim["used"], "Unreconciled quota at submission")
    if observed["lost"]:
        check(observed["terminal"] != "COMPLETE" and not output.exists(), "Recover the completed output")
        hours, outcome = cap, "lost"
        failed = (["restart"] if claim["rehearsal"] else ["final"] if claim["roster"] else
                  next([j for j in group if j not in done] for group in batches() if any(j not in done for j in group)))
    else:
        digest = observed["digest"]
        state = verify(output, digest)
        check(state["number"] == i and state["claim"] == task_hash(claim) and done.items() <= state["done"].items(),
              "Wrong download or changed session output")
        validate_output(output/"runs", state, claim, folder.parent)
        hours, outcome, failed, done = state["hours"], state["status"], state["failed"], state["done"]
        check(type(hours) in (float, int) and 0 < hours <= cap, "Unknown session time")
        parent = dict(number=i, digest=digest, id=claim["id"])
        if not claim["roster"] and not claim["rehearsal"]:
            finished = progress(output/"runs", done, claim["method"])
    failures = previous["failures"].copy()
    for j in failed:
        failures[j] = failures.get(j, 0)+1
    charged = account(opening, end, hours)
    used = charged["used"]
    if outcome != "no_rate" and not claim["roster"] and not claim["rehearsal"]:
        if slow(claim["method"], used, finished) or (outcome == "paused" and finished <= previous["finished"]):
            outcome = "slow"
    return dict(number=i, id=claim["id"], claim=task_hash(claim), used=used, finished=finished,
                quota=charged["quota"], observation=task_hash(observed),
                parent=parent, failures=failures, status=outcome, done=done)


def settle(api, home, lost=False):
    folder = sorted(home.glob("session-*"))[-1]
    claim = read(folder/"claim.json")
    check(not (folder/"receipt.json").exists(), "Already settled")
    previous = history(home, pending=True)
    terminal = status(api, claim["id"])
    check(terminal in TERMINAL, "Session still active or unknown")
    output = folder/"output"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = output
        if not lost and not output.exists():
            path = Path(tmp)/"download"
            api.kernels_output(claim["id"], str(path), quiet=True)
        evidence_path = folder/"observation.json"
        if evidence_path.exists():
            observed = read(evidence_path)
            check(observed["lost"] == lost and observed["terminal"] == terminal, "Settlement changed")
        else:
            observed = dict(claim=task_hash(claim), terminal=terminal, lost=lost, quota=quota(api),
                            digest=None if lost else checksum(path/"session.json"))
        result = receipt(folder, claim, previous, observed, path)
        if path != output:
            path.rename(output)
        freeze(evidence_path, observed)
        freeze(folder/"receipt.json", result)
    print(result["status"], round(result["used"], 3), "hours")
    if claim["rehearsal"] and result["status"] == "complete":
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
    parser.add_argument("--script", type=Path)
    args = parser.parse_args()
    digest = e13.file_hash(e13.PLAN)
    base = HOME/digest
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(base/"owner.lock", timeout=0):
        choice = base/PLAN["update_choice"]["choice_file"]
        if args.action == "choose":
            selected = choose(args.check, args.script)
            if selected["method"] == "fast" and not choice.exists():
                folder = base/"evidence"
                folder.mkdir(exist_ok=True)
                for name in RAW:
                    shutil.copyfile(args.check/name, folder/name)
                shutil.copyfile(args.script, folder/"speed_test.py")
                freeze(folder/"evidence.json", selected)
            verify_choice(base, selected)
            freeze(choice, selected)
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
            verify_choice(base, update)
            if not rehearsal:
                check(read(base/"restart/identity.json") == dict(sources=e13.manifest(), owner=args.owner, update=update),
                      "Use the same owner and settings as the restart rehearsal")
        from kaggle import api
        if submitting:
            launch(api, home, args.owner, update, rehearsal=rehearsal, final=args.action == "final",
                   reduced=args.approve_reduced)
        else:
            settle(api, home, lost=args.action == "lost")


if __name__ == "__main__":
    main()

"""Owner commands for E13. Only launch, final and rehearse can submit a private kernel, only publish a private dataset."""
import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import lzma
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

from filelock import FileLock
import e13
import e13_stats as stats
from e13_session import PLAN, TIME, PLATFORM, batches, pending_group, progress, slow, unpack, verify
from e10_data import HERE, check, checksum, freeze, read
from sql_score import task_hash

HOME = Path.home()/".llm-post-training-lab"/"e13-kaggle"
MODULES = (*e13.BASE, *e13.SOURCES, "sql_update", "e13", "e13_stats", "e13_session")
FILES = [n+".py" for n in MODULES] + ["e10_requirements.txt", "e13_plan.json", "sql_probe.json", "sql_tasks.json"]
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
PIN = dict(commit="f2ec3e305aa8b8f4e62485040d75f570843a08c0",
           script="4fb68b891f943c20bcfdab15d2b6da872f8c41e23072cfc179f10f8f084951f4",
           criteria="f66436df9c425bdade5933450bb8e183ce6632154f5894461ad4e25c3a9ee453")
CLIENT = dict(kaggle="2.2.6", kagglesdk="0.1.40")
SCRIPT_BYTES = 800_000    # A script of 530,455 bytes was accepted on 23 December 2026. Users report refusals from about 1 MB.
OUTPUT_FILES = 17         # 14 training jobs, the final one, open work and session.json.
REFUSED = {400, 401, 403, 404, 413, 422, 429}    # The server answered and did not accept the push.
UNCLEAR_SECONDS = 3600    # Without such an answer, wait this long before Kaggle's lists count as proof.
RAW = ("events.jsonl", "part_a.json", "part_b.json")


class NotPassed(ValueError):
    """The evidence is genuine and complete, and says no."""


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
        check(json.loads(json.dumps(result)) == read(folder/(part+".json")), "Missing or different "+part+" verdict")
        if result["state"] != "passed":
            raise NotPassed(part+" did not pass")
    return dict(method="fast", pin=PIN, bundle=hashes, files={k: checksum(folder/k) for k in RAW},
                plan=e13.file_hash(e13.PLAN), settings=PLAN["update_choice"], revision=model["revision"],
                gpu=gpu["model"], memory=gpu["memory"], torch=torch["version"])


def choose(folder, script, keep_old=False):
    """A wrong path or damaged evidence stops. It must never decide for the old update by accident."""
    if keep_old:
        check(not folder and not script, "Use either --keep-old or the evidence")
        return dict(method="old")
    check(folder and script, "Give both --check and --script, or --keep-old")
    missing = [str(p) for p in (script, *(folder/n for n in RAW)) if not p.is_file()]
    check(not missing, "Missing evidence. Nothing was chosen. Use --keep-old if the check really ended without it: "+", ".join(missing))
    try:
        return evidence(folder, script)
    except NotPassed as error:
        print("Keeping old:", error)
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
                raise ValueError("Practice files belong in the dataset")
            check(checksum(path) == claim["payloads"][key], "Changed input")
            z.write(path, key+".json")
        z.writestr("claim.json", json.dumps(claim))
    blob = packed.getvalue()
    source = (HERE/"e13_kernel.py").read_text(encoding="utf8")
    script = source.replace('"@BUNDLE@"', repr(base64.b85encode(blob).decode())).replace("@DIGEST@", hashlib.sha256(blob).hexdigest())
    folder.mkdir()
    size = len(json.dumps(script))
    check(size <= SCRIPT_BYTES, f"The script has {size} bytes, more than the safe limit of {SCRIPT_BYTES}. Nothing was claimed")
    (folder/"kernel.py").write_text(script, encoding="utf8", newline="\n")
    meta = dict(id=claim["id"], title=claim["id"].split("/")[-1], code_file="kernel.py", language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                machine_shape=PLATFORM["accelerator"], kernel_sources=[claim["parent"]["id"]] if claim["parent"] else [],
                dataset_sources=[claim["data"]["ref"]] if claim["data"]["files"] else [], competition_sources=[], model_sources=[])
    freeze(folder/"kernel-metadata.json", meta)


def answer(error):
    """Status and text of the HTTP answer behind a client error. The client hides a 401 or 403 in a plain ValueError."""
    while error:
        response = getattr(error, "response", None)
        if response is not None:
            return response.status_code, response.text
        error = error.__cause__ or error.__context__
    return None, ""


def access(api, owner, known=()):
    """All own kernels. Proves that this login sees the owner's private kernels, or stops."""
    user = api.config_values.get("username")
    check(user and user == owner, f"--owner must be exactly the signed-in account {user}")
    found = {}
    for page in range(1, 101):                     # The service sends no page token, so read until an empty page.
        rows = api.kernels_list_with_response(mine=True, page=page, page_size=100).kernels
        names = {k.ref.lower() for k in rows or []}
        if not names:
            break
        check(not names <= found.keys(), "The kernel list repeats itself. Access is unclear")
        found.update({k.ref.lower(): k.ref for k in rows})
    else:
        raise ValueError("The kernel list does not end")
    own = [name for name in found if name.startswith(owner.lower()+"/")]
    check(own, "No own kernel is visible, so access is not proven")
    check({k.lower() for k in known} <= found.keys(), "The kernel list lacks an earlier session. Access is unclear")
    for name in own:
        try:
            status(api, found[name])
            return sorted(own)
        except Exception as error:
            check(answer(error)[0] in (403, 404), "Kaggle did not answer clearly. Try again")
    raise ValueError("No own kernel can be read. Sign in again")


def absent(api, kernel, owner, known=()):
    """True only if Kaggle denies this kernel while the same login can read the owner's other kernels.

    Kaggle answers 403 for a kernel that does not exist, and also for a wrong login."""
    try:
        status(api, kernel)
        return False
    except Exception as error:
        code, text = answer(error)
        check(code == 404 or (code == 403 and "kernels.get" in text), "Kaggle did not say whether this kernel exists. Try again")
    return kernel.lower() not in access(api, owner, known)


def pack_data(base):
    """Build the practice files once and compress them for the dataset. Local only."""
    folder = base/"dataset"
    (folder/"raw").mkdir(parents=True, exist_ok=True)
    (folder/"upload").mkdir(exist_ok=True)
    files = {}
    for seed in (e13.PROBE["seed"], PLAN["seeds"]["tuning"], *PLAN["seeds"]["main"]):
        raw, packed = folder/f"raw/{seed}.json", folder/f"upload/e13-{seed}.pack"
        if not raw.exists():
            staging = raw.with_suffix(".tmp")
            staging.write_bytes(e13.practice(PLAN, seed))
            staging.replace(raw)
        e13.verify_tasks(raw, checksum(raw), seed, PLAN)
        if not packed.exists():
            staging = folder/"pack.tmp"
            staging.write_bytes(lzma.compress(raw.read_bytes()))
            staging.replace(packed)
        check(hashlib.sha256(lzma.decompress(packed.read_bytes())).hexdigest() == checksum(raw), "Damaged practice archive")
        files[str(seed)] = dict(name=packed.name, sha256=checksum(packed), bytes=packed.stat().st_size, raw=checksum(raw))
    freeze(folder/"manifest.json", files)
    return task_hash(files)


def publish(api, base, owner, approved):
    """Create the private dataset. Its name contains the hash, so a repeated call can never create other content."""
    folder = base/"dataset"
    files = read(folder/"manifest.json")
    check(approved == task_hash(files), "Approval of this exact dataset hash required")
    check({p.name: checksum(p) for p in (folder/"upload").glob("*.pack")} == {f["name"]: f["sha256"] for f in files.values()},
          "Practice archives changed")
    access(api, owner)                             # Before anything is written, so a mistyped owner cannot stick.
    slug = "e13-practice-"+approved[:12]
    freeze(folder/"request.json", dict(ref=f"{owner}/{slug}", digest=approved))
    try:
        api.dataset_status(f"{owner}/{slug}")
    except Exception as error:
        check(answer(error)[0] in (403, 404), "Kaggle did not say whether the dataset exists. Try again")
    else:
        print("The dataset exists already. Run check-dataset")
        return
    freeze(folder/"upload/dataset-metadata.json", dict(id=f"{owner}/{slug}", title=slug, licenses=[dict(name="other")]))
    response = api.dataset_create_new(str(folder/"upload"), public=False, quiet=True)
    check(response and not response.error, "Kaggle refused the dataset. Look at it before trying again")
    print("Created", f"{owner}/{slug}", "Wait until Kaggle has processed it, then run check-dataset")


def live_data(api, ref):
    state = json.loads(api.dataset_status(ref, format="json"))
    check(state == dict(status="ready", current_version_number=1), "The dataset is not ready or has another version")
    with tempfile.TemporaryDirectory() as tmp:
        info = read(api.dataset_metadata(ref, tmp))
    check(info.get("info", {}).get("isPrivate") is True, "Kaggle does not confirm that the dataset is private. Stop for review")


def check_data(api, base):
    """Download version 1 and compare every byte before any session may use it."""
    request, files = read(base/"dataset/request.json"), read(base/"dataset/manifest.json")
    live_data(api, request["ref"])
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        listed = api.dataset_list_files(request["ref"]+"/1", page_size=100).dataset_files
        check(sorted(f.name for f in listed) == sorted(f["name"] for f in files.values()), "Wrong files in the dataset")
        for item in files.values():
            api.dataset_download_file(request["ref"]+"/1", item["name"], path=tmp, quiet=True, unzip=True)
            check(checksum(Path(tmp)/item["name"]) == item["sha256"], "The dataset differs from the local files")
    freeze(base/"dataset.json", dict(ref=request["ref"], version=1, files=files))
    print("Verified", request["ref"], "version 1")


def quota(api):
    view = api.quota_view()
    q, end = view.gpu_quota, view.quota_refresh_time
    check(isinstance(end, datetime), "Unknown quota period")
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return dict(refresh=end.timestamp(), reserved=q.time_reserved.total_seconds()/3600, seen=datetime.now(timezone.utc).timestamp(),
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


def latest(home):
    folders = sorted(home.glob("session-*"))
    check(folders, "No session was claimed yet")
    return folders[-1]


def close_unstarted(claim, previous, proof):
    """Accept a claim as never started, or stop. Reads only saved evidence, so history can repeat it."""
    push, reading, before = proof["push"], proof["quota"], claim["quota"]
    check(proof["claim"] == task_hash(claim) and proof["absent"] == claim["id"] and claim["id"].lower() not in proof["kernels"]
          and proof["kernels"], "No proof that Kaggle has no such session")
    check(not (push and push["version"]), "Kaggle confirmed a version. Download it instead")
    refused = bool(push and push["refused"])
    check(refused or reading["seen"] >= before["seen"]+UNCLEAR_SECONDS,
          "The push ended without a clear answer. Try again one hour after the claim. It stays locked until then")
    opening = account(previous, before)
    check(opening["used"] == claim["used"], "Unreconciled quota at submission")
    check(reading["reserved"] == 0, "Kaggle holds quota for a running session. The claim stays locked")
    available(opening["quota"], reading)
    if reading["refresh"] == before["refresh"]:
        # A drop within the hours that were already charged locally is an older session that Kaggle posted late.
        check(reading["left"] >= opening["quota"]["available"], "Quota was used since the claim. The claim stays locked for review")
    else:
        check(refused and reading["left"] == TIME["week_quota_hours"], "The quota week changed, so its use is unclear. The claim stays locked")
    closed = account(opening, reading)
    # Same work, no attempt and no hours. The number moves on, so this kernel name is never used again.
    return dict(previous, number=claim["number"], used=closed["used"], quota=closed["quota"])


def never_started(api, home):
    folder = latest(home)
    claim, owner = read(folder/"claim.json"), read(home/"identity.json")["owner"]
    check(not any((folder/n).exists() for n in ("receipt.json", "never-started.json", "observation.json", "output")),
          "This session is already closed or downloaded")
    previous = history(home, pending=True)
    push = read(folder/"push.json") if (folder/"push.json").exists() else None
    known = sessions(home)
    check(absent(api, claim["id"], owner, known), "The session exists on Kaggle. Wait for it and download it")
    proof = dict(claim=task_hash(claim), push=push, absent=claim["id"], kernels=access(api, owner, known), quota=quota(api))
    close_unstarted(claim, previous, proof)
    freeze(folder/"never-started.json", proof)
    print(claim["id"], "never started. No hours and no attempt were charged")


def sessions(home, closed=False):
    """Kernel names of the settled sessions, or of those that never started."""
    name = "never-started.json" if closed else "receipt.json"
    homes = [home.parent/"restart", home] if home.name == "run" else [home]
    return [read(p.with_name("claim.json"))["id"] for h in homes for p in sorted(h.glob("session-*/"+name))]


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
        saved = read(home.parent/"dataset.json")
        check(claim["data"] == dict(saved, files={} if final else {k: saved["files"][k] for k in claim["payloads"]}),
              "Claim for another dataset")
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
        if (folder/"never-started.json").exists():
            check(not (folder/"receipt.json").exists() and not (folder/"output").exists(), "Session closed twice")
            record = close_unstarted(claim, record, read(folder/"never-started.json"))
        else:
            check((folder/"receipt.json").exists(), "Unsettled session. Download and verify before continuing, or use "
                  "never-started if Kaggle has no such session")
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


def push(api, folder, bundle, hard):
    """Submit once and save what Kaggle answered. Every other end keeps the claim locked."""
    locked = "The claim is locked. Run never-started to check whether Kaggle has the session"
    try:
        response = api.kernels_push(str(bundle), timeout=str(hard), acc=PLATFORM["accelerator"])
    except BaseException as error:
        code, _ = answer(error)
        freeze(folder/"push.json", dict(version=0, refused=code in REFUSED, code=code, error=type(error).__name__))
        if not isinstance(error, Exception):
            raise
        raise ValueError(("Kaggle refused the push. " if code in REFUSED else "Submission uncertain. ")+locked) from error
    version = response.version_number if response else 0
    message = response.error if response else ""
    bad = [*response.invalid_kernel_sources, *response.invalid_dataset_sources] if response else []
    freeze(folder/"push.json", dict(version=version, refused=bool(message) and not version, code=200, error=message, invalid=bad))
    check(version and not message, f"Kaggle did not confirm a version. {message} {locked}")
    check(not bad, f"Submitted, but Kaggle refused the inputs {bad}. The session will stop by itself. Wait for it and download it")
    check(version == 1, "This kernel had an earlier version. Stop for review")


def launch(api, home, owner, update, *, rehearsal=False, final=False, reduced=False):
    verify_choice(home.parent, update)
    record = history(home)
    check(not reduced or final, "Reduced approval is for final scoring only")
    check(record["status"] != "slow" or (final and reduced), "Speed limit reached. Stop for review")
    number = record["number"]+1
    slug = "e13-restart" if rehearsal else "e13-run"
    kernel = f"{owner}/{slug}-{number:04}"
    if record.get("id"):
        check(status(api, record["id"]) in TERMINAL, "Previous session is not terminal")
    known = sessions(home)
    for name in sessions(home, closed=True):
        check(absent(api, name, owner, known), f"{name} was closed as never started, but exists now. Stop for review")
    check(absent(api, kernel, owner, known), "Session already exists. Restore local history")
    data = read(home.parent/"dataset.json")
    check(data["ref"].split("/")[0] == owner, "Dataset of another owner")
    if not final:
        live_data(api, data["ref"])
    method = update["method"]

    reading = quota(api)
    record = late_reading(home, record, reading)
    reserve(record, method, available(record["quota"], reading), final, rehearsal)
    check(final or not (home/"roster.json").exists(), "Final roster already frozen")
    check(final or record["status"] != "ready", "Training complete. Request final answers separately")
    roster = freeze_roster(home, record, reduced) if final else []
    sources = e13.manifest()
    freeze(home/"identity.json", dict(sources=sources, owner=owner, update=update))
    payloads = {}
    if final:
        import e13_final
        e13_final.pin_roster(roster)
        cache = home/"inputs"
        cache.mkdir(exist_ok=True)
        path = cache/"final.json"
        sent = any(read(p)["roster"] and not p.with_name("never-started.json").exists() for p in home.glob("session-*/claim.json"))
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
    if final:
        data = dict(data, files={})
        hashes = {k: checksum(v) for k, v in payloads.items()} if payloads else read(home/"prompts.json")
    else:
        data = dict(data, files={str(s): data["files"][str(s)] for s in seeds})
        hashes = {k: f["raw"] for k, f in data["files"].items()}
    freeze(home/("prompts.json" if final else "tasks.json"), hashes)
    reading = quota(api)
    record = late_reading(home, record, reading)
    check(record["status"] != "slow" or (final and reduced and roster != PLAN["seeds"]["main"]),
          "Speed limit reached. Stop for review")
    remaining = available(record["quota"], reading)
    stop, hard = reserve(record, method, remaining, final, rehearsal)
    claim = dict(id=kernel, number=number, prior=task_hash(record), parent=record["parent"], done=record["done"],
                 sources=sources, update=update, method=method, used=record["used"], stop=stop, hard=hard,
                 rehearsal=rehearsal, roster=roster, reduced=reduced, payloads=hashes, data=data,
                 quota=reading)
    folder = home/f"session-{number:04}"
    with tempfile.TemporaryDirectory(dir=home) as temp:
        bundle = Path(temp)/"kernel"
        build(bundle, claim, payloads)
        fresh = quota(api)
        late_reading(home, record, fresh)
        check(fresh["refresh"] == reading["refresh"] and fresh["left"] == reading["left"],
              "Quota changed during packing")
        check(e13.manifest() == sources, "Code changed during packing")
        staged = Path(temp)/"session"              # The folder appears together with its claim, or not at all.
        staged.mkdir()
        freeze(staged/"claim.json", claim)
        staged.rename(folder)
        push(api, folder, bundle, hard)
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
    for name in state["done"].keys()-claim["done"].keys():
        if (root/name/"first_rollout.json").exists():
            # The exception for a moved arm needs a move that the sessions themselves recorded.
            for arm, place in read(root/name/"first_rollout.json")["placement"].items():
                lanes = (state if place["session"] == claim["number"] else
                         read(home/f"session-{place['session']:04}"/"output/session.json"))["lanes"]
                check(any(gpu == place["gpu"] and job == name and arm in phases for gpu, job, phases in lanes),
                      "Unproven move between the arms")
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
        failed = pending_group(claim, done)
    else:
        digest = observed["digest"]
        state = read(output/"session.json")
        unusable = state["setup"] or (claim["rehearsal"] and state["status"] == "failed")
        if unusable:
            check(checksum(output/"session.json") == digest and state["status"] == "failed" and state["errors"]
                  and state["done"] == claim["done"], "Invalid failed session")
        else:
            state = verify(output, digest)
        check(state["number"] == i and state["claim"] == task_hash(claim) and done.items() <= state["done"].items(),
              "Wrong download or changed session output")
        if not unusable:
            validate_output(output/"runs", state, claim, folder.parent)
        hours, outcome, failed, done = state["hours"], state["status"], state["failed"], state["done"]
        check(type(hours) in (float, int) and 0 < hours <= cap, "Unknown session time")
        if unusable:                               # The parent stays the last good copy.
            failed = pending_group(claim, done)
        else:
            parent = dict(number=i, digest=digest, id=claim["id"])
        if not unusable and not claim["roster"] and not claim["rehearsal"]:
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


def fetch(api, folder, claim):
    """Download into a folder that survives an interruption, so the client can continue large files."""
    path = folder/"download"
    if (path/"runs").exists():
        shutil.rmtree(path/"runs")
    files, _ = api.kernels_output(claim["id"], str(path), quiet=True, page_size=100)
    check((path/"session.json").exists(), "No session.json in the output. Repeat the download. If the session failed, use lost")
    check(len([f for f in files if not f.endswith(".log")]) <= OUTPUT_FILES, "Unexpected output files")
    try:
        if not read(path/"session.json")["setup"]:
            unpack(path, path/"runs")
    except (ValueError, KeyError, TypeError):
        shutil.rmtree(path)
        raise
    return path


def settle(api, home, lost=False):
    folder = latest(home)
    claim = read(folder/"claim.json")
    check(not (folder/"receipt.json").exists() and not (folder/"never-started.json").exists(), "Already settled")
    previous = history(home, pending=True)
    try:
        terminal = status(api, claim["id"])
    except Exception as error:
        raise ValueError("Kaggle shows no status for this session. If it was never created, use never-started. "
                         "Otherwise check the login") from error
    check(terminal in TERMINAL, "Session still active or unknown")
    output = path = folder/"output"
    if not lost and not output.exists():
        path = fetch(api, folder, claim)
    evidence_path = folder/"observation.json"
    if evidence_path.exists():
        observed = read(evidence_path)
        check(observed["lost"] == lost and observed["terminal"] == terminal, "Settlement changed")
    else:
        observed = dict(claim=task_hash(claim), terminal=terminal, lost=lost, quota=quota(api),
                        digest=None if lost else checksum(path/"session.json"))
    try:
        result = receipt(folder, claim, previous, observed, path)
    except Exception:
        if path != output:                         # The archives match their hashes. Fetch only their list again.
            (path/"session.json").unlink()
        raise
    if lost:
        shutil.rmtree(folder/"download", ignore_errors=True)
    elif path != output:
        for archive in path.glob("*.pack"):        # Every file in it is extracted and verified.
            archive.unlink()
        path.rename(output)
    freeze(evidence_path, observed)
    freeze(folder/"receipt.json", result)
    print(result["status"], round(result["used"], 3), "hours")
    if not lost:
        for error in read(output/"session.json")["errors"]:
            print("Error", error)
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


def client():
    """The answers are interpreted by their exact form, so only the tested client counts."""
    from importlib.metadata import version
    for name, expected in CLIENT.items():
        check(version(name) == expected, f"Install {name}=={expected} from requirements-kaggle.txt")
    from kaggle import api
    return api


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["choose", "pack-dataset", "publish-dataset", "check-dataset", "rehearse", "launch",
                                           "final", "download", "lost", "never-started", "score"])
    parser.add_argument("--approve-plan")
    parser.add_argument("--approve-reduced", action="store_true")
    parser.add_argument("--restart", action="store_true", help="Download or account for a rehearsal session")
    parser.add_argument("--owner")
    parser.add_argument("--approve-dataset")
    parser.add_argument("--keep-old", action="store_true")
    parser.add_argument("--check", type=Path)
    parser.add_argument("--script", type=Path)
    args = parser.parse_args()
    digest = e13.file_hash(e13.PLAN)
    base = HOME/digest
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(base/"owner.lock", timeout=0):
        choice = base/PLAN["update_choice"]["choice_file"]
        if args.action == "choose":
            selected = choose(args.check, args.script, args.keep_old)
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
        if args.action == "pack-dataset":
            print("Dataset hash", pack_data(base))
            print("Bytes", sum(f["bytes"] for f in read(base/"dataset/manifest.json").values()))
            return
        if args.action in ("publish-dataset", "check-dataset"):
            if args.action == "publish-dataset":
                check(args.approve_plan == digest and args.owner, "Approval of this exact plan and an owner are required")
                publish(client(), base, args.owner, args.approve_dataset)
            else:
                check_data(client(), base)
            return
        settling = ("download", "lost", "never-started")
        check(not args.restart or args.action in settling, "Use --restart with download, lost or never-started")
        rehearsal = args.restart or args.action == "rehearse"
        home = base/("restart" if rehearsal else "run")
        home.mkdir(exist_ok=True)
        if args.action == "score":
            print(json.dumps(score(home), indent=2))
            return
        submitting = args.action in ("launch", "rehearse", "final")
        if submitting:
            check(args.approve_plan == digest and args.owner, "Approval of this exact plan and an owner are required")
            check(choice.exists() and (base/"dataset.json").exists(), "Run choose and check-dataset first")
            update = read(choice)
            verify_choice(base, update)
            if not rehearsal:
                check(read(base/"restart/identity.json") == dict(sources=e13.manifest(), owner=args.owner, update=update),
                      "Use the same owner and settings as the restart rehearsal")
        api = client()
        if submitting:
            launch(api, home, args.owner, update, rehearsal=rehearsal, final=args.action == "final",
                   reduced=args.approve_reduced)
        elif args.action == "never-started":
            never_started(api, home)
        else:
            settle(api, home, lost=args.action == "lost")


if __name__ == "__main__":
    main()

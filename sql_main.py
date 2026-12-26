"""Training of the main multi-turn SQL experiment, the same on Modal, Colab and Kaggle. Rules, sizes and seeds: sql_main_plan.json.

    python sql_main.py show                                     Plan hash, hours, open numbers
    python sql_main.py numbers FOLDER_OF_THE_CHECK              Put the numbers of the finished check into the plan
    python sql_main.py build FILE --approve HASH --place colab --lanes s201-sft,s201-grpo,s201-same
    python sql_main.py build FOLDER --approve HASH --place kaggle --owner NAME --lanes s202-sft,s202-grpo s203-sft,s203-grpo [--after KERNEL]
    python sql_main.py status STORE                             Finished updates of every run in a store

A run is `s<seed>-<phase>`: `sft`, then `grpo`, `same` or `more` from it. `s201-float32` scores two finished runs in float32. A lane is a list of runs on one GPU. A store is a folder that
outlives the machine: a Modal volume, this computer (Colab), Google Drive, or the output of a Kaggle session. After every update the run is copied to its
store. To move a run, copy its folder to the other store. No command here starts a GPU job. sql_main_modal.py is the start on Modal.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
from sql_main_stats import PLAN, hours, numbers

PHASES = dict(sft="traces", grpo="grpo", same="more", more="more")         # Of sql_agent_train. `same` and `more` differ only in size.
COMPARED = "float32"            # A run that trains nothing. It scores `grpo` and `same` of one seed in float32.
GIB_PER_RUN = 0.5              # Two states of 0.1 GiB, their copies while they are written, the adapter and the episodes.
FAULTS = ("Nonfinite loss", "Nonfinite weights", "Zero gradient")              # Of the training itself. It would fail again.
DATA = ("sql_main_plan.json", "sql_baselines.json", "e13_plan.json", "sql_repair_plan.json")
CORRECTIONS = HERE / "sql_corrections.json"            # Made by sql_repair_check.py. Only there after it.
MODULES = ("sql_main", "sql_main_stats")
COLAB_STORE, COLAB_INPUT = "/content/sql-main", "/content/sql-main-input"       # On the disk of the runtime. sql_main_colab.py copies them.
RESERVE = 300                  # Seconds of a session after the last update.
KERNEL = program.KERNEL.replace("sql_agent_check.py", "sql_main.py").replace("import sql_agent_check\n", "import sql_main\n").replace(
    "sql_agent_check.session(Path(tmp), BEGAN)", "sql_main.session(Path(tmp), BEGAN, @OPTIONS@)")


def plan_hash():
    return hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def approved(value):
    """Training may start only with a complete plan and the owner's yes to exactly this plan."""
    plan = read(PLAN)
    missing = [k for k in plan["open"] if not k.startswith("bird.")]           # BIRD is only scored, after the training.
    check(not missing, f"The plan still has open numbers: {', '.join(missing)}")
    check(value == plan_hash(), f"Needs the owner's yes: --approve {plan_hash()}")


def split_name(name, plan):
    seed, _, phase = name.removeprefix("s").partition("-")
    seeds = plan["more"]["seeds"] if phase == "more" else [plan["float32"]["seed"]] if phase == COMPARED else plan["seeds"] if phase in PHASES else []
    check(name.startswith("s") and seed.isdigit() and int(seed) in seeds, f"Unknown run {name}")
    return int(seed), phase


def lanes_of(values, plan):
    lanes = [v.split(",") for v in values]
    names = [n for lane in lanes for n in lane]
    check(names and len(set(names)) == len(names), "Every run may be in one lane only")
    for name in names:
        split_name(name, plan)
    return lanes


# ---- Store: runs that outlive a machine ----

def files_of(folder):
    """What belongs to a run. Without the README.md that peft writes: `colab download` changes its Windows line ends, so its hash is never right."""
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix not in (".tmp", ".part") and p.name not in ("manifest.json", "manifest-before.json", "lease.json", "README.md")}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(source, "rb") as data, open(part, "wb") as out:
        shutil.copyfileobj(data, out, 2 ** 20)
        out.flush()
        os.fsync(out.fileno())
    part.replace(target)


def manifest_of(folder):
    """The newest readable manifest of a run, or None. A machine can die while it writes one, so the one before it is kept."""
    for name in ("manifest.json", "manifest-before.json"):
        found = readable(folder / name)
        if found:
            return found
        if (folder / name).exists():
            print("Not readable:", folder.name, name, flush=True)
    return None


def readable(path):
    try:
        return read(path)
    except (OSError, ValueError):
        return None


def code_of(files):
    """The digest of code.json, which every run remembers. So all of its sessions have the same code and plan, on every machine."""
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def same_code(store, files):
    """Refuse a store whose runs were started with other code or another plan."""
    other = [p.name for p in sorted(Path(store).glob("s*")) if (found := manifest_of(p)) and found["code"] != code_of(files)]
    check(not other, f"Started with another code or plan: {', '.join(other)}. Continue from that commit, or use a new store")


class Store:
    """Copies of the run folders. The newest session that pulled a run owns it, and an older one stops at its next push."""

    def __init__(self, folder, session=None):
        self.folder, self.session = Path(folder), session or uuid.uuid4().hex
        self.code = code_of(read(self.folder / "code.json"))

    def pull(self, name, target, *, take=True):
        """Copy every file that is whole. A machine can die in the middle of a copy, so a broken state is left out, and the run
        goes on from the one before it."""
        source = self.folder / name
        manifest = manifest_of(source)
        check(manifest is None or manifest["code"] == self.code, f"{name} was started with another code or plan")
        if take:                                       # Only now, because a session that is refused must not stop the one that runs.
            source.mkdir(parents=True, exist_ok=True)
            _atomic_json(source / "lease.json", self.session)
        shutil.rmtree(target, ignore_errors=True)
        if manifest is None:                           # New, or broken in its very first copy. Then nothing worth keeping is lost.
            return
        whole = {n: (source / n).exists() and checksum(source / n) == sha for n, sha in manifest["files"].items()}
        if not all(ok for n, ok in whole.items() if n.startswith("adapter/")):                             # Made again from the last state.
            whole.update({n: False for n in whole if n.startswith("adapter/")})
        for n in list(whole):                          # A state is of no use without the episodes of its update, which replay() needs.
            if n.startswith("state-") and not whole.get(n.replace("state", "episodes").replace(".pt", ".json"), False):
                whole[n] = False
        for name_, ok in whole.items():
            if ok:
                copy(source / name_, target / name_)
            else:
                print("Not whole, left out:", name, name_, flush=True)
                if take:                               # So that the next push writes it again.
                    (source / name_).unlink(missing_ok=True)

    def push(self, name, source, step):
        target = self.folder / name
        check(readable(target / "lease.json") == self.session, f"Another session has taken over {name}")
        files, old = files_of(source), target / "manifest.json"
        known = (manifest_of(target) or dict(files={}))["files"]
        found = {n: checksum(p) for n, p in files.items()}
        for n, p in files.items():
            if known.get(n) != found[n] or not (target / n).exists():
                copy(p, target / n)
        if readable(old):
            copy(old, target / "manifest-before.json")
        _atomic_json(old, dict(step=step, files=found, code=self.code, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        for n, p in files_of(target).items():
            if n not in found:
                p.unlink()


def status(folder, plan=None):
    """Finished updates of every run in a store."""
    plan, found = plan or read(PLAN), {}
    for path in sorted(p for p in Path(folder).glob("s*") if p.is_dir()):
        saved, (_, phase) = manifest_of(path), split_name(path.name, plan)
        if saved is None:
            continue
        done = "done.json" if phase == COMPARED else "adapter/progress.json"
        found[path.name] = dict(step=saved["step"], of=None if phase == COMPARED else plan[phase]["updates"], finished=done in saved["files"],
                                failed="failed.json" in saved["files"], at=saved["at"])
    return found


# ---- Training ----

def order(tasks, seed, count):
    """The first `count` questions of this seed. A seed has its own order, and goes through all questions again if it needs more."""
    found, turn = [], 0
    while len(found) < count:
        part = list(tasks)
        random.Random(f"sql-main:{seed}:{turn}").shuffle(part)
        found += part
        turn += 1
    return found[:count]


def questions(part, tok, runner):
    import spider_data
    import sql_agent
    return program.fitting(sql_agent.prepare(spider_data.load_part(part), runner), tok)


def correction_tasks(pool, saved, runner, seed, count):
    """`count` questions for supervised training from those that a model has attempted once: half of them with its failed attempt, less if
    too few failed, more if too few others are there. saved: dict(questions=IDs of all attempted ones, failed=[dict(id, sql)])."""
    asked, attempts = set(saved["questions"]), {x["id"]: x["sql"] for x in saved["failed"]}
    pool = [t for t in pool if t["id"] in asked]
    check(len(pool) == len(asked), "Some of the attempted questions are missing")
    mixed = order(pool, seed, len(pool))
    failed, others = ([t for t in mixed if (t["id"] in attempts) == wanted] for wanted in (True, False))
    failed = [with_attempt(t, attempts, runner) for t in failed[:max(count // 2, count - len(others))]]
    others = others[:count - len(failed)]
    check(len(failed) + len(others) == count, "Too few attempted questions")
    return order(failed + others, seed, count)


def with_attempt(task, attempts, runner):
    """The task with its failed attempt, if it has one. The error is made again, and must still be one."""
    import sql_agent
    if task["id"] not in attempts:
        return task
    found = sql_agent.corrected(task, attempts[task["id"]], runner)
    check(found, f"The attempt at {task['id']} does not fail any more")
    return found


def failed_attempts(records, tasks, runner):
    """The attempts of a model whose first query failed with a visible error, in the order of the questions."""
    import sql_agent
    known, found = {r["id"]: r["samples"][0] for r in records}, []
    for task in tasks:
        sample = known[task["id"]]
        if sample["turns"][0][2] == "call" and sample["queries"] and sql_agent.corrected(task, sample["queries"][0]["sql"], runner):
            found.append(dict(id=task["id"], sql=sample["queries"][0]["sql"]))
    return found


def own_attempts(folder, model, adapter, tasks, plan, seed, runner, push):
    """`same` learns from its own mistakes too: the SFT model tries each question of `grpo` once, before the training."""
    how = plan["corrections"]
    settings = dict(sequences=how["sequences"], dtype=plan["same"]["dtype"], seed=seed)
    once = list({t["id"]: t for t in tasks}.values())  # A small pool repeats questions.
    program.play_all(folder / "attempts", model, adapter, once, settings, SavingClock(float(os.environ["E13_STOP_AT"]), push), runner, temperature=how["temperature"])
    parts = [read(p) for p in sorted((folder / "attempts").glob("batch-*.json"))]
    failed = failed_attempts([r for p in parts for r in p["records"]], once, runner)
    freeze(folder / "attempts.json", dict(questions=len(once), failed=failed, seconds=sum(p["seconds"] for p in parts)))
    return [with_attempt(t, {x["id"]: x["sql"] for x in failed}, runner) for t in tasks]


def fault(error):
    """The training itself failed in a new update. A machine that cannot repeat an old one says nothing about the run."""
    from sql_agent_train import ReplayError
    return not isinstance(error, ReplayError) and (str(error) in FAULTS or "non-finite" in str(error))


def parent_of(name, parent, root, store):
    """The adapter of a finished run that `name` needs."""
    folder = root / parent
    if not (folder / "adapter/progress.json").exists():
        store.pull(parent, folder, take=False)
    check((folder / "adapter/progress.json").exists(), f"{name} needs the finished run {parent}")
    return folder / "adapter"


class SavingClock(program.Clock):
    """Copies every finished batch to the store."""

    def __init__(self, deadline, saved):
        super().__init__(deadline)
        self.saved = saved

    def __exit__(self, kind, *rest):
        super().__exit__(kind, *rest)
        if kind is None:
            self.saved()


def score_float32(name, root, store, model, tasks, plan, runner, deadline):
    """`grpo` and `same` of one seed on the 300 held-out questions of the check. Everything but the card and the number format is as on
    the owner's computer, so that the report can show what the format changes. No number is printed."""
    import sql_agent_train as training
    from sql_baselines import bounded
    seed, _ = split_name(name, plan)
    settings = dict(read(HERE / "sql_baselines.json")["settings"], dtype="float32")
    adapters, folder = {a: parent_of(name, f"s{seed}-{a}", root, store) for a in ("grpo", "same")}, root / name
    store.pull(name, folder)
    folder.mkdir(parents=True, exist_ok=True)
    push, original = lambda: store.push(name, folder, len(list(folder.glob("*/batch-*.json")))), training.generate
    training.generate = bounded(original, settings["tokens_at_once"], settings["alone_from"])
    try:
        for arm, adapter in adapters.items():
            program.play_all(folder / arm, model, adapter, tasks, settings, SavingClock(deadline, push), runner)
            training.release()
    finally:
        training.generate = original
    _atomic_json(folder / "done.json", dict(questions=len(tasks)))
    push()


def train_run(name, root, store, model, tasks, plan, runner):
    """One run from its last saved update to its end. All arms of a seed start from the same SFT adapter and share the question order."""
    import sql_agent_train as training
    seed, phase = split_name(name, plan)
    recipe, folder, start = plan[phase], root / name, None
    if phase != "sft":
        start = parent_of(name, f"s{seed}-sft", root, store)
    store.pull(name, folder)
    if (folder / "adapter/progress.json").exists():
        return
    move = dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: store.push(name, folder, step))
    count, how = recipe["updates"] * recipe["batch"], plan["corrections"]
    if phase == "sft" and how["on"]:                   # First ordinary traces, then those with corrections, from other questions.
        saved, late = read(CORRECTIONS), how["sft_updates"] * recipe["batch"]
        check(checksum(CORRECTIONS) == how["sha256"], "sql_corrections.json is not the file of the plan")
        asked = set(saved["questions"])
        chosen = (order([t for t in tasks["supervised"] if t["id"] not in asked], seed, count - late)
                  + correction_tasks(tasks["supervised"], saved, runner, seed, late))
    else:
        chosen = order(tasks["supervised" if phase == "sft" else "rl"], seed, count)
    if phase == "same" and how["on"]:
        folder.mkdir(parents=True, exist_ok=True)
        chosen = own_attempts(folder, model, start, chosen, plan, seed, runner, lambda: store.push(name, folder, 0))
        training.release()
    go = lambda: training.train(folder, PHASES[phase], model, seed, chosen, recipe, runner, start, move=move)
    try:
        go()
    except (ValueError, RuntimeError) as error:
        if not fault(error):                           # A crash from outside: the next session goes on.
            raise
        freeze(folder / "failed.json", dict(error=str(error)))
    if (folder / "failed.json").exists() and not (folder / "adapter/progress.json").exists():              # Here the error no longer holds the model.
        training.release()
        go()                                           # Exports the last saved weights. They count as the result of this run.
    store.push(name, folder, len(read(folder / "metrics.json")["steps"]))


def work(root, store, models, names, deadline):
    """One lane. Exit code 75 means that the time is over."""
    from spider_sql import Runner
    import sql_agent_train
    from sql_train import load_tokenizer
    plan, root = read(PLAN), Path(root)
    os.environ["E13_STOP_AT"] = str(deadline - plan["stop_margin_seconds"])    # Read by pause_point before every update.
    memory = program.memory_test()
    check(memory["passed"], f"The memory limit of the query process does not hold here: {memory}")
    with Runner() as runner:
        tok = load_tokenizer(models / "base")
        phases = {split_name(n, plan)[1] for n in names}
        tasks = {part: questions(part, tok, runner) for part, wanted in (("supervised", {"sft"}), ("rl", {"grpo", "same", "more"})) if phases & wanted}
        for name in names:
            if split_name(name, plan)[1] == COMPARED:
                score_float32(name, root, Store(store), models / "base", program.load_tasks(read(program.PLAN), tok, runner)["held_out"], plan, runner,
                              deadline - plan["stop_margin_seconds"])
            else:
                train_run(name, root, Store(store), models / "base", tasks, plan, runner)
            sql_agent_train.release()
            print("Finished", name, flush=True)


def inputs_ready(tmp, options, deadline):
    """Packages, the pinned base model and the training part of Spider. Returns the Python to use."""
    pins, parts = read(program.PLAN), tuple(options.get("parts", ("supervised", "rl")))
    if any(n.endswith(f"-{COMPARED}") for lane in options["lanes"] for n in lane):
        parts += ("held_out",)
    pins["models"] = dict(base=pins["models"]["base"])
    (tmp / "models").mkdir()
    if options.get("inputs"):                          # On Modal the image has the packages, and the check has left the files on its volume.
        files = Path(options["inputs"])
        os.symlink(files / "models/base", tmp / "models/base", target_is_directory=True)
        archive = files / "data" / Path(pins["data"]["url"]).name
        for path, sha256 in {**{files / "models/base" / n: s for n, s in pins["models"]["base"]["files"].items()}, archive: pins["data"]["sha256"]}.items():
            check(checksum(path) == sha256, f"{path.name} is not the pinned file")
        program.unpack_spider(archive, tmp / "spider", parts)
        return sys.executable
    from e13_kernel import install
    # install() of E13 also downloads the model that this file names. Here it is the base model.
    _atomic_json(tmp / "sql_probe.json", dict(models={"2b": pins["models"]["base"]}))
    python = install(tmp, dict(hard=deadline - time.time()), time.time())
    (tmp / "model").rename(tmp / "models/base")
    program.fetch(tmp, pins, deadline, parts)          # Checks every hash, and downloads the Spider archive.
    return python


def room_for(store, runs):
    """Google Drive reports its own free space here, but nobody has tested that with a full Drive."""
    free, needed = shutil.disk_usage(store).free / 2 ** 30, GIB_PER_RUN * (runs + 1)
    check(free >= needed, f"Only {free:.1f} GiB are free in {store}, and {needed:.1f} are needed")


def unpack_parts(folder):
    """Runs that sql_main_colab.py has uploaded in parts."""
    parts = sorted(Path(folder).parent.glob(Path(folder).name + ".zip.*"))
    if parts:
        with open(f"{folder}.zip", "wb") as whole:
            for part in parts:
                whole.write(part.read_bytes())
        zipfile.ZipFile(f"{folder}.zip").extractall(folder)


def session(tmp, began, options):
    """One session on any machine: one process for each lane, each on its own GPU. Returns the exit codes."""
    tmp, store = Path(tmp).resolve(), Path(options["store"])
    deadline = min(options.get("until", float("inf")), began + options["hours"] * 3600) - RESERVE
    check(not options.get("mount") or os.path.ismount(options["mount"]), f"{options.get('mount')} is not mounted, so everything would be lost with this machine")
    store.mkdir(parents=True, exist_ok=True)
    code, copies = {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")}, {}
    if options.get("after"):
        unpack_parts(options["after"])
    for path in Path(options["after"]).rglob("manifest*.json") if options.get("after") else ():            # Those, or the output of earlier Kaggle sessions.
        copies.setdefault(path.parent.name, set()).add(path.parent)
    for name, folders in copies.items():               # The copy that got furthest.
        best = max((f for f in sorted(folders) if manifest_of(f)), key=lambda f: manifest_of(f)["step"], default=None)
        if best and not (store / name).exists():
            shutil.copytree(best, store / name)
    same_code(store, code)
    _atomic_json(store / "code.json", code)
    if options.get("mount"):
        room_for(store, sum(map(len, options["lanes"])))
    python = inputs_ready(tmp, options, deadline)
    lanes, running = options["lanes"], []
    for gpu, names in enumerate(lanes):
        env = dict(os.environ, PYTHONPATH=str(tmp), SPIDER_DIR=str(tmp / "spider"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        log = open(store / f"lane-{gpu}.log", "a")
        running.append((log, subprocess.Popen([str(python), "-u", options.get("program", "sql_main.py"), "work", str(tmp / f"runs-{gpu}"), "--store", str(store), "--models", str(tmp / "models"),
                                               "--lanes", ",".join(names), "--deadline", str(deadline)], cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT)))
    codes = []
    try:
        for _, process in running:
            try:
                codes.append(process.wait(max(1, deadline + RESERVE / 2 - time.time())))
            except subprocess.TimeoutExpired:
                codes.append(program.PAUSED)
    finally:
        for log, process in running:
            if process.poll() is None:
                process.kill()
                process.wait()
            log.close()
    print(json.dumps(dict(codes=codes, runs=None if options.get("program") else status(store))), flush=True)
    return codes


# ---- On the owner's computer ----

def bundle(*more):
    """All code and data of a session. `more` names further programs."""
    memory = io.BytesIO(program.bundle(*MODULES, *more))
    with zipfile.ZipFile(memory, "a", zipfile.ZIP_LZMA) as archive:
        for name in DATA + ((CORRECTIONS.name,) if CORRECTIONS.exists() else ()):
            archive.writestr(zipfile.ZipInfo(name), (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
    return memory.getvalue()


def script_of(options, packed, place):
    """One self-contained file that runs a session with these options."""
    script = (KERNEL.replace("@BUNDLE@", base64.b85encode(packed).decode()).replace("@DIGEST@", hashlib.sha256(packed).hexdigest())
              .replace("@OPTIONS@", repr(options)))
    if place == "colab":                               # `colab exec` passes the code on, so that a pause (75) is not taken for the end.
        script = script.replace("    sql_main.session(", "    CODES = sql_main.session(") + "sys.exit(max(CODES, key=abs))\n"
    check(len(script) < 800_000, "The script is too large for Kaggle")
    return script


def build(target, place, lanes, approve, owner=None, after=None, part=1):
    """Write one self-contained script. This uploads and starts nothing."""
    approved(approve)
    lanes, target = lanes_of(lanes, read(PLAN)), Path(target)
    check(place in ("colab", "drive", "kaggle") and len(lanes) <= (2 if place == "kaggle" else 1), "Colab has one GPU, Kaggle two")
    options = dict(colab=dict(store=COLAB_STORE, hours=11.5, after=COLAB_INPUT),
                   drive=dict(store="/content/drive/MyDrive/sql-main", mount="/content/drive", hours=11.5),
                   kaggle=dict(store="/kaggle/working/sql-main", hours=11, after="/kaggle/input"))[place]
    script = script_of(dict(options, lanes=lanes), bundle(), place)
    if place != "kaggle":
        target.write_text(script, encoding="utf-8", newline="\n")
        print("Nothing was started.", f"Start: python sql_main_colab.py {target} FOLDER_FOR_THE_RUNS" if place == "colab" else
              "In Colab: choose a T4, mount Google Drive, upload this file and run it with `!python FILE`")
        return
    check(owner, "Kaggle needs --owner")
    target.mkdir(parents=True)
    slug = f"sql-main-{part}"
    (target / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    (target / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{owner}/{slug}", title=slug, code_file="kernel.py", language="python", kernel_type="script", is_private=True, enable_gpu=True,
        enable_internet=True, machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[], model_sources=[],
        kernel_sources=[f"{owner}/{after}"] if after else []), indent=1))
    print(f"Nothing was uploaded. Only after E13 has downloaded its final answers, the owner runs:\n"
          f"kaggle kernels push -p {target} -t {12 * 3600} --accelerator NvidiaTeslaT4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "numbers", "build", "status", "work", "session"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--place", choices=("colab", "drive", "kaggle"))
    parser.add_argument("--lanes", nargs="+", default=[])
    parser.add_argument("--owner")
    parser.add_argument("--after", help="The Kaggle kernel whose output goes on")
    parser.add_argument("--part", type=int, default=1, help="Number of the new Kaggle kernel")
    parser.add_argument("--store", type=Path, help="Only inside a session")
    parser.add_argument("--models", type=Path, help="Only inside a session")
    parser.add_argument("--deadline", type=float, help="Only inside a session")
    args = parser.parse_args()
    if args.action == "show":
        print(json.dumps(dict(hours=hours(read(PLAN)), open=read(PLAN)["open"]), indent=1), "\nPlan hash:", plan_hash())
    elif args.action == "numbers":
        found = numbers(read(PLAN), args.path)
        if found["corrections"]["on"]:
            shutil.copyfile(args.path / "corrections.json", CORRECTIONS)
        _atomic_json(PLAN, found)
        print("Written. Read the change, commit it, and ask the owner for the approval of", plan_hash())
    elif args.action == "build":
        build(args.path, args.place, args.lanes, args.approve, args.owner, args.after, args.part)
    elif args.action == "status":
        print(json.dumps(status(args.path), indent=1))
    elif args.action == "session":
        options = read(args.path)
        codes = session(HERE, time.time(), options)
        sys.exit(0 if set(codes) <= {0, program.PAUSED} else 1)
    else:
        lane, = lanes_of(args.lanes, read(PLAN))
        work(args.path, args.store, args.models, lane, args.deadline)

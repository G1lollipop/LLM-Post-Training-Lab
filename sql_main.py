"""Training of the main multi-turn SQL experiment, the same on Modal, Colab and Kaggle. Rules, sizes and seeds: sql_main_plan.json.

    python sql_main.py show                                     Plan hash, hours, open numbers
    python sql_main_kaggle.py start FOLDER --approve HASH ...   Kaggle: two lanes at once. See there
    python sql_main.py build FILE --approve HASH --place colab --lanes s201-sft,s201-grpo,s201-same
    python sql_main.py status STORE                             Finished updates of every run in a store

A run is `s<seed>-<phase>`: `sft`, then `grpo`, `same` or `more` from it. `s201-float32` scores two finished runs in float32. A lane is a list of runs on one GPU. A store is a folder that
outlives the machine: a Modal volume, this computer (Colab), Google Drive, or the output of a Kaggle session. After every update the run is copied to its
store. To move a run, copy its folder to the other store, and size.json too. No command here starts a GPU job. sql_main_modal.py is the start on Modal.

The first GRPO updates of the first seed are a test. They measure memory and time, and size.json then says how many updates every seed
gets, or that all runs stop.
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
from tempfile import TemporaryDirectory
import time
import uuid
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
from sql_main_stats import PLAN, hours, judged

PHASES = dict(sft="traces", grpo="grpo", same="more", more="more")         # Of sql_agent_train. `same` and `more` differ only in size.
COMPARED = "float32"            # A run that trains nothing. It scores `grpo` and `same` of one seed in float32.
GIB_PER_RUN = 0.5              # Two states of 0.1 GiB, their copies while they are written, the adapter and the episodes.
FAULTS = ("Nonfinite loss", "Nonfinite weights", "Zero gradient")              # Of the training itself. It would fail again.
DATA = ("sql_main_plan.json", "sql_baselines.json", "e13_plan.json")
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

def needs(names):
    """These runs and those they start from."""
    names = set(names)
    return names | {f"{n.split('-')[0]}-{arm}" for n in names for arm in (("grpo", "same") if n.endswith(f"-{COMPARED}") else ("sft",))}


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
    """Finished updates of every run in a store. `of` is what is planned, or what the first test has chosen."""
    plan, found, size = plan or read(PLAN), {}, readable(Path(folder) / SIZE) or {}
    most = plan["grpo"]["updates"]
    planned = lambda phase: plan[phase]["updates"] if phase == "sft" else plan[phase]["updates"] * (size.get("updates") or most) // most
    for path in sorted(p for p in Path(folder).glob("s*") if p.is_dir()):
        saved, (_, phase) = manifest_of(path), split_name(path.name, plan)
        if saved is None:
            continue
        done = "done.json" if phase == COMPARED else "adapter/progress.json"
        found[path.name] = dict(step=saved["step"], of=None if phase == COMPARED else planned(phase), finished=done in saved["files"],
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


# ---- The first test, and the number of updates ----

SIZE, WORST = "size.json", "worst.json"               # In the store, next to the runs. Every run follows size.json.


def worst_batch(path, model_path, tasks, plan):
    """The largest sampling and the longest training pass that can happen, before anything is trained. So a lack of memory shows in the
    first minutes. The weights are thrown away. The texts are repeated prompts, because only the lengths count here."""
    import torch
    import sql_agent
    import sql_agent_train as training
    from sql_train import load_policy, peak
    recipe, began, found = plan["grpo"], time.time(), []
    tok, model, _, params = load_policy(model_path, None, recipe["dtype"])
    opt = torch.optim.AdamW(params, lr=recipe["lr"], weight_decay=0.)
    text = max((sql_agent.prompt_ids(tok, t) for t in sorted(tasks, key=lambda t: -len(t["schema"]))[:20]), key=len)
    fill = lambda length: (text * (length // len(text) + 1))[:length]
    # A token of an observation has at least one byte, and 60 more are its frame.
    longest = sql_agent.MAX_PROMPT + sql_agent.MAX_NEW + sql_agent.MAX_CALLS * (sql_agent.SHOWN_BYTES + 60)

    def measured(what, work):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        work()
        found.append(dict(what=what, **peak()))
    model.eval()
    for count in (recipe["sequences"], recipe["sequences"] // 4 or 1):         # Many short contexts, and few long ones. Both fill one generate().
        contexts = [fill(training.INPUT_TOKENS // recipe["sequences"] if count == recipe["sequences"] else min(longest, training.INPUT_TOKENS // count))] * count
        measured(f"sampling {count}", lambda: training.generate(model, tok, contexts, sql_agent.MAX_NEW, recipe["temperature"]))
    one = lambda length: (fill(length), [0] * (length - sql_agent.MAX_NEW) + [1] * sql_agent.MAX_NEW)
    for step in (1, 2):                                # In the second one AdamW has its state from the start.
        measured(f"update {step}", lambda: training.grpo_update(model, opt, params, [one(longest)] + [one(training.PASS_TOKENS // 4)] * 4, torch.ones(5), tok.pad_token_id))
    _atomic_json(path, dict(steps=found, longest=longest, reserved_gib=max(s["reserved"] for s in found) / 2 ** 30, seconds=time.time() - began))


def stop_all(store, reason, **more):
    """No run of any seed goes on. The plan must change, and with it its hash and the store."""
    freeze(Path(store) / SIZE, dict(dict(passed=False, updates=None, reasons=[reason]), **more))
    print("The first test did not pass:", reason, flush=True)
    raise SystemExit(program.STOP)


def before_the_first_run(store, model_path, tasks, plan):
    """worst_batch once in the life of a store."""
    store, rule = Path(store), plan["first_test"]
    if (store / WORST).exists() or (store / SIZE).exists():
        return
    try:
        worst_batch(store / WORST, model_path, tasks, plan)
    except (RuntimeError, ValueError) as error:
        if not (out_of_memory(error) or fault(error)):
            raise
        reason = f"worst-case batch: {str(error)[:200]}"
    else:
        reserved = read(store / WORST)["reserved_gib"]
        if reserved <= rule["reserved_gib"]:
            return
        reason = f"worst-case batch: {reserved:.1f} GiB of memory"
    stop_all(store, reason)


def out_of_memory(error):
    return "out of memory" in str(error)


def size_of(store):
    """The number of GRPO updates that the first test has chosen, or None before it is finished."""
    path = Path(store) / SIZE
    if not path.exists():
        return None
    found = read(path)
    if not found["passed"]:
        print("The first test did not pass:", *found["reasons"], flush=True)
        raise SystemExit(program.STOP)
    return found["updates"]


def limit_for(name, store, plan, deadline=float("inf")):
    """The `limit` of train(). The first seed makes the test with its first updates. Every other run waits for the result."""
    _, phase = split_name(name, plan)
    rule, folder = plan["first_test"], store.folder

    def limit(steps):
        updates = size_of(folder)
        if updates is None:
            if len(steps) < rule["updates"]:
                return plan["grpo"]["updates"]
            found = judged(plan, steps)
            if not found["passed"]:
                stop_all(folder, "; ".join(found["reasons"]), **found)
            freeze(folder / SIZE, found)
            print("The first test passed. GRPO updates for every seed:", found["updates"], flush=True)
            updates = found["updates"]
        return plan[phase]["updates"] * updates // plan["grpo"]["updates"]     # `same` keeps exactly the questions of `grpo`.
    if phase == "sft":
        return lambda steps: (size_of(folder), plan["sft"]["updates"])[1]      # It needs no result, but stops after a failed test.
    if name != rule["run"]:
        end = min(time.time() + rule["wait_seconds"], deadline)
        while size_of(folder) is None:                 # Only while the other lane still tests.
            if time.time() >= end:
                print(name, "has waited for the first test. It goes on in the next session", flush=True)
                raise SystemExit(program.PAUSED)
            time.sleep(min(15, max(0.0, end - time.time())))
    return limit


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


def train_run(name, root, store, model, tasks, plan, runner, deadline=float("inf")):
    """One run from its last saved update to its end. All arms of a seed start from the same SFT adapter and share the question order."""
    import sql_agent_train as training
    seed, phase = split_name(name, plan)
    recipe, folder, start = plan[phase], root / name, None
    if phase != "sft":
        start = parent_of(name, f"s{seed}-sft", root, store)
    store.pull(name, folder)
    if (folder / "adapter/progress.json").exists():
        return
    limit = limit_for(name, store, plan, deadline)
    move = dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: store.push(name, folder, step))
    chosen = order(tasks["supervised" if phase == "sft" else "rl"], seed, recipe["updates"] * recipe["batch"])
    go = lambda: training.train(folder, PHASES[phase], model, seed, chosen, recipe, runner, start, move=move, limit=limit)
    testing = lambda: name == plan["first_test"]["run"] and not (store.folder / SIZE).exists()
    try:
        go()
    except (ValueError, RuntimeError) as error:
        if testing() and (fault(error) or out_of_memory(error)):               # A result of the test.
            stop_all(store.folder, str(error)[:200])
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
        if plan["first_test"]["run"] in names:
            before_the_first_run(store, models / "base", tasks["rl"], plan)
            sql_agent_train.release()
        for name in names:
            if split_name(name, plan)[1] == COMPARED:
                score_float32(name, root, Store(store), models / "base", program.load_tasks(read(program.PLAN), tok, runner)["held_out"], plan, runner,
                              deadline - plan["stop_margin_seconds"])
            else:
                train_run(name, root, Store(store), models / "base", tasks, plan, runner, deadline - plan["stop_margin_seconds"])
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


def pack(store, path, names=None):
    """The runs of a store in one file, with the results of the first test. Nobody needs the states of a finished run again."""
    store = Path(store)
    runs = [p for p in sorted(store.glob("s2*")) if (names is None or p.name in names) and manifest_of(p)]
    more = [p for p in (store / SIZE, store / WORST) if p.exists()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for run in runs:
            for name, file in {**files_of(run), "manifest.json": run / "manifest.json"}.items():
                if name.startswith(("state-", "episodes-")) and (run / "adapter/progress.json").exists():
                    continue
                archive.write(file, f"{run.name}/{name}")
        for path in more:
            archive.write(path, path.name)
    return [p.name for p in runs + more]


def gather(source, store):
    """Take over runs from other places, also from files of pack(): of each run the copy that got furthest, if it is further than ours."""
    store, copies = Path(store), {}
    with TemporaryDirectory(dir=store) as tmp:
        for number, path in enumerate(sorted(Path(source).rglob("runs.zip"))):
            zipfile.ZipFile(path).extractall(Path(tmp) / str(number))
        for folder in (Path(source), Path(tmp)):
            for path in folder.rglob("manifest*.json"):
                copies.setdefault(path.parent.name, set()).add(path.parent)
            for name in (SIZE, WORST):
                for path in folder.rglob(name):
                    freeze(store / name, read(path))   # One store has one result. Another one is refused.
        for name, folders in copies.items():
            best = max((f for f in sorted(folders) if manifest_of(f)), key=lambda f: manifest_of(f)["step"], default=None)
            mine = manifest_of(store / name) if (store / name).exists() else None
            if best and (mine is None or manifest_of(best)["step"] > mine["step"]):
                shutil.rmtree(store / name, ignore_errors=True)
                shutil.copytree(best, store / name)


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
    code = {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")}
    if options.get("after"):
        unpack_parts(options["after"])
        gather(options["after"], store)
    if options.get("size"):                            # The result of a first test on another machine.
        freeze(store / SIZE, options["size"])
    same_code(store, code)
    for name, step in options.get("expect", {}).items():                       # A missing input must not start a run again.
        found = manifest_of(store / name)
        check(found and found["step"] >= step, f"{name} should be here with update {step}")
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
        if options.get("pack"):                        # Kaggle keeps only this folder.
            pack(store, Path(options["pack"]) / "runs.zip")
            for path in store.glob("lane-*.log"):
                shutil.copyfile(path, Path(options["pack"]) / path.name)
    print(json.dumps(dict(codes=codes, runs=None if options.get("program") else status(store))), flush=True)
    return codes


# ---- On the owner's computer ----

def bundle(*more):
    """All code and data of a session. `more` names further programs."""
    memory = io.BytesIO(program.bundle(*MODULES, *more))
    with zipfile.ZipFile(memory, "a", zipfile.ZIP_LZMA) as archive:
        for name in DATA:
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


def build(target, place, lanes, approve, owner=None, after=(), part=1, hours=11, datasets=(), expect=None):
    """Write one self-contained script. This uploads and starts nothing. Kaggle: only for sql_main_kaggle.py. `after`: the kernels whose
    output goes on. `datasets`: runs from the local store. `expect`: the update that a run must have there at least."""
    approved(approve)
    lanes, target = lanes_of(lanes, read(PLAN)), Path(target)
    check(place in ("colab", "drive", "kaggle") and len(lanes) <= (2 if place == "kaggle" else 1), "Colab has one GPU, Kaggle two")
    options = dict(colab=dict(store=COLAB_STORE, hours=11.5, after=COLAB_INPUT),
                   drive=dict(store="/content/drive/MyDrive/sql-main", mount="/content/drive", hours=11.5),
                   kaggle=dict(store="/kaggle/tmp/sql-main", hours=hours, after="/kaggle/input", pack="/kaggle/working", expect=expect or {}))[place]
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
        enable_internet=True, machine_shape="NvidiaTeslaT4", dataset_sources=[f"{owner}/{name}" for name in datasets], competition_sources=[], model_sources=[],
        kernel_sources=[f"{owner}/{name}" for name in after]), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "build", "status", "work", "session"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--approve", metavar="PLAN_HASH")
    parser.add_argument("--place", choices=("colab", "drive"))
    parser.add_argument("--lanes", nargs="+", default=[])
    parser.add_argument("--store", type=Path, help="Only inside a session")
    parser.add_argument("--models", type=Path, help="Only inside a session")
    parser.add_argument("--deadline", type=float, help="Only inside a session")
    args = parser.parse_args()
    if args.action == "show":
        print(json.dumps(dict(hours=hours(read(PLAN)), open=read(PLAN)["open"]), indent=1), "\nPlan hash:", plan_hash())
    elif args.action == "build":
        build(args.path, args.place, args.lanes, args.approve)
    elif args.action == "status":
        print(json.dumps(status(args.path), indent=1))
    elif args.action == "session":
        options = read(args.path)
        codes = session(HERE, time.time(), options)
        sys.exit(0 if set(codes) <= {0, program.PAUSED} else 1)
    else:
        lane, = lanes_of(args.lanes, read(PLAN))
        work(args.path, args.store, args.models, lane, args.deadline)

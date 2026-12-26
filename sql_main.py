"""Training of the main multi-turn SQL experiment, the same on Modal, Colab and Kaggle. Rules, sizes and seeds: sql_main_plan.json.

    python sql_main.py show                                     Plan hash, hours, open numbers
    python sql_main.py numbers REPORT                           Put the numbers of the finished check into the plan
    python sql_main.py build FILE --approve HASH --place colab --lanes s201-sft,s201-grpo,s201-more
    python sql_main.py build FOLDER --approve HASH --place kaggle --owner NAME --lanes s202-sft,s202-grpo s203-sft,s203-grpo [--after KERNEL]
    python sql_main.py status STORE                             Finished updates of every run in a store

A run is `s<seed>-<phase>`: `sft`, then `grpo` or `more` from it. A lane is a list of runs on one GPU. A store is a folder that
outlives the machine: a Modal volume, Google Drive, or the output of a Kaggle session. After every update the run is copied to its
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
from tempfile import TemporaryDirectory
import time
import uuid
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
from sql_main_stats import PLAN, hours, numbers

PHASES = dict(sft="traces", grpo="grpo", more="more")
FAULTS = ("Nonfinite loss", "Nonfinite weights", "Zero gradient")              # Of the training itself. It would fail again.
DATA = ("sql_main_plan.json",)
MODULES = ("sql_main", "sql_main_stats")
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
    check(name.startswith("s") and seed.isdigit() and int(seed) in plan["seeds"] and phase in PHASES, f"Unknown run {name}")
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
    return {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix not in (".tmp", ".part") and p.name not in ("manifest.json", "lease.json")}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    shutil.copyfile(source, part)
    part.replace(target)


class Store:
    """Copies of the run folders. The newest session that pulled a run owns it, and an older one stops at its next push."""

    def __init__(self, folder, session=None):
        self.folder, self.session = Path(folder), session or uuid.uuid4().hex
        self.code = checksum(self.folder / "code.json")

    def pull(self, name, target, *, take=True):
        """Copy every file that is whole. A machine can die in the middle of a copy, so a broken state is left out, and the run
        goes on from the one before it."""
        source = self.folder / name
        if take:
            source.mkdir(parents=True, exist_ok=True)
            _atomic_json(source / "lease.json", self.session)
        shutil.rmtree(target, ignore_errors=True)
        if not (source / "manifest.json").exists():
            return
        manifest = read(source / "manifest.json")
        check(manifest["code"] == self.code, f"{name} was started with another code or plan")
        whole = {n: (source / n).exists() and checksum(source / n) == sha for n, sha in manifest["files"].items()}
        if not all(ok for n, ok in whole.items() if n.startswith("adapter/")):                             # Made again from the last state.
            whole.update({n: False for n in whole if n.startswith("adapter/")})
        for name_, ok in whole.items():
            if ok:
                copy(source / name_, target / name_)
            else:
                print("Not whole, left out:", name, name_, flush=True)
                if take:                               # So that the next push writes it again.
                    (source / name_).unlink(missing_ok=True)

    def push(self, name, source, step):
        target = self.folder / name
        check(read(target / "lease.json") == self.session, f"Another session has taken over {name}")
        files, old = files_of(source), target / "manifest.json"
        known = read(old)["files"] if old.exists() else {}
        found = {n: checksum(p) for n, p in files.items()}
        for n, p in files.items():
            if known.get(n) != found[n] or not (target / n).exists():
                copy(p, target / n)
        _atomic_json(old, dict(step=step, files=found, code=self.code, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        for n, p in files_of(target).items():
            if n not in found:
                p.unlink()


def status(folder, plan=None):
    """Finished updates of every run in a store."""
    plan, found = plan or read(PLAN), {}
    for path in sorted(Path(folder).glob("s*/manifest.json")):
        saved, (_, phase) = read(path), split_name(path.parent.name, plan)
        found[path.parent.name] = dict(step=saved["step"], of=plan[phase]["updates"], finished="adapter/progress.json" in saved["files"],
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


def fault(error):
    return str(error) in FAULTS or "non-finite" in str(error)


def train_run(name, root, store, model, tasks, plan, runner):
    """One run from its last saved update to its end. Both arms of a seed start from the same SFT adapter and share the question order."""
    import sql_agent_train as training
    seed, phase = split_name(name, plan)
    recipe, folder, start = plan[phase], root / name, None
    if phase != "sft":
        parent = root / f"s{seed}-sft"
        if not (parent / "adapter/progress.json").exists():
            store.pull(parent.name, parent, take=False)
        check((parent / "adapter/progress.json").exists(), f"{name} needs the finished run {parent.name}")
        start = parent / "adapter"
    store.pull(name, folder)
    if (folder / "adapter/progress.json").exists():
        return
    move = dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: store.push(name, folder, step))
    chosen = order(tasks["supervised" if phase == "sft" else "rl"], seed, recipe["updates"] * recipe["batch"])
    go = lambda: training.train(folder, PHASES[phase], model, seed, chosen, recipe, runner, start, move=move)
    try:
        go()
    except (ValueError, RuntimeError) as error:
        if not fault(error):                           # A crash from outside: the next session goes on.
            raise
        freeze(folder / "failed.json", dict(error=str(error)))
        go()                                           # Exports the last saved weights. They count as the result of this run.
    store.push(name, folder, len(read(folder / "metrics.json")["steps"]))


def work(root, store, models, names, deadline):
    """One lane. Exit code 75 means that the time is over."""
    from spider_sql import Runner
    from sql_train import load_tokenizer
    plan, root = read(PLAN), Path(root)
    os.environ["E13_STOP_AT"] = str(deadline - plan["stop_margin_seconds"])    # Read by pause_point before every update.
    memory = program.memory_test()
    check(memory["passed"], f"The memory limit of the query process does not hold here: {memory}")
    with Runner() as runner:
        tok = load_tokenizer(models / "base")
        needed = {"supervised" if n.endswith("-sft") else "rl" for n in names}
        tasks = {part: questions(part, tok, runner) for part in sorted(needed)}
        for name in names:
            train_run(name, root, Store(store), models / "base", tasks, plan, runner)
            print("Finished", name, flush=True)


def inputs_ready(tmp, options, deadline):
    """Packages, the pinned base model and the training part of Spider. Returns the Python to use."""
    pins, parts = read(program.PLAN), ("supervised", "rl")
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


def session(tmp, began, options):
    """One session on any machine: one process for each lane, each on its own GPU. Returns the exit codes."""
    tmp, store = Path(tmp).resolve(), Path(options["store"])
    deadline = min(options.get("until", float("inf")), began + options["hours"] * 3600) - RESERVE
    store.mkdir(parents=True, exist_ok=True)
    for path in Path(options["after"]).rglob("manifest.json") if options.get("after") else ():             # The output of an earlier Kaggle session.
        if not (store / path.parent.name).exists():
            shutil.copytree(path.parent, store / path.parent.name)
    # Every run remembers this file. So all sessions of a run have the same code and plan, on every machine.
    _atomic_json(store / "code.json", {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")})
    python = inputs_ready(tmp, options, deadline)
    lanes, running = options["lanes"], []
    for gpu, names in enumerate(lanes):
        env = dict(os.environ, PYTHONPATH=str(tmp), SPIDER_DIR=str(tmp / "spider"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        log = open(store / f"lane-{gpu}.log", "a")
        running.append((log, subprocess.Popen([str(python), "-u", "sql_main.py", "work", str(tmp / f"runs-{gpu}"), "--store", str(store), "--models", str(tmp / "models"),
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
    print(json.dumps(dict(codes=codes, runs=status(store))), flush=True)
    return codes


# ---- On the owner's computer ----

def bundle(*more):
    memory = io.BytesIO(program.bundle(*MODULES, *more))
    with zipfile.ZipFile(memory, "a", zipfile.ZIP_LZMA) as archive:
        for name in DATA:
            archive.writestr(zipfile.ZipInfo(name), (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n"))
        archive.writestr(zipfile.ZipInfo("e13_plan.json"), (HERE / "e13_plan.json").read_text(encoding="utf-8").replace("\r\n", "\n"))
    return memory.getvalue()


def build(target, place, lanes, approve, owner=None, after=None, part=1):
    """Write one self-contained script. This uploads and starts nothing."""
    approved(approve)
    lanes, target = lanes_of(lanes, read(PLAN)), Path(target)
    check(place in ("colab", "kaggle") and len(lanes) <= (2 if place == "kaggle" else 1), "Colab has one GPU, Kaggle two")
    options = dict(colab=dict(store="/content/drive/MyDrive/sql-main", hours=11.5),
                   kaggle=dict(store="/kaggle/working/sql-main", hours=11, after="/kaggle/input"))[place]
    packed = bundle()
    script = (KERNEL.replace("@BUNDLE@", base64.b85encode(packed).decode()).replace("@DIGEST@", hashlib.sha256(packed).hexdigest())
              .replace("@OPTIONS@", repr(dict(options, lanes=lanes))))
    check(len(script) < 800_000, "The script is too large for Kaggle")
    if place == "colab":
        target.write_text(script, encoding="utf-8", newline="\n")
        print("Nothing was started. In Colab: choose a T4, mount Google Drive, upload this file and run it with `!python FILE`")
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
    parser.add_argument("--place", choices=("colab", "kaggle"))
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
        _atomic_json(PLAN, numbers(read(PLAN), read(args.path)))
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

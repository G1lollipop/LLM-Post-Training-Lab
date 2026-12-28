"""A seed of the hidden-schema experiment on another machine than Kaggle: the claim, the job, and the result of both arms in one folder.

    python sql_hidden_other.py merge RUNS --seed N       Both finished arms as one output, which `sql_hidden_score.py add` takes
    python sql_hidden_other.py release RUNS --seed N     Give up a seed on Colab that has trained nothing. For Modal use `release` of sql_hidden_modal.py

RUNS is the folder of the Kaggle sessions. A seed on another machine has the folder RUNS/seed-N:
    machine.json         Where it runs. Both arms run there, so that the pair stays comparable
    arms/ARM/STORE       The last copy of each arm
    hidden-full          The result
The training is sql_hidden_full.py from the same archive as on Kaggle. sql_hidden_modal.py and sql_hidden_colab.py start it. None of the three files is part of
the approval hash, because they change nothing that is trained or scored. But a run remembers the hash of this file, so it must not change during a seed.
"""
import argparse
from importlib import metadata
import io
import json
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from unittest.mock import patch
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
import sql_hidden_full as full
from sql_hidden_pilot import FILES, runner_test
import sql_main

STORE = "s2-hidden-full"       # sql_main_colab.py only copies names that begin with s2. Here one such name is the whole output of an arm.
LOOK = 20                      # Seconds between two looks for a new update.
# What `pip install uv` and `uv venv --python 3.12.16` gave on Kaggle on 28 December 2026 (uv 0.14.0). Another SQLite answers some queries differently.
SYSTEM = dict(python="3.12.16", sqlite="3.55.0")


# ---- On this computer ----

def claim_seed(runs, seed, place):
    """Take a seed for this machine, or refuse. The Kaggle start writes its claim and then looks for this folder, and here it is the other way round. So of
    two starts at the same moment, never both go on."""
    folder = full.elsewhere(runs, seed)
    check(seed in read(full.PLAN)["seeds"], f"Unknown seed {seed}")
    check(any(Path(runs).glob("part-*/claim.json")), f"{runs} has no Kaggle session. Use the folder of the Kaggle sessions, or a seed could start twice")
    try:
        folder.mkdir()
        new = True
    except FileExistsError:
        new = False
    try:
        for part in Path(runs).glob("part-*"):
            push = read(part / "push.json") if (part / "push.json").exists() else {}
            check(push.get("refused") or not (part / "claim.json").exists() or read(part / "claim.json")["seed"] != seed, f"Kaggle has begun or finished seed {seed}. It stays there")
        check(new or (folder / "machine.json").exists(), f"{folder} has no machine.json, so nobody knows where this seed runs")
        freeze(folder / "machine.json", dict(place=place, approval=full.approval()))         # Another machine or other code is refused.
    except BaseException:
        if new:
            shutil.rmtree(folder)                      # Made a moment ago, and empty.
        raise
    return folder


def arm_store(runs, seed, arm):
    return full.elsewhere(runs, seed) / "arms" / arm / STORE


def finished(runs, seed, arm):
    store = arm_store(runs, seed, arm)
    return (store / FILES).exists() and full.finished(store / f"s{seed}-{arm}")


def work_of(store, seed):
    """Sampled batches and saved updates of both arms in a store."""
    return sum(sum(full.saved(Path(store) / f"s{seed}-{arm}")) for arm in full.ARMS)


def release(runs, seed, place):
    """Give a seed back, so that it can run on any machine. Only if nothing was trained. The folder gets another name, and nothing is deleted."""
    from sql_main_colab import Lock
    folder = full.elsewhere(runs, seed)
    check((folder / "machine.json").exists(), f"Seed {seed} is not claimed here")
    check(read(folder / "machine.json")["place"] == place, f"Seed {seed} runs on {read(folder / 'machine.json')['place']}. Release it there")
    for arm in full.ARMS:
        check(not work_of(arm_store(runs, seed, arm), seed), f"{arm} of seed {seed} has saved work. It is not released")
        if (folder / "arms" / arm).exists():
            with Lock(folder / "arms" / arm):          # Refuses while a loop still uses it.
                pass
    number = sum(1 for _ in Path(runs).glob(f"released-{seed}-*")) + 1
    folder.rename(Path(runs) / f"released-{seed}-{number}")
    print(f"Seed {seed} is free again")


def merge(runs, seed):
    """Both arms as one output, as a Kaggle session leaves it. Every file must have the hash that its session has written."""
    target = full.elsewhere(runs, seed) / full.NAME
    check(all(finished(runs, seed, arm) for arm in full.ARMS), f"Seed {seed} does not have both arms yet")
    stores = {arm: arm_store(runs, seed, arm) for arm in full.ARMS}
    check(read(stores["grpo"] / "full.json") == read(stores["self"] / "full.json"), "The arms have different code, plans or machines")
    for arm, store in stores.items():
        path = store / f"s{seed}-{arm}/system.json"
        check(path.exists() and read(path) == SYSTEM, f"{arm} ran with another Python or SQLite than on Kaggle, or did not note it")
    part = target.with_suffix(".part")
    shutil.rmtree(part, ignore_errors=True)
    listed = {"full.json": checksum(stores["grpo"] / "full.json")}
    for arm, store in stores.items():
        name, files = f"s{seed}-{arm}", read(store / FILES)
        bad = [p for p in (store / name).rglob("*") if p.is_file() and files.get(p.relative_to(store).as_posix()) != checksum(p)]
        check(not bad, f"{bad[:1]} is damaged. Copy this arm again")
        shutil.copytree(store / name, part / name)
        shutil.copyfile(store / "log.json", part / f"log-{arm}.json")
        listed.update({n: h for n, h in files.items() if n.startswith(name + "/")})
    shutil.copyfile(stores["grpo"] / "full.json", part / "full.json")
    freeze(part / FILES, listed)
    if target.exists():
        check(read(target / FILES) == listed, f"{target} has another result")
        shutil.rmtree(part)
    else:
        part.replace(target)
    print(f"Seed {seed} is complete. Take it over with sql_hidden_score.py add")


# ---- In the job ----

def bundle():
    """The archive of Kaggle, and this file."""
    memory = io.BytesIO(full.packed())
    with zipfile.ZipFile(memory, "a") as archive:
        archive.writestr(zipfile.ZipInfo(Path(__file__).name), Path(__file__).read_bytes().replace(b"\r\n", b"\n"), zipfile.ZIP_LZMA)
    return memory.getvalue()


def options_of(seed, arm, store, place, **more):
    return dict(seed=seed, arms=[arm], store=str(store), approval=full.approval(), machine=place, after="none", **more)


def packages():
    return {re.sub("[-_.]+", "-", d.metadata["Name"]).lower() + "==" + d.version for d in metadata.distributions()}


def selfcheck(inputs):
    """Everything that a job needs besides the GPU: Python, SQLite, the packages of the lock, the query process, and the pinned files. In the Python of the job."""
    found = dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version)
    check(found == SYSTEM, f"Kaggle has {SYSTEM}, and this is {found}")
    locked = {line for line in (HERE / "e10_requirements.txt").read_text(encoding="utf-8").splitlines() if "==" in line}
    check(packages() == locked, f"Other packages than in the lock: {sorted(packages() ^ locked)[:6]}")
    import peft, torch, transformers                   # noqa: E401. They load here, and not only their files are there.
    memory = program.memory_test()
    check(memory["passed"], f"The memory limit of the query process does not hold here: {memory}")
    runner_test()
    pins = read(program.PLAN)
    files = {Path(inputs) / "models/base" / n: h for n, h in pins["models"]["base"]["files"].items()}
    files[Path(inputs) / "data" / Path(pins["data"]["url"]).name] = pins["data"]["sha256"]
    wrong = [p.name for p, h in files.items() if not p.exists() or checksum(p) != h]
    check(not wrong, f"Missing or not the pinned files: {', '.join(wrong)}")
    return dict(found, torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, files=len(files), passed=True)


def session(tmp, began, options):
    """full.session(), which only begins with the Python and SQLite of Kaggle, and notes them beside each arm."""
    ready = sql_main.inputs_ready

    def checked(*args):
        python = ready(*args)
        found = json.loads(subprocess.run([str(python), "-c", "import json, platform, sqlite3; print(json.dumps(dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version)))"],
                                          capture_output=True, text=True, check=True).stdout)
        check(found == SYSTEM, f"Not started. Kaggle has {SYSTEM}, and this machine has {found}")
        for arm in options["arms"]:
            run = Path(options["store"]) / f"s{options['seed']}-{arm}"
            run.mkdir(parents=True, exist_ok=True)
            freeze(run / "system.json", found)
        return python
    with patch.object(sql_main, "inputs_ready", checked):
        return full.session(tmp, began, options)


def code_of(codes):
    """One exit code: 0 if the arm is finished, 75 if it goes on later."""
    return max(codes, key=abs)


def share(shown, work, seed, arm, last=None):
    """A whole copy of the output for the loop on the owner's computer, if there is a new batch or update. Returns how far it is.
    It is copied first, because the training goes on, and without the logs, which always grow."""
    done = sum(full.saved(work / f"s{seed}-{arm}"))
    if last is None or done > last:
        still = shown.folder / ".still"
        shutil.rmtree(still, ignore_errors=True)
        shutil.copytree(work, still, ignore=shutil.ignore_patterns("*.log", "*.tmp", "*.part"))
        shown.push(STORE, still, done)
    return done


def colab_session(tmp, began, options, given=Path(sql_main.COLAB_INPUT), shown=Path(sql_main.COLAB_STORE)):
    """One arm on Colab, from the last copy that the owner's computer has uploaded. Every new batch and update can be copied at once."""
    (seed, (arm,)), work, over = (options["seed"], options["arms"]), Path(options["store"]), threading.Event()
    sql_main.unpack_parts(given)
    earlier = given / STORE
    if earlier.exists():
        files = sql_main.manifest_of(earlier)["files"]
        check(all((earlier / n).exists() and checksum(earlier / n) == h for n, h in files.items()), "The uploaded copy is not whole. Start again")
        shutil.copytree(earlier, work, ignore=shutil.ignore_patterns("manifest*.json", "lease.json"))
    shown.mkdir(parents=True, exist_ok=True)
    _atomic_json(shown / "code.json", dict(approval=options["approval"]))
    place = sql_main.Store(shown)
    place.pull(STORE, Path(tmp) / "nothing")           # Takes the lease that push() asks for.

    def loop():
        last = 0
        while not over.wait(LOOK):
            try:
                last = share(place, work, seed, arm, last)
            except (OSError, ValueError) as error:     # The training has just replaced a file. The next look gets the next one.
                print("Not shared yet:", type(error).__name__, flush=True)
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        return session(tmp, began, options)
    finally:
        over.set()
        thread.join()
        if work.exists():
            share(place, work, seed, arm)
            for log in work.glob("lane-*.log"):
                shutil.copyfile(log, shown / log.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("merge", "release", "session", "selfcheck"), help="The last two only inside a job")
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.action == "session":
        sys.exit(code_of(session(HERE, time.time(), read(args.path))))
    try:
        if args.action == "selfcheck":
            print(json.dumps(selfcheck(args.path)))
        else:
            merge(args.path, args.seed) if args.action == "merge" else release(args.path, args.seed, "Colab")
    except ValueError as error:
        sys.exit(str(error))

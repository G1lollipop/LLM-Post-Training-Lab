"""A seed of the hidden-schema experiment on another machine than Kaggle: the claim, the job, and the result of both arms in one folder.

    python sql_hidden_other.py merge RUNS --seed N       Both finished arms as one output, which `sql_hidden_score.py add` takes

RUNS is the folder of the Kaggle sessions. A seed on another machine has the folder RUNS/seed-N:
    machine.json         Where it runs. Both arms run there, so that the pair stays comparable
    arms/ARM/STORE       The last copy of each arm
    hidden-full          The result
The training is sql_hidden_full.py from the same archive as on Kaggle. sql_hidden_modal.py and sql_hidden_colab.py start it. None of the three files is part of
the approval hash, because they change nothing that is trained or scored.
"""
import argparse
import io
from pathlib import Path
import shutil
import sys
import threading
import time
import zipfile

from e10_data import HERE, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_hidden_full as full
from sql_hidden_pilot import FILES
import sql_main

STORE = "s2-hidden-full"       # sql_main_colab.py only copies names that begin with s2. Here one such name is the whole output of an arm.
LOOK = 20                      # Seconds between two looks for a new update.


# ---- On this computer ----

def claim_seed(runs, seed, place):
    """Take a seed for this machine, or refuse. The Kaggle start writes its claim and then looks for this folder, and here it is the other way round. So of
    two starts at the same moment, never both go on."""
    folder = full.elsewhere(runs, seed)
    check(seed in read(full.PLAN)["seeds"], f"Unknown seed {seed}")
    try:
        folder.mkdir(parents=True)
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


def merge(runs, seed):
    """Both arms as one output, as a Kaggle session leaves it. Every file must have the hash that its session has written."""
    target = full.elsewhere(runs, seed) / full.NAME
    check(all(finished(runs, seed, arm) for arm in full.ARMS), f"Seed {seed} does not have both arms yet")
    stores = {arm: arm_store(runs, seed, arm) for arm in full.ARMS}
    check(read(stores["grpo"] / "full.json") == read(stores["self"] / "full.json"), "The arms have different code, plans or machines")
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
        return full.session(tmp, began, options)
    finally:
        over.set()
        thread.join()
        if work.exists():
            share(place, work, seed, arm)
            for log in work.glob("lane-*.log"):
                shutil.copyfile(log, shown / log.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("merge", "session"), help="session: only inside a job")
    parser.add_argument("path", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.action == "session":
        sys.exit(code_of(full.session(HERE, time.time(), read(args.path))))
    try:
        merge(args.path, args.seed)
    except ValueError as error:
        sys.exit(str(error))

"""Rehearsal of the full run on the CPU: the real archive, session, processes and files, with a tiny random model, scripted answers and fewer updates.

    python sql_hidden_full_dry.py whole FOLDER --models DIR --spider DIR      One session without any trouble
    python sql_hidden_full_dry.py broken FOLDER --models DIR --spider DIR     The same in three sessions: in the first one a card fails and the other arm
                                                                              runs out of time, the second one is killed as a whole, the third one ends
    python sql_hidden_full_dry.py compare WHOLE BROKEN                        Both must have the same weights and the same measurements

Nothing of this file is sent to Kaggle, and it is not part of the approval hash.
"""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
import zipfile

import torch

from e10_data import HERE, check, checksum, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
import sql_hidden_full as full
import sql_hidden_pilot as pilot
import sql_main

FAULTS = "HIDDEN_FAULTS"       # {run: [what, update]}. `dies`: the process ends at once after this update. `stops`: no time is left after it.
SEED = 301
MEASURED = ("seconds", "sample_s", "query_seconds", "reserved", "allocated", "sha256")         # Times and memory. The hash is that of a file with times.


class Choice:
    """Random choices that a resumed run repeats, because every update sets the seed of torch."""
    choice = staticmethod(lambda ways: ways[int(torch.randint(len(ways), (1,)))])


class scripted(pilot.scripted):
    """The answers of the pilot's rehearsal, and the faults of this run."""

    def __init__(self, plan, name=None):
        super().__init__(dict(seed=0, card=plan["card"]))
        self.random, self.fault = Choice(), json.loads(os.environ.get(FAULTS, "{}")).get(name)

    def __enter__(self):
        super().__enter__()
        if self.fault:
            (what, at), note = self.fault, pilot.note_steps

            def noted(folder):
                note(folder)
                if (folder / f"state-{at:03}.pt").exists():
                    if what == "dies":
                        os._exit(9)
                    os.environ["E13_STOP_AT"] = "1"    # The clock of pause_point.
            self.patches.append(patch.object(pilot, "note_steps", noted))
            self.patches[-1].__enter__()


def small(plan, spider):
    plan = json.loads(json.dumps(plan))
    plan["grpo"].update(updates=5, batch=2, sequences=8)
    plan["rollouts"].update(sequences=8)
    plan["self"].update(updates=5, batch=4)
    with patch.dict(os.environ, SPIDER_DIR=str(spider)):
        plan["questions_sha256"] = {str(SEED): program.ids_hash(full.unused(plan)[:10])}
    return plan


def prepared(folder, models, spider):
    """The unpacked archive with the tiny model and the smaller plan."""
    check(not folder.exists(), f"{folder} exists already")
    code = folder / "code"
    code.mkdir(parents=True)
    zipfile.ZipFile(io.BytesIO(full.packed())).extractall(code)
    shutil.copyfile(__file__, code / Path(__file__).name)
    _atomic_json(code / full.PLAN.name, small(read(full.PLAN), spider))
    pilot.tiny_model(folder / "base", Path(models) / "base")


def play(folder, spider, number, goes_on):
    """One session. It runs in a process of its own, so that all of it can be killed."""
    code = folder / f"session-{number}"
    shutil.copytree(folder / "code", code)
    shutil.copytree(folder / "base", code / "models/base")

    def ready(tmp, options, deadline):
        # Only the parts that the kernel unpacks too. A missing database is an error here as there.
        parts = read(HERE / "spider_split.json")["parts"]
        (tmp / "spider/data/database").mkdir(parents=True)
        for name in ["train_spider.json"] + [f"database/{db}.sqlite" for part in ("supervised", "rl") for db in parts[part]["databases"]]:
            shutil.copyfile(Path(spider) / "data" / name, tmp / "spider/data" / name)
        return sys.executable
    with patch.object(sql_main, "inputs_ready", ready):
        print("codes", full.session(code, time.time(), dict(store=str(folder / f"out-{number}" / full.NAME), after=str(folder / f"out-{number - 1}"), seed=SEED, goes_on=goes_on,
                                                            hours=2, approval="rehearsal", machine="rehearsal")), flush=True)


def start(folder, spider, number, goes_on, faults=None):
    command = [sys.executable, str(HERE / "sql_hidden_full_dry.py"), "session", str(folder), "--spider", str(spider), "--number", str(number)] + ["--goes-on"] * goes_on
    return subprocess.Popen(command, env=dict(os.environ, **{pilot.DRY: "1", FAULTS: json.dumps(faults or {})}))


def kill_all(process):
    """The session and all its processes, as when Kaggle ends the machine."""
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True) if os.name == "nt" else process.kill()
    process.wait()


def codes_of(folder, number):
    return read(folder / f"out-{number}" / full.NAME / "log.json")[-1]["codes"]


def whole(folder, models, spider):
    prepared(folder, models, spider)
    check(start(folder, spider, 1, False).wait() == 0 and codes_of(folder, 1) == [0, 0], f"The session failed. See the logs in {folder / 'out-1'}")
    (folder / "out-1").rename(folder / "end")


def broken(folder, models, spider):
    prepared(folder, models, spider)
    grpo, own = (f"s{SEED}-{arm}" for arm in full.ARMS)
    check(start(folder, spider, 1, False, {grpo: ["dies", 2], own: ["stops", 1]}).wait() == 0, "The first session failed")
    check(codes_of(folder, 1) == [9, program.PAUSED], f"Unexpected codes: {codes_of(folder, 1)}")
    second, store = start(folder, spider, 2, True), folder / "out-2" / full.NAME
    while not all(any((store / name / "train").glob(f"state-00{at}.pt")) for name, at in ((grpo, "[345]"), (own, "[2345]"))):
        check(second.poll() is None, "The second session ended too early")
        time.sleep(0.05)
    kill_all(second)
    check(codes_of(folder, 2) is None and not (store / pilot.FILES).exists(), "The second session was not cut off")
    check(start(folder, spider, 3, True).wait() == 0 and codes_of(folder, 3) == [0, 0], f"The third session failed. See the logs in {folder / 'out-3'}")
    (folder / "out-3").rename(folder / "end")


def compare(one, other):
    """The same weights, the same rollouts of `self`, the same scores and gradients of every update."""
    stores = [Path(p) / "end" / full.NAME for p in (one, other)]
    for arm in full.ARMS:
        runs = [s / f"s{SEED}-{arm}" for s in stores]
        steps = [[{k: v for k, v in s.items() if k not in MEASURED} for s in read(r / "train/metrics.json")["steps"]] for r in runs]
        check(steps[0] == steps[1] and any(s["applied"] for s in steps[0]), f"The updates of {arm} differ")
        check(len({checksum(r / "train/adapter/adapter_model.safetensors") for r in runs}) == 1, f"The weights of {arm} differ")
        check(checksum(runs[0] / "train/adapter/adapter_model.safetensors") != checksum(runs[0] / "start/adapter_model.safetensors"), f"{arm} has learned nothing")
    plays = [[([[s["reward"] for s in r["samples"]] for r in b["records"]], b["sequences"]) for b in program.batches(s / f"s{SEED}-self", "rollouts")] for s in stores]
    check(plays[0] == plays[1], "The rollouts differ")
    print("Equal:", json.dumps(full.status(stores[1])), "sessions:", len(read(stores[1] / "log.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("whole", "broken", "compare", "session"))
    parser.add_argument("folder", type=Path, nargs="+")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--spider", type=Path)
    parser.add_argument("--number", type=int, help="Only for `session`, which the others start")
    parser.add_argument("--goes-on", action="store_true")
    args = parser.parse_args()
    if args.action == "compare":
        compare(*args.folder)
    elif args.action == "session":
        play(args.folder[0].resolve(), args.spider, args.number, args.goes_on)
    else:
        dict(whole=whole, broken=broken)[args.action](args.folder[0].resolve(), args.models, args.spider)

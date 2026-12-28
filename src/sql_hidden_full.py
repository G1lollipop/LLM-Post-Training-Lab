"""The full run of the hidden-schema experiment: `grpo` and `self` of one seed, each on its own T4. Settings: sql_hidden_full.json.

    python sql_hidden_full.py show                                   Approval hash, hours, and the command that starts a session
    python sql_hidden_full.py status STORE                           Finished updates. Never a score

sql_hidden_full_kaggle.py submits a session, and sql_hidden_full_dry.py rehearses one on the CPU. No command here uses GPU hours.

grpo    32 updates from the untrained model, with its own episodes and their reward
self    the untrained model answers the same questions equally often. Supervised updates on its own right episodes follow, for the time that `grpo`
        needs beyond the sampling, but at most 3 passes

Both start from the same new LoRA and see the questions in the same environment. A correct query reaches no training text. It only decides whether an
episode was right. The session is that of sql_main.py, and the training that of sql_agent_train.py. Both stay unchanged.
"""
import argparse
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import threading
import time
from unittest.mock import patch
import zipfile

from e10_data import HERE, SOURCES, check, checksum, freeze, read
from evaluate_gsm8k import _atomic_json
import sql_agent_check as program
import sql_hidden_pilot as pilot
import sql_main

PLAN = HERE / "sql_hidden_full.json"
NAME = "hidden-full"
ARMS = ("grpo", "self")
PROGRAMS = ("sql_hidden_full", "sql_hidden_full_kaggle", "sql_hidden_score")
SETTINGS = (PLAN.name, "sql_hidden_score.json", "sql_hidden_pilot.json", "sql_hidden_check.json", "spider_split.json", "sql_agent_plan.json", "sql_probe.json", "e10_requirements.txt") + sql_main.DATA
DRY = pilot.DRY


@lru_cache(maxsize=None)
def files():
    """All code and settings of the training, its start, the scoring and the verdicts."""
    return sorted({f"{n}.py" for n in program.modules(*PROGRAMS, *SOURCES)} | set(SETTINGS))


def hashes():
    return {n: hashlib.sha256((HERE / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in files()}


def approval():
    """One hash of all of them. So the verdicts are fixed before the training starts."""
    return hashlib.sha256(json.dumps(hashes()).encode()).hexdigest()


# ---- Questions ----

def unused(plan):
    """One wording of each query of the RL part, without those that the pilot or the check of the untrained models has seen, in a random fixed order."""
    import spider_data
    import sql_hidden_check as before
    rl, key, first = spider_data.load_part("rl"), lambda x: (x["db_id"], x["query"]), read(pilot.PLAN)
    known = {key(x) for x in before.one_wording(rl, read(before.CONFIG)["salt"])[:before.LOOKED_AT]}
    fresh = [x for x in before.one_wording(rl, first["salt"]) if key(x) not in known]
    known |= {key(x) for x in fresh[:first["rollouts"]["questions"] + first["grpo"]["updates"] * first["grpo"]["batch"]]}
    return program.hashed([x for x in before.one_wording(rl, plan["salt"]) if key(x) not in known], plan["salt"])


def items_of(plan, seed):
    """The questions of one seed. No two seeds share a query."""
    count, at = plan["grpo"]["updates"] * plan["grpo"]["batch"], plan["seeds"].index(seed)
    chosen = unused(plan)[at * count:(at + 1) * count]
    check(len(chosen) == count and program.ids_hash(chosen) == plan["questions_sha256"][str(seed)], f"The questions of seed {seed} differ from the plan")
    return chosen


# ---- One arm ----

def split(name):
    seed, _, arm = name.removeprefix("s").partition("-")
    check(name.startswith("s") and seed.isdigit() and arm in ARMS, f"Unknown run {name}")
    return int(seed), arm


def start_adapter(folder, model_path, plan, seed):
    """A new LoRA, whose effect is zero. The seed is the same for both arms, so they start from the same weights."""
    import sql_agent_train as training
    from sql_train import load_policy
    if not (folder / "start/progress.json").exists():
        training.seed_everything(seed)
        _, model, _, _ = load_policy(model_path, None, plan["grpo"]["dtype"])
        model.save_pretrained(folder / "start", selected_adapters=["default"], save_embedding_layers=False)
        _atomic_json(folder / "start/progress.json", dict(settings=dict(update=dict(dtype=plan["grpo"]["dtype"])), updates=0,
                                                          adapter_sha256=checksum(folder / "start/adapter_model.safetensors")))
    return folder / "start"


def memory_of_self(model_path, start, task, longest, plan):
    """Peak memory of `self`: one forward and backward pass over the longest episode that can happen, with the LoRA and the loss of its updates. Nothing
    is updated, the model is thrown away, and the random numbers go on as before. So a lack of memory shows before the hours of sampling."""
    import numpy as np
    import torch
    from sql_agent import MAX_NEW
    import sql_agent_train as training
    import sql_hidden
    from sql_train import load_policy, peak
    began, kept = time.time(), (random.getstate(), np.random.get_state())
    try:
        with torch.random.fork_rng():
            tok, model, _, _ = load_policy(model_path, start, plan["self"]["dtype"])
            model.train()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            text = sql_hidden.prompt_ids(tok, task, [])
            episode = (text * (longest // len(text) + 1))[:longest], [0] * (longest - MAX_NEW) + [1] * MAX_NEW
            hidden, labels = training.hidden_states(model, [episode], tok.pad_token_id)
            training.completion_loss(hidden, labels, model.get_base_model().lm_head, MAX_NEW).backward()
            found = dict(longest=longest, reserved_gib=round(peak()["reserved"] / 2 ** 30, 2), seconds=round(time.time() - began, 1))
    except RuntimeError as error:
        if not sql_main.out_of_memory(error):
            raise
        raise SystemExit(f"The memory of this card is not enough for an update of `self` with an episode of {longest} tokens. Nothing was sampled. The other arm goes on") from None
    finally:
        random.setstate(kept[0])
        np.random.set_state(kept[1])
    print("Memory test of self:", json.dumps(found), flush=True)
    return found


def right_episodes(folder, group):
    """The model's own right episodes, as the tokens and flags of the rollout. Flag 1 marks only what the model itself has written."""
    found = []
    for batch in program.batches(folder, "rollouts"):
        check(len(batch["sequences"]) == group * len(batch["records"]), "A rollout without its episodes")
        for n, record in enumerate(batch["records"]):
            check(len(record["samples"]) == group, "A question without all of its episodes")
            found += [dict(id=f"{record['id']}#{k}", sequence=batch["sequences"][n * group + k]) for k, sample in enumerate(record["samples"]) if sample["reward"]]
    return found


def supervised(plan, seed, right):
    """(tasks, recipe) of `self`: the fixed number of updates, or fewer so that no episode is seen more often than `passes` times."""
    recipe = dict(plan["self"])
    recipe["updates"] = min(recipe["updates"], plan["passes"] * len(right) // recipe["batch"])
    return sql_main.order(right, seed, recipe["updates"] * recipe["batch"]) if right else [], recipe


def finish(folder, go, release):
    """Run train(). If the training itself fails, the last saved weights are the result of the arm, as in the main experiment."""
    try:
        go()
    except (ValueError, RuntimeError) as error:
        if not sql_main.fault(error):                  # From outside. The next session goes on.
            raise
        freeze(folder / "failed.json", dict(error=str(error)[:300]))
        print("Failed:", str(error)[:300], flush=True)
    if (folder / "failed.json").exists() and not (folder / "adapter/progress.json").exists():
        release()
        go()


def lane(name, folder, models, deadline, plan):
    """One arm of one seed. Goes on where the last session ended."""
    import sql_agent_train as training
    import sql_hidden
    from sql_hidden_runner import HiddenRunner
    from sql_train import load_tokenizer
    (seed, arm), target = split(name), folder / "train"
    if (target / "adapter/progress.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    last = deadline - plan["limits"]["stop_margin_seconds"]
    os.environ["E13_STOP_AT"] = str(last)              # Read by pause_point before every update.
    move = dict(card=plan["card"], tolerance=plan["replay_tolerance"], saved=lambda step: pilot.note_steps(target))
    with HiddenRunner() as runner, sql_hidden.installed():
        tasks = sql_hidden.prepare(items_of(plan, seed), runner)
        longest = pilot.longest_episode(load_tokenizer(models / "base"), tasks, [])
        check(longest <= plan["longest_episode"], f"An episode can have {longest} tokens. The pilot has tested the memory for {plan['longest_episode']}")
        start = start_adapter(folder, models / "base", plan, seed)
        training.release()
        train = lambda phase, tasks, recipe: finish(target, lambda: training.train(target, phase, models / "base", seed, tasks, recipe, runner, start, move=move), training.release)
        if arm == "grpo":
            return train("grpo", tasks, plan["grpo"])
        if not (folder / "memory.json").exists():
            _atomic_json(folder / "memory.json", memory_of_self(models / "base", start, tasks[0], longest, plan))
            training.release()
        rollouts = dict(plan["rollouts"], seed=seed)   # Without a schema the order stays, so every batch has the questions of one update of `grpo`.
        program.play_all(folder / "rollouts", models / "base", None, [dict(t, schema="") for t in tasks], rollouts, program.Clock(last), runner,
                         group=rollouts["group"], temperature=rollouts["temperature"])
        training.release()
        with patch.object(training, "trace", lambda tok, task: task["sequence"]):                            # Never a scripted trace: those hold correct queries.
            train("more", *supervised(plan, seed, right_episodes(folder, rollouts["group"])))


def work(store, models, name, deadline):
    plan = read(PLAN)
    memory = program.memory_test() if not os.environ.get(DRY) else dict(passed=True)
    check(memory["passed"], f"The memory limit of the query process does not hold here: {memory}")
    pilot.runner_test()
    with importlib.import_module("sql_hidden_full_dry").scripted(plan, name) if os.environ.get(DRY) else nullcontext():
        lane(name, store / name, models, deadline, plan)
    print("Finished", name, flush=True)


# ---- A session ----

def finished(run):
    """The final adapter of a run is there and whole."""
    adapter = Path(run) / "train/adapter"
    return (adapter / "progress.json").exists() and read(adapter / "progress.json")["adapter_sha256"] == checksum(adapter / "adapter_model.safetensors")


def status(store):
    """Progress and T4 time of every arm in a store. No score and no reward is shown, so nothing about a later seed can hang on one."""
    found = {}
    for run in sorted(p for p in Path(store).glob("s*-*") if p.is_dir()):
        path = next((p for p in (run / "train/metrics.json", run / "train/steps.json") if p.exists()), None)
        seconds, sampled = [s["seconds"] for s in read(path)["steps"]] if path else [], [read(p)["seconds"] for p in (run / "rollouts").glob("batch-*.json")]
        found[run.name] = dict(sampled_batches=len(sampled), updates=len(seconds), finished=finished(run), failed=(run / "train/failed.json").exists(),
                               hours=round((sum(seconds) + sum(sampled)) / 3600, 2))
    return found


def elsewhere(folder, seed):
    """The folder of a seed that runs on another machine than Kaggle, beside the parts of the Kaggle sessions. If it exists, Kaggle never starts this seed.
    At the end it holds `hidden-full` with both arms, as a Kaggle session leaves it."""
    return Path(folder) / f"seed-{seed}"


def session(tmp, began, options):
    """One session with both arms of one seed. `hours` comes from the start command, which counts all sessions.
    Another machine than Kaggle may run one arm of `arms`, and give sql_main.session the time of its end (`until`) and files that it has (`inputs`)."""
    tmp, store, after, seed = Path(tmp).resolve(), Path(options["store"]), Path(options.get("after", "/kaggle/input")), options["seed"]
    earlier = [p.parent for p in after.rglob("full.json")] if after.exists() else []
    check(len(earlier) == bool(options.get("goes_on")), "The output of the last session is missing, or there are several")
    if earlier and not store.exists():
        shutil.copytree(earlier[0], store)
    store.mkdir(parents=True, exist_ok=True)
    code = {p.name: checksum(p) for p in sorted(tmp.iterdir()) if p.suffix in (".py", ".json")}
    freeze(store / "full.json", dict(seed=seed, approval=options["approval"], machine=options["machine"], code=code))      # Any other is refused.
    (store / pilot.FILES).unlink(missing_ok=True)      # That of the session before.
    log, lost, codes, over = pilot.log_of(store), options.get("lost", 0), None, threading.Event()

    def save():
        _atomic_json(store / "log.json", log + [dict(began=began, seconds=time.time() - began, lost=lost, codes=codes)])

    def keep():
        while not over.wait(pilot.LOG_SECONDS):        # So a session that dies is counted too.
            save()
    save()
    thread = threading.Thread(target=keep, daemon=True)
    thread.start()
    try:
        codes = sql_main.session(tmp, began, dict({k: options[k] for k in ("until", "inputs") if k in options}, store=str(store), hours=options["hours"],
                                                  lanes=[[f"s{seed}-{arm}"] for arm in options.get("arms", ARMS)], program=PLAN.with_suffix(".py").name))
    finally:
        over.set()
        thread.join()
        save()
        _atomic_json(store / pilot.FILES, pilot.contents(store))
    return codes


def packed():
    """All code and settings of a session. Nothing of the scoring."""
    memory, inner = io.BytesIO(), zipfile.ZipFile(io.BytesIO(sql_main.bundle("sql_hidden_full", "sql_hidden_pilot", "sql_hidden", "sql_hidden_runner", "sql_hidden_check")))
    files = {name: inner.read(name) for name in inner.namelist()}
    files.update({n: (HERE / n).read_bytes().replace(b"\r\n", b"\n") for n in (PLAN.name, pilot.PLAN.name, "sql_hidden_check.json")})
    with zipfile.ZipFile(memory, "w") as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_LZMA)
    return memory.getvalue()


def saved(run):
    """(sampled batches, last saved update, finished) of a run."""
    run = Path(run)
    return len(list((run / "rollouts").glob("batch-*.json"))), max((int(p.stem.split("-")[1]) for p in (run / "train").glob("state-*.pt")), default=0), finished(run)


def expected(plan, done=None):
    """Hours of one session from the times of the pilot: both arms take the same time by the compute rule, so one card never waits long for the other.
    done: {arm: saved(run)} for a session that goes on. Then only what is left counts."""
    times, own = plan["pilot_times"], plan["self"]
    left = lambda arm, which, count: 0 if done and done[arm][2] else max(0, count - (done[arm][which] if done else 0))
    grpo, sampling = left("grpo", 1, plan["grpo"]["updates"]) * times["grpo_update"], left("self", 0, plan["grpo"]["updates"]) * times["sampling_of_8_questions"]
    learning = left("self", 1, own["updates"]) * own["batch"] * times["right_episode_tokens"] / 1000 * times["training_of_1000_tokens"]
    return dict(grpo=grpo / 3600, self=(sampling + learning) / 3600, session=(max(grpo, sampling + learning) + times["start"]) / 3600, longest=plan["limits"]["hours"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "status", "work"))
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--models", type=Path)
    for option in ("--store", "--lanes", "--deadline"):
        parser.add_argument(option, help="Only inside a session")
    args = parser.parse_args()
    if args.action == "work":
        work(Path(args.store), args.models, args.lanes, float(args.deadline))
    elif args.action == "status":
        print(json.dumps(status(args.path), indent=1))
    else:
        print(json.dumps(dict(hours=expected(read(PLAN)), limits=read(PLAN)["limits"]), indent=1))
        print("Approval hash:", approval(), "\nStart: python src/sql_hidden_full_kaggle.py start FOLDER --approve", approval())

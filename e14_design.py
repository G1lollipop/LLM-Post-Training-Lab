"""E14 design: which structures and examples each run trains on, and the task file. CPU only. See E14_PLAN.md.

`python e14_design.py --build results/e14-variety/tasks.json` writes the task file, slowly and on one core. It can be
stopped and repeated. Only the 46 training and 12 dev_new structures are used. New questions, saved hashes untouched.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import cycle, islice
import json
from pathlib import Path
import random

from e10_data import check, checksum, read
from evaluate_gsm8k import _atomic_json
import sql_data
import sql_score
import sql_tasks

PLAN = Path(__file__).resolve().parent / "e14_plan.json"
ARMS = ("base", "examples", "structures")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def allowed():
    """The 58 structures that E14 may use. The 35 final ones are never touched."""
    splits = sql_tasks.structure_splits()
    names = sorted(splits["train"] + splits["dev"])
    check(len(names) == 58 and not set(names) & set(splits["final"]), "Unexpected structure split")
    return names


def deal(names, hands, key):
    """Deal structures to `hands` groups, family by family in hash order, so that every group is balanced."""
    order = sorted(names, key=lambda n: (sql_tasks.family(n), digest(f"{key}:{n}")))
    return [sorted(order[i::hands]) for i in range(hands)]


@lru_cache(maxsize=None)
def folds():
    """Held-out structures of each fold. Every structure is held out exactly once."""
    return deal(allowed(), read(PLAN)["design"]["folds"], "e14:fold")


@lru_cache(maxsize=None)
def small_sets(fold):
    """Four disjoint sets of 10 structures, one for each replicate. Together they are the 40 structures of the large set.

    So over the replicates, the arms with few structures see exactly the structures that the arm with many sees.
    """
    design = read(PLAN)["design"]
    pool = [n for n in allowed() if n not in folds()[fold]]
    while len(pool) > design["large"]:     # 3 or 4 are left over. Drop them from the family that is largest at the moment.
        sizes = Counter(map(sql_tasks.family, pool))
        largest = max(sorted(sizes), key=sizes.get)
        pool.remove(min((n for n in pool if sql_tasks.family(n) == largest), key=lambda n: digest(f"e14:drop:{fold}:{n}")))
    return deal(pool, design["replicates"], f"e14:small:{fold}")


def runs():
    """Every run in order: whole replicates, then folds. The arm that goes first rotates."""
    design = read(PLAN)["design"]
    return [dict(replicate=r, fold=f, arm=ARMS[(r + f + i) % 3], seed=14000 + 100 * r + f)
            for r in range(design["replicates"]) for f in range(design["folds"]) for i in range(3)]


def run_name(run):
    return f"r{run['replicate']}-f{run['fold']}-{run['arm']}"


def training_structures(run):
    sets = small_sets(run["fold"])
    return sorted(n for s in sets for n in s) if run["arm"] == "structures" else sets[run["replicate"]]


def training_tasks(run, data):
    """The examples of one run in training order. `base` repeats its examples. All arms have equally many."""
    design, arm = read(PLAN)["design"], read(PLAN)["design"]["arms"][run["arm"]]
    names = training_structures(run)
    check(len(names) == arm["structures"] and not set(names) & set(folds()[run["fold"]]), "A held-out structure in training")
    # A few structures have fewer than 32 different questions. They repeat theirs, so every structure weighs the same.
    chosen = [t for n in names for t in islice(cycle(data["train"][f"{run['replicate']}:{n}"][:arm["examples"]]), arm["examples"])]
    order = []
    for i in range(arm["passes"]):
        part = list(chosen)
        random.Random(f"e14:order:{run['seed']}:{i}").shuffle(part)
        order += part
    check(run["arm"] == "examples" or len({t["id"] for t in chosen}) == len(chosen), "Repeated example")
    check(len(order) == design["examples_per_run"], "The arms differ in the number of examples")
    return order


def evaluation_tasks(run, data):
    """All tasks of the held-out structures. The same for every arm and replicate."""
    return [t for n in folds()[run["fold"]] for t in data["eval"][n]]


# ---- Task file ----

def needed(replicate, name):
    """How many different examples a structure should have in one replicate: 32 if some fold has it in a small set, 8 if not."""
    design, counts = read(PLAN)["design"], [0]
    for f in range(design["folds"]):
        for r, names in enumerate(small_sets(f)):
            if name in names:
                counts.append(design["arms"]["examples" if r == replicate else "structures"]["examples"])
    return max(counts)


def build_structure(name):
    """All tasks of one structure. Training examples keep no databases, because nothing runs them."""
    plan = read(PLAN)
    check(name in allowed(), f"{name} is not allowed in E14")
    schemas = sql_tasks.schemas_for(name, "train")

    def some(key, count, label, hidden):
        tasks, seen = [], set()
        for i in range(count):
            for j in range(len(schemas)):  # If one schema has no new question left, try the next one.
                try:
                    task = sql_tasks.make_task(name, schemas[(i + j) % len(schemas)], f"e14:{key}:{i}", hidden=hidden, avoid=seen)
                    break
                except RuntimeError:
                    continue
            else:                          # This structure has no more different questions.
                check(len(tasks) >= 8, f"Too few questions for {name}")
                break
            seen.add(task["id"])
            tasks.append(dict(task, set=label) if hidden else dict(task, set=label, databases=[]))
        return tasks
    train = {f"{r}:{name}": some(f"train:{r}", needed(r, name), "e14_train", False) for r in range(plan["design"]["replicates"])}
    return dict(train=train, eval={name: some("eval", plan["evaluation"]["tasks_per_structure"], "e14_eval", True)})


def build(path):
    """Write the task file, one structure at a time. Returns its hash."""
    path = Path(path)
    parts = path.with_name("task-parts")
    parts.mkdir(parents=True, exist_ok=True)
    data = dict(train={}, eval={})
    for name in allowed():
        part = parts / f"{name}.json"
        if not part.exists():
            _atomic_json(part, build_structure(name))
            print("built", name, flush=True)
        for kind, tasks in read(part).items():
            data[kind].update(tasks)
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8", newline="\n")
        temporary.replace(path)
    return checksum(path)


def load(path):
    """The task file, only if it matches the hash in the plan. Its tasks can then be used as prompts and scored.

    sql_score and sql_data accept only tasks from a verified source. Their own loader knows only the saved sets, so this
    adds the E14 tasks after the same kind of check: file hash, and no structure or set other than those of E14.
    """
    expected = read(PLAN)["tasks_sha256"]
    check(expected and checksum(path) == expected, "The task file differs from the hash in e14_plan.json")
    data, names = read(path), set(allowed())
    tasks = [t for kind in ("train", "eval") for v in data[kind].values() for t in v]
    check({t["structure"] for t in tasks} == names == set(data["eval"]), "Unexpected structures in the task file")
    check({t["set"] for v in data["train"].values() for t in v} == {"e14_train"}
          and {t["set"] for v in data["eval"].values() for t in v} == {"e14_eval"}, "Unexpected set in the task file")
    register(tasks)
    return data


def register(tasks):
    sql_score._from_file.update(sql_score.task_hash(t) for t in tasks)
    sql_data._messages.update({t["id"]: [
        dict(role="system", content=sql_tasks.SYSTEM),
        dict(role="user", content=sql_tasks.USER.format(schema=t["schema"], question=t["question"]))] for t in tasks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    from e14_run import be_polite
    be_polite(1, idle=True)
    print(build(parser.parse_args().build))

"""E14 design: which structures and examples each run trains on, and the task file. CPU only. See E14_PLAN.md.

`python e14_design.py --build results/e14-variety/tasks-2.json` writes the task file, slowly and on one core. It can be
stopped and repeated. Only the 46 training and 12 dev_new structures are used. New questions, saved hashes untouched.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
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
    chosen, order = [], []
    for n in names:
        some = data["train"][f"{run['replicate']}:{n}"][:arm["examples"]]
        # A few structures have fewer than 32 different questions. They repeat random ones, so every structure weighs the same.
        again = random.Random(f"e14:repeat:{run['seed']}:{n}").sample(some, arm["examples"] - len(some))
        chosen += some + again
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


# ---- Schemas ----

@lru_cache(maxsize=None)
def schema_start(kind, name):
    """Where a structure starts in its list of schemas. 8 tasks do not divide evenly over 6, 5 or 3 schemas, so a common
    start would favour the first ones. Structures with the same schemas start at different ones, dealt in hash order.
    `kind` is train or eval. Each has its own hash, so the two starts of a structure are independent."""
    same = [n for n in allowed() if sql_tasks.schemas_for(n, "train") == sql_tasks.schemas_for(name, "train")]
    return sorted(same, key=lambda n: digest(f"e14:schema:{kind}:{n}")).index(name)


def schema_order(kind, replicate, name, index):
    """The schema of example `index`, and the ones to try after it if it has no new question left. Each replicate goes on
    where the 8 examples of the previous one ended."""
    schemas, base = sql_tasks.schemas_for(name, "train"), read(PLAN)["design"]["arms"]["base"]["examples"]
    first = schema_start(kind, name) + replicate * base + index
    return [schemas[(first + j) % len(schemas)] for j in range(len(schemas))]


def schema_shares(data):
    """Share of each schema in the examples of each arm over all runs, and in the evaluation: all tasks, then by the number
    of tables in the query."""
    sets = {arm: [t for run in runs() if run["arm"] == arm for t in training_tasks(run, data)] for arm in ARMS}
    sets["eval"] = [t for tasks in data["eval"].values() for t in tasks]
    result = {}
    for tables in ("all", 1, 2, 3):
        result[tables] = {}
        for name, tasks in sets.items():
            count = Counter(t["schema_name"] for t in tasks if tables in ("all", len(sql_tasks.tables_used(t["structure"]))))
            result[tables][name] = {s: count[s] / count.total() for s in sql_tasks.SCHEMA_SPLITS["train"]}
    return result


def check_schemas(data):
    """The arms may differ only in variety and quantity, not in the schemas they practise."""
    limit = read(PLAN)["schema_share_limit"]
    for tables, shares in schema_shares(data).items():
        for schema in sql_tasks.SCHEMA_SPLITS["train"]:
            values = [shares[arm][schema] for arm in ARMS]
            check(max(values) - min(values) <= limit, f"The arms differ in their share of {schema} ({tables} tables)")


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

    def some(kind, replicate, count, label, hidden):
        tasks, seen = [], set()
        for i in range(count):
            for schema in schema_order(kind, replicate, name, i):
                try:
                    task = sql_tasks.make_task(name, schema, f"e14:2:{kind}:{replicate}:{i}", hidden=hidden, avoid=seen)
                    break
                except RuntimeError:
                    continue
            else:                          # This structure has no more different questions.
                check(len(tasks) >= 8, f"Too few questions for {name}")
                break
            seen.add(task["id"])
            tasks.append(dict(task, set=label) if hidden else dict(task, set=label, databases=[]))
        return tasks
    train = {f"{r}:{name}": some("train", r, needed(r, name), "e14_train", False) for r in range(plan["design"]["replicates"])}
    return dict(train=train, eval={name: some("eval", 0, plan["evaluation"]["tasks_per_structure"], "e14_eval", True)})


def build(path):
    """Write the task file, one structure at a time. Returns its hash."""
    path = Path(path)
    parts = path.with_name(path.stem + "-parts")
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
    data = read(path)
    tasks = [t for kind in ("train", "eval") for v in data[kind].values() for t in v]
    check({t["structure"] for t in tasks} == set(allowed()) == set(data["eval"]), "Unexpected structures in the task file")
    check({t["set"] for v in data["train"].values() for t in v} == {"e14_train"}
          and {t["set"] for v in data["eval"].values() for t in v} == {"e14_eval"}, "Unexpected set in the task file")
    check_schemas(data)
    _register(tasks)
    return data


def _register(tasks):
    """Only for load. It repeats the checks that keep final tasks out, so that no other caller can add them."""
    check({t["structure"] for t in tasks} <= set(allowed()) and {t["schema_name"] for t in tasks} <= set(sql_tasks.SCHEMA_SPLITS["train"])
          and {t["set"] for t in tasks} <= {"e14_train", "e14_eval"}, "Only E14 tasks can be registered")
    sql_score._from_file.update(sql_score.task_hash(t) for t in tasks)
    sql_data._messages.update({t["id"]: [
        dict(role="system", content=sql_tasks.SYSTEM),
        dict(role="user", content=sql_tasks.USER.format(schema=t["schema"], question=t["question"]))] for t in tasks})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, help="Write the task file and print its hash")
    group.add_argument("--shares", type=Path, help="Print the share of each schema in the arms and the evaluation")
    args = parser.parse_args()
    from e14_run import be_polite
    be_polite(1, idle=True)
    if args.build:
        print(build(args.build))
    else:
        for tables, sets in schema_shares(read(args.shares)).items():
            for name, shares in sets.items():
                print(f"{tables} tables, {name}:", ", ".join(f"{s} {100 * v:.1f}%" for s, v in shares.items()))

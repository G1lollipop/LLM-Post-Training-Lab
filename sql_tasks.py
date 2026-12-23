"""Deterministic text-to-SQL tasks. Splits by query structure and by schema, fixed before any model run.

A task has a question, the table definitions, one correct query and four visible databases. Hidden databases exist only
for evaluation sets. See SQL_TASKS.md.
"""
import atexit
from collections import Counter
from functools import lru_cache
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import platform
import random
import re
import sqlite3
import sys

from sql_mutations import mutations
from sql_structures import NOVELTY, SCHEMA_SPLITS, SCHEMAS, STRUCTURES, family, skeleton, tables_used

PLAN = Path(__file__).with_name("sql_tasks.json")
DATABASES = 4          # Visible databases per task, and hidden ones per evaluation task.
POOL = 32              # Random databases from which those are chosen.
MIN_RESULTS = 3        # Different correct answers needed among the chosen databases, so a constant answer fails.
WARMUP, ONLINE = 6, 24  # Tasks for each training structure and seed.

# set -> (structures, schemas, tasks per structure). Training sets depend on a seed, the others are fixed.
SETS = dict(warmup=("train", "train", WARMUP), online=("train", "train", ONLINE),
            dev_new=("dev", "train", 6), dev_seen=("train", "dev", 2),
            final_new=("final", "train", 12), final_seen=("train", "final", 4))
TRAINING, FINAL = ("warmup", "online"), ("final_new", "final_seen")
PRACTICE = TRAINING + ("dev_new", "dev_seen")
SEEDS = (0, 9001, *range(60, 71))  # Add training seeds with --append-practice.

COMPARE = {"<": "less than", ">": "more than", "<=": "at most", ">=": "at least"}
SYSTEM = "You translate questions into SQLite queries."
USER = ("Tables:\n{schema}\n\nQuestion: {question}\n\nAnswer with one SQLite SELECT statement and nothing else. "
        "Return exactly the requested columns, in the order in which the question names them.")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def structure_splits():
    """Within each family, order by a hash of the skeleton. The first half trains, the next eighth is development."""
    result = dict(train=[], dev=[], final=[])
    for group in sorted({family(name) for name in STRUCTURES}):
        names = sorted((n for n in STRUCTURES if family(n) == group), key=lambda n: digest("sql:split:42:" + skeleton(plain(n))))
        train, dev = round(len(names) / 2), round(len(names) / 8)
        result["train"] += names[:train]
        result["dev"] += names[train:train + dev]
        result["final"] += names[train + dev:]
    return {k: sorted(v) for k, v in result.items()}


def plain(name):
    """A structure's query on one schema with fixed values, only to compute its skeleton."""
    return render(STRUCTURES[name][0], SCHEMAS["hotels"], parameters("hotels", random.Random(0)))


# ---- Questions ----

def pools(schema):
    return {k: schema[k].split(",") for k in ("names", "groups", "kinds", "tops", "regions") if k in schema}


def parameters(schema_name, rng):
    """Values for every parameter: name -> (SQL text, English text). Unused ones are ignored."""
    schema, pool = SCHEMAS[schema_name], pools(SCHEMAS[schema_name])
    quote = "'{}'".format
    result = {}

    def bound(key, low, high, ops):
        op, value = rng.choice(ops), rng.randint(low, high)
        result[key] = (f"{op} {value}", f"{COMPARE[op]} {value}")

    def words(keys, values):
        for key, value in zip(keys, rng.sample(values, len(keys))):
            result[key] = (quote(value), quote(value))

    _, _, low, high = schema["M"]["num"]
    bound("N", low + 1, high - 1, list(COMPARE))
    bound("F", low + 1, low + 3, [">", ">="])
    low_value = rng.randint(low + 2, high - 3)
    result["LO"], result["HI"] = [(str(v), str(v)) for v in (low_value, rng.randint(low_value + 1, high - 1))]
    words(["G", "G2"], pool["groups"])
    words(["A1"], pool["names"])
    letter = rng.choice(pool["names"])[0]
    result["P"] = (quote(letter + "%"), quote(letter))
    count = rng.choice([(">=", 2), (">=", 3), (">=", 4), (">", 2), (">", 3), (">", 4), (">=", 5), ("=", 2), ("=", 3), ("=", 4)])
    result["C"] = (f"{count[0]} {count[1]}", f"{COMPARE.get(count[0], 'exactly')} {count[1]}")
    n, position = rng.randint(2, 5), rng.randint(2, 5)
    result["n"], result["o"] = (str(n), str(n)), (str(position - 1), str(position))
    result["D"] = rng.choice([("DESC", "largest to smallest"), ("ASC", "smallest to largest")])
    result["A"] = rng.choice([("SUM", "total"), ("MAX", "largest"), ("MIN", "smallest")])
    result["X"] = rng.choice([("MAX", "largest"), ("MIN", "smallest")])
    result["O"] = rng.choice([(">", "larger"), ("<", "smaller")])
    result["E"] = rng.choice([("=", "is"), ("<>", "is not")])
    result["out"] = rng.choice(["name", "id"])
    if "L" in schema:
        _, _, low, high = schema["L"]["qty"]
        bound("Q", low + 1, high - 1, list(COMPARE))
        bound("FQ", low + 1, low + 2, [">", ">="])
        bound("S", low + high, 2 * high - 2, [">", ">="])   # Two or three rows can reach it.
        words(["K", "K2"], pool["kinds"])
        _, _, low, high = schema["L"]["year"]
        for key, value in zip(("Y", "Y2"), rng.sample(range(low, high + 1), 2)):
            result[key] = (str(value), str(value))
    if "T" in schema:
        words(["R"], pool["regions"])
    return result


def column(schema, role, attribute):
    value = schema[role][attribute]
    return value if isinstance(value, str) else value[0]


def render(sql, schema, values):
    """Fill a query template. With a single table and no alias, column names are not qualified."""
    aliased = re.search(r"\b[ML]\d\b", sql)
    single = not aliased and len(set(re.findall(r"\b[MLT]\b", sql))) == 1

    def name(match):
        role, alias, attribute = match["role"], match["alias"], match["attribute"]
        if not attribute:
            return "ab"[int(alias) - 1] if alias else schema[role]["table"]
        text = column(schema, role, values["out"] if attribute == "out" else attribute)
        return text if single else f"{'ab'[int(alias) - 1] if alias else schema[role]['table']}.{text}"

    sql = re.sub(r"\b(?P<role>[MLT])(?P<alias>\d?)(?:\.(?P<attribute>\w+))?\b", name, sql)
    return re.sub(r":(\w+)", lambda m: values[m[1]][0], sql)


def ask(text, schema, values):
    main, leaf, top = schema["M"], schema.get("L"), schema.get("T")
    words = {k: v[1] for k, v in values.items() if k != "out"}
    words.update(m=main["one"], ms=main["many"], out="id" if values["out"] == "id" else main["name"][1],
                 **{k: main[k][1] for k in ("name", "group", "num", "opt")})
    if leaf:
        words.update(l=leaf["one"], ls=leaf["many"], **{k: leaf[k][1] for k in ("kind", "qty", "year")})
    if top:
        words.update(t=top["one"], ts=top["many"], tname=top["name"][1], region=top["region"][1])
        words["tout"] = "id" if values["out"] == "id" else words["tname"]
    return re.sub(r"\ba (?=[aeiou])", "a" + "n ", text.format(**words))


def table_sql(schema_name):
    """CREATE TABLE statements. The column order differs between schemas."""
    schema, parts = SCHEMAS[schema_name], []
    for role in "TML":
        table = schema.get(role)
        if not table:
            continue
        columns = [f"{table[k][0]} {kind}" for k, kind in dict(
            name="TEXT NOT NULL UNIQUE", group="TEXT NOT NULL", num="INTEGER NOT NULL", opt="INTEGER", kind="TEXT NOT NULL",
            qty="INTEGER NOT NULL", year="INTEGER NOT NULL", region="TEXT NOT NULL").items() if k in table]
        for key, parent in (("fk", "M"), ("top", "T")):
            if key in table:
                columns.append(f"{table[key]} INTEGER NOT NULL REFERENCES {schema[parent]['table']}({schema[parent]['id']})")
        random.Random(f"sql:columns:{schema_name}:{role}").shuffle(columns)
        parts.append(f"CREATE TABLE {table['table']} (\n  " + ",\n  ".join([f"{table['id']} INTEGER PRIMARY KEY"] + columns) + "\n);")
    return "\n".join(parts)


# ---- Databases ----

def database(schema_name, values, rng):
    """INSERT statements for one random database. Small value ranges give ties and rows exactly on a bound."""
    schema, pool = SCHEMAS[schema_name], pools(SCHEMAS[schema_name])

    def some(values_in_pool, keys):
        """Four values, always with those that the question names."""
        named = [values[k][0].strip("'") for k in keys if k in values]
        others = [v for v in values_in_pool if v not in named]
        return named + rng.sample(others, max(0, min(len(others), 4 - len(named))))

    def ids(count):
        return rng.sample(range(1, 2 * count + 1), count)

    groups, rows = some(pool["groups"], ("G", "G2")), {}
    if "T" in schema:
        tops = ids(rng.randint(5, 7))
        rows["T"] = [dict(id=i, name=n, region=rng.choice(pool["regions"])) for i, n in zip(tops, rng.sample(pool["tops"], len(tops)))]
        used = tops[:-1]                           # One top row has no main row.
    main = ids(rng.randint(9, 15))
    _, _, low, high = schema["M"]["num"]
    _, _, first, last = schema["M"]["opt"]
    rows["M"] = [dict(id=i, name=n, group=rng.choice(groups), num=rng.randint(low, high),
                      opt=None if rng.random() < 0.35 else rng.randint(first, last), top=rng.choice(used) if "T" in schema else None)
                 for i, n in zip(main, rng.sample(pool["names"], len(main)))]
    if "L" in schema:
        parents = main[:-rng.randint(2, 4)]        # Some main rows have no leaf row.
        kinds, leaf = some(pool["kinds"], ("K", "K2")), schema["L"]
        years = [int(y) for y in some([str(y) for y in range(leaf["year"][2], leaf["year"][3] + 1)], ("Y", "Y2"))]
        rows["L"] = [dict(id=i, fk=rng.choice(parents), kind=rng.choice(kinds), qty=rng.randint(*leaf["qty"][2:]), year=rng.choice(years))
                     for i in ids(rng.randint(18, 32))]
    parts = []
    for role in "TML":
        if role in rows:
            table = schema[role]
            keys = [k for k in rows[role][0] if k in table]
            lines = ["(" + ", ".join("NULL" if r[k] is None else str(r[k]) if isinstance(r[k], int) else f"'{r[k]}'" for k in keys) + ")"
                     for r in rows[role]]
            parts.append(f"INSERT INTO {table['table']} ({', '.join(column(schema, role, k) for k in keys)}) VALUES\n" + ",\n".join(lines) + ";")
    return "\n".join(parts)


def run(connection, sql, limit=-1):
    """At most `limit` rows, or None for a failing query. Only for queries written here. Model answers go through sql_score."""
    try:
        return connection.execute(sql).fetchmany(limit) if limit > 0 else connection.execute(sql).fetchall()
    except sqlite3.Error:
        return None


def same(a, b, ordered):
    return a is not None and b is not None and (a == b if ordered else Counter(a) == Counter(b))


def connect(schema_sql, seed):
    connection = sqlite3.connect(":memory:")
    connection.executescript(schema_sql + seed)
    return connection


def wrong_queries(sql, schema_name):
    """Mutations of a rendered query, with this schema's keys and text values."""
    schema, pool = SCHEMAS[schema_name], pools(SCHEMAS[schema_name])
    keys = {}
    for role, key in (("L", "fk"), ("M", "top")):
        if role in schema and key in schema[role]:
            table, foreign, primary = (schema[role][k] for k in ("table", key, "id"))
            keys[f"{table}.{foreign}"] = f"{table}.{primary}"
    swap = {f"'{v}'": f"'{w}'" for k in ("groups", "kinds", "regions") if k in pool for v, w in zip(pool[k], pool[k][1:] + pool[k][:1])}
    return mutations(sql, keys, swap)


@lru_cache(maxsize=None)
def general_databases(schema_name):
    """Open databases that belong to no task. They tell a weak question from a mutation that changes nothing."""
    connections = [connect(table_sql(schema_name), database(schema_name, {}, random.Random(f"sql:general:{schema_name}:{i}")))
                   for i in range(100)]
    atexit.register(lambda: [c.close() for c in connections])
    return connections


def may_be_equivalent(kind, detail):
    """The only mutations that can leave the meaning unchanged: DISTINCT on rows or counted ids that are unique anyway, a LEFT
    JOIN whose extra rows a later condition removes or that has none, and LIMIT 1 on a result that always has one row."""
    return (kind == "DISTINCT" and detail in ("added", "added inside COUNT")) or kind == "first row only" or (kind == "wrong join" and detail.endswith("-> LEFT JOIN"))


def choose_databases(schema_name, schema_sql, sql, values, rng):
    """Pick databases on which the wrong queries fail. Returns (chosen, first ones of the pool), or None for a weak question."""
    ordered, pool = " ORDER BY " in sql, []
    found = wrong_queries(sql, schema_name)
    wrong = [m[2] for m in found]
    for _ in range(4 * POOL):
        seed = database(schema_name, values, rng)
        connection = connect(schema_sql, seed)
        gold = run(connection, sql)
        # An empty result, NULL or a lone 0 would reward an answer that finds nothing.
        if gold and gold not in ([(None,)], [(0,)]):
            caught = {i for i, w in enumerate(wrong) if not same(gold, run(connection, w, len(gold) + 1), ordered)}
            pool.append((seed, caught, repr(gold if ordered else sorted(gold, key=repr))))
        connection.close()
        if len(pool) == POOL:
            break
    else:
        return None
    left, chosen, results = set().union(*(p[1] for p in pool)), [], set()
    while len(chosen) < DATABASES:
        best = max((p for p in pool if p not in chosen), key=lambda p: (len(p[1] & left), p[2] not in results))
        chosen.append(best)
        left -= best[1]
        results.add(best[2])
    if left or len(results) < MIN_RESULTS:
        return None
    for i in set(range(len(wrong))) - set().union(*(p[1] for p in chosen)):
        if not may_be_equivalent(*found[i][:2]) or any(
                not same(run(c, sql), run(c, wrong[i]), ordered) for c in general_databases(schema_name)):
            return None                            # A real mistake that the databases do not catch.
    return [p[0] for p in chosen], [p[0] for p in pool[:DATABASES]]


def hidden_databases(schema_name, schema_sql, sql, values, key):
    """Retries for this question, so the choice of hidden databases never decides which questions exist."""
    for attempt in range(100):
        found = choose_databases(schema_name, schema_sql, sql, values, random.Random(f"{key}:{attempt}"))
        if found:
            return found[0]
    raise RuntimeError(f"No usable hidden databases for {sql}")


# ---- Tasks ----

def make_task(structure, schema_name, key, *, hidden=False, avoid=(), selected=True):
    """One task, fully determined by its arguments. The visible part is the same with and without hidden databases.
    selected=False gives the same question with the first random databases, to measure what the selection adds."""
    sql, question, *others = STRUCTURES[structure]
    schema, schema_sql = SCHEMAS[schema_name], table_sql(schema_name)
    for attempt in range(400):
        rng = random.Random(f"sql:{key}:{structure}:{schema_name}:{attempt}")
        values = parameters(schema_name, rng)
        text = ask(question, schema, values)
        name = digest(schema_sql + "\n" + text)
        if name in avoid:
            continue
        # Only values that the question uses are forced into the data.
        used = {k: v for k, v in values.items() if re.search(rf":{k}\b", sql)}
        gold = render(sql, schema, values)
        visible = choose_databases(schema_name, schema_sql, gold, used, rng)
        if visible:
            task = dict(id=name, structure=structure, schema_name=schema_name, schema=schema_sql, question=text, sql=gold,
                        ordered=" ORDER BY " in gold and not re.search(r"LIMIT 1\b", gold), databases=visible[0 if selected else 1])
            if hidden:
                task["hidden"] = hidden_databases(schema_name, schema_sql, gold, used, f"sql:hidden:{key}:{name}")
            return task
    raise RuntimeError(f"No usable {structure} task on {schema_name}")


def schemas_for(structure, split):
    return [s for s in SCHEMA_SPLITS[split] if tables_used(structure) <= set(SCHEMAS[s])]


def build(name, seed=None, *, selected=True):
    """Generate a set without any check. Tasks from here are unknown to messages() and score(). Use load_practice or load_final."""
    structures, schemas, count = SETS[name]
    if (name in TRAINING) != (seed is not None):
        raise ValueError("Training sets need a seed, evaluation sets must not have one")
    tasks, start = [], WARMUP if name == "online" else 0
    stream = f"train:{seed}" if name in TRAINING else name
    for structure in structure_splits()[structures]:
        choices, seen = schemas_for(structure, schemas), set()
        # Online practice continues the warm-up stream, so the two never share a question.
        for i in range(start + count):
            task = make_task(structure, choices[i % len(choices)], f"{stream}:{i}", hidden=name not in TRAINING, avoid=seen,
                             selected=selected)
            seen.add(task["id"])
            if i >= start:
                tasks.append(dict(task, set=name))
    random.Random(f"sql:{stream}:{name}:order").shuffle(tasks)
    return tasks


def set_key(name, seed):
    return name if seed is None else f"{name}:{seed}"


def set_hash(tasks):
    return digest(json.dumps(tasks, sort_keys=True))


# ---- Access. A guard against accidents, not a secret: the generator is public. ----

_loaded = set()        # Digests of every task that a load function returned in this process, with all its content.


def _load(name, seed):
    expected = json.loads(PLAN.read_text(encoding="utf-8"))["sets"].get(set_key(name, seed))
    if not expected:
        raise ValueError(f"No saved hash for {set_key(name, seed)}. Add the seed to SEEDS and run --write")
    tasks = build(name, seed)
    if set_hash(tasks) != expected["sha256"]:
        raise RuntimeError(f"Task set {set_key(name, seed)} differs from its saved hash")
    _loaded.update(set_hash(t) for t in tasks)
    return tasks


def load_practice(name, seed=None):
    """warmup or online with a seed, dev_new or dev_seen without. Never returns final tasks. The saved hash must match."""
    if name not in PRACTICE:
        raise ValueError(f"load_practice only knows {', '.join(PRACTICE)}")
    return _load(name, seed)


def load_final(name, *, final_evaluation=False):
    """final_new or final_seen, only for the final evaluation of finished models. The saved hash must match."""
    if name not in FINAL:
        raise ValueError(f"load_final only knows {', '.join(FINAL)}")
    if final_evaluation is not True:
        raise ValueError("Final tasks need final_evaluation=True")
    return _load(name, None)


def check_known(tasks):
    """Raise unless every task is exactly as a load function returned it. An altered or relabelled task is unknown."""
    for task in {id(t): t for t in tasks}.values():
        if set_hash(task) not in _loaded:
            raise ValueError(f"Unknown or altered task {task.get('id')}. Use load_practice or load_final")


def allow_for_tests_only(tasks):
    """Lets unit tests score tasks that belong to no set. Never call this from an experiment."""
    _loaded.update(set_hash(t) for t in tasks)


def messages(task):
    check_known([task])
    return [dict(role="system", content=SYSTEM),
            dict(role="user", content=USER.format(schema=task["schema"], question=task["question"]))]


def describe(name, seed):
    tasks = build(name, seed)
    return dict(tasks=len(tasks), structures=len({t["structure"] for t in tasks}), schemas=len({t["schema_name"] for t in tasks}),
                seed=seed, sha256=set_hash(tasks))


def plan(hash_sets=True):
    """Everything that must not change after the first model run. Building every set takes a few minutes in two processes."""
    result = dict(structures={k: {n: digest(skeleton(plain(n))) for n in v} for k, v in structure_splits().items()},
                  schemas={k: {s: digest(table_sql(s)) for s in v} for k, v in SCHEMA_SPLITS.items()}, novelty=NOVELTY)
    if hash_sets:
        sets = [(name, seed) for name in SETS for seed in (SEEDS if name in TRAINING else (None,))]
        with Pool(2) as pool:
            result["sets"] = dict(zip((set_key(*s) for s in sets), pool.starmap(describe, sets, chunksize=1)))
    return result


def append_practice(path):
    """Add only missing training hashes. Never regenerate evaluation data or replace a saved digest."""
    saved = json.loads(path.read_bytes())
    missing = [(name, seed) for seed in SEEDS for name in TRAINING if set_key(name, seed) not in saved["sets"]]
    if missing:
        for name, seed in missing:
            saved["sets"][set_key(name, seed)] = describe(name, seed)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
        temporary.replace(path)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        made_with = dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version)
        PLAN.write_text(json.dumps(dict(made_with=made_with, **plan()), indent=1) + "\n", encoding="utf-8", newline="\n")
    elif sys.argv[1:] == ["--append-practice"]:
        append_practice(PLAN)
    elif sys.argv[1:] == ["--check"]:
        saved = json.loads(PLAN.read_text(encoding="utf-8"))
        saved.pop("made_with")                     # A record only. Other versions may give the same tasks.
        if plan() != saved:
            sys.exit("The tasks differ from sql_tasks.json")
        print("All task sets match sql_tasks.json")
    else:
        sys.exit("Use --append-practice for new seeds, --check for all sets or --write to fix new splits")

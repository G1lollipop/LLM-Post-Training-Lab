"""Is there a stricter judge than one database? Tested: the original database and copies of it from which rows were removed. No value is ever added or changed.

    python spider_copies.py SCORES SPIDER COPIES OUTPUT       Compares this judge with the official test suites on the saved answers of the
                                                              main SQL experiment on Spider dev. Runs no model, prints and saves only counts

The official suites cover dev, but not train and not test. So the copies are measured where the suites exist. Result: they refuse only a few
of the wrong answers, so HIDDEN_SCHEMA_PLAN.md does not use them.
"""
import json
from pathlib import Path
import random
import shutil
import sqlite3
import sys

import numpy as np

from spider_check import trivial
from spider_sql import FINAL_ROWS, Runner, compare, is_ordered
from sql_main_stats import analyze

SEEDS, JUDGES = range(201, 206), ("one_database", "with_copies", "official_suites")
SHARES = (0.5, 0.7, 0.85)      # Of the rows that a copy keeps, in turn.
COPIES = 9
LARGEST = 10 * 2 ** 20         # Bytes. A larger database is no weak judge because of few rows, and gets no copies. In Spider these are a handful.


def make_copy(source, target, number):
    """Copy `number` of a database, always the same one. Every table keeps at least one row."""
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    shutil.copyfile(source, partial)
    connection = sqlite3.connect(partial, isolation_level=None)
    connection.text_factory = bytes
    try:
        for pragma in ("foreign_keys = OFF", "synchronous = OFF", "journal_mode = MEMORY"):
            connection.execute(f"PRAGMA {pragma}")
        connection.execute("BEGIN")
        for trigger, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            connection.execute(f"DROP TRIGGER {quoted(trigger)}")
        for table, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite@_%' ESCAPE '@'").fetchall():
            draw = random.Random(f"{Path(source).stem}:{number}:{table.decode()}")
            mixed = f"((rowid * {draw.randrange(2 ** 31) * 2 + 1} + {draw.randrange(2 ** 31)}) & 4294967295)"
            connection.execute(f"DELETE FROM {quoted(table)} WHERE {mixed} >= ? AND rowid <> (SELECT min(rowid) FROM {quoted(table)})",
                               (int(SHARES[number % len(SHARES)] * 2 ** 32),))
        connection.execute("COMMIT")
    finally:
        connection.close()
    partial.replace(target)
    return target


def paths_of(source, folder, count=COPIES):
    source = Path(source)
    return [] if source.stat().st_size > LARGEST else [make_copy(source, Path(folder) / f"{source.stem}-{n}.sqlite", n) for n in range(count)]


def quoted(name):
    return '"' + name.decode().replace('"', '""') + '"'


def agrees(runner, paths, gold, answer, known=None):
    """The number of databases, in order, on which both queries give the same result before the first difference. A correct query that
    does not run on a copy within the limits says nothing there. `known` keeps the results of correct queries between calls."""
    ordered, known = is_ordered(gold), {} if known is None else known
    for number, path in enumerate(paths):
        if (path, gold) not in known:
            known[path, gold] = runner.run(path, gold)
        right = known[path, gold]
        if right.ok and compare(right, runner.run(path, answer), ordered) != "same":
            return number
    return len(paths)


def study(scores, spider, folder, output):
    """The two main arms under three judges. The suites are the truth here. `wrongly_accepted` are answers that only the suites refuse."""
    dev = json.loads((Path(spider) / "data/dev.json").read_text(encoding="utf-8"))
    gold, databases = [(x["db_id"], x["query"].strip()) for x in dev], np.array([x["db_id"] for x in dev])
    file = lambda db: Path(spider) / "data/database" / f"{db}.sqlite"
    known, passed, table = {}, {}, {j: {} for j in JUDGES}
    with Runner(max_rows=FINAL_ROWS) as runner:
        empty = {g: trivial(runner.run(file(g[0]), g[1])) for g in set(gold)}

        def passes(pair, sql):                         # Most answers and correct queries occur several times.
            if (pair, sql) not in passed:
                paths = [] if sql == pair[1] else paths_of(file(pair[0]), folder)
                passed[pair, sql] = agrees(runner, paths, pair[1], sql, known) == len(paths)
            return passed[pair, sql]
        for name in (f"s{s}-{a}" for s in SEEDS for a in ("grpo", "same")):
            part = Path(scores) / "results/spider_dev" / name
            official, rows = json.loads((part / "official.json").read_text()), {j: np.zeros(len(gold)) for j in JUDGES}
            for path in part.glob("batch-*.json"):
                for record in json.loads(path.read_text(encoding="utf-8"))["records"]:
                    i, sample = int(record["id"].removeprefix("dev-")), record["samples"][0]
                    rows["official_suites"][i], rows["one_database"][i] = official[record["id"]][0], sample["reward"]
                    rows["with_copies"][i] = sample["reward"] and passes(gold[i], sample["queries"][-1]["sql"])
            for judge in JUDGES:
                table[judge][name] = rows[judge]
    found, full = dict(note="Saved answers of the main SQL experiment on Spider dev, five seeds. No model was run", copies=COPIES, rows_kept=SHARES), np.array([not empty[g] for g in gold])
    for name, keep in (("all_questions", np.ones(len(gold), bool)), ("without_empty_or_zero_results", full)):
        found[name] = dict(questions=int(keep.sum()))
        for judge in JUDGES:
            arm = {a: np.array([table[judge][f"s{s}-{a}"][keep] for s in SEEDS]) for a in ("grpo", "same")}
            truth = {a: np.array([table["official_suites"][f"s{s}-{a}"][keep] for s in SEEDS]) for a in arm}
            gap = analyze(arm["grpo"], arm["same"], databases[keep], 0.03)
            found[name][judge] = dict({a: float(t.mean()) for a, t in arm.items()}, grpo_minus_same={k: gap[k] for k in ("delta", "low", "high")},
                                      wrongly_accepted={a: float(((t == 1) & (truth[a] == 0)).sum(1).mean()) for a, t in arm.items()},
                                      wrongly_refused={a: float(((t == 0) & (truth[a] == 1)).sum(1).mean()) for a, t in arm.items()})
    Path(output).write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    study(*sys.argv[1:])

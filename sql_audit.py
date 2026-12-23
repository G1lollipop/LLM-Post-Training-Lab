"""Measure which wrong queries the databases catch, with the real scoring function. Needs a few minutes on one CPU core.

    python sql_audit.py warmup dev_new dev_seen final_new final_seen     # Writes one part per set to results/sql_audit
    python sql_audit.py --merge                                          # Joins the parts into sql_audit.json
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

from sql_mutations import constant, empty
from sql_score import score
from sql_structures import SCHEMAS
from sql_tasks import TRAINING, connect, database, load, run, same, table_sql, wrong_queries

PARTS = Path(__file__).with_name("results") / "sql_audit"
REPORT = Path(__file__).with_name("sql_audit.json")
SETS = ("warmup", "dev_new", "dev_seen", "final_new", "final_seen")
DOUBLE = 6             # Queries with two mistakes per task. The database selection never sees them.
EXTRA = 200            # Random databases per schema, to tell a missed mistake from an equivalent query.


def wrong_answers(task):
    """(kind, detail, query) for one task. Constants repeat the correct answer of one visible database."""
    found = wrong_queries(task["sql"], task["schema_name"])
    rng, double = random.Random("sql:double:" + task["id"]), []
    for _ in range(DOUBLE):
        kind, detail, sql = rng.choice(found)
        second = rng.choice(wrong_queries(sql, task["schema_name"]))
        double.append(("two mistakes", f"{kind}: {detail} | {second[0]}: {second[1]}", second[2]))
    golds = []
    for seed in task["databases"]:
        connection = connect(task["schema"], seed)
        golds.append(run(connection, task["sql"]))
        connection.close()
    constants = [("constant answer", f"database {i}", constant(gold)) for i, gold in enumerate(golds)]
    return found + constants + [("empty result", "", empty(len(golds[0][0])))] + double


def extra_databases():
    return {name: [connect(table_sql(name), database(name, {}, random.Random(f"sql:extra:{name}:{i}"))) for i in range(EXTRA)]
            for name in SCHEMAS}


def agrees(task, sql, connections):
    """Same result on every database. A plain comparison without the verifier, for the two side measurements."""
    return all(same(run(c, task["sql"]), run(c, sql), task["ordered"]) for c in connections)


def audit(name, connections):
    """Counts per structure and per kind, and every wrong query that passed the visible databases."""
    seed = 0 if name in TRAINING else None
    rows = []                                      # (task, same task without selection, kind, detail, wrong query)
    for task, other in zip(load(name, seed), load(name, seed, selected=False)):
        rows += [(task, other, *answer) for answer in wrong_answers(task)]
    visible = [r["score"] for r in score([r[0] for r in rows], [r[4] for r in rows])]
    survivors = [r for r, ok in zip(rows, visible) if ok]
    hidden = iter([None] * len(survivors) if name in TRAINING else
                  [r["score"] for r in score([r[0] for r in survivors], [r[4] for r in survivors], hidden=True)])
    counts, passed, last, unselected = defaultdict(Counter), [], None, []
    for (task, other, kind, detail, sql), ok in zip(rows, visible):
        if task["id"] != last:
            for connection in unselected:
                connection.close()
            last, unselected = task["id"], [connect(other["schema"], s) for s in other["databases"]]
        verdict = "caught"
        if ok:
            verdict = "equivalent" if agrees(task, sql, connections[task["schema_name"]]) else "missed"
            if kind != "two mistakes":
                detail = re.sub(r"'[^']*'|\b\d+\b", "v", detail)
            passed.append(dict(set=name, structure=task["structure"], kind=kind, detail=detail, verdict=verdict,
                               passes_hidden=next(hidden), correct=task["sql"], wrong=sql))
        row = counts[f"{task['structure']}|{kind}"]
        row[verdict] += 1
        row["caught_without_selection"] += verdict != "equivalent" and not agrees(task, sql, unselected)
    return dict(set=name, tasks=len({r[0]["id"] for r in rows}), counts=counts, passed=passed)


def share(rows):
    total = sum(rows, Counter())
    real = total["caught"] + total["missed"]
    return dict(wrong=real, caught=total["caught"], share=round(total["caught"] / real, 4) if real else None,
                share_without_selection=round(total["caught_without_selection"] / real, 4) if real else None,
                equivalent=total["equivalent"])


def merge(parts):
    """Totals. Queries with two mistakes stay separate, because they are an independent check of the selection."""
    rows = [(p["set"], *key.split("|"), Counter(c)) for p in parts for key, c in p["counts"].items()]
    single = [r for r in rows if r[2] != "two mistakes"]
    passed = [p for part in parts for p in part["passed"]]
    equivalent = Counter((p["structure"], p["kind"], re.sub(r"JOIN \w+ ->", "JOIN ->", p["detail"])) for p in passed
                         if p["verdict"] == "equivalent" and p["kind"] != "two mistakes")
    return dict(
        tasks={p["set"]: p["tasks"] for p in parts},
        one_mistake=share([r[3] for r in single]), two_mistakes=share([r[3] for r in rows if r[2] == "two mistakes"]),
        sets={s: share([r[3] for r in single if r[0] == s]) for s in SETS},
        kinds={k: share([r[3] for r in single if r[2] == k]) for k in sorted({r[2] for r in single})},
        structures={k: share([r[3] for r in single if r[1] == k]) for k in sorted({r[1] for r in rows})},
        missed=[p for p in passed if p["verdict"] == "missed"],
        equivalent=[dict(structure=s, kind=k, detail=d, times=n) for (s, k, d), n in sorted(equivalent.items())])


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:
        parts = [json.loads((PARTS / f"{s}.json").read_text(encoding="utf-8")) for s in SETS]
        REPORT.write_text(json.dumps(merge(parts), indent=1) + "\n", encoding="utf-8", newline="\n")
    elif sys.argv[1:] and set(sys.argv[1:]) <= set(SETS):
        PARTS.mkdir(parents=True, exist_ok=True)
        databases = extra_databases()
        for name in sys.argv[1:]:
            (PARTS / f"{name}.json").write_text(json.dumps(audit(name, databases)), encoding="utf-8")
            print("done", name, flush=True)
    else:
        sys.exit(__doc__)

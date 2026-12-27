"""Measure which wrong queries the databases catch, with the real scoring function. Needs a few minutes on one CPU core.

Each changed query is one of three:
  equivalent   proven by sql_equivalence.py to give the correct result for every database in its DOMAIN
  wrong        some database shows a different result. It is caught, or missed by the visible databases
  unresolved   no proof, and no difference on any database tried. It may be wrong, so it only widens the reported range

    python sql_audit.py warmup dev_new dev_seen final_new final_seen     # Writes one part per set to results/sql_audit
    python sql_audit.py --merge                                          # Joins the parts into sql_audit.json

The audit stops if a database that it uses is outside the domain, or contradicts a proof.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

from sql_equivalence import DOMAIN, RULES, proof
from sql_mutations import constant, empty
from sql_score import score
from sql_structures import SCHEMAS, TOKEN
from sql_tasks import FINAL, TRAINING, build, connect, database, load_final, load_practice, run, same, table_sql, wrong_queries

PARTS = Path(__file__).resolve().parents[1] / "results/sql_audit"
REPORT = Path(__file__).resolve().parents[1] / "reports/sql_audit.json"
SETS = ("warmup", "dev_new", "dev_seen", "final_new", "final_seen")
DOUBLE = 6             # Queries with two mistakes per task. The database selection never sees them.
SEPARATE = ("two mistakes", "wrong column", "wrong unit")   # Not used by the generator, so reported separately.
EXTRA = 200            # Random databases per schema. A difference on one proves a query wrong. Agreement on all proves nothing.
KNOWN = dict(hotels=[201])   # Numbers of further random databases that a reviewer found to show a difference.


INTEGERS, TEXTS = ("id", "fk", "top", "num", "opt", "qty", "year"), ("name", "group", "kind", "region")


def own_from(tokens, i):
    """Index of the FROM of the SELECT that token i belongs to."""
    for step in (1, -1):
        depth, j = 0, i
        while 0 <= j < len(tokens) and depth >= 0:
            if tokens[j] == "FROM" and depth == 0:
                return j
            depth += step * ((tokens[j] == "(") - (tokens[j] == ")"))
            j += step
    raise ValueError("No FROM")


def held_out(task):
    """Two kinds of mistake that the generator does not use. "wrong column" replaces one column by each other column of the
    same table and type. "wrong unit" counts the different values of a column instead of the rows."""
    schema, sql = SCHEMAS[task["schema_name"]], task["sql"]
    tables = {t["table"]: t for t in schema.values() if isinstance(t, dict)}
    aliases = {alias: table for table, alias in re.findall(r"(\w+) AS ([ab])\b", sql)}
    used = [t for t in tables if re.search(rf"(FROM|JOIN) {t}\b", sql)]
    tokens, found = TOKEN.findall(sql), []

    def names(table, kinds):
        return [v if isinstance(v, str) else v[0] for k, v in tables[table].items() if k in kinds]

    for i, token in enumerate(tokens):
        prefix, _, column = token.rpartition(".")
        table = aliases.get(prefix, prefix) if prefix else used[0]
        for kinds in (INTEGERS, TEXTS):
            if table in tables and column in names(table, kinds) and tokens[i - 1] not in ("FROM", "JOIN"):
                for other in names(table, kinds):
                    if other != column:
                        wrong = prefix + "." * bool(prefix) + other
                        found.append(("wrong column", f"{token} -> {wrong}", " ".join(tokens[:i] + [wrong] + tokens[i + 1:])))
        if tokens[i:i + 4] == ["COUNT", "(", "*", ")"]:
            source = own_from(tokens, i)
            if tokens[source + 1] in tables:
                table = tokens[source + 1]
                alias = tokens[source + 3] + "." if tokens[source + 2:source + 3] == ["AS"] else table + "." if "." in sql else ""
                for other in names(table, INTEGERS + TEXTS):
                    wrong = ["COUNT", "(", "DISTINCT", alias + other, ")"]
                    found.append(("wrong unit", f"COUNT(*) -> COUNT(DISTINCT {alias + other})", " ".join(tokens[:i] + wrong + tokens[i + 4:])))
    known = {w[2] for w in wrong_queries(sql, task["schema_name"])}    # Swapping a foreign key for the id is a known wrong join.
    return [f for f in found if f[2] not in known]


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
    return found + constants + [("empty result", "", empty(len(golds[0][0])))] + double + held_out(task)


def check_domain(connection):
    """Raise if a database is outside sql_equivalence.DOMAIN. SQLite itself enforces only NOT NULL and UNIQUE here."""
    for table, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall():
        for _, column, kind, *_ in connection.execute(f"PRAGMA table_info({table})").fetchall():
            if connection.execute(f"SELECT 1 FROM {table} WHERE typeof({column}) NOT IN ('{kind.lower()}', 'null') LIMIT 1").fetchone():
                raise ValueError(f"{table}.{column} holds a value that is not {kind}")
    if connection.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("A foreign key has no row")
    return connection


def extra_databases():
    return {name: [check_domain(connect(table_sql(name), database(name, {}, random.Random(f"sql:extra:{name}:{i}"))))
                   for i in [*range(EXTRA), *KNOWN.get(name, [])]] for name in SCHEMAS}


def agrees(task, sql, connections):
    """Same result on every database. A plain comparison without the verifier, for the two side measurements."""
    return all(same(run(c, task["sql"]), run(c, sql), task["ordered"]) for c in connections)


def classify(task, sql, passes, connections):
    """(verdict, rules). `passes` are the scores on the visible and, if there are any, the hidden databases."""
    rules = proof(task["sql"], sql, SCHEMAS[task["schema_name"]])
    differs = not all(passes) or not agrees(task, sql, connections)
    if rules is not None:
        if differs:
            raise RuntimeError(f"A proof in sql_equivalence.py is wrong for {sql}")
        return "equivalent", rules
    return ("missed" if passes[0] else "caught") if differs else "unresolved", None


def audit(name, connections):
    """Counts per structure and per kind, and every wrong query that passed the visible databases."""
    training_seed = 0 if name in TRAINING else None
    rows = []                                      # (task, same task without selection, kind, detail, wrong query)
    tasks = load_final(name, final_evaluation=True) if name in FINAL else load_practice(name, training_seed)
    for task, other in zip(tasks, build(name, training_seed, selected=False)):
        rows += [(task, other, *answer) for answer in wrong_answers(task)]
        for seed in task["databases"] + task.get("hidden", []) + other["databases"]:
            check_domain(connect(task["schema"], seed)).close()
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
        with_hidden = next(hidden) if ok else None
        verdict, rules = classify(task, sql, [ok] + [with_hidden] * (with_hidden is not None),
                                  unselected + (connections[task["schema_name"]] if ok else []))
        if ok:
            # No query of a final task leaves this function.
            row = dict(set=name, structure=task["structure"], kind=kind, verdict=verdict, passes_hidden=with_hidden, rules=rules)
            passed.append(row if name in FINAL else dict(row, detail=detail, correct=task["sql"], wrong=sql))
        row = counts[f"{task['structure']}|{kind}"]
        row[verdict] += 1
        row["missed_with_hidden"] += verdict == "missed" and bool(with_hidden)
        row["caught_without_selection"] += verdict in ("caught", "missed") and not agrees(task, sql, unselected)
    for connection in unselected:
        connection.close()
    return dict(set=name, tasks=len({r[0]["id"] for r in rows}), counts=counts, passed=passed)


def share(rows):
    """The true share caught lies between at_least (every unresolved query is wrong) and at_most (every one is equivalent in the domain)."""
    total = sum(rows, Counter())
    wrong, unresolved = total["caught"] + total["missed"], total["unresolved"]
    return dict(wrong=wrong, caught=total["caught"], missed=total["missed"], missed_with_hidden=total["missed_with_hidden"],
                unresolved=unresolved, equivalent=total["equivalent"],
                at_least=round(total["caught"] / (wrong + unresolved), 4) if wrong + unresolved else None,
                at_most=round(total["caught"] / wrong, 4) if wrong else None,
                without_selection_at_most=round(total["caught_without_selection"] / wrong, 4) if wrong else None)


def merge(parts):
    """Totals. The kinds that the generator never uses stay separate, because they are the fair test of the databases."""
    rows = [(p["set"], *key.split("|"), Counter(c)) for p in parts for key, c in p["counts"].items()]
    used = [r for r in rows if r[2] not in SEPARATE]
    passed = [p for part in parts for p in part["passed"]]
    missed = [p for p in passed if p["verdict"] == "missed"]
    equivalent = Counter((p["structure"], p["kind"], tuple(p["rules"])) for p in passed if p["verdict"] == "equivalent")
    return dict(
        note="Shares of our generated wrong queries, not the error rate of a model. missed_with_hidden covers only sets with hidden databases.",
        tasks={p["set"]: p["tasks"] for p in parts},
        used_by_generator=share([r[3] for r in used]),
        held_out={k: share([r[3] for r in rows if r[2] == k]) for k in SEPARATE},
        held_out_sets={s: {k: share([r[3] for r in rows if r[0] == s and r[2] == k]) for k in SEPARATE} for s in SETS},
        kinds={k: share([r[3] for r in used if r[2] == k]) for k in sorted({r[2] for r in used})},
        structures={k: dict(used_by_generator=share([r[3] for r in used if r[1] == k]),
                            held_out=share([r[3] for r in rows if r[1] == k and r[2] in SEPARATE])) for k in sorted({r[1] for r in rows})},
        missed_counts=[dict(set=s, kind=k, passes_hidden=h, times=n) for (s, k, h), n in sorted(
            Counter((p["set"], p["kind"], str(p["passes_hidden"])) for p in missed).items())],
        missed_practice=[p for p in missed if p["set"] not in FINAL],
        unresolved=[dict(set=s, structure=t, kind=k, times=n) for (s, t, k), n in sorted(
            Counter((p["set"], p["structure"], p["kind"]) for p in passed if p["verdict"] == "unresolved").items())],
        domain=DOMAIN, rules=RULES,
        equivalent=[dict(structure=s, kind=k, rules=r, times=n) for (s, k, r), n in sorted(equivalent.items())])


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
        for connection in sum(databases.values(), []):
            connection.close()
    else:
        sys.exit(__doc__)

"""CPU check of Spider 1.0. Writes counts to spider_check.json and the split to spider_split.json. SPIDER_CHECK.md explains both.

python spider_check.py counts --tokenizer PATH
python spider_check.py rules --evaluator PATH
python spider_check.py suites --evaluator PATH --suites PATH

Dev and test are read by the program, but only counts and lengths leave it.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import types

import spider_data
import spider_sql
from spider_sql import Runner, compare, is_ordered, words

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "spider_check.json"
THREADS = 2
# Row orders of the copies: a multiplier and an offset for the row number. None is the reverse order.
COPIES = dict(reversed=None, mixed1=(2654435761, 12345), mixed2=(1103515245, 77), mixed3=(2246822519, 9), mixed4=(3266489917, 3))
# Same data as a BIRD dev database. The second is european_football_2 there.
IN_BIRD_DEV = ("formula_1", "soccer_1")
HELD_OUT, SUPERVISED = 30, 35
SALT = "spider-split-1"
SHARED = 0.5           # Databases that share this much of the smaller one's columns stay in one part.
LEVELS = ("easy", "medium", "hard", "extra")


def by_database(items, job):
    """job(runner, db_id, items) for every database, on two processes. Returns the results by database."""
    groups = defaultdict(list)
    for x in items:
        groups[x["db_id"]].append(x)
    todo = sorted(groups.items(), key=lambda g: -len(g[1]))

    def worker(k):
        with Runner() as runner:
            return {db: job(runner, db, group) for db, group in todo[k::THREADS]}

    with ThreadPoolExecutor(THREADS) as pool:
        return {db: value for part in pool.map(worker, range(THREADS)) for db, value in part.items()}


# ---- Copies with another row order ----

def make_copy(db_id, kind):
    """The same rows in another order, without keys and indexes. A result that changes depends on something the query leaves open."""
    source, target = spider_data.database(db_id), spider_data.root() / "copies" / kind / f"{db_id}.sqlite"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    partial.unlink(missing_ok=True)
    order = "(rowid * {} + {}) % 4294967296".format(*COPIES[kind]) if COPIES[kind] else "rowid DESC"
    connection = sqlite3.connect(partial.as_uri(), uri=True, isolation_level=None)
    try:
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute("ATTACH ? AS old", (f"{source.resolve().as_uri()}?mode=ro&immutable=1",))
        connection.execute("BEGIN")
        quote = lambda s: '"' + s.replace('"', '""') + '"'
        for (table,) in connection.execute("SELECT name FROM old.sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite@_%' "
                                           "ESCAPE '@' ORDER BY rowid").fetchall():
            columns = connection.execute("SELECT name, type FROM pragma_table_info(?, 'old')", (table,)).fetchall()
            collations = dict(re.findall(r'["`\[]?(\w+)["`\]]?[^,]*?\bCOLLATE\s+(\w+)', connection.execute(
                "SELECT sql FROM old.sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()[0], re.I))
            body = ", ".join(f"{quote(c)} {t}" + (f" COLLATE {collations[c]}" if c in collations else "") for c, t in columns)
            connection.execute(f"CREATE TABLE main.{quote(table)} ({body})")
            connection.execute(f"INSERT INTO main.{quote(table)} SELECT * FROM old.{quote(table)} ORDER BY {order}")
        for (view,) in connection.execute("SELECT sql FROM old.sqlite_master WHERE type = 'view'").fetchall():
            connection.execute(view)
        connection.execute("COMMIT")
    finally:
        connection.close()
    partial.replace(target)
    return target


def count_rows(db_id):
    connection = sqlite3.connect((spider_data.root() / "copies" / "reversed" / f"{db_id}.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        tables = [t for t, in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return sum(connection.execute('SELECT count(*) FROM "' + t.replace('"', '""') + '"').fetchone()[0] for t in tables)
    finally:
        connection.close()


# ---- Correct queries ----

def trivial(result):
    """No rows, or one row that holds only NULL and 0. A query that finds nothing would also be right."""
    return not result.rows or (len(result.rows) == 1 and all(v is None or v == 0 for v in result.rows[0]))


def limit_only(sql):
    """LIMIT without any ORDER BY. The copies find the other open results."""
    found = [w for w, _ in words(sql)]
    return "LIMIT" in found and "ORDER" not in found


def check_gold(runner, db_id, items):
    path, seen, found = spider_data.database(db_id), {}, {}
    copies = [make_copy(db_id, kind) for kind in COPIES]
    for x in items:
        if x["query"] in seen:
            found[x["id"]] = seen[x["query"]]
            continue
        gold = runner.run(path, x["query"])
        flags = dict(status=gold.status, seconds=gold.seconds, rows=len(gold.rows), columns=gold.columns)
        if gold.ok:
            ordered = is_ordered(x["query"])
            others = [runner.run(copy, x["query"]) for copy in copies]
            verdicts = {compare(gold, o, ordered) for o in others}
            flags |= dict(empty=not gold.rows, trivial=trivial(gold), ordered=ordered, open=verdicts != {"same"},
                          copy_failed="failed" in verdicts, only_order=verdicts <= {"same", "order"} and "order" in verdicts,
                          limit="LIMIT" in {w for w, _ in words(x["query"])}, no_order_by=limit_only(x["query"]),
                          exact=all(sorted(map(repr, gold.rows)) == sorted(map(repr, o.rows)) for o in others))
        seen[x["query"]] = found[x["id"]] = flags
    return found


def plain(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def spread(values):
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * len(v)))]
    return dict(median=pick(.5), p95=pick(.95), p99=pick(.99), max=v[-1])


def summary(items, gold, tokens):
    flags = [gold[x["id"]] for x in items]
    same = Counter((x["db_id"], plain(x["question"])) for x in items)
    queries = {(x["db_id"], plain(x["question"])): set() for x in items}
    for x in items:
        queries[x["db_id"], plain(x["question"])].add(" ".join(x["query"].lower().split()))
    bad = Counter(f["status"] for f in flags if f["status"] != "ok")
    count = lambda key: sum(bool(f.get(key)) for f in flags)
    return dict(questions=len(items), databases=len({x["db_id"] for x in items}),
                different_queries=len({(x["db_id"], x["query"]) for x in items}), not_ok=dict(bad), slower_than_1s=sum(f["seconds"] > 1 for f in flags),
                slowest_seconds=round(max(f["seconds"] for f in flags), 1), more_than_100_rows=sum(f["rows"] > 100 for f in flags), most_rows=max(f["rows"] for f in flags),
                empty=count("empty"), empty_null_or_zero=count("trivial"), ordered=count("ordered"),
                open_result=count("open"), open_only_in_order=count("only_order"), open_with_limit=sum(bool(f.get("open") and f["limit"]) for f in flags),
                limit_without_order_by=count("no_order_by"), copy_failed=count("copy_failed"), differs_without_rounding=sum(f["status"] == "ok" and not f["exact"] and not f["open"] for f in flags),
                repeated_questions=sum(n - 1 for n in same.values()), of_these_with_another_query=sum(len(q) - 1 for q in queries.values()),
                difficulty=dict(Counter(level(x["sql"]) for x in items)), schema_and_question_tokens=spread(tokens))


def level(sql):
    """Difficulty as in the official evaluator (test-suite-sql-eval, Apache 2.0), from Spider's parsed query."""
    conditions = [sql["from"]["conds"], sql["where"], sql["having"]]
    units = [u for c in conditions for u in c[::2]]
    first = sum(map(bool, (sql["where"], sql["groupBy"], sql["orderBy"]))) + (sql["limit"] is not None)
    first += max(0, len(sql["from"]["table_units"]) - 1) + sum(c == "or" for part in conditions for c in part[1::2])
    first += sum(u[1] == 9 for u in units)                                                    # LIKE
    nested = sum(isinstance(v, dict) for u in units for v in u[3:5]) + sum(sql[k] is not None for k in ("intersect", "except", "union"))
    aggregate = lambda group: sum(u[0] != 0 for u in group)
    order = [u for v in (sql["orderBy"][1] if sql["orderBy"] else []) for u in v[1:3] if u]
    # The official code counts "having" with its connectors, whose first letter is never 0, and "not" in conditions.
    total = aggregate(sql["select"][1]) + aggregate(sql["where"][::2]) + aggregate(sql["groupBy"]) + aggregate(order) + aggregate(sql["having"])
    other = (total > 1) + (len(sql["select"][1]) > 1) + (len(sql["where"]) > 1) + (len(sql["groupBy"]) > 1)
    if first <= 1 and other == 0 and nested == 0:
        return "easy"
    if nested == 0 and (other <= 2 and first <= 1 or first <= 2 and other < 2):
        return "medium"
    if nested == 0 and (other > 2 and first <= 2 or 2 < first <= 3 and other <= 2) or first <= 1 and other == 0 and nested <= 1:
        return "hard"
    return "extra"


# ---- Split of the training databases ----

def table_columns(runner, db_id):
    return {(table.lower(), column.lower()) for table, column in runner.columns(spider_data.database(db_id))}


def shared(a, b):
    return len(a & b) / min(len(a), len(b))


def families(columns):
    """Groups of databases with the same name up to a number, or with at least half of the smaller one's columns in common."""
    parent = {db: db for db in columns}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    names = sorted(columns)
    for i, a in enumerate(names):
        for b in names[:i]:
            if re.sub(r"_\d+$", "", a) == re.sub(r"_\d+$", "", b) or shared(columns[a], columns[b]) >= SHARED:
                parent[find(a)] = find(b)
    groups = defaultdict(list)
    for db in names:
        groups[find(db)].append(db)
    return sorted(groups.values())


def assign(groups):
    """Families in the order of a hash fill held_out, then supervised, to an exact number. The rest is for RL."""
    order = sorted(groups, key=lambda g: hashlib.sha256(f"{SALT}:{g[0]}".encode()).hexdigest())
    parts = {"held_out": [], "supervised": [], "rl": []}
    for part, size in (("held_out", HELD_OUT), ("supervised", SUPERVISED)):
        for group in list(order):
            if len(parts[part]) + len(group) <= size:
                parts[part] += group
                order.remove(group)
    parts["rl"] = [db for group in order for db in group]
    return {part: sorted(dbs) for part, dbs in parts.items()}


def exclusions(items, gold, closed_questions):
    """Reasons for each item that no part may use. They come from the data alone and were fixed before any model was scored."""
    reasons, first = defaultdict(list), {}
    for x in items:
        flags, key = gold[x["id"]], (x["db_id"], plain(x["question"]))
        tests = dict(in_bird_dev=x["db_id"] in IN_BIRD_DEV, not_ok=flags["status"] != "ok", empty_null_or_zero=flags.get("trivial"),
                     open_result=flags.get("open"), repeated_question=key in first, question_in_dev_or_test=plain(x["question"]) in closed_questions)
        first.setdefault(key, x["id"])
        for reason, hit in tests.items():
            if hit:
                reasons[x["id"]].append(reason)
    return dict(reasons)


# ---- Comparison with the official rule ----

TOKEN = re.compile(r"""'(?:[^']|'')*'|"[^"]*"|\w+|\s+|<=|>=|!=|<>|.""", re.S)


def variants(sql):
    """Simple changes to a correct query by kind. The first group keeps the meaning, most others break it."""
    t = TOKEN.findall(sql.rstrip("; \n"))
    up, depth, levels = [x.upper() for x in t], 0, []
    for x in t:
        depth += (x == "(") - (x == ")")
        levels.append(depth)
    at = lambda *names: [i for i, x in enumerate(up) if x in names and levels[i] == 0]
    after = lambda i, *names: min([j for j in at(*names) if j > i], default=len(t))
    swap = lambda changes: "".join(changes.get(i, x) for i, x in enumerate(t))
    found, sets = {}, ("INTERSECT", "UNION", "EXCEPT")
    start, end = at("SELECT")[0] + 1, at("FROM")[0]
    lead = next((i for i in at("DISTINCT") if i < end), None)
    commas = [i for i in at(",") if i < end]
    begin = start if lead is None else lead + 1
    plain_from = not at(*sets)
    if commas and plain_from:
        edges = [begin - 1, *commas, end]
        columns = ["".join(t[a + 1:b]).strip() for a, b in zip(edges, edges[1:])]
        found["keeps: columns reversed"] = "".join(t[:begin]) + " " + ", ".join(columns[::-1]) + " " + "".join(t[end:])
    if plain_from:
        found["keeps: count as float"] = re.sub(r"(?i)count\s*\(\s*\*\s*\)", "(count(*) * 1.0)", "".join(t[:end])) + "".join(t[end:])
        found["extra column"] = "".join(t[:end]) + ", 1 " + "".join(t[end:])
    if lead is not None:
        found["DISTINCT removed"] = swap({lead: ""})
    else:
        found["DISTINCT added"] = "".join(t[:start]) + " DISTINCT" + "".join(t[start:])
    for keyword, stops in (("WHERE", ("GROUP", "ORDER", "LIMIT", *sets)), ("HAVING", ("ORDER", "LIMIT", *sets)), ("ORDER", ("LIMIT", *sets)), ("LIMIT", sets)):
        if at(keyword):
            i = at(keyword)[0]
            found[f"{keyword} removed"] = "".join(t[:i] + t[after(i, *stops):])
    if at("ORDER"):
        i = at("ORDER")[0]
        stop = after(i, "LIMIT", *sets)
        turned = [j for j in range(i, stop) if up[j] in ("ASC", "DESC")]
        found["sort direction"] = swap({j: "ASC" if up[j] == "DESC" else "DESC" for j in turned}) if turned else "".join(t[:stop]).rstrip() + " DESC " + "".join(t[stop:])
    numbers = [i for i, x in enumerate(t) if x.isdigit()]
    if numbers:
        found["number + 1"] = swap({numbers[-1]: str(int(t[numbers[-1]]) + 1)})
    signs = {"=": "!=", "!=": "=", ">": ">=", ">=": ">", "<": "<=", "<=": "<"}
    where = [i for i, x in enumerate(t) if x in signs and any(up[j] == "WHERE" for j in range(i))]
    if where:
        found["comparison sign"] = swap({where[-1]: signs[t[where[-1]]]})
    aggregates = {"MAX": "MIN", "MIN": "MAX", "SUM": "AVG", "AVG": "SUM"}
    if any(x in aggregates for x in up):
        found["other aggregate"] = swap({i: aggregates[x] for i, x in enumerate(up) if x in aggregates})
    strings = {i: x.lower() for i, x in enumerate(t) if x[:1] in "'\"" and x != x.lower()}
    if strings:
        found["text in lower case"] = swap(strings)
    found["no rows"] = "SELECT 1 WHERE 0"
    return {k: v for k, v in found.items() if v != sql}


def official(evaluator):
    """The official functions, unchanged. Only comparison and text functions are used, never its database access, which can write."""
    sys.path.insert(0, str(evaluator))
    sys.modules.setdefault("tqdm", types.ModuleType("tqdm"))
    from exec_eval import postprocess, replace_cur_year, result_eq
    from parse import remove_distinct
    return types.SimpleNamespace(clean=lambda q: replace_cur_year(postprocess(q)), equal=result_eq, remove_distinct=remove_distinct)


class Remember:
    """Runs each query on each database once."""

    def __init__(self, runner):
        self.runner, self.known = runner, {}

    def run(self, path, sql):
        if (path, sql) not in self.known:
            self.known[path, sql] = self.runner.run(path, sql)
        return self.known[path, sql]


def official_verdict(rule, runner, path, gold_sql, sql, keep_distinct):
    a, b = rule.clean(gold_sql), rule.clean(sql)
    if not keep_distinct:
        a, b = rule.remove_distinct(a), rule.remove_distinct(b)
    gold, answer = runner.run(path, a), runner.run(path, b)
    return answer.ok and rule.equal(list(gold.rows), list(answer.rows), order_matters="order by" in a.lower())


def compare_rules(items, rule, suites=None):
    """For each kind of change: tried, accepted by us, by the official default rule, and by the official rule with DISTINCT kept."""
    def job(process, db_id, group):
        path, table, notes = spider_data.database(db_id), defaultdict(Counter), Counter()
        more = sorted((suites / db_id).glob("*.sqlite")) if suites else []
        for x in group:
            runner = Remember(process)
            gold = runner.run(path, x["query"])
            if not gold.ok:
                continue
            ordered = is_ordered(x["query"])
            for kind, sql in {"itself": x["query"], **variants(x["query"])}.items():
                answer = runner.run(path, sql)
                verdict = compare(gold, answer, ordered)
                ours = verdict == "same"
                default, distinct = (official_verdict(rule, runner, path, x["query"], sql, keep) for keep in (False, True))
                row = Counter(tried=1, ours=ours, official=default, official_keep_distinct=distinct)
                if ours != distinct:
                    why = ("ours only: " if ours else "official only: ") + (
                        "ORDER BY only inside brackets" if ours and not ordered and "order by" in x["query"].lower()
                        else "both empty, other column count" if verdict == "columns" and not gold.rows else verdict)
                    notes[why] += 1
                if suites and ours and kind != "itself":                # Do more databases of the official test suite still accept it?
                    row["ours_all_databases"] = all(accept(runner, p, x["query"], sql, ordered) for p in more)
                table[kind] += row
        return table, notes

    table, notes = defaultdict(Counter), Counter()
    for part, more_notes in by_database(items, job).values():
        notes += more_notes
        for kind, row in part.items():
            table[kind].update(row)
    return dict(kinds={k: dict(v) for k, v in sorted(table.items())}, disagreements_with_distinct_kept=dict(notes))


def accept(runner, path, gold_sql, sql, ordered):
    gold = runner.run(path, gold_sql)
    return not gold.ok or compare(gold, runner.run(path, sql), ordered) == "same"


# ---- Main ----

def low_priority():
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)       # Below normal. Workers inherit it.
        kernel.SetProcessAffinityMask(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.c_size_t(0b11))
    else:
        os.nice(10)


def save(new):
    """Replace the given entries of the result file."""
    old = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    RESULTS.write_text(json.dumps(old | new, indent=1) + "\n", encoding="utf-8", newline="\n")


def count_everything(tokenizer_path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    items = {s: spider_data.load(s, final_evaluation=True) for s in spider_data.FILES}
    everything = [x for group in items.values() for x in group]
    gold = {k: v for part in by_database(everything, check_gold).values() for k, v in part.items()}
    with Runner() as runner:
        schemas = {db: runner.schema(spider_data.database(db)) for db in sorted({x["db_id"] for x in everything})}
        columns = {db: table_columns(runner, db) for db in schemas}
    with Runner(spider_sql.FINAL_ROWS) as runner:
        too_long = {s: [x for x in items[s] if gold[x["id"]]["status"] != "ok"] for s in spider_data.CLOSED}
        final = {s: sum(not runner.run(spider_data.database(x["db_id"]), x["query"]).ok for x in group) for s, group in too_long.items()}
    lengths = {}
    for split, group in items.items():
        lengths[split] = [len(e) for e in tokenizer([schemas[x["db_id"]] + "\n\n" + x["question"] for x in group])["input_ids"]]
    names = {s: {x["db_id"] for x in group} for s, group in items.items()}
    questions = {s: {plain(x["question"]) for x in group} for s, group in items.items()}
    train = items["train"]

    reasons = exclusions(train, gold, questions["dev"] | questions["test"])
    usable = {x["db_id"] for x in train if x["id"] not in reasons}
    groups = families({db: columns[db] for db in usable})
    chosen = assign(groups)
    by_reason = defaultdict(list)
    for x in train:
        for reason in reasons.get(x["id"], ()):
            by_reason[reason].append(int(x["id"].split("-")[1]))
    split = dict(source_sha256=spider_data.ZIP_SHA256, license="CC BY-SA 4.0", salt=SALT, parts={},
                 excluded=dict(by_reason))
    part_counts = {}
    for part, dbs in chosen.items():
        of_part = [x for db in dbs for x in train if x["db_id"] == db]
        kept = [x for x in of_part if x["id"] not in reasons]
        ids = {db: [int(x["id"].split("-")[1]) for x in kept if x["db_id"] == db] for db in dbs}
        split["parts"][part] = dict(sha256=spider_data.items_hash(kept), databases=ids)
        size = Counter(level(x["sql"]) for x in kept)
        part_counts[part] = dict(databases=len(dbs), questions_before=len(of_part), questions=len(kept),
                                 different_queries=len({(x["db_id"], x["query"]) for x in kept}), difficulty={k: size[k] for k in LEVELS},
                                 percent={k: round(100 * size[k] / len(kept)) for k in LEVELS})
    text = json.dumps(split, indent=1)
    text = re.sub(r"\[[^\[\]{}]*\]", lambda m: " ".join(m[0].split()), text)
    spider_data.SPLIT.write_text(text + "\n", encoding="utf-8", newline="\n")

    rows = {db: count_rows(db) for db in columns}
    save(dict(
        source=dict(sha256=spider_data.ZIP_SHA256, sqlite=sqlite3.sqlite_version, python=sys.version.split()[0]),
        limits=dict(spider_sql.CONFIG, memory_mb=spider_sql.MEMORY_MB),
        final_scoring=dict(max_rows=spider_sql.FINAL_ROWS, correct_queries_not_ok=final),
        splits={s: summary(group, gold, lengths[s]) for s, group in items.items()},
        databases_without_rows={s: sum(rows[db] == 0 for db in names[s]) for s in names},
        median_rows_per_database={s: spread([rows[db] for db in names[s]])["median"] for s in names},
        shared_databases={f"{a} and {b}": len(names[a] & names[b]) for a in names for b in names if a < b},
        questions_also_in_dev_or_test={s: sum(plain(x["question"]) in questions["dev"] | questions["test"] for x in items[s]) for s in ("train", "others")},
        databases_half_shared_with_train={s: sum(any(shared(columns[a], columns[b]) >= SHARED for b in names["train"]) for a in names[s]) for s in ("dev", "test")},
        excluded=dict(questions=len(reasons), by_reason={k: len(v) for k, v in by_reason.items()},
                      databases_without_usable_questions=len(names["train"] - usable)),
        parts=part_counts, families_with_several_databases=sum(len(g) > 1 for g in groups), largest_family=max(map(len, groups))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("counts", "rules", "suites"))
    parser.add_argument("--tokenizer", help="Folder with the tokenizer of Qwen3.5-2B-Base")
    parser.add_argument("--evaluator", type=Path, help="Folder with exec_eval.py and parse.py of test-suite-sql-eval")
    parser.add_argument("--suites", type=Path, help="Folder with the official test-suite databases, one folder each")
    parser.add_argument("--sample", type=int, default=1000, help="Different training queries for the comparison of rules")
    args = parser.parse_args()
    low_priority()
    if args.stage == "counts":
        return count_everything(args.tokenizer)
    split = "train" if args.stage == "rules" else "dev"
    different = {(x["db_id"], x["query"]): x for x in spider_data.load(split, final_evaluation=True)}.values()
    sample = sorted(different, key=lambda x: hashlib.sha256(x["id"].encode()).hexdigest())
    if split == "train":
        save(dict(rules_on_train=compare_rules(sample[:args.sample], official(args.evaluator))))
    else:
        save(dict(rules_on_dev=compare_rules(sample, official(args.evaluator), args.suites)))


if __name__ == "__main__":
    main()

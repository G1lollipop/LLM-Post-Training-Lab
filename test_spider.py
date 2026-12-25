"""Spider runner, comparison, loader and split. Uses tiny databases made here, never the download."""
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import spider_check
import spider_data
import spider_sql
from spider_sql import Result, Runner, compare, is_ordered

SCHEMA = """CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INT, "home town" TEXT);
CREATE TABLE song (id INTEGER, singer INTEGER, title TEXT, sales REAL, FOREIGN KEY (singer) REFERENCES singer (id));
INSERT INTO singer VALUES (1, 'Ann', 30, 'Oslo'), (2, 'Bo', 30, 'Rome'), (3, 'Cy', 41, NULL);
INSERT INTO song VALUES (1, 1, 'A', 0.1), (2, 1, 'B', 0.2), (3, 2, 'C', 5);"""


def make(path, script=SCHEMA):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript(script)
    connection.close()
    return path


def table(*rows, columns=None):
    return Result("ok", columns if columns is not None else len(rows[0]), tuple(rows))


def slow_compare(gold, answer, ordered):
    """The same rule by trying every column order."""
    a = [tuple(map(spider_sql.cell, r)) for r in gold.rows]
    for order in itertools.permutations(range(gold.columns)):
        b = [tuple(spider_sql.cell(r[i]) for i in order) for r in answer.rows]
        if a == b or not ordered and Counter(a) == Counter(b):
            return True
    return False


class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = make(Path(cls.folder.name) / "a b" / "x.sqlite")
        cls.runner = Runner()
        cls.addClassCleanup(cls.runner.close)

    def run_sql(self, sql):
        return self.runner.run(self.path, sql)

    def test_rows_and_types(self):
        result = self.run_sql("SELECT id, name, \"home town\", 1.5, x'00ff', 9223372036854775807 FROM singer WHERE id = 3;")
        self.assertEqual(result.rows, ((3, "Cy", None, 1.5, b"\x00\xff", 9223372036854775807),))
        self.assertEqual((result.status, result.columns), ("ok", 6))
        self.assertEqual(self.run_sql("SELECT id, name FROM singer WHERE 0").columns, 2)

    def test_nothing_can_be_written_or_reached(self):
        before = hashlib.sha256(self.path.read_bytes()).digest()
        other = self.path.with_name("new.sqlite")
        for sql in ("DROP TABLE singer", "DELETE FROM singer", "INSERT INTO singer VALUES (9, 'X', 1, '')", "CREATE TEMP TABLE t (x)",
                    "WITH a AS (SELECT 1) DELETE FROM singer", f"ATTACH '{other}' AS o", "PRAGMA query_only = OFF", f"VACUUM INTO '{other}'",
                    "SELECT load_extension('x')", "SELECT writefile('x', 'y')", "SELECT readfile('x')", "SELECT * FROM pragma_database_list",
                    "SELECT 1; DROP TABLE singer", "BEGIN", "EXPLAIN SELECT 1", "SELECT * FROM other.singer"):
            with self.subTest(sql=sql):
                self.assertFalse(self.run_sql(sql).ok)
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).digest(), before)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["x.sqlite"])

    def test_malformed_input_never_stops_the_runner(self):
        generator = random.Random(7)
        pieces = ["SELECT", "FROM", "singer", "name", "(", ")", "'", '"', ";", "--", "/*", "*", ",", "\0", "\ud800", "é", "\n", "1e999", "WITH",
                  "ORDER BY", "UNION", "count(", "[", "`", "NULL", "-", "9" * 40, "\x1b", "LIMIT -1", "CASE", " ", " "]
        for _ in range(400):
            sql = " ".join(generator.choices(pieces, k=generator.randint(0, 12)))
            self.assertIsInstance(self.run_sql(sql), Result)
        for sql in ("", " ", "(" * 3000, "SELECT " + "(" * 1500 + "1", "x" * 10 ** 6, "SELECT " + "-" * 3000 + "1"):
            self.assertFalse(self.run_sql(sql).ok)
        with self.assertRaises(TypeError):
            self.run_sql(None)
        self.assertEqual(self.run_sql("SELECT 1").rows, ((1,),))

    def test_limits(self):
        count = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c{}) SELECT {} FROM c"
        self.assertEqual(self.run_sql(count.format(" WHERE x < 10000", "x")).status, "ok")
        self.assertEqual(self.run_sql(count.format(" WHERE x < 10001", "x")).status, "result_too_large")
        self.assertEqual(self.run_sql(count.format("", "x, hex(x) || '" + "a" * 3000 + "'")).status, "result_too_large")
        self.assertEqual(self.run_sql(count.format("", "count(*)")).status, "timeout")

    def test_another_row_limit(self):
        with Runner(max_rows=2) as runner:
            self.assertTrue(runner.run(self.path, "SELECT id FROM singer LIMIT 2").ok)
            self.assertEqual(runner.run(self.path, "SELECT id FROM singer").status, "result_too_large")
        self.assertGreater(spider_sql.FINAL_ROWS, 20_662)                           # The longest correct result of dev and test.

    def test_a_killed_process_is_replaced(self):
        with patch.object(spider_sql, "SECONDS", 0.2), patch.object(spider_sql, "GRACE", 0):
            result = self.run_sql("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c")
        self.assertEqual(result.status, "killed")
        self.assertTrue(self.run_sql("SELECT 1").ok)

    def test_a_bad_database_is_an_error_not_an_answer(self):
        junk = self.path.with_name("junk.sqlite")
        junk.write_bytes(b"not a database" * 100)
        self.addCleanup(junk.unlink)
        for path in (junk, self.path.with_name("missing.sqlite")):
            with self.assertRaises(RuntimeError):
                self.runner.run(path, "SELECT 1")
        self.assertFalse(self.path.with_name("missing.sqlite").exists())

    def test_text_that_is_not_utf8(self):
        path = make(Path(self.folder.name) / "raw" / "raw.sqlite", "CREATE TABLE t (x TEXT); INSERT INTO t VALUES (CAST(x'41ff' AS TEXT));")
        self.assertEqual(self.runner.run(path, "SELECT x FROM t").rows, (("A\ufffd",),))

    def test_schema(self):
        self.assertEqual(self.runner.schema(self.path).splitlines(), [
            'CREATE TABLE singer (id INTEGER, name TEXT, age INT, "home town" TEXT, PRIMARY KEY (id));',
            "CREATE TABLE song (id INTEGER, singer INTEGER, title TEXT, sales REAL, FOREIGN KEY (singer) REFERENCES singer (id));"])


    def test_columns(self):
        path = make(Path(self.folder.name) / "keys" / "keys.sqlite", """CREATE TABLE "a b" ("x, y" DECIMAL(10, 2), B INT, c, PRIMARY KEY (B, c));
            CREATE TABLE k (b INT, c INT, FOREIGN KEY (b, c) REFERENCES "a b" (B, c));""")
        expected = {("a b", "x, y"), ("a b", "b"), ("a b", "c"), ("k", "b"), ("k", "c")}
        with patch.object(spider_data, "database", return_value=path):
            self.assertEqual(spider_check.table_columns(self.runner, "keys"), expected)


class LayerTest(unittest.TestCase):
    """Each read-only layer alone, with the others switched off."""
    WRITE = "INSERT INTO singer VALUES (9, 'X', 1, '')"

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = make(Path(folder.name) / "x.sqlite")

    def open(self, connection):
        self.addCleanup(connection.close)
        return connection

    def plain(self):
        return self.open(sqlite3.connect(self.path, isolation_level=None))

    def test_without_any_layer_the_write_works(self):
        self.plain().execute(self.WRITE)

    def test_text_check(self):
        config = spider_sql.verifier.VerifierConfig(**spider_sql.CONFIG)
        with patch.object(spider_sql, "connect", side_effect=AssertionError("opened")):
            for sql in (self.WRITE, "DROP TABLE singer", "ATTACH 'x' AS y", "PRAGMA query_only = OFF"):
                self.assertEqual(spider_sql.execute(self.path, sql, config)["status"], "forbidden_statement")
            self.assertEqual(spider_sql.execute(self.path, "SELECT 1; " + self.WRITE, config)["status"], "multiple_statements")

    def test_file_is_opened_read_only(self):
        connection = self.open(spider_sql.connect(self.path))
        connection.execute("PRAGMA query_only = OFF")
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            connection.execute(self.WRITE)

    def test_no_journal_files_are_made(self):
        connection = sqlite3.connect(self.path)
        connection.execute("PRAGMA journal_mode = WAL")
        connection.close()
        self.open(spider_sql.connect(self.path)).execute("SELECT * FROM singer").fetchall()
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["x.sqlite"])

    def test_query_only(self):
        with patch.object(spider_sql.sqlite3, "connect", return_value=self.plain()):
            connection = spider_sql.connect(self.path)                              # The file itself is writable here.
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            connection.execute(self.WRITE)

    def test_action_filter(self):
        connection = self.plain()
        spider_sql.lock(connection, spider_sql.verifier.VerifierConfig(**spider_sql.CONFIG))
        for sql in (self.WRITE, "DROP TABLE singer", "ATTACH ':memory:' AS y", "PRAGMA query_only = OFF", "SELECT load_extension('x')"):
            with self.subTest(sql=sql), self.assertRaisesRegex(sqlite3.DatabaseError, "not authorized"):
                connection.execute(sql)
        self.assertEqual(connection.execute("SELECT count(*) FROM singer").fetchone(), (3,))


class CompareTest(unittest.TestCase):
    def check(self, gold, answer, expected, ordered=False):
        self.assertEqual(compare(gold, answer, ordered), expected)

    def test_rules(self):
        self.check(table((1,), (2,)), table((2,), (1,)), "same")
        self.check(table((1,), (2,)), table((2,), (1,)), "order", ordered=True)
        self.check(table((1,), (1,)), table((1,)), "rows")
        self.check(table((1,), (1,), (2,)), table((1,), (2,), (2,)), "values")
        self.check(table((1, "a")), table(("a", 1)), "same")
        self.check(table((1, 2), (2, 1)), table((1, 1), (2, 2)), "values")         # Each column alone has the right values.
        self.check(table((1, 2), (3, 4)), table((2, 1), (3, 4)), "values")         # One column order for all rows.
        self.check(table((1,)), table((1, 1)), "columns")
        self.check(table(columns=1), table(columns=2), "columns")
        self.check(table(columns=1), table(columns=1), "same")
        self.check(table((1,)), Result("timeout"), "failed")
        with self.assertRaises(ValueError):
            compare(Result("timeout"), table((1,)), False)

    def test_values(self):
        same = [(1, 1.0), (0.1 + 0.2, 0.3), (0.0, -0.0), (3, 2.9999999999999996), (None, None), (float("inf"), float("inf")), (2 ** 60, 2.0 ** 60)]
        different = [(None, 0), (None, ""), ("1", 1), ("a", "A"), ("a", "a "), (b"a", "a"), (0.1, 0.1001), (2 ** 60, 2 ** 60 + 1),
                     (1e12 + 0.5, 10 ** 12), (float("inf"), float("-inf")), (1, 1.00000000001)]
        for pairs, expected in ((same, "same"), (different, "values")):
            for a, b in pairs:
                with self.subTest(a=a, b=b):
                    self.check(table((a,)), table((b,)), expected)
                    self.check(table((b,)), table((a,)), expected)

    def test_random_tables_against_the_slow_rule(self):
        generator = random.Random(3)
        seen = Counter()
        for _ in range(3000):
            columns, count, ordered = generator.randint(1, 4), generator.randint(1, 4), generator.random() < .5
            value = lambda: generator.choice([0, 1, 1.0, "1", None, "a"])
            gold = table(*[tuple(value() for _ in range(columns)) for _ in range(count)])
            order = generator.sample(range(columns), columns)
            rows = [[row[i] for i in order] for row in gold.rows]
            if generator.random() < .5:
                generator.shuffle(rows)
            if generator.random() < .5:
                rows[generator.randrange(count)][generator.randrange(columns)] = value()
            answer = table(*map(tuple, rows))
            verdict = compare(gold, answer, ordered)
            self.assertEqual(verdict == "same", slow_compare(gold, answer, ordered), (gold.rows, answer.rows, ordered))
            seen[verdict] += 1
        self.assertGreater(min(seen["same"], seen["values"], seen["order"]), 100)

    def test_duplicates_count_when_each_column_agrees(self):
        gold = table((0, 0), (0, 0), (1, 1), (1, 1), (0, 1), (1, 0))
        wrong = table((0, 0), (1, 1), (0, 1), (0, 1), (1, 0), (1, 0))                # The same columns and the same set of rows.
        for ordered in (False, True):
            self.check(gold, wrong, "values", ordered)
        # The last check of the search must also count duplicates, without the numbers from _refine.
        nothing = lambda left, right: ([0] * 6, [0] * 6, [0] * 2, [0] * 2)
        with patch.object(spider_sql, "_refine", nothing):
            self.check(gold, wrong, "values")

    def test_many_columns_with_equal_contents(self):
        generator = random.Random(1)
        for columns, count in ((10, 10), (14, 10), (20, 20), (10, 40)) * 10:
            base = [i % 2 for i in range(count)]
            gold = table(*zip(*[generator.sample(base, count) for _ in range(columns)]))
            order = generator.sample(range(columns), columns)
            rows = [tuple(row[i] for i in order) for row in gold.rows]
            self.check(gold, table(*rows), "same", ordered=True)
            self.check(gold, table(*generator.sample(rows, count)), "same")

    def test_an_unfinished_search_is_reported(self):
        # Two Latin squares: every row and column looks alike, so only the search can tell them apart.
        a = table(*[tuple((i + j) % 8 for j in range(8)) for i in range(8)])
        b = table(*[tuple(i ^ j for j in range(8)) for i in range(8)])
        with patch.object(spider_sql, "MAX_STEPS", 5):
            for ordered in (False, True):
                self.check(a, b, "undecided", ordered)
        with patch.object(spider_sql, "MAX_STEPS", 10 ** 6):
            for ordered in (False, True):
                self.check(a, b, "values", ordered)
                self.check(a, table(*a.rows[::-1]), "order" if ordered else "same", ordered)
        same = [[i % 2 for i in range(200)] for _ in range(12)]
        self.check(table(*zip(*same)), table(*reversed(list(zip(*same)))), "same")

    def test_order_counts_only_outside_brackets(self):
        self.assertTrue(is_ordered("SELECT a FROM t ORDER  BY a"))
        self.assertTrue(is_ordered("SELECT a FROM t order by (SELECT 1)"))
        for sql in ("SELECT a FROM (SELECT a FROM t ORDER BY a)", "SELECT 'order by' FROM t", "SELECT a FROM t -- ORDER BY a", 'SELECT "order by" FROM t'):
            self.assertFalse(is_ordered(sql))


class DataTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = patch.dict(os.environ, SPIDER_DIR=str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def archive(self):
        database = make(self.root / "source.sqlite").read_bytes()
        item = dict(db_id="music", question=" How many? ", query="SELECT count(*) FROM singer", sql={}, query_toks=[])
        path = self.root / "a.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name in spider_data.FILES.values():
                z.writestr(f"spider_data/{name}", json.dumps([item, dict(item, question="Why?")]))
            z.writestr("spider_data/test_database/music/music.sqlite", database)
            z.writestr("spider_data/test_database/music/evil.py", "raise SystemExit")
            z.writestr("spider_data/test_database/../../evil.sqlite", database)
            z.writestr("__MACOSX/spider_data/test_database/music/music.sqlite", b"x")
        return path, spider_data.file_hash(path)

    def test_prepare_and_load(self):
        path, digest = self.archive()
        with self.assertRaises(ValueError):
            spider_data.prepare(path)                                              # Not the pinned release.
        self.assertEqual(spider_data.prepare(path, digest), 1)
        files = sorted(p.relative_to(self.root / "data").as_posix() for p in (self.root / "data").rglob("*") if p.is_file())
        self.assertEqual(files, sorted([*spider_data.FILES.values(), "database/music.sqlite"]))
        items = spider_data.load("train")
        self.assertEqual([(x["id"], x["question"]) for x in items], [("train-0000", "How many?"), ("train-0001", "Why?")])
        for split in spider_data.CLOSED:
            with self.assertRaises(PermissionError):
                spider_data.load(split)
            self.assertEqual(len(spider_data.load(split, final_evaluation=True)), 2)
        with self.assertRaises(ValueError):
            spider_data.database("../x")

    def test_prepare_suites(self):
        spider_data.prepare(*self.archive())
        path = self.root / "s.zip"
        with zipfile.ZipFile(path, "w") as z:
            for name in ("music/music.sqlite", "music/musicv1.sqlite", "music/run.py", "other/other.sqlite", "music/../../x.sqlite"):
                z.writestr("database/" + name, b"x")
        with self.assertRaises(ValueError):
            spider_data.prepare_suites(path)
        self.assertEqual(spider_data.prepare_suites(path, spider_data.file_hash(path)), 2)
        self.assertEqual(sorted(p.name for p in (self.root / "suites").rglob("*.*")), ["music.sqlite", "musicv1.sqlite"])

    def test_a_part_must_match_its_hash(self):
        path, digest = self.archive()
        spider_data.prepare(path, digest)
        saved = self.root / "split.json"
        good = spider_data.items_hash(spider_data.load("train")[1:])
        with patch.object(spider_data, "SPLIT", saved):
            saved.write_text(json.dumps(dict(parts=dict(rl=dict(sha256=good, databases=dict(music=[1]))))))
            self.assertEqual([x["id"] for x in spider_data.load_part("rl")], ["train-0001"])
            saved.write_text(json.dumps(dict(parts=dict(rl=dict(sha256=good, databases=dict(music=[0]))))))
            with self.assertRaises(ValueError):
                spider_data.load_part("rl")

    def test_open_results_are_found(self):
        make(spider_data.database("music"))
        queries = dict(tie="SELECT name FROM singer ORDER BY age", limit="SELECT name FROM singer ORDER BY age LIMIT 1", first="SELECT name FROM singer LIMIT 1",
                       full="SELECT name FROM singer ORDER BY age, name", bag="SELECT name FROM singer", total="SELECT sum(sales) FROM song",
                       empty="SELECT name FROM singer WHERE age = 1", zero="SELECT count(*) FROM singer WHERE age = 1", broken="SELECT x FROM singer")
        with Runner() as runner:
            found = spider_check.check_gold(runner, "music", [dict(id=k, db_id="music", query=v) for k, v in queries.items()])
        self.assertEqual({k for k, v in found.items() if v.get("open")}, {"tie", "limit", "first"})
        self.assertEqual({k for k, v in found.items() if v.get("only_order")}, {"tie"})
        self.assertEqual({k for k, v in found.items() if v.get("trivial")}, {"empty", "zero"})
        self.assertEqual({k for k, v in found.items() if v.get("no_order_by")}, {"first"})
        self.assertEqual(found["broken"]["status"], "missing_schema")


class SplitTest(unittest.TestCase):
    def test_families_stay_together(self):
        columns = {"a_1": {1, 2}, "a_2": {3, 4}, "b": {4, 5}, "c": {6, 7, 8}, "d": {8, 9, 10}}
        self.assertEqual(spider_check.families(columns), [["a_1", "a_2", "b"], ["c"], ["d"]])

    def test_assign_fills_exact_sizes_and_keeps_families(self):
        groups = [[f"g{i}_{k}" for k in range(1 + i % 4)] for i in range(40)]
        parts = spider_check.assign(groups)
        self.assertEqual((len(parts["held_out"]), len(parts["supervised"])), (spider_check.HELD_OUT, spider_check.SUPERVISED))
        self.assertEqual(sorted(db for part in parts.values() for db in part), sorted(db for g in groups for db in g))
        for group in groups:
            self.assertEqual(sum(bool(set(group) & set(part)) for part in parts.values()), 1)
        self.assertEqual(spider_check.assign(groups[::-1]), parts)

    def test_each_exclusion_reason(self):
        fine = dict(status="ok", trivial=False, open=False)
        rows = [("a", "db", "Keep me?", fine), ("b", "formula_1", "One?", fine), ("c", "soccer_1", "Two?", fine), ("d", "db", "Three?", dict(status="timeout")),
                ("e", "db", "Four?", dict(fine, trivial=True)), ("f", "db", "Five?", dict(fine, open=True)), ("g", "db", "keep  ME", fine),
                ("h", "db", "In test?", fine), ("i", "other", "Keep me?", fine), ("j", "formula_1", "Six?", dict(fine, open=True))]
        items = [dict(id=i, db_id=db, question=q) for i, db, q, _ in rows]
        self.assertEqual(spider_check.exclusions(items, {i: flags for i, _, _, flags in rows}, {"in test"}), dict(
            b=["in_bird_dev"], c=["in_bird_dev"], d=["not_ok"], e=["empty_null_or_zero"], f=["open_result"], g=["repeated_question"],
            h=["question_in_dev_or_test"], j=["in_bird_dev", "open_result"]))

    def test_saved_split(self):
        saved = json.loads(spider_data.SPLIT.read_text(encoding="utf-8"))
        parts = saved["parts"]
        self.assertEqual({k: len(v["databases"]) for k, v in parts.items() if k != "rl"},
                         dict(held_out=spider_check.HELD_OUT, supervised=spider_check.SUPERVISED))
        names = [db for part in parts.values() for db in part["databases"]]
        ids = [i for part in parts.values() for group in part["databases"].values() for i in group]
        excluded = {i for group in saved["excluded"].values() for i in group}
        self.assertEqual((len(names), len(ids)), (len(set(names)), len(set(ids))))
        self.assertFalse(set(names) & set(spider_check.IN_BIRD_DEV))
        self.assertFalse(set(ids) & excluded)
        self.assertEqual(set(ids) | excluded, set(range(7000)))
        self.assertEqual(saved["source_sha256"], spider_data.ZIP_SHA256)

    def test_variants(self):
        found = spider_check.variants("SELECT name , age FROM singer WHERE age > 30 AND name = 'Bo' ORDER BY age DESC LIMIT 3")
        self.assertEqual(found["LIMIT removed"], "SELECT name , age FROM singer WHERE age > 30 AND name = 'Bo' ORDER BY age DESC ")
        self.assertEqual(found["WHERE removed"], "SELECT name , age FROM singer ORDER BY age DESC LIMIT 3")
        self.assertEqual(found["keeps: columns reversed"].split(), "SELECT age, name FROM singer WHERE age > 30 AND name = 'Bo' ORDER BY age DESC LIMIT 3".split())
        self.assertIn("ORDER BY age ASC", found["sort direction"])
        self.assertIn("LIMIT 4", found["number + 1"])
        self.assertIn("name != 'Bo'", found["comparison sign"])
        self.assertIn("'bo'", found["text in lower case"])


if __name__ == "__main__":
    unittest.main()

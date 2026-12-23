"""Unit tests for the read-only SQLite execution verifier."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import unittest

import sql_verifier
from sql_verifier import (
    DatabaseSpec,
    VerifierConfig,
    load_test_cases,
    run_test_suite,
    validate_sql,
    verify_sql,
    verify_sql_on_db,
)


SHOP_SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    amount REAL,
    status TEXT
);
"""

SHOP_SEED_1 = """
INSERT INTO customers VALUES (1, 'Alice', 'NYC'), (2, 'Bob', 'LA'), (3, 'Cara', NULL);
INSERT INTO orders VALUES
    (10, 1, 25.5, 'paid'),
    (11, 1, 10.0, 'paid'),
    (12, 2, 15.0, 'pending'),
    (13, 1, 5.0, 'cancelled');
"""

SHOP_SEED_2 = """
INSERT INTO customers VALUES (1, 'Dan', 'SF'), (2, 'Eve', 'SF'), (3, 'Finn', 'NYC');
INSERT INTO orders VALUES
    (20, 1, 40.0, 'paid'),
    (21, 2, 40.0, 'paid'),
    (22, 3, 0.0, 'paid');
"""


class EquivalentRewriteTests(unittest.TestCase):
    def setUp(self):
        self.dbs = [
            DatabaseSpec("shop_1", SHOP_SCHEMA, SHOP_SEED_1),
            DatabaseSpec("shop_2", SHOP_SCHEMA, SHOP_SEED_2),
        ]

    def test_whitespace_comments_aliases_and_trailing_semicolon(self):
        gold = "SELECT name, city FROM customers WHERE city IS NOT NULL"
        cand = """
        /* leading block comment */
        -- leading line comment
        SELECT   c.name   AS customer_name,
                 c.city   AS home_city  -- inline comment
        FROM customers c
        WHERE c.city IS NOT NULL; /* trailing comment */
        """
        res = verify_sql(gold, cand, visible_dbs=self.dbs)
        self.assertTrue(res.all_passed)
        self.assertTrue(res.syntax_valid)
        self.assertTrue(res.execution_ok)
        self.assertTrue(res.result_match)
        self.assertEqual(res.error_type, "none")

    def test_cte_vs_subquery_vs_join(self):
        gold = """
        SELECT c.name, SUM(o.amount) AS total
        FROM customers c
        JOIN orders o ON o.customer_id = c.id
        WHERE o.status = 'paid'
        GROUP BY c.id, c.name
        """
        cand_cte = """
        WITH paid AS (
            SELECT customer_id, amount FROM orders WHERE status = 'paid'
        )
        SELECT name, (SELECT SUM(p.amount) FROM paid p WHERE p.customer_id = c.id) AS amt
        FROM customers c
        WHERE EXISTS (SELECT 1 FROM paid p WHERE p.customer_id = c.id)
        """
        res = verify_sql(gold, cand_cte, visible_dbs=self.dbs)
        self.assertTrue(res.all_passed)
        self.assertEqual(res.error_type, "none")

    def test_materialized_cte_and_values_query(self):
        gold = "VALUES (1, 'a'), (2, 'b')"
        cand = """
        WITH t(x, y) AS MATERIALIZED (SELECT 2, 'b'),
             u(x, y) AS NOT MATERIALIZED (SELECT 1, 'a')
        SELECT x, y FROM t UNION ALL SELECT x, y FROM u
        """
        res = verify_sql(gold, cand, visible_dbs=[self.dbs[0]])
        self.assertTrue(res.all_passed)

    def test_row_order_ignored_when_not_order_sensitive(self):
        gold = "SELECT name FROM customers ORDER BY name ASC"
        cand = "SELECT name FROM customers ORDER BY name DESC"
        res = verify_sql(gold, cand, visible_dbs=self.dbs, order_sensitive=False)
        self.assertTrue(res.all_passed)
        self.assertEqual(res.error_type, "none")

    def test_window_function_and_json_each_allowed(self):
        gold = "SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM customers"
        res = verify_sql(gold, gold, visible_dbs=[self.dbs[0]])
        self.assertTrue(res.all_passed)

        json_gold = "SELECT value FROM json_each('[1, 2, 3]')"
        res_json = verify_sql(json_gold, "VALUES (3), (1), (2)", visible_dbs=[self.dbs[0]])
        self.assertTrue(res_json.all_passed)


class MultisetAndOrderTests(unittest.TestCase):
    def setUp(self):
        schema = "CREATE TABLE tags (id INT, tag TEXT);"
        seed = "INSERT INTO tags VALUES (1, 'a'), (2, 'a'), (3, 'b');"
        self.db = DatabaseSpec("tags", schema, seed)

    def test_duplicates_must_match_multiset(self):
        res = verify_sql(
            "SELECT tag FROM tags",
            "SELECT DISTINCT tag FROM tags",
            visible_dbs=[self.db],
        )
        self.assertFalse(res.all_passed)
        self.assertTrue(res.syntax_valid)
        self.assertTrue(res.execution_ok)
        self.assertFalse(res.result_match)
        self.assertEqual(res.error_type, "value_mismatch")

    def test_permuted_duplicates_match_when_unordered(self):
        res = verify_sql(
            "VALUES ('a'), ('b'), ('a')",
            "VALUES ('b'), ('a'), ('a')",
            visible_dbs=[self.db],
            order_sensitive=False,
        )
        self.assertTrue(res.all_passed)

    def test_order_mismatch_vs_value_mismatch_when_order_sensitive(self):
        res_order = verify_sql(
            "VALUES ('a'), ('b'), ('a')",
            "VALUES ('b'), ('a'), ('a')",
            visible_dbs=[self.db],
            order_sensitive=True,
        )
        self.assertFalse(res_order.all_passed)
        self.assertTrue(res_order.syntax_valid)
        self.assertTrue(res_order.execution_ok)
        self.assertEqual(res_order.error_type, "order_mismatch")

        res_value = verify_sql(
            "VALUES ('a'), ('b')",
            "VALUES ('a'), ('c')",
            visible_dbs=[self.db],
            order_sensitive=True,
        )
        self.assertFalse(res_value.all_passed)
        self.assertEqual(res_value.error_type, "value_mismatch")

    def test_order_sensitive_exact_order_passes(self):
        res = verify_sql(
            "SELECT id, tag FROM tags ORDER BY id ASC",
            "SELECT id, tag FROM tags ORDER BY id ASC",
            visible_dbs=[self.db],
            order_sensitive=True,
        )
        self.assertTrue(res.all_passed)


class MultiDBAndHiddenIsolationTests(unittest.TestCase):
    def test_multi_db_catches_empty_result_coincidence(self):
        empty_db = DatabaseSpec("empty", SHOP_SCHEMA, "")
        nonempty_db = DatabaseSpec("full", SHOP_SCHEMA, SHOP_SEED_1)
        gold = "SELECT name FROM customers WHERE city = 'NYC'"
        cand = "SELECT name FROM customers WHERE city = 'Boston'"

        single = verify_sql(gold, cand, visible_dbs=[empty_db])
        self.assertTrue(single.all_passed)
        self.assertTrue(single.visible_results[0].is_empty_result)
        self.assertEqual(single.visible_results[0].gold_row_count, 0)

        multi = verify_sql(gold, cand, visible_dbs=[empty_db, nonempty_db])
        self.assertFalse(multi.all_passed)
        self.assertFalse(multi.visible_passed)
        self.assertEqual(multi.error_type, "value_mismatch")
        self.assertTrue(multi.visible_results[0].is_empty_result)
        self.assertFalse(multi.visible_results[1].is_empty_result)
        self.assertEqual(multi.visible_results[1].gold_row_count, 1)

    def test_multi_db_catches_lucky_single_row_constant(self):
        db1 = DatabaseSpec("d1", SHOP_SCHEMA, "INSERT INTO customers VALUES (1, 'Alice', 'NYC');")
        db2 = DatabaseSpec("d2", SHOP_SCHEMA, "INSERT INTO customers VALUES (1, 'Bob', 'NYC');")
        res = verify_sql(
            "SELECT name FROM customers",
            "SELECT 'Alice'",
            visible_dbs=[db1, db2],
        )
        self.assertTrue(res.visible_results[0].result_match)
        self.assertFalse(res.visible_results[1].result_match)
        self.assertFalse(res.all_passed)

    def test_hidden_db_isolation_and_visible_summary(self):
        vis = DatabaseSpec(
            "vis",
            SHOP_SCHEMA,
            "INSERT INTO customers VALUES (1, 'Alice', 'NYC');",
        )
        hid = DatabaseSpec(
            "secret_holdout",
            SHOP_SCHEMA,
            "INSERT INTO customers VALUES (1, 'Alice', 'NYC'), (2, 'Bob', 'LA');",
        )
        res = verify_sql(
            "SELECT name FROM customers",
            "SELECT 'Alice'",
            visible_dbs=[vis],
            hidden_dbs=[hid],
        )
        self.assertTrue(res.visible_passed)
        self.assertFalse(res.hidden_passed)
        self.assertFalse(res.all_passed)
        self.assertEqual(res.visible_error_type, "none")
        self.assertEqual(res.hidden_error_type, "value_mismatch")
        self.assertTrue(res.visible_results[0].result_match)
        self.assertFalse(res.visible_results[0].is_hidden)
        self.assertTrue(res.hidden_results[0].is_hidden)

        summary = res.visible_summary()
        self.assertTrue(summary["visible_passed"])
        self.assertEqual(summary["error_type"], "none")
        self.assertEqual(len(summary["databases"]), 1)
        self.assertNotIn("hidden_passed", summary)
        self.assertNotIn("hidden_results", summary)
        self.assertNotIn("hidden_error_type", summary)
        self.assertNotIn("secret_holdout", json.dumps(summary))

    def test_verify_sql_requires_at_least_one_db(self):
        with self.assertRaises(ValueError):
            verify_sql("SELECT 1", "SELECT 1")

    def test_visible_dbs_rejects_explicit_is_hidden_true_before_execution(self):
        vis = DatabaseSpec("vis", SHOP_SCHEMA, "")
        misplaced_hidden = DatabaseSpec(
            "secret_holdout",
            "INVALID SQL SCHEMA SHOULD NEVER RUN",
            "",
            is_hidden=True,
        )
        with self.assertRaises(ValueError) as ctx:
            verify_sql(
                "SELECT name FROM customers",
                "SELECT name FROM customers WHERE 0",
                visible_dbs=[vis, misplaced_hidden],
            )
        self.assertIn("is_hidden=True", str(ctx.exception))
        self.assertIn("secret_holdout", str(ctx.exception))


class AdversarialWrongSQLTests(unittest.TestCase):
    def setUp(self):
        self.dbs = [
            DatabaseSpec("s1", SHOP_SCHEMA, SHOP_SEED_1),
            DatabaseSpec("s2", SHOP_SCHEMA, SHOP_SEED_2),
        ]

    def test_wrong_where_clause(self):
        res = verify_sql(
            "SELECT id FROM orders WHERE status = 'paid'",
            "SELECT id FROM orders WHERE status != 'cancelled'",
            visible_dbs=self.dbs,
        )
        self.assertFalse(res.all_passed)
        self.assertEqual(res.error_type, "value_mismatch")

    def test_inner_vs_left_join(self):
        gold = """
        SELECT c.name, COUNT(o.id)
        FROM customers c
        LEFT JOIN orders o ON o.customer_id = c.id
        GROUP BY c.id, c.name
        """
        cand = """
        SELECT c.name, COUNT(o.id)
        FROM customers c
        INNER JOIN orders o ON o.customer_id = c.id
        GROUP BY c.id, c.name
        """
        res = verify_sql(gold, cand, visible_dbs=self.dbs)
        self.assertFalse(res.all_passed)
        self.assertEqual(res.error_type, "value_mismatch")

    def test_group_by_having_bug(self):
        gold = """
        SELECT customer_id
        FROM orders
        GROUP BY customer_id
        HAVING SUM(amount) > 30
        """
        cand = """
        SELECT DISTINCT customer_id
        FROM orders
        WHERE amount > 30
        """
        res = verify_sql(gold, cand, visible_dbs=self.dbs)
        self.assertFalse(res.all_passed)
        self.assertEqual(res.error_type, "value_mismatch")

    def test_extra_and_fewer_columns_including_empty_rows(self):
        res_extra = verify_sql(
            "SELECT name FROM customers",
            "SELECT name, city FROM customers",
            visible_dbs=self.dbs,
        )
        self.assertFalse(res_extra.all_passed)
        self.assertTrue(res_extra.execution_ok)
        self.assertEqual(res_extra.error_type, "schema_mismatch")

        res_empty_arity = verify_sql(
            "SELECT name FROM customers WHERE 0",
            "SELECT name, city FROM customers WHERE 0",
            visible_dbs=[self.dbs[0]],
        )
        self.assertFalse(res_empty_arity.all_passed)
        self.assertEqual(res_empty_arity.error_type, "schema_mismatch")

    def test_null_zero_empty_string_zero_string_blob_distinct(self):
        values = ["NULL", "0", "''", "'0'", "X''"]
        for i, v1 in enumerate(values):
            for v2 in values[i + 1 :]:
                with self.subTest(v1=v1, v2=v2):
                    res = verify_sql(
                        f"SELECT {v1}",
                        f"SELECT {v2}",
                        visible_dbs=[self.dbs[0]],
                    )
                    self.assertFalse(res.all_passed)
                    self.assertEqual(res.error_type, "value_mismatch")


class SecurityAndReadOnlyTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseSpec("sec", SHOP_SCHEMA, SHOP_SEED_1)

    def test_forbidden_dml_ddl_and_admin_statements(self):
        forbidden = [
            "INSERT INTO customers VALUES (99, 'X', 'Y')",
            "UPDATE customers SET city = 'Z'",
            "DELETE FROM customers",
            "REPLACE INTO customers VALUES (1, 'X', 'Y')",
            "DROP TABLE customers",
            "ALTER TABLE customers ADD COLUMN age INT",
            "CREATE TABLE evil (x INT)",
            "ATTACH DATABASE ':memory:' AS other",
            "DETACH DATABASE main",
            "PRAGMA table_info(customers)",
            "VACUUM",
            "REINDEX",
            "ANALYZE",
            "BEGIN",
            "COMMIT",
            "ROLLBACK",
            "SAVEPOINT sp1",
            "RELEASE sp1",
            "EXPLAIN SELECT 1",
            "/* comment */ -- line\nDROP TABLE customers",
            "WITH cte AS (SELECT 1 AS x) INSERT INTO customers VALUES (99, 'X', 'Y')",
            "WITH cte AS (SELECT 1 AS x) DELETE FROM customers WHERE id = (SELECT x FROM cte)",
            "WITH cte AS (SELECT 1 AS x) UPDATE customers SET name = 'X' WHERE id = (SELECT x FROM cte)",
            "WITH cte(x) AS (SELECT 1) REPLACE INTO customers VALUES (1, 'X', 'Y')",
        ]
        for sql in forbidden:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertFalse(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "forbidden_statement")

    def test_blocked_functions_and_table_valued_pragma(self):
        blocked = [
            "SELECT load_extension('evil')",
            "SELECT randomblob(1000000)",
            "SELECT zeroblob(1000000)",
            "SELECT fts3_tokenizer('simple')",
            "SELECT printf('%5000s', 'a')",
            "SELECT format('%5000s', 'a')",
            "SELECT length(printf('%5000s', 'a')) IS NULL",
            "SELECT * FROM pragma_table_info('customers')",
        ]
        for sql in blocked:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertFalse(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "forbidden_statement")

    def test_printf_and_format_fail_closed_on_both_sides(self):
        cfg = VerifierConfig(max_bytes=4096, timeout_seconds=1.0)
        for fn in ("printf", "format"):
            expr = f"SELECT {fn}('%5000s', 'a')"
            with self.subTest(fn=fn, side="candidate"):
                res_cand = verify_sql_on_db("SELECT NULL", expr, self.db, config=cfg)
                self.assertFalse(res_cand.result_match)
                self.assertFalse(res_cand.syntax_valid)
                self.assertFalse(res_cand.execution_ok)
                self.assertEqual(res_cand.error_type, "forbidden_statement")
            with self.subTest(fn=fn, side="gold"):
                res_gold = verify_sql_on_db(expr, "SELECT NULL", self.db, config=cfg)
                self.assertFalse(res_gold.result_match)
                self.assertEqual(res_gold.error_type, "gold_error")
                self.assertEqual(res_gold.gold_error_type, "forbidden_statement")
            with self.subTest(fn=fn, side="length_isnull"):
                res_len = verify_sql_on_db(
                    "SELECT 1",
                    f"SELECT length({fn}('%5000s', 'a')) IS NULL",
                    self.db,
                    config=cfg,
                )
                self.assertFalse(res_len.result_match)
                self.assertEqual(res_len.error_type, "forbidden_statement")

    def test_multiple_statements_rejected(self):
        cases = [
            "SELECT 1; DROP TABLE customers;",
            "SELECT 1; SELECT 2",
            "DROP TABLE customers; SELECT 1",
            "SELECT 1;;",
            "SELECT 1; /* c */ SELECT 2;",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertFalse(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "multiple_statements")

    def test_semicolons_and_keywords_inside_strings_and_comments_allowed(self):
        res1 = verify_sql_on_db(
            "SELECT 'a; DROP TABLE customers;'",
            "SELECT 'a; DROP TABLE customers;' /* ; DELETE FROM customers */ -- ; VACUUM",
            self.db,
        )
        self.assertTrue(res1.result_match)

        res2 = verify_sql_on_db(
            "SELECT CASE WHEN id = 1 THEN 'yes' ELSE 'no' END FROM customers",
            "SELECT replace(CASE WHEN id = 1 THEN 'yes' ELSE 'no' END, 'z', 'q') AS \"delete\" FROM customers",
            self.db,
        )
        self.assertTrue(res2.result_match)

    def test_leading_semicolon_and_unterminated_tokens_are_syntax_errors(self):
        bad = [
            "; SELECT 1",
            "",
            "   -- only a comment\n  ",
            "/* unclosed comment",
            "SELECT 'unclosed string",
            'SELECT "unclosed ident',
            "SELECT [unclosed bracket",
        ]
        for sql in bad:
            with self.subTest(sql=sql):
                valid, err_type, _ = validate_sql(sql)
                self.assertFalse(valid)
                self.assertEqual(err_type, "syntax_error")

    def test_file_backed_db_path_opened_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "sample.sqlite"
            conn = sqlite3.connect(db_file)
            conn.executescript(SHOP_SCHEMA + SHOP_SEED_1)
            conn.commit()
            conn.close()

            spec = DatabaseSpec("file_db", db_path=str(db_file))
            ok = verify_sql_on_db(
                "SELECT COUNT(*) FROM customers",
                "SELECT 3",
                spec,
            )
            self.assertTrue(ok.result_match)

            blocked = verify_sql_on_db(
                "SELECT 1",
                "DELETE FROM customers",
                spec,
            )
            self.assertEqual(blocked.error_type, "forbidden_statement")

            # Confirm the file on disk is completely unchanged.
            check = sqlite3.connect(db_file)
            count = check.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            check.close()
            self.assertEqual(count, 3)


class TimeoutAndSizeLimitTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseSpec("lim", "CREATE TABLE nums (n INT);", "INSERT INTO nums VALUES (1), (2), (3), (4), (5), (6), (7), (8), (9), (10);")

    def test_infinite_recursive_cte_times_out(self):
        cfg = VerifierConfig(timeout_seconds=0.1, progress_steps=1000)
        infinite = (
            "WITH RECURSIVE inf(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM inf) "
            "SELECT COUNT(*) FROM inf"
        )
        res = verify_sql_on_db("SELECT 1", infinite, self.db, config=cfg)
        self.assertTrue(res.syntax_valid)
        self.assertFalse(res.execution_ok)
        self.assertFalse(res.result_match)
        self.assertEqual(res.error_type, "timeout")

    def test_large_cross_join_times_out(self):
        cfg = VerifierConfig(timeout_seconds=0.1, progress_steps=1000)
        cross = (
            "SELECT COUNT(*) FROM nums a, nums b, nums c, nums d, nums e, nums f, nums g, nums h"
        )
        res = verify_sql_on_db("SELECT 1", cross, self.db, config=cfg)
        self.assertTrue(res.syntax_valid)
        self.assertFalse(res.execution_ok)
        self.assertFalse(res.result_match)
        self.assertEqual(res.error_type, "timeout")

    def test_max_rows_limit_exact_and_overflow(self):
        cfg = VerifierConfig(max_rows=5, timeout_seconds=1.0)
        exact = verify_sql_on_db(
            "SELECT n FROM nums WHERE n <= 5",
            "SELECT n FROM nums WHERE n <= 5",
            self.db,
            config=cfg,
        )
        self.assertTrue(exact.result_match)

        overflow = verify_sql_on_db(
            "SELECT 1",
            "SELECT n FROM nums WHERE n <= 6",
            self.db,
            config=cfg,
        )
        self.assertTrue(overflow.syntax_valid)
        self.assertFalse(overflow.execution_ok)
        self.assertFalse(overflow.result_match)
        self.assertEqual(overflow.error_type, "result_too_large")

    def test_max_bytes_limit_utf8_and_blob(self):
        cfg = VerifierConfig(max_bytes=20, max_rows=100, timeout_seconds=1.0)
        ok = verify_sql_on_db(
            "SELECT 'hello'",
            "SELECT 'hello'",
            self.db,
            config=cfg,
        )
        self.assertTrue(ok.result_match)

        too_big_utf8 = verify_sql_on_db(
            "SELECT 'ok'",
            "SELECT '东京东京东京东京'",  # 8 chars * 3 UTF-8 bytes = 24 bytes > 20
            self.db,
            config=cfg,
        )
        self.assertTrue(too_big_utf8.syntax_valid)
        self.assertFalse(too_big_utf8.execution_ok)
        self.assertFalse(too_big_utf8.result_match)
        self.assertEqual(too_big_utf8.error_type, "result_too_large")

        too_big_blob = verify_sql_on_db(
            "SELECT X'01'",
            "SELECT X'000102030405060708090A0B0C0D0E0F1011121314'",  # 21 bytes > 20
            self.db,
            config=cfg,
        )
        self.assertEqual(too_big_blob.error_type, "result_too_large")

    def test_max_sql_length_and_engine_setlimit(self):
        cfg = VerifierConfig(max_sql_length=64, max_bytes=4096, timeout_seconds=1.0)
        long_sql = "SELECT " + "1+" * 40 + "1"
        valid, err_type, msg = validate_sql(long_sql, max_sql_length=cfg.max_sql_length)
        self.assertFalse(valid)
        self.assertEqual(err_type, "syntax_error")
        self.assertIn("max_sql_length", msg)

        res_long = verify_sql_on_db("SELECT 1", long_sql, self.db, config=cfg)
        self.assertFalse(res_long.syntax_valid)
        self.assertFalse(res_long.execution_ok)
        self.assertEqual(res_long.error_type, "syntax_error")

        if hasattr(sqlite3.Connection, "setlimit"):
            conn = sql_verifier._open_readonly_connection(self.db, cfg)
            try:
                self.assertEqual(conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH), 4096)
                self.assertEqual(conn.getlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH), 64)
                self.assertEqual(conn.getlimit(sqlite3.SQLITE_LIMIT_ATTACHED), 0)
                self.assertEqual(conn.getlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH), 4096)
                # Engine length limit raises SQLITE_TOOBIG for oversized string construction.
                with self.assertRaises(sqlite3.DataError):
                    conn.execute("SELECT '" + "a" * 3000 + "' || '" + "a" * 3000 + "'").fetchall()
                # printf/format are denied before execution so they cannot silently return NULL.
                with self.assertRaises(sqlite3.OperationalError):
                    conn.execute("SELECT printf('%5000s', 'a')").fetchall()
            finally:
                conn.close()

        # Fallback when setlimit is unavailable must not raise.
        sql_verifier._apply_engine_limits(object(), cfg)  # type: ignore[arg-type]

        # SQLite engine error classifications.
        toobig_exc = sqlite3.DataError("string or blob too big")
        self.assertEqual(
            sql_verifier._classify_sqlite_error(toobig_exc),
            (True, "result_too_large", "string or blob too big"),
        )
        sqllen_exc = sqlite3.DataError("query string is too large")
        self.assertEqual(
            sql_verifier._classify_sqlite_error(sqllen_exc),
            (False, "syntax_error", "query string is too large"),
        )


class NumericAndValueEdgeCaseTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseSpec("vals", "CREATE TABLE t (x INT);", "")

    def test_int_float_equivalence_and_signed_zero(self):
        for g, c in [
            ("SELECT 1", "SELECT 1.0"),
            ("SELECT 0", "SELECT -0.0"),
            ("SELECT 0.1 + 0.2", "SELECT 0.3"),
            ("SELECT 1.00000000049", "SELECT 1.00000000051"),
        ]:
            with self.subTest(g=g, c=c):
                res = verify_sql_on_db(g, c, self.db)
                self.assertTrue(res.result_match, res.error_message)

    def test_float_mismatch_and_large_integer_precision(self):
        for g, c in [
            ("SELECT 1.0", "SELECT 1.0001"),
            ("SELECT 9007199254740993", "SELECT 9007199254740992"),
            ("SELECT 9007199254740993", "SELECT 9007199254740992.0"),
            ("SELECT 1e308 * 10", "SELECT -1e308 * 10"),  # +inf vs -inf
        ]:
            with self.subTest(g=g, c=c):
                res = verify_sql_on_db(g, c, self.db)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "value_mismatch")

    def test_bipartite_float_multiset_without_bucket_bug(self):
        # Straddles the 1e-9 rounding boundary; must match as a multiset.
        gold = "VALUES ('k', 1.00000000049, 2.0), ('k', 1.00000000051, 3.0)"
        cand = "VALUES ('k', 1.00000000048, 3.0), ('k', 1.00000000050, 2.0)"
        res = verify_sql_on_db(gold, cand, self.db)
        self.assertTrue(res.result_match, res.error_message)

    def test_unordered_tolerance_chaining_without_exact_cancellation(self):
        gold = "VALUES (0.0), (0.0000000009)"
        cand = "VALUES (0.0000000009), (0.0000000018)"
        for ordered in (True, False):
            with self.subTest(ordered=ordered):
                res = verify_sql_on_db(gold, cand, self.db, order_sensitive=ordered)
                self.assertTrue(res.result_match, res.error_message)

        gold_multi = "VALUES ('k', 0.0, 2.0), ('k', 0.0000000009, 2.0)"
        cand_multi = "VALUES ('k', 0.0000000009, 2.0), ('k', 0.0000000018, 2.0)"
        res_multi = verify_sql_on_db(gold_multi, cand_multi, self.db, order_sensitive=False)
        self.assertTrue(res_multi.result_match, res_multi.error_message)

        res_too_far = verify_sql_on_db(
            "VALUES (0.0), (0.0000000009)",
            "VALUES (0.0000000009), (0.000000003)",
            self.db,
            order_sensitive=False,
        )
        self.assertFalse(res_too_far.result_match)
        self.assertEqual(res_too_far.error_type, "value_mismatch")

    def test_mixed_int_float_two_row_unordered_and_reversed(self):
        gold = "VALUES (3000000000), (3000000001.0)"
        for cand in (
            "VALUES (3000000002.0), (3000000001)",
            "VALUES (3000000001), (3000000002.0)",
        ):
            with self.subTest(cand=cand):
                res = verify_sql_on_db(gold, cand, self.db, order_sensitive=False)
                self.assertTrue(res.result_match, res.error_message)
        res_ordered = verify_sql_on_db(
            gold,
            "VALUES (3000000002.0), (3000000001)",
            self.db,
            order_sensitive=True,
        )
        self.assertTrue(res_ordered.result_match, res_ordered.error_message)

    def test_large_mixed_numeric_group_over_200_rows_aligned_and_shuffled(self):
        # 199 identical (2, 2) rows plus 2 tolerance-paired rows = 201 rows total.
        pad = ", ".join(["(2, 2)"] * 199)
        gold = f"VALUES (0.0, 0), (5e-10, 1), {pad}"
        cand_aligned = f"VALUES (5e-10, 0), (0.0, 1), {pad}"
        pad_front = ", ".join(["(2, 2)"] * 100)
        pad_back = ", ".join(["(2, 2)"] * 99)
        cand_shuffled = f"VALUES {pad_front}, (0.0, 1), {pad_back}, (5e-10, 0)"
        cand_bad = f"VALUES (5e-10, 0), (0.0, 2), {pad}"

        self.assertTrue(verify_sql_on_db(gold, cand_aligned, self.db, order_sensitive=True).result_match)
        self.assertTrue(verify_sql_on_db(gold, cand_aligned, self.db, order_sensitive=False).result_match)
        self.assertTrue(verify_sql_on_db(gold, cand_shuffled, self.db, order_sensitive=False).result_match)
        res_bad = verify_sql_on_db(gold, cand_bad, self.db, order_sensitive=False)
        self.assertFalse(res_bad.result_match)
        self.assertEqual(res_bad.error_type, "value_mismatch")

    def test_large_integral_float_exact_match_with_zero_tolerance(self):
        zero_tol = VerifierConfig(float_rel_tol=0.0, float_abs_tol=0.0)
        for ordered in (True, False):
            with self.subTest(ordered=ordered, case="equal"):
                res = verify_sql_on_db(
                    "SELECT 9007199254740994",
                    "SELECT 9007199254740994.0",
                    self.db,
                    order_sensitive=ordered,
                    config=zero_tol,
                )
                self.assertTrue(res.result_match, res.error_message)
            with self.subTest(ordered=ordered, case="unequal"):
                res = verify_sql_on_db(
                    "SELECT 9007199254740993",
                    "SELECT 9007199254740992.0",
                    self.db,
                    order_sensitive=ordered,
                    config=zero_tol,
                )
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "value_mismatch")

    def test_case_whitespace_unicode_blob_and_null_multiset(self):
        for g, c, expected in [
            ("SELECT 'Alice'", "SELECT 'alice'", False),
            ("SELECT 'Alice'", "SELECT 'Alice '", False),
            ("SELECT 'café'", "SELECT 'café'", True),
            ("SELECT '东京'", "SELECT '北京'", False),
            ("SELECT X'00FF'", "SELECT X'00FF'", True),
            ("SELECT X'00FF'", "SELECT X'00FE'", False),
            ("VALUES (NULL), (NULL), (1)", "VALUES (1), (NULL), (NULL)", True),
            ("VALUES (NULL), (NULL), (1)", "VALUES (1), (NULL)", False),
        ]:
            with self.subTest(g=g, c=c):
                res = verify_sql_on_db(g, c, self.db)
                self.assertEqual(res.result_match, expected)

    def test_canonical_nan_and_inf_helpers(self):
        self.assertEqual(sql_verifier._canonical_cell(float("nan")), ("nan", None))
        self.assertEqual(sql_verifier._canonical_cell(float("inf")), ("inf", 1))
        self.assertEqual(sql_verifier._canonical_cell(float("-inf")), ("inf", -1))
        self.assertTrue(
            sql_verifier._cells_equal(
                sql_verifier._canonical_cell(math.nan),
                sql_verifier._canonical_cell(math.nan),
                1e-9,
                1e-9,
            )
        )


class ErrorFlagCategoryTests(unittest.TestCase):
    def setUp(self):
        self.db = DatabaseSpec("err", SHOP_SCHEMA, SHOP_SEED_1)

    def test_syntax_error_flags(self):
        for sql in [
            "SELECT * FORM customers",
            "SELECT",
            "SELECT (1",
            "SELECT 1 +",
            "SELECT 1,",
            "SELECT * FROM",
            "SELECT $",
        ]:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertFalse(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "syntax_error")

    def test_missing_schema_flags(self):
        for sql in [
            "SELECT * FROM no_such_table",
            "SELECT no_such_col FROM customers",
            "SELECT id FROM customers JOIN orders",
            "SELECT no_such_fn(1)",
        ]:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertTrue(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "missing_schema")

    def test_runtime_error_flags(self):
        for sql in [
            "SELECT SUM(id) FROM customers WHERE SUM(id) > 1",
            "SELECT json_extract('{bad', '$.a')",
            "SELECT abs(-9223372036854775808)",
        ]:
            with self.subTest(sql=sql):
                res = verify_sql_on_db("SELECT 1", sql, self.db)
                self.assertTrue(res.syntax_valid)
                self.assertFalse(res.execution_ok)
                self.assertFalse(res.result_match)
                self.assertEqual(res.error_type, "runtime_error")

    def test_gold_error_never_matches_even_when_candidate_also_fails(self):
        res_both_fail = verify_sql_on_db(
            "SELECT * FROM missing_gold",
            "SELECT * FROM missing_gold",
            self.db,
        )
        self.assertTrue(res_both_fail.syntax_valid)
        self.assertFalse(res_both_fail.execution_ok)
        self.assertFalse(res_both_fail.result_match)
        self.assertEqual(res_both_fail.error_type, "gold_error")
        self.assertEqual(res_both_fail.gold_error_type, "missing_schema")
        self.assertIsNone(res_both_fail.gold_row_count)
        self.assertIsNone(res_both_fail.is_empty_result)

        res_cand_ok = verify_sql_on_db(
            "SELECT * FORM customers",
            "SELECT 1",
            self.db,
        )
        self.assertTrue(res_cand_ok.syntax_valid)
        self.assertTrue(res_cand_ok.execution_ok)
        self.assertFalse(res_cand_ok.result_match)
        self.assertEqual(res_cand_ok.error_type, "gold_error")
        self.assertEqual(res_cand_ok.gold_error_type, "syntax_error")

        cfg = VerifierConfig(timeout_seconds=0.1, progress_steps=1000)
        res_gold_timeout = verify_sql_on_db(
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r",
            "SELECT 1",
            self.db,
            config=cfg,
        )
        self.assertFalse(res_gold_timeout.result_match)
        self.assertEqual(res_gold_timeout.error_type, "gold_error")
        self.assertEqual(res_gold_timeout.gold_error_type, "timeout")


class ConfigAndDatabaseValidationTests(unittest.TestCase):
    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            VerifierConfig(timeout_seconds=0)
        with self.assertRaises(ValueError):
            VerifierConfig(timeout_seconds=float("nan"))
        with self.assertRaises(ValueError):
            VerifierConfig(max_rows=0)
        with self.assertRaises(ValueError):
            VerifierConfig(max_bytes=0)
        with self.assertRaises(ValueError):
            VerifierConfig(max_sql_length=0)
        with self.assertRaises(ValueError):
            VerifierConfig(max_sql_length=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            VerifierConfig(progress_steps=0)
        with self.assertRaises(ValueError):
            VerifierConfig(float_rel_tol=-1.0)
        with self.assertRaises(ValueError):
            VerifierConfig(float_abs_tol=True)  # type: ignore[arg-type]

    def test_invalid_db_spec_rejected(self):
        with self.assertRaises(ValueError):
            DatabaseSpec("", schema_sql="CREATE TABLE t (x INT);")
        with self.assertRaises(ValueError):
            DatabaseSpec("d", schema_sql="", seed_sql="")
        with self.assertRaises(ValueError):
            DatabaseSpec("d", schema_sql="CREATE TABLE t (x INT);", db_path="x.db")


class JSONLoaderAndCLITests(unittest.TestCase):
    def _write_json(self, tmp_dir: str, name: str, payload: object) -> Path:
        path = Path(tmp_dir) / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_load_and_run_object_and_array_formats_with_cli(self):
        payload = {
            "cases": [
                {
                    "id": "equiv_ok",
                    "category": "rewrite",
                    "schema_sql": "CREATE TABLE items (id INT, tag TEXT);",
                    "databases": [
                        {"id": "d1", "seed_sql": "INSERT INTO items VALUES (1, 'a'), (2, 'a');"},
                        "INSERT INTO items VALUES (1, 'b');",
                    ],
                    "hidden_databases": [
                        {"id": "h1", "seed_sql": "INSERT INTO items VALUES (1, 'c'), (2, 'd');"}
                    ],
                    "gold_sql": "SELECT DISTINCT tag FROM items",
                    "candidate_sql": "SELECT tag AS t FROM items GROUP BY tag;",
                    "expected_correct": True,
                    "reason": "GROUP BY matches DISTINCT.",
                },
                {
                    "id": "hidden_catch",
                    "category": "hidden",
                    "schema_sql": "CREATE TABLE items (id INT, tag TEXT);",
                    "databases": [
                        {"id": "v1", "seed_sql": "INSERT INTO items VALUES (1, 'a');"},
                        {"id": "h_inline", "seed_sql": "INSERT INTO items VALUES (1, 'a'), (2, 'a');", "is_hidden": True},
                    ],
                    "gold_sql": "SELECT DISTINCT tag FROM items",
                    "candidate_sql": "SELECT tag FROM items",
                    "expected_correct": False,
                    "reason": "Duplicate row only appears in hidden DB.",
                },
                {
                    "id": "timeout_case",
                    "category": "timeout",
                    "schema_sql": "CREATE TABLE items (id INT);",
                    "databases": [{"seed_sql": "INSERT INTO items VALUES (1);"}],
                    "gold_sql": "SELECT id FROM items",
                    "candidate_sql": "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r",
                    "expected_correct": False,
                    "reason": "Infinite CTE must time out.",
                },
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_json(tmp, "suite.json", payload)
            cases = load_test_cases(path)
            self.assertEqual(len(cases), 3)
            self.assertEqual(len(cases[1].visible_dbs), 1)
            self.assertEqual(len(cases[1].hidden_dbs), 1)

            report = run_test_suite(cases, config=VerifierConfig(timeout_seconds=0.1, progress_steps=1000))
            self.assertEqual(report.total, 3)
            self.assertEqual(report.matched_expected, 3)
            self.assertEqual(report.false_positives, 0)
            self.assertEqual(report.false_negatives, 0)
            self.assertEqual(report.timeouts, 1)
            self.assertEqual(report.errors, 1)
            self.assertEqual(report.gold_errors, 0)
            self.assertEqual(report.hidden_only_failures, 1)

            # CLI text mode
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = sql_verifier.main([str(path), "--timeout", "0.1"])
            self.assertEqual(exit_code, 0)
            self.assertIn("Summary: total=3 matched_expected=3", stdout.getvalue())

            # CLI JSON mode
            json_out = io.StringIO()
            with contextlib.redirect_stdout(json_out):
                exit_code_json = sql_verifier.main([str(path), "--timeout", "0.1", "--json"])
            self.assertEqual(exit_code_json, 0)
            parsed = json.loads(json_out.getvalue())
            self.assertEqual(parsed["hidden_only_failures"], 1)

            # Array top-level format with db_path
            db_file = Path(tmp) / "fixture.db"
            conn = sqlite3.connect(db_file)
            conn.execute("CREATE TABLE t (v INT)")
            conn.execute("INSERT INTO t VALUES (42)")
            conn.commit()
            conn.close()
            arr_path = self._write_json(
                tmp,
                "array.json",
                [
                    {
                        "schema_sql": "",
                        "databases": [{"id": "file1", "db_path": str(db_file)}],
                        "gold_sql": "SELECT v FROM t",
                        "candidate_sql": "SELECT 99",
                        "expected_correct": True,  # Intentionally wrong label to test exit code 1.
                        "reason": "Expect false negative.",
                    }
                ],
            )
            fail_out = io.StringIO()
            with contextlib.redirect_stdout(fail_out):
                rc = sql_verifier.main([str(arr_path)])
            self.assertEqual(rc, 1)
            self.assertIn("false_negatives=1", fail_out.getvalue())

    def test_malformed_json_and_missing_fields_raise_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_test_cases(bad_json)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = sql_verifier.main([str(bad_json)])
            self.assertEqual(rc, 2)

            base_case = {
                "schema_sql": "CREATE TABLE t (x INT);",
                "databases": [{"seed_sql": "INSERT INTO t VALUES (1);"}],
                "gold_sql": "SELECT x FROM t",
                "candidate_sql": "SELECT x FROM t",
                "expected_correct": True,
                "reason": "ok",
            }
            invalid_payloads = [
                {},
                {"cases": "not-a-list"},
                [{k: v for k, v in base_case.items() if k != "schema_sql"}],
                [{k: v for k, v in base_case.items() if k != "databases"}],
                [{k: v for k, v in base_case.items() if k != "gold_sql"}],
                [{k: v for k, v in base_case.items() if k != "candidate_sql"}],
                [{k: v for k, v in base_case.items() if k != "expected_correct"}],
                [{k: v for k, v in base_case.items() if k != "reason"}],
                [{**base_case, "expected_correct": 1}],
                [{**base_case, "order_sensitive": "true"}],
                [{**base_case, "databases": []}],
                [{**base_case, "hidden_databases": [{"seed_sql": "", "is_hidden": False}]}],
            ]
            for idx, payload in enumerate(invalid_payloads):
                with self.subTest(idx=idx):
                    p = self._write_json(tmp, f"invalid_{idx}.json", payload)
                    with self.assertRaises(ValueError):
                        load_test_cases(p)


if __name__ == "__main__":
    unittest.main()

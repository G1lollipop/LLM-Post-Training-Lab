"""CPU tests for the SQL tasks. No model and no downloads."""
import json
import random
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import sql_audit
import sql_score
import sql_tasks
from sql_mutations import constant, empty, mutations
from sql_score import extract_sql, score
from sql_structures import SCHEMA_SPLITS, SCHEMAS, STRUCTURES, skeleton
from sql_tasks import SETS, connect, make_task, plain, render, run, schemas_for, structure_splits

ENDLESS = "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT COUNT(*) FROM r"


def sample():
    """One evaluation-style task per structure, on schemas from every split. Built once."""
    if not hasattr(sample, "tasks"):
        sample.tasks = []
        for i, name in enumerate(STRUCTURES):
            choices = [s for split in SCHEMA_SPLITS for s in schemas_for(name, split)]
            sample.tasks.append(make_task(name, choices[i % len(choices)], "test", hidden=True))
    return sample.tasks


def results(task, sql, databases):
    rows = []
    for seed in databases:
        connection = connect(task["schema"], seed)
        rows.append(run(connection, sql))
        connection.close()
    return rows


class SplitTests(unittest.TestCase):
    def test_splits_match_the_saved_plan(self):
        # Task contents are checked by `python sql_tasks.py --check`, which takes minutes.
        saved = json.loads(sql_tasks.PLAN.read_text(encoding="utf-8"))
        self.assertEqual(sql_tasks.plan(hash_sets=False), {k: saved[k] for k in ("structures", "schemas")})
        self.assertEqual(set(saved["sets"]), set(SETS))

    def test_small_part_of_a_saved_set_is_reproduced(self):
        saved = json.loads(sql_tasks.PLAN.read_text(encoding="utf-8"))["sets"]
        self.assertEqual(sql_tasks.set_hash(sql_tasks.load("dev_new")), saved["dev_new"]["sha256"])

    def test_skeletons_are_unique_so_splits_are_disjoint(self):
        splits = structure_splits()
        names = [n for v in splits.values() for n in v]
        self.assertEqual(sorted(names), sorted(STRUCTURES))
        self.assertEqual(len({skeleton(plain(n)) for n in names}), len(names))
        self.assertGreaterEqual(len(splits["final"]), 20)
        self.assertGreaterEqual(len(names), 40)
        schemas = [s for v in SCHEMA_SPLITS.values() for s in v]
        self.assertEqual(sorted(schemas), sorted(SCHEMAS))

    def test_skeleton_ignores_names_values_and_operators(self):
        a = "SELECT hotels.name FROM hotels WHERE hotels.rooms >= 4 AND city IN ('a', 'b') ORDER BY rooms DESC"
        b = "SELECT x.id FROM peaks AS x WHERE x.h < 9 AND x.r IN ('c') ORDER BY x.h"
        self.assertEqual(skeleton(a), skeleton(b))
        self.assertNotEqual(skeleton(a), skeleton(b.replace("AND", "OR")))
        self.assertNotEqual(skeleton("SELECT a FROM t"), skeleton("SELECT DISTINCT a FROM t"))

    def test_skeleton_is_the_same_for_every_schema_and_value(self):
        for name in STRUCTURES:
            found = set()
            for schema in (s for split in SCHEMA_SPLITS for s in schemas_for(name, split)):
                values = sql_tasks.parameters(schema, random.Random(schema))
                found.add(skeleton(render(STRUCTURES[name][0], SCHEMAS[schema], values)))
            self.assertEqual(len(found), 1, name)

    def test_warmup_covers_training_structures_evenly_and_shares_nothing_with_online(self):
        with patch.object(sql_tasks, "structure_splits", lambda: dict(train=["filter", "group_having", "three_anti"])), \
                patch.dict(SETS, online=("train", "train", 4)):
            warmup, online = sql_tasks.load("warmup", 5), sql_tasks.load("online", 5)
            self.assertEqual(warmup, sql_tasks.load("warmup", 5))
            self.assertNotEqual(warmup, sql_tasks.load("warmup", 6))
        self.assertEqual([sum(t["structure"] == n for t in warmup) for n in ("filter", "group_having", "three_anti")],
                         [sql_tasks.WARMUP] * 3)
        self.assertEqual(len({t["id"] for t in warmup + online}), len(warmup) + len(online))
        self.assertTrue(all("hidden" not in t for t in warmup + online))

    def test_sets_need_the_right_seed(self):
        for name, seed in (("online", None), ("final_new", 1)):
            with self.assertRaises(ValueError):
                sql_tasks.load(name, seed)


class TaskTests(unittest.TestCase):
    def test_answers_are_integers_text_or_null_and_never_trivial(self):
        for task in sample():
            for rows in results(task, task["sql"], task["databases"] + task["hidden"]):
                self.assertTrue(rows)
                self.assertNotIn(rows, ([(0,)], [(None,)]))
                self.assertLessEqual({type(v) for row in rows for v in row}, {int, str, type(None)})
            self.assertNotRegex(task["sql"] + task["schema"], r"(?i)\b(printf|format|real|avg)\b|/")
            self.assertFalse(set(task["databases"]) & set(task["hidden"]))

    def test_order_counts_only_when_the_question_asks(self):
        for task in sample():
            self.assertEqual(task["ordered"], "Sort" in task["question"] and not re.search(r"LIMIT 1\b", task["sql"]), task["question"])

    def test_result_does_not_depend_on_row_order(self):
        """Ties are resolved by the query: the same rows inserted in reverse, with new row ids, give the same answer."""
        for task in sample():
            for seed in task["databases"]:
                backwards = "\n".join(self.reverse(s) for s in re.findall(r"INSERT.*?;", seed, re.S))
                schema = task["schema"].replace("INTEGER PRIMARY KEY", "INT PRIMARY KEY")
                rows = [run(connect(schema, s), task["sql"]) for s in (seed, backwards)]
                self.assertTrue(sql_tasks.same(*rows, task["ordered"]), task["sql"])

    @staticmethod
    def reverse(insert):
        head, rows = insert.rstrip(";").split(" VALUES\n")
        return head + " VALUES\n" + ",\n".join(reversed(rows.split(",\n"))) + ";"

    def test_questions_are_complete(self):
        for task in sample():
            self.assertNotRegex(task["question"], r"[{}]|\bexactly 1\b|\bmore than 1\b")
            self.assertNotIn(":", task["sql"])
            for value in re.findall(r"'(\w[^'%]*)'", task["sql"]):
                self.assertIn(value, task["question"])
            self.assertIn(task["question"], sql_tasks.messages(task)[1]["content"])

    def test_hidden_databases_do_not_change_the_visible_task(self):
        task = make_task("join", "farm", "same", hidden=True)
        hidden = task.pop("hidden")
        self.assertEqual(task, make_task("join", "farm", "same"))
        self.assertEqual(len(hidden), sql_tasks.DATABASES)


class ScoreTests(unittest.TestCase):
    def test_correct_queries_pass_on_visible_and_hidden_databases(self):
        self.assertEqual({r["status"] for r in score(sample(), [t["sql"] for t in sample()], hidden=True)}, {"none"})

    def test_other_correct_queries_pass(self):
        tasks, answers = [], []
        for name, (sql, _, *others) in STRUCTURES.items():
            for other in others:
                schema = schemas_for(name, "train")[0]
                for attempt in range(3):
                    task = make_task(name, schema, f"other:{attempt}", hidden=True)
                    # Find the values of this task again by rendering the main query.
                    values = next(v for v in (sql_tasks.parameters(schema, random.Random(
                        f"sql:other:{attempt}:{name}:{schema}:{i}")) for i in range(400)) if self.matches(name, schema, v, task))
                    tasks.append(task)
                    answers.append(render(other, SCHEMAS[schema], values))
        self.assertGreater(len(tasks), 40)
        for task, answer, result in zip(tasks, answers, score(tasks, answers, hidden=True)):
            self.assertEqual(result["score"], 1, f"{result} {task['sql']} | {answer}")

    @staticmethod
    def matches(name, schema, values, task):
        return (render(STRUCTURES[name][0], SCHEMAS[schema], values) == task["sql"]
                and sql_tasks.ask(STRUCTURES[name][1], SCHEMAS[schema], values) == task["question"])

    def test_wrong_queries_fail(self):
        tasks, queries = [], []
        for task in sample()[::4]:
            for kind, detail, sql in sql_audit.wrong_answers(task):
                if kind != "two mistakes" and not sql_tasks.may_be_equivalent(kind, detail):
                    tasks.append(task)
                    queries.append(sql)
        self.assertGreater(len(tasks), 200)
        passed = [q for q, r in zip(queries, score(tasks, queries)) if r["score"]]
        self.assertEqual(passed, [])

    def test_one_wrong_database_is_enough_to_fail(self):
        task = next(t for t in sample() if t["structure"] == "filter")
        task = dict(task, databases=task["databases"][:3] + [task["databases"][3] + "\nDELETE FROM " + re.search(
            r"FROM (\w+)", task["sql"])[1] + ";"])
        first = constant(results(task, task["sql"], task["databases"])[0])
        self.assertEqual([r["score"] for r in score([task] * 2, [task["sql"], first])], [1, 0])

    def test_hidden_databases_are_refused_for_training_and_ignored_by_default(self):
        task = sample()[0]
        for bad in (dict(task, set="online"), dict(task, set="warmup"), {k: v for k, v in task.items() if k != "hidden"}):
            with self.assertRaises(ValueError):
                score([bad], [task["sql"]], hidden=True)
        broken = dict(task, hidden=["not SQL"])
        self.assertEqual(score([broken], [task["sql"]])[0]["score"], 1)

    def test_formats(self):
        self.assertEqual(extract_sql("```sql\nSELECT 1\n```"), "SELECT 1")
        self.assertEqual(extract_sql("Here it is:\n```\nSELECT 1;\n```\nDone."), "SELECT 1;")
        self.assertEqual(extract_sql("  SELECT 1 "), "SELECT 1")
        two = "```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```"
        self.assertEqual(extract_sql(two), two)

    def test_bad_answers_score_zero_and_do_not_affect_the_next(self):
        task = sample()[0]
        bad = ["", "I do not know", "DROP TABLE hotels", "SELECT 1; SELECT 2", ENDLESS, "SELECT '\ud800'", "(" * 5000, "SELECT nothing FROM nowhere"]
        found = score([task] * (len(bad) + 1), bad + [task["sql"]])
        self.assertEqual([r["score"] for r in found], [0] * len(bad) + [1])

    def test_a_hanging_answer_is_killed(self):
        task = sample()[0]
        with patch.object(sql_score, "ANSWER_SECONDS", 0.1):
            self.assertEqual(score([task], [ENDLESS])[0], dict(score=0, status="killed"))
        self.assertEqual(score([task], [task["sql"]])[0]["score"], 1)

    def test_memory_limit_is_enforced_by_the_system(self):
        code = ("import sql_score\nsql_score.limit_memory(200)\ntry:\n    bytearray(400 * 2 ** 20)\n"
                "except MemoryError:\n    print('refused')")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=sql_tasks.PLAN.parent, timeout=60)
        self.assertEqual(done.stdout.strip(), "refused", done.stderr)

    def test_a_failing_correct_query_raises(self):
        with self.assertRaises(RuntimeError):
            score([dict(sample()[0], sql="SELECT missing FROM nowhere")], ["SELECT 1"])


class MutationTests(unittest.TestCase):
    def test_kinds(self):
        sql = "SELECT DISTINCT a.x FROM a JOIN b ON b.k = a.id WHERE a.x >= 3 AND a.y = 'u' ORDER BY a.x DESC, a.y LIMIT 2"
        found = {(k, q) for k, _, q in mutations(sql, {"b.k": "b.id"}, {"'u'": "'v'"})}
        for kind, query in (
                ("missing filter", sql.replace("a.x >= 3 AND ", "")), ("missing filter", sql.replace(" AND a.y = 'u'", "")),
                ("off-by-one", sql.replace(">=", ">")), ("off-by-one", sql.replace("LIMIT 2", "LIMIT 3")),
                ("wrong join", sql.replace("JOIN", "LEFT JOIN")), ("wrong join", sql.replace("b.k", "b.id")),
                ("wrong join", sql.replace(" ON b.k = a.id", "")), ("DISTINCT", sql.replace("DISTINCT ", "")),
                ("wrong value", sql.replace("'u'", "'v'")), ("order", sql.replace("DESC, a.y", "DESC"))):
            self.assertIn((kind, " ".join(sql_tasks.mutations.__globals__["TOKEN"].findall(query))), found)

    def test_constant_and_empty(self):
        connection = connect("", "")
        rows = [(1, "a'b", None), (2, "c", 3)]
        self.assertEqual(run(connection, constant(rows)), rows)
        self.assertEqual(run(connection, empty(2)), [])

    def test_saved_audit(self):
        report = json.loads(sql_audit.REPORT.read_text(encoding="utf-8"))
        self.assertEqual(set(report["structures"]), set(STRUCTURES))
        self.assertTrue(all(s["share"] >= 0.95 for s in report["structures"].values()))
        for row in report["equivalent"]:
            self.assertTrue(sql_tasks.may_be_equivalent(row["kind"], row["detail"]), row)


if __name__ == "__main__":
    unittest.main()

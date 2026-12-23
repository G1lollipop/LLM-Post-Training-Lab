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
from sql_equivalence import DOMAIN, RULES, canonical, proof
from sql_score import extract_sql, score
from sql_structures import NOVELTY, NOVELTY_CLASSES, SCHEMA_SPLITS, SCHEMAS, STRUCTURES, skeleton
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


def judge(tasks, answers, **options):
    """score() for tasks that belong to no set."""
    sql_tasks.allow_for_tests_only(tasks)
    return score(tasks, answers, **options)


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
        self.assertEqual(sql_tasks.plan(hash_sets=False), {k: saved[k] for k in ("structures", "schemas", "novelty")})
        self.assertEqual({k.split(":")[0] for k in saved["sets"]}, set(SETS))
        self.assertEqual(set(saved["made_with"]), {"python", "sqlite"})

    def test_small_part_of_a_saved_set_is_reproduced(self):
        self.assertEqual(len(sql_tasks.load_practice("dev_new")), 72)    # Raises if the hash differs.

    def test_load_checks_the_saved_hash(self):
        with patch.object(sql_tasks, "structure_splits", lambda: dict(dev=["filter_or"])), self.assertRaisesRegex(RuntimeError, "differs"):
            sql_tasks.load_practice("dev_new")
        with self.assertRaisesRegex(ValueError, "No saved hash"):
            sql_tasks.load_practice("online", 987654)

    def test_every_final_structure_has_a_novelty_label(self):
        self.assertEqual(set(NOVELTY), set(structure_splits()["final"]))
        self.assertEqual(set(NOVELTY.values()), set(NOVELTY_CLASSES))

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
            warmup, online = (sql_tasks.build(n, 5) for n in ("warmup", "online"))
            self.assertEqual(warmup, sql_tasks.build("warmup", 5))
            self.assertNotEqual(warmup, sql_tasks.build("warmup", 6))
        self.assertEqual([sum(t["structure"] == n for t in warmup) for n in ("filter", "group_having", "three_anti")],
                         [sql_tasks.WARMUP] * 3)
        self.assertEqual(len({t["id"] for t in warmup + online}), len(warmup) + len(online))
        self.assertTrue(all("hidden" not in t for t in warmup + online))

    def test_sets_need_the_right_seed(self):
        for name, seed in (("online", None), ("final_new", 1)):
            with self.assertRaises(ValueError):
                sql_tasks.build(name, seed)


class AccessTests(unittest.TestCase):
    """Only unchanged tasks from a load function can be shown to a model or scored."""

    def setUp(self):
        structures = dict(train=["filter"], dev=["filter_or"], final=["filter_and"])
        for patcher in (patch.object(sql_tasks, "structure_splits", lambda: structures), patch.object(sql_tasks, "_loaded", set()),
                        patch.object(sql_tasks, "set_hash", self.any_set)):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def any_set(value, original=sql_tasks.set_hash):
        """The saved hash for a whole set, because the sets here are cut down. The real one for a single task."""
        saved = json.loads(sql_tasks.PLAN.read_text(encoding="utf-8"))["sets"]
        return saved[sql_tasks.set_key(value[0]["set"], 0 if value[0]["set"] in sql_tasks.TRAINING else None)]["sha256"] \
            if isinstance(value, list) else original(value)

    def test_practice_never_returns_final_tasks(self):
        for name in sql_tasks.FINAL:
            with self.assertRaises(ValueError):
                sql_tasks.load_practice(name)
            for options in ({}, dict(final_evaluation=False), dict(final_evaluation="yes")):
                with self.assertRaises(ValueError):
                    sql_tasks.load_final(name, **options)
        with self.assertRaises(ValueError):
            sql_tasks.load_final("dev_new", final_evaluation=True)
        self.assertEqual({t["set"] for t in sql_tasks.load_final("final_new", final_evaluation=True)}, {"final_new"})

    def test_unknown_altered_or_relabelled_tasks_are_rejected(self):
        final = sql_tasks.build("final_new")[0]
        task = sql_tasks.load_practice("dev_new")[0]
        self.assertEqual(score([task], [task["sql"]], hidden=True)[0]["score"], 1)
        self.assertIn(task["question"], sql_tasks.messages(json.loads(json.dumps(task)))[1]["content"])
        unlabelled = {k: v for k, v in final.items() if k != "set"}
        for bad in (final, unlabelled, dict(final, set="dev_new"), dict(final, set="online"), dict(task, set="online"),
                    dict(task, question="Other"), dict(task, databases=task["databases"][:1]), {k: v for k, v in task.items() if k != "set"}):
            with self.assertRaisesRegex(ValueError, "Unknown or altered"):
                sql_tasks.messages(bad)
            with self.assertRaisesRegex(ValueError, "Unknown or altered"):
                score([task, bad], ["SELECT 1"] * 2)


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
                rows = results(dict(task, schema=schema), task["sql"], (seed, backwards))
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

    def test_hidden_databases_do_not_change_the_visible_task(self):
        task = make_task("join", "farm", "same", hidden=True)
        hidden = task.pop("hidden")
        self.assertEqual(task, make_task("join", "farm", "same"))
        self.assertEqual(len(hidden), sql_tasks.DATABASES)

    def test_a_failed_choice_of_hidden_databases_keeps_the_question(self):
        expected, real, calls = make_task("join", "farm", "same"), sql_tasks.choose_databases, []

        def fail_first_hidden(*arguments):
            calls.append(1)
            return real(*arguments) if len(calls) != 2 else None

        with patch.object(sql_tasks, "choose_databases", fail_first_hidden):
            task = make_task("join", "farm", "same", hidden=True)
        self.assertEqual(len(calls), 3)
        self.assertEqual({k: v for k, v in task.items() if k != "hidden"}, expected)

    def test_difference_is_zero_without_rows(self):
        task = next(t for t in sample() if t["structure"] == "difference")
        self.assertEqual(results(task, task["sql"], [""]), [[(0,)]])


class ScoreTests(unittest.TestCase):
    def test_correct_queries_pass_on_visible_and_hidden_databases(self):
        self.assertEqual({r["status"] for r in judge(sample(), [t["sql"] for t in sample()], hidden=True)}, {"none"})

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
        for task, answer, result in zip(tasks, answers, judge(tasks, answers, hidden=True)):
            self.assertEqual(result["score"], 1, f"{result} {task['sql']} | {answer}")

    @staticmethod
    def matches(name, schema, values, task):
        return (render(STRUCTURES[name][0], SCHEMAS[schema], values) == task["sql"]
                and sql_tasks.ask(STRUCTURES[name][1], SCHEMAS[schema], values) == task["question"])

    def test_wrong_queries_fail(self):
        tasks, queries = [], []
        for task in sample()[::4]:
            for kind, detail, sql in sql_audit.wrong_answers(task):
                if kind not in sql_audit.SEPARATE and not sql_tasks.may_be_equivalent(kind, detail):
                    tasks.append(task)
                    queries.append(sql)
        self.assertGreater(len(tasks), 200)
        passed = [q for q, r in zip(queries, judge(tasks, queries)) if r["score"]]
        self.assertEqual(passed, [])

    def test_distinct_inside_an_aggregate_fails(self):
        tasks = [t for t in sample() if "SUM(" in t["sql"]]
        self.assertGreater(len(tasks), 8)
        found = judge(tasks, [t["sql"].replace("SUM(", "SUM(DISTINCT ") for t in tasks])
        self.assertEqual({r["score"] for r in found}, {0})

    def test_one_wrong_database_is_enough_to_fail(self):
        task = next(t for t in sample() if t["structure"] == "filter")
        task = dict(task, databases=task["databases"][:3] + [task["databases"][3] + "\nDELETE FROM " + re.search(
            r"FROM (\w+)", task["sql"])[1] + ";"])
        first = constant(results(task, task["sql"], task["databases"])[0])
        self.assertEqual([r["score"] for r in judge([task] * 2, [task["sql"], first])], [1, 0])

    def test_hidden_databases_are_refused_for_training_and_ignored_by_default(self):
        task = sample()[0]
        for bad in (dict(task, set="online"), dict(task, set="warmup"), {k: v for k, v in task.items() if k != "hidden"}):
            with self.assertRaises(ValueError):
                judge([bad], [task["sql"]], hidden=True)
        broken = dict(task, hidden=["not SQL"])
        self.assertEqual(judge([broken], [task["sql"]])[0]["score"], 1)

    def test_formats(self):
        self.assertEqual(extract_sql("```sql\nSELECT 1\n```"), "SELECT 1")
        self.assertEqual(extract_sql("Here it is:\n```\nSELECT 1;\n```\nDone."), "SELECT 1;")
        self.assertEqual(extract_sql("  SELECT 1 "), "SELECT 1")
        two = "```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```"
        self.assertEqual(extract_sql(two), two)
        self.assertEqual(extract_sql("````sql\nSELECT 1\n````"), "SELECT 1")
        self.assertEqual(extract_sql("````python\nSELECT 1\n````"), "````python\nSELECT 1\n````")
        for mixed in ("```python\nx = 1\n```sql\nSELECT 1\n```", "```python\nx = 1\n```\n```sql\nSELECT 1\n```", "```python\nSELECT 1\n```"):
            self.assertEqual(extract_sql(mixed), mixed)
        task = sample()[0]
        answer = "```python\nx = 1\n```\n```sql\n" + task["sql"] + "\n```"
        self.assertEqual(judge([task], [answer])[0]["score"], 0)

    def test_bad_answers_score_zero_and_do_not_affect_the_next(self):
        task = sample()[0]
        bad = ["", "I do not know", "DROP TABLE hotels", "SELECT 1; SELECT 2", ENDLESS, "SELECT '\ud800'", "(" * 5000, "SELECT nothing FROM nowhere"]
        found = judge([task] * (len(bad) + 1), bad + [task["sql"]])
        self.assertEqual([r["score"] for r in found], [0] * len(bad) + [1])

    def test_a_hanging_answer_is_killed(self):
        task = sample()[0]
        judge([task], [task["sql"]])               # The task is checked here, with the normal limit.
        with patch.object(sql_score, "ANSWER_SECONDS", 0.1):
            self.assertEqual(judge([task], [ENDLESS])[0], dict(score=0, status="killed"))
        self.assertEqual(judge([task], [task["sql"]])[0]["score"], 1)

    def test_memory_limit_is_enforced_by_the_system(self):
        code = ("import sql_score\nsql_score.limit_memory(200)\ntry:\n    bytearray(400 * 2 ** 20)\n"
                "except MemoryError:\n    print('refused')")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=sql_tasks.PLAN.parent, timeout=60)
        self.assertEqual(done.stdout.strip(), "refused", done.stderr)

    def test_a_task_without_databases_raises(self):
        task = sample()[0]
        for answer in ("", "DROP TABLE x", task["sql"]):
            with self.assertRaises(ValueError):
                judge([dict(task, databases=[])], [answer])

    def test_a_broken_task_raises_whatever_the_answer_is(self):
        task, late = sample()[0], sample()[0]["databases"]
        slow_later = "SELECT CASE WHEN (SELECT COUNT(*) FROM s) = 0 THEN 1 ELSE (" + ENDLESS + ") END"
        broken = dict(
            seed=dict(task, databases=["NOT SQL;"]), later_seed=dict(task, databases=late[:3] + ["NOT SQL;"]),
            schema=dict(task, schema=""), missing=dict(task, sql="SELECT missing FROM nowhere"),
            surrogate=dict(task, sql="SELECT '\ud800'"), endless=dict(task, sql=ENDLESS),
            endless_later=dict(schema="CREATE TABLE s (x INTEGER);", sql=slow_later, ordered=False,
                               databases=["", "INSERT INTO s VALUES (1);"]))
        for name, bad in broken.items():
            for answer in ("SELECT 'wrong'", "", "x" * 5000):
                with self.subTest(name), self.assertRaisesRegex(RuntimeError, "broken"):
                    judge([bad], [answer])

    def test_a_correct_query_over_the_answer_limit_raises(self):
        with patch.object(sql_score, "ANSWER_SECONDS", 0.1), self.assertRaisesRegex(RuntimeError, "killed"):
            judge([dict(sample()[0], sql=ENDLESS)], ["SELECT 1"])

    def test_a_changed_verifier_raises(self):
        with patch.object(sql_score, "VERIFIER_SHA256", "0" * 64), self.assertRaisesRegex(RuntimeError, "changed"):
            judge([sample()[0]], ["SELECT 1"])

    def test_long_answers_never_reach_the_worker(self):
        task, sent = sample()[0], []
        judge([task], [task["sql"]])
        with patch.object(sql_score.Worker, "ask", lambda self, job: sent.append(job)):
            found = judge([task] * 2, ["x" * (sql_score.MAX_BYTES + 1), "\u00e9" * (sql_score.MAX_BYTES // 2 + 1)])
        self.assertEqual(found, [dict(score=0, status="too_long")] * 2)
        self.assertEqual(sent, [])

    def test_a_blocked_write_ends(self):
        worker = sql_score.Worker()
        self.addCleanup(worker.close)
        task = sample()[0]
        busy = dict(schema=task["schema"], gold=task["sql"], answer=ENDLESS, ordered=False, databases=task["databases"])
        worker.process.stdin.write(json.dumps(busy) + "\n")
        worker.process.stdin.flush()
        with patch.object(sql_score, "ANSWER_SECONDS", 0.2):     # The worker is busy for 0.5 s and does not read.
            self.assertIsNone(worker.ask(dict(busy, answer="x" * 10 ** 7)))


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
        connection.close()

    def test_agreement_on_samples_is_not_equivalence(self):
        """A query that the first audit wrongly called equivalent. It agrees on the visible and on 200 random databases."""
        task = make_task("group_top", "hotels", "train:0:0")
        wrong = task["sql"].replace("COUNT(*)", "COUNT(DISTINCT chain_id)")
        self.assertEqual(task["id"][:10], "b8731c5886")
        self.assertEqual(judge([task], [wrong])[0]["score"], 1)
        self.assertIsNone(proof(task["sql"], wrong, SCHEMAS["hotels"]))

        def database(number):
            return connect(task["schema"], sql_tasks.database("hotels", {}, random.Random(f"sql:extra:hotels:{number}")))

        sampled, witness = [database(i) for i in range(sql_audit.EXTRA)], database(201)
        self.assertEqual(sql_audit.classify(task, wrong, [1], sampled), ("unresolved", None))
        self.assertEqual(sql_audit.classify(task, wrong, [1], sampled + [witness]), ("missed", None))
        self.assertIn(201, sql_audit.KNOWN["hotels"])
        self.assertEqual(sql_audit.classify(task, wrong, [1, 0], sampled), ("missed", None))     # Hidden databases count too.
        proven = task["sql"].replace("COUNT(*)", "COUNT(DISTINCT hotel_id)")
        self.assertEqual(sql_audit.classify(task, proven, [1], sampled), ("equivalent", [4]))
        for connection in sampled + [witness]:
            connection.close()

    def test_a_refuted_proof_stops_the_audit(self):
        task = sample()[0]
        with self.assertRaisesRegex(RuntimeError, "proof"):
            sql_audit.classify(task, task["sql"], [0], [])

    def test_unresolved_queries_widen_the_range(self):
        found = sql_audit.share([sql_audit.Counter(caught=90, missed=5, unresolved=5, equivalent=7)])
        self.assertEqual((found["at_least"], found["at_most"]), (0.9, round(90 / 95, 4)))

    def test_proofs(self):
        schema = SCHEMAS["hotels"]
        join = "SELECT hotels.name FROM hotels {}JOIN bookings ON bookings.hotel_id = hotels.hotel_id {}"
        up = "SELECT {} FROM bookings {}JOIN hotels ON bookings.hotel_id = hotels.hotel_id"
        group = "GROUP BY hotels.hotel_id HAVING "
        for rules, a, b in (
                ([1], "SELECT name FROM hotels WHERE rooms > 3", "SELECT name FROM hotels WHERE rooms >= 4"),
                (None, "SELECT name FROM hotels WHERE rooms > 3", "SELECT name FROM hotels WHERE rooms >= 3"),
                ([5], "SELECT name FROM hotels", "SELECT DISTINCT name FROM hotels"),
                (None, "SELECT city FROM hotels", "SELECT DISTINCT city FROM hotels"),
                (None, join.format("", ""), join.format("", "").replace("SELECT", "SELECT DISTINCT")),
                (None, join.format("", ""), join.format("LEFT ", "")),
                ([2], join.format("", "WHERE bookings.year = 2020"), join.format("LEFT ", "WHERE bookings.year = 2020")),
                (None, join.format("", "WHERE bookings.year = 2020 OR hotels.rooms = 1"), join.format("LEFT ", "WHERE bookings.year = 2020 OR hotels.rooms = 1")),
                ([2], join.format("", group + "COUNT(*) >= 2"), join.format("LEFT ", group + "COUNT(*) >= 2")),
                (None, join.format("", group + "COUNT(*) >= 1"), join.format("LEFT ", group + "COUNT(*) >= 1")),
                (None, join.format("", group + "COUNT(*) <= 2"), join.format("LEFT ", group + "COUNT(*) <= 2")),
                ([2], up.format("bookings.nights", ""), up.format("bookings.nights", "LEFT ")),
                (None, up.format("bookings.nights", ""), up.format("bookings.nights", "LEFT ") + " AND hotels.rooms = 1"),
                ([4], up.format("COUNT(*)", ""), up.format("COUNT(DISTINCT bookings.booking_id)", "")),
                (None, up.format("COUNT(*)", ""), up.format("COUNT(DISTINCT hotels.hotel_id)", "")),
                (None, "SELECT COUNT(*) FROM hotels", "SELECT COUNT(DISTINCT chain_id) FROM hotels"),
                (None, "SELECT COUNT(*) FROM hotels", "SELECT COUNT(renovated_in) FROM hotels"),
                ([3], "SELECT COUNT(*) FROM hotels", "SELECT COUNT(rooms) FROM hotels"),
                ([6], "SELECT COUNT(*) FROM hotels", "SELECT COUNT(*) FROM hotels LIMIT 1"),
                (None, "SELECT city, COUNT(*) FROM hotels GROUP BY city", "SELECT city, COUNT(*) FROM hotels GROUP BY city LIMIT 1"),
                ([7], "SELECT COUNT(*) FROM (SELECT city FROM hotels GROUP BY city HAVING COUNT(*) >= 2)",
                 "SELECT COUNT(*) FROM (SELECT name FROM hotels GROUP BY city HAVING COUNT(*) >= 2)"),
                ([0], "SELECT COUNT(*) FROM hotels", "SELECT COUNT ( * ) FROM hotels")):
            self.assertEqual(proof(a, b, schema), rules, b)

    def test_rule_1_holds_only_in_the_domain(self):
        """SQLite accepts 46.5 in an INTEGER column. A reviewer's database shows that the pair differs there."""
        task = make_task("group_sort", "hotels", "train:0:0")
        changed = task["sql"].replace("rooms > 46", "rooms >= 47")
        self.assertEqual(task["id"][:10], "9f58c8423c")
        self.assertEqual(proof(task["sql"], changed, SCHEMAS["hotels"]), [1])
        rows = "INSERT INTO chains VALUES (1, 'Italy', 'X'); INSERT INTO hotels VALUES (1, {}, 'Lyon', NULL, {}, 'A');"
        outside = connect(task["schema"], rows.format(1, 46.5))
        self.assertEqual((run(outside, task["sql"]), run(outside, changed)), ([("Lyon", 1)], []))
        no_parent, inside = connect(task["schema"], rows.format(2, 47)), connect(task["schema"], rows.format(1, 47))
        for connection, message in ((outside, "hotels.rooms"), (no_parent, "foreign key")):
            with self.assertRaisesRegex(ValueError, message):
                sql_audit.check_domain(connection)
        self.assertEqual(run(sql_audit.check_domain(inside), task["sql"]), run(inside, changed))
        for connection in (outside, no_parent, inside):
            connection.close()

    def test_rules_refuse_other_query_forms(self):
        """Pairs that differ on a database in the domain. A reviewer found the first of each rule."""
        join = "SELECT hotels.name FROM hotels {}JOIN bookings ON bookings.hotel_id = hotels.hotel_id "
        grouped = "SELECT COUNT(*) FROM (SELECT {} FROM hotels GROUP BY {}) {}"
        connection = connect(sql_tasks.table_sql("hotels"), """
            INSERT INTO chains VALUES (1, 'Italy', 'X'), (2, 'Spain', 'Y');
            INSERT INTO hotels VALUES (1, 1, 'Lyon', NULL, 46, 'A'), (2, 1, 'Oslo', NULL, 48, 'B'), (3, 1, 'Oslo', NULL, 48, 'C');
            INSERT INTO bookings VALUES (1, 2, 'app', 2, 2023), (2, 2, 'app', 2, 2023);""")
        sql_audit.check_domain(connection)
        for a, b in (
                *((join.format("") + rest, join.format("LEFT ") + rest) for rest in (
                    "WHERE bookings.year = 2023 IS NULL", "WHERE bookings.year = 2023 IS NOT 1", "WHERE NOT bookings.year = 2023 IS NOT NULL")),
                ("SELECT city FROM hotels UNION SELECT COUNT(*) FROM bookings", "SELECT city FROM hotels UNION SELECT COUNT(*) FROM bookings LIMIT 1"),
                ("SELECT COUNT(*) OVER () FROM hotels", "SELECT COUNT(*) OVER () FROM hotels LIMIT 1"),
                ("SELECT MAX(rooms, 1) FROM hotels", "SELECT MAX(rooms, 1) FROM hotels LIMIT 1"),
                (grouped.format("city", "1", ""), grouped.format("name", "1", "")),
                (grouped.format("city", "city", "WHERE city = 'Oslo'"), grouped.format("name", "city", "WHERE city = 'Oslo'")),
                ("SELECT name FROM hotels WHERE rooms > 15 * 3", "SELECT name FROM hotels WHERE rooms >= 16 * 3"),
                ("SELECT name FROM hotels WHERE rooms / 10.0 > 4", "SELECT name FROM hotels WHERE rooms / 10.0 >= 5"),
                ("SELECT COUNT(*) FROM hotels, bookings", "SELECT COUNT(*) FROM hotels, chains, bookings")):
            first, second = run(connection, a), run(connection, b)
            self.assertIsNone(proof(a, b, SCHEMAS["hotels"]), b)
            self.assertIsNotNone(first, a)
            self.assertFalse(sql_tasks.same(first, second, False), b)          # Also if the second query fails.
        connection.close()

    def test_rewriting_keeps_every_result(self):
        """The rewritten form of each correct query and of its proven variants, on databases down to a few rows."""
        for task in sample():
            name, sql = task["schema_name"], task["sql"]
            forms = {canonical(sql, SCHEMAS[name])} | {w[2] for w in sql_tasks.wrong_queries(sql, name) if proof(sql, w[2], SCHEMAS[name]) is not None}
            for seed in range(6):
                connection = connect(task["schema"], sql_tasks.database(name, {}, random.Random(seed)))
                if seed > 2:                       # The last table has no table that points to it.
                    connection.execute(f"DELETE FROM {re.findall(r'CREATE TABLE (.*?) ', task['schema'])[-1]} WHERE rowid % {seed} > 0")
                correct = run(connection, sql)
                for form in forms:
                    self.assertTrue(sql_tasks.same(correct, run(connection, form), task["ordered"]), f"{sql} | {form}")
                connection.close()

    def test_saved_audit(self):
        report = json.loads(sql_audit.REPORT.read_text(encoding="utf-8"))
        self.assertEqual(set(report["structures"]), set(STRUCTURES))
        self.assertTrue(all(s["used_by_generator"]["at_least"] == 1 for s in report["structures"].values()))
        self.assertEqual(report["rules"], {str(k): v for k, v in RULES.items()})
        self.assertEqual(report["domain"], DOMAIN)
        self.assertTrue(all(row["rules"] for row in report["equivalent"]))
        unit = report["held_out"]["wrong unit"]
        self.assertEqual((unit["caught"], unit["wrong"], unit["missed"], unit["missed_with_hidden"]), (942, 986, 44, 9))
        text = json.dumps(dict(report, missed_practice=[]))
        self.assertNotIn("SELECT", text)
        self.assertFalse([r for r in report["missed_practice"] if r["set"] in sql_tasks.FINAL])

    def test_audit_of_final_tasks_returns_no_queries(self):
        final = [dict(sample()[0], set="final_new")]
        sql_tasks.allow_for_tests_only(final)
        with patch.object(sql_audit, "load_final", lambda *a, **k: final), patch.object(sql_audit, "build", lambda *a, **k: final):
            part = sql_audit.audit("final_new", {final[0]["schema_name"]: []})
        self.assertTrue(part["passed"])
        self.assertNotIn("SELECT", json.dumps(part))


if __name__ == "__main__":
    unittest.main()

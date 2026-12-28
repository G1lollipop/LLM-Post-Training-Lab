"""CPU tests of the SQL agent without the schema in the prompt. Tiny databases and a tiny tokenizer, no data and no download."""
import json
import os
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import spider_copies
import spider_sql
import sql_agent
from sql_agent import DONE, END
import sql_hidden as hidden
import sql_hidden_check as check
import sql_hidden_stats as stats
from sql_hidden import ERRORS, MAX_CALLS, REPEATS, HiddenEpisode, call_text, lookups, parse, plain
from sql_hidden_runner import HiddenRunner
from tests.test_sql_agent import PIECES, tiny_tokenizer

SCRIPT = """CREATE TABLE singer (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INT);
CREATE TABLE "Song List" (song_id INTEGER PRIMARY KEY, singer_id INT REFERENCES singer (id), title TEXT);
CREATE TABLE venue (city TEXT);
INSERT INTO singer VALUES (1, 'Ann', 30), (2, 'Bo', 25), (3, 'Cy', 41);
INSERT INTO "Song List" VALUES (1, 3, 'A'), (2, 3, 'B'), (3, 1, 'C');
INSERT INTO venue VALUES ('Oslo');"""
ONE = "SELECT name FROM singer WHERE age > 30"
TWO = 'SELECT T1.name, count(*) FROM singer AS T1 JOIN "Song List" AS T2 ON T1.id = T2.singer_id GROUP BY T1.id'
LISTING = '3 tables: singer, "Song List", venue'
LIST, SINGER = call_text("list_tables"), call_text("describe_table", "singer")
query = lambda sql: call_text("execute_sql", sql)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name) / "data/database/music.sqlite"
        path.parent.mkdir(parents=True)
        connection = sqlite3.connect(path)
        connection.executescript(SCRIPT)
        connection.close()
        cls.enterClassContext(patch.dict(os.environ, SPIDER_DIR=folder.name))
        cls.runner = cls.enterClassContext(HiddenRunner())
        cls.items = [dict(id=f"train-{i:04}", db_id="music", question=f"Question {i}?", query=q, sql={}) for i, q in enumerate((ONE, TWO))]
        cls.tasks = hidden.prepare(cls.items, cls.runner)
        cls.tok = tiny_tokenizer(folder.name)

    def play(self, *turns, task=0, **more):
        episode = HiddenEpisode(dict(self.tasks[task], **more), self.runner)
        return episode, [episode.step(text, True) for text in turns]


class ParserTests(unittest.TestCase):
    def test_every_form_has_one_meaning(self):
        for text, expected in {
                LIST: ("call", ("list_tables", None)), "First the tables.\n" + LIST + "\n": ("call", ("list_tables", None)),
                SINGER: ("call", ("describe_table", "singer")), query("SELECT 1 < 2"): ("call", ("execute_sql", "SELECT 1 < 2")),
                LIST + SINGER: ("invalid", "several_calls"), LIST + "\nDone.": ("invalid", "text_after_call"), SINGER + "x": ("invalid", "text_after_call"),
                SINGER.replace("=table", "=name"): ("invalid", "malformed_call"), query("x").replace("=query", "=table"): ("invalid", "malformed_call"),
                SINGER.replace("describe", "drop"): ("invalid", "unknown_tool"), "<tool_call>\n<function=describe_table>\n</function>\n</tool_call>": ("invalid", "malformed_call"),
                LIST.replace("</function>", ""): ("invalid", "malformed_call"), SINGER.replace("describe_table", "list_tables"): ("invalid", "malformed_call"),
                LIST + "<tool_response>": ("forged", None), DONE: ("reply", None), "": ("reply", None)}.items():
            with self.subTest(text=text):
                self.assertEqual(parse(text), expected)

    def test_queries_are_read_as_in_the_old_environment(self):
        generator = random.Random(1)
        for _ in range(20_000):
            text = "".join(generator.choices(PIECES, k=generator.randint(0, 9)))
            (kind, content), (old, before) = parse(text), sql_agent.parse(text)
            self.assertEqual(kind, old)
            if kind == "call":
                self.assertEqual(content, ("execute_sql", before))


class LookupTests(Fixture):
    def test_the_prompt_does_not_show_the_schema(self):
        for task in self.tasks:
            text = self.tok.decode(hidden.prompt_ids(self.tok, task))
            for word in ("singer", "Song", "CREATE", "music"):
                self.assertNotIn(word, text)
        self.assertIn("list_tables", text)
        self.assertNotIn("list_tables", self.tok.decode(hidden.prompt_ids(self.tok, dict(task, blind=True), self.tasks)))

    def test_a_whole_episode(self):
        episode, seen = self.play(LIST, SINGER, call_text("describe_table", '"song list"'), query(TWO), DONE, task=1)
        self.assertEqual(seen[:2], [LISTING, "CREATE TABLE singer (id INTEGER, name TEXT, age INT, PRIMARY KEY (id));"])
        self.assertIn("FOREIGN KEY (singer_id) REFERENCES singer (id)", seen[2])
        self.assertTrue(seen[3].startswith("2 rows, 2 columns"))
        record = episode.record()
        self.assertEqual((record["status"], record["reward"], record["listed"]), ("correct", 1, True))
        self.assertEqual((record["described"], record["needed"]), (["singer", "song list"], ["singer", "song list"]))
        self.assertEqual((record["queries"][0]["tables"], record["queries"][0]["unseen"]), (["singer", "song list"], []))
        json.dumps(record)

    def test_lookups_earn_nothing_and_a_guess_is_counted(self):
        self.assertEqual(self.play(LIST, SINGER, DONE)[0].status, "no_query")
        looked, guess, late = (self.play(*turns)[0].record() for turns in ([LIST, SINGER, query(ONE), DONE], [query(ONE), DONE], [query(ONE), SINGER, DONE]))
        self.assertEqual([r["reward"] for r in (looked, guess, late)], [1, 1, 1])
        self.assertEqual([r["queries"][-1]["unseen"] for r in (looked, guess, late)], [[], ["singer"], ["singer"]])
        found = lookups([dict(samples=[r]) for r in (looked, guess, late)])
        self.assertEqual([round(found[k], 3) for k in ("grounded", "guessed", "guessed_of_right", "listed_first", "described_first")], [.333, .667, .667, .333, .333])
        self.assertEqual((found["calls"], found["most_calls"]), (2, 3))
        for turns, reason in (([LIST] * REPEATS, "table_missing"), ([SINGER] * REPEATS, "did_not_finish"), ([query("SELECT name FROM singer"), DONE], "table_missing"),
                              ([SINGER, query("SELECT nothing FROM singer"), DONE], "failed_query"), ([SINGER, query("SELECT name FROM singer"), DONE], "wrong_result")):
            self.assertEqual(hidden.failure(self.play(*turns)[0].record()), reason)

    def test_the_names_are_only_in_the_lookups(self):
        for sql in ("SELECT name FROM sqlite_master", 'SELECT sql FROM "SQLite_Schema"', "SELECT * FROM pragma_table_info('singer')", "SELECT name FROM sqlite_sequence",
                    "SELECT count(*) FROM main . [sqlite_sequence]", "SELECT 1 FROM singer WHERE name IN (SELECT name FROM temp.sqlite_master)"):
            episode, seen = self.play(query(sql))
            self.assertEqual((seen, episode.queries), ([f"Error: {ERRORS['catalog_query']}"], []), sql)
        self.assertEqual(self.play(query("PRAGMA table_list"))[0].queries[0]["status"], "forbidden_statement")
        # The words alone are allowed.
        for sql in ("SELECT name FROM singer WHERE name = 'pragma'", "SELECT name AS sqlite_master FROM singer -- pragma"):
            self.assertEqual(self.play(query(sql))[0].queries[0]["status"], "ok")
        self.assertEqual(self.play(call_text("describe_table", "nobody"))[1], [f"Error: {ERRORS['unknown_table']}"])
        self.assertEqual(self.play(LIST, SINGER, blind=True)[1], [f"Error: {ERRORS['unknown_tool']}"] * 2)

    def test_endings_and_the_limit_of_calls(self):
        episode, seen = self.play(*[query(f"SELECT {i}") for i in range(MAX_CALLS)])
        self.assertEqual([s.endswith("No calls left. Finish with a short reply.") for s in seen], [False] * (MAX_CALLS - 1) + [True])
        self.assertIsNone(episode.step(query(ONE), True))
        self.assertEqual(episode.status, "out_of_turns")
        for turns, status in (([query(ONE), LIST, DONE], "correct"), ([query("SELECT name FROM singer"), DONE], "wrong"), ([query("SELECT x FROM singer"), DONE], "sql_error"),
                              ([query("SELECT 1"), DONE], "no_table"), ([LIST + "<|im_end|>"], "forged")):
            self.assertEqual(self.play(*turns)[0].status, status)
        episode = HiddenEpisode(self.tasks[0], self.runner)
        episode.step(LIST, False)
        self.assertEqual(episode.status, "out_of_tokens")

    def test_a_refused_query_is_not_the_answer(self):
        episode, _ = self.play(SINGER, query(ONE), query("SELECT * FROM sqlite_sequence"), DONE)
        self.assertEqual((episode.status, [t[2] for t in episode.turns]), ("correct", ["describe_table", "call", "catalog_query", "reply"]))

    def test_the_tables_of_a_query_are_those_that_sqlite_reads(self):
        for sql, expected in {
                ONE: ["singer"], TWO: ["singer", "song list"], "SELECT 1 FROM singer, venue": ["singer", "venue"], "SELECT count(*) FROM SINGER": ["singer"],
                "SELECT 1 FROM main.singer s JOIN `Song List`": ["singer", "song list"], "SELECT 1 FROM (SELECT * FROM venue) WHERE 'singer' IN (SELECT name FROM SINGER)": ["venue", "singer"],
                # The old reader of the text got these wrong.
                "SELECT * FROM (SELECT 1) AS x, singer": ["singer"], "SELECT * FROM venue, (SELECT 1) AS x, singer": ["venue", "singer"],
                "SELECT * FROM venue JOIN (SELECT 1) AS x ON 1=1, singer": ["venue", "singer"], "WITH singer AS (SELECT 1 AS name) SELECT name FROM singer": [],
                "WITH singer AS (SELECT 1 AS name) SELECT count(*) FROM singer": [], "SELECT (SELECT count(*) FROM venue), name, \"Song List\".title FROM singer JOIN \"Song List\"": ["venue", "singer", "song list"],
                "SELECT 1": [], "SELECT 1 FROM nobody": None, "SELECT 'singer": None, "": None}.items():
            with self.subTest(sql=sql):
                found = self.runner.run(self.tasks[0]["path"], sql).tables
                self.assertEqual(found if found is None else set(found), expected if expected is None else set(expected))

    def test_an_episode_counts_the_real_tables(self):
        for sql, tables, unseen in (("SELECT * FROM (SELECT 1) AS x, singer", ["singer"], []), ("SELECT * FROM venue JOIN (SELECT 1) AS x ON 1=1, singer", ["singer", "venue"], ["venue"]),
                                    ("WITH venue AS (SELECT 1 AS name) SELECT venue.name FROM venue, singer", ["singer"], [])):
            episode, _ = self.play(LIST, SINGER, query(sql), DONE)
            self.assertEqual((sorted(episode.queries[0]["tables"]), episode.queries[0]["unseen"]), (tables, unseen), sql)

    def test_a_column_that_is_called_like_a_table(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "t.sqlite"
            connection = sqlite3.connect(path)
            connection.executescript("CREATE TABLE venue (singer TEXT); CREATE TABLE singer (id INT);")
            connection.close()
            self.assertEqual(self.runner.run(path, "SELECT (SELECT count(*) FROM venue), singer FROM venue").tables, ("venue",))

    def test_results_are_those_of_the_old_runner(self):
        with spider_sql.Runner() as old:
            for sql in (ONE, TWO, "SELECT 1", "SELECT x FROM singer", "DROP TABLE singer", "SELECT 'a", "SELECT * FROM singer, singer", "x" * 5000):
                a, b = (r.run(self.tasks[0]["path"], sql) for r in (self.runner, old))
                self.assertEqual([getattr(a, k) for k in ("status", "columns", "rows", "error", "reads_table")], [getattr(b, k) for k in ("status", "columns", "rows", "error", "reads_table")], sql)

    def test_names_with_quotes(self):
        for name, expected in {'"a""b"': 'a"b', "`a``b`": "a`b", "[A b]": "a b", " Singer ": "singer", '"Song List"': "song list", "a's": "a's", '"': '"', "": ""}.items():
            self.assertEqual(plain(name), expected)

    def test_a_query_that_fails_is_no_guess(self):
        """SQLite cannot compile it, so nobody knows its tables. Before, a wrong column in a described table counted as a guess."""
        wrong, unknown = (self.play(LIST, SINGER, query(sql), DONE)[0].record() for sql in ("SELECT nothing FROM singer", "SELECT 1 FROM nobody"))
        self.assertEqual([r["queries"][0]["unseen"] for r in (wrong, unknown)], [None, None])
        self.assertEqual(lookups([dict(samples=[wrong, unknown])])["guessed"], 0)

    def test_looking_up_first_needs_a_query(self):
        found = lookups([dict(samples=[self.play(LIST, SINGER, DONE)[0].record(), self.play(LIST, query(ONE), DONE)[0].record()])])
        self.assertEqual((found["listed_first"], found["described_first"], found["no_query"]), (.5, 0, .5))

    def test_the_same_call_for_the_third_time_ends_the_episode(self):
        for turns in ([LIST] * 3, [query(ONE), query(ONE + " ;"), query(ONE.replace(" ", "  "))], ["<tool_call>"] * 3, [SINGER, LIST, call_text("describe_table", '"Singer"'), SINGER]):
            episode, seen = self.play(*turns)
            self.assertEqual((episode.status, episode.reward, seen[-1]), ("repeated", 0, None))
        episode, _ = self.play(query("SELECT 'a' FROM singer"), query("SELECT 'A' FROM singer"), query("SELECT 'b' FROM singer"), query(ONE), query(TWO), query(ONE), DONE)
        self.assertEqual(episode.status, "correct")

    def test_all_output_of_an_episode_has_a_limit(self):
        with patch.object(hidden, "ALL_BYTES", 150):
            episode, seen = self.play(LIST, SINGER, call_text("describe_table", "Song List"), query(ONE), query("SELECT x FROM singer"), DONE)
        self.assertEqual(episode.reward, 0)
        self.assertLess(sum(len(s.split("\nNo room")[0].encode()) for s in seen[:-1]), 150 + 5 * len("… (cut)".encode()))
        self.assertIn("No room for more output", seen[2])
        self.assertEqual(episode.record()["described"], ["singer", "song list"])

    def test_the_summary_knows_the_new_tools(self):
        """That of sql_agent said that no episode called a tool, and left out refused lookups."""
        records = [dict(samples=[dict(self.play(*turns)[0].record(), tokens=1, length=2)]) for turns in ([LIST, SINGER, query(ONE), DONE], [call_text("describe_table", "nobody"), query("SELECT * FROM sqlite_master"), DONE])]
        self.assertEqual(sql_agent.summary(records)["called"], 0)
        found = hidden.summary(records)
        self.assertEqual((found["called"], round(found["invalid"], 3), found["score"], found["lookups"]["queries"]), (.5, round(2 / 7, 3), .5, .5))       # A refused call is none.

    def test_many_tables_are_no_error(self):
        with patch.object(hidden, "MAX_CALLS", 3):
            task = hidden.prepare(self.items[1:], self.runner)[0]
            with self.assertRaises(ValueError):
                hidden.trace_calls(task)

    def test_dev_and_test_stay_closed(self):
        for name in ("dev-0001", "test-0001"):
            with self.assertRaises(PermissionError):
                hidden.prepare([dict(self.items[0], id=name)], self.runner)


class TraceTests(Fixture):
    def test_a_trace_is_what_the_environment_would_show(self):
        for number, task in enumerate(self.tasks):
            steps = hidden.trace_calls(task)
            episode, seen = self.play(*[call_text(tool, value) for tool, value, _ in steps], DONE, task=number)
            self.assertEqual(seen[:-1], [observation for _, _, observation in steps])
            self.assertEqual((episode.reward, episode.record()["queries"][-1]["unseen"]), (1, []))

    def test_tokens_and_masks_follow_the_chat_template(self):
        for task in self.tasks:
            ids, flags = hidden.trace(self.tok, task)
            chat = hidden.messages(task) + hidden.messages(dict(question=""), [task])[2:-1]
            text = self.tok.apply_chat_template(chat, tools=hidden.TOOLS, tokenize=False)
            self.assertEqual(self.tok.decode(ids) + "\n", text)
            trained = self.tok.decode([t for t, f in zip(ids, flags) if f])
            self.assertEqual(trained, "".join(call_text(tool, value) + END for tool, value, _ in hidden.trace_calls(task)) + DONE + END)

    def test_the_old_rollout_plays_the_new_episodes(self):
        original = sql_agent.Episode
        with hidden.installed() as training:
            self.assertEqual((sql_agent.MAX_CALLS, training.summary), (MAX_CALLS, hidden.summary))       # train() writes the first one into settings.json.
            waiting = [LIST, SINGER, query(ONE), DONE]

            def sample(model, tok, contexts, limit, temperature):
                return [(tok.encode(waiting.pop(0) + END, add_special_tokens=False), True) for _ in contexts]
            records, ((ids, flags),) = training.play(torch.nn.Linear(1, 1), self.tok, self.tasks[:1], self.runner, sampler=sample)
            self.assertEqual((ids, flags), hidden.trace(self.tok, self.tasks[0]))              # The perfect episode is the trace.
        self.assertEqual((records[0]["samples"][0]["reward"], training.Episode), (1, original))
        self.assertEqual(sql_agent.MAX_CALLS, 3)
        with hidden.installed(self.tasks[1:]) as training:
            self.assertEqual(training.prompt_ids(self.tok, self.tasks[0]), hidden.prompt_ids(self.tok, self.tasks[0], self.tasks[1:]))


class CopyTests(Fixture):
    def test_copies_only_lose_rows_and_are_repeatable(self):
        with TemporaryDirectory() as one, TemporaryDirectory() as two:
            source = self.tasks[0]["path"]
            first, second = (spider_copies.paths_of(source, folder) for folder in (one, two))
            self.assertEqual(len(first), spider_copies.COPIES)
            whole, smaller = set(self.runner.run(source, "SELECT * FROM singer").rows), 0
            for a, b in zip(first, second):
                rows = [self.runner.run(path, "SELECT * FROM singer").rows for path in (a, b)]
                self.assertEqual(rows[0], rows[1])
                self.assertTrue(rows[0] and set(rows[0]) <= whole)
                smaller += len(rows[0]) < len(whole)
            self.assertGreater(smaller, 2)
            self.assertEqual(spider_copies.agrees(self.runner, first, ONE, ONE), len(first))
            self.assertLess(spider_copies.agrees(self.runner, first, ONE, "SELECT name FROM singer WHERE name IN ('Cy') OR (SELECT count(*) FROM singer) < 3"), len(first))
            self.assertEqual(len(self.runner.run(source, "SELECT * FROM singer").rows), 3)     # The original is unchanged.


class CheckTests(Fixture):
    def test_the_job_ends_when_its_time_is_used_up(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "part").mkdir()
            (out / "part/batch-001.json").write_text(json.dumps(dict(seconds=59)))
            with check.Budget("part", 2, out, 1):
                pass
            (out / "part/batch-002.json").write_text(json.dumps(dict(seconds=2)))
            with self.assertRaises(ValueError), check.Budget("part", 2, out, 1):
                pass

    def test_saved_episodes_are_played_again(self):
        tasks = {t["id"]: t for t in self.tasks}
        texts = [LIST, SINGER, query(ONE), query(ONE), query(ONE), DONE]
        old = dict(id="train-0000", samples=[dict(turns=[[t, True, "?"] for t in texts])])
        (record,) = check.replay([old], tasks, self.tok, self.runner, ())
        sample = record["samples"][0]
        self.assertEqual((sample["status"], len(sample["turns"]), sample["described"]), ("repeated", 5, ["singer"]))
        self.assertEqual(sample["tokens"], sum(len(t) + 1 for t in (LIST, SINGER, *[query(ONE)] * 3)) - 5 * (len("<tool_call>") + len("</tool_call>") - 2))

    def test_the_test_split_of_the_simulation(self):
        self.assertEqual((len(stats.TEST), sum(stats.TEST)), (40, 1145))

    def test_the_saved_simulation_is_that_of_the_code(self):
        saved = json.loads((Path(stats.HERE).parent / "reports/sql_hidden_simulation.json").read_text(encoding="utf-8"))
        self.assertEqual([saved[k] for k in ("bar", "margin", "gates", "pilot_cases")], [stats.BAR, stats.MARGIN, json.loads(json.dumps(stats.GATES)), stats.CASES])
        row = next(r for r in saved["outcomes"] if (r["seeds"], r["spread"], r["gain"], r["more"]) == (3, "wide", 0.10, 0.05))
        again = stats.simulate(3, "wide", 0.10, 0.05)
        self.assertAlmostEqual(again["learned"], row["learned"], 6)
        self.assertAlmostEqual(again["both"], row["both"], 6)
        self.assertEqual(saved["hours"]["examples-0"][0], stats.hours("examples-0", 40))

    def test_no_true_gain_is_seldom_called_one(self):
        for spread in stats.SPREADS:
            found = stats.simulate(3, spread, 0.0, 0.0, trials=1000)
            self.assertLess(found["learned"], 0.01)
            self.assertLess(found["better"][str(stats.MARGIN)], 0.04)


if __name__ == "__main__":
    unittest.main()

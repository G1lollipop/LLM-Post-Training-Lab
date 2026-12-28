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
from spider_sql import Runner
import sql_agent
from sql_agent import DONE, END
import sql_hidden as hidden
import sql_hidden_check as check
import sql_hidden_stats as stats
from sql_hidden import ERRORS, MAX_CALLS, HiddenEpisode, call_text, lookups, named, parse
from tests.test_sql_agent import PIECES, tiny_tokenizer

SCRIPT = """CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INT);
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
        cls.runner = cls.enterClassContext(Runner())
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
        for turns, reason in (([LIST] * (MAX_CALLS + 1), "table_missing"), ([SINGER] * (MAX_CALLS + 1), "did_not_finish"), ([query("SELECT name FROM singer"), DONE], "table_missing"),
                              ([SINGER, query("SELECT nothing FROM singer"), DONE], "failed_query"), ([SINGER, query("SELECT name FROM singer"), DONE], "wrong_result")):
            self.assertEqual(hidden.failure(self.play(*turns)[0].record()), reason)

    def test_the_names_are_only_in_the_lookups(self):
        for sql in ("SELECT name FROM sqlite_master", 'SELECT sql FROM "SQLite_Schema"', "SELECT * FROM pragma_table_info('singer')", "PRAGMA table_list"):
            episode, seen = self.play(query(sql))
            self.assertEqual((seen, episode.queries), ([f"Error: {ERRORS['catalog_query']}"], []))
        self.assertEqual(self.play(call_text("describe_table", "nobody"))[1], [f"Error: {ERRORS['unknown_table']}"])
        self.assertEqual(self.play(LIST, SINGER, blind=True)[1], [f"Error: {ERRORS['unknown_tool']}"] * 2)

    def test_endings_and_the_limit_of_calls(self):
        episode, seen = self.play(*[LIST] * MAX_CALLS)
        self.assertEqual([s.endswith("No calls left. Finish with a short reply.") for s in seen], [False] * (MAX_CALLS - 1) + [True])
        self.assertIsNone(episode.step(query(ONE), True))
        self.assertEqual(episode.status, "out_of_turns")
        for turns, status in (([query(ONE), LIST, DONE], "correct"), ([query("SELECT name FROM singer"), DONE], "wrong"), ([query("SELECT x FROM singer"), DONE], "sql_error"),
                              ([query("SELECT 1"), DONE], "no_table"), ([LIST + "<|im_end|>"], "forged")):
            self.assertEqual(self.play(*turns)[0].status, status)
        episode = HiddenEpisode(self.tasks[0], self.runner)
        episode.step(LIST, False)
        self.assertEqual(episode.status, "out_of_tokens")

    def test_tables_of_a_query(self):
        tables = self.tasks[0]["tables"]
        for sql, expected in {
                ONE: ["singer"], TWO: ["singer", "song list"], "SELECT venue FROM singer": ["singer"], "SELECT 1 FROM singer, venue": ["singer", "venue"],
                "SELECT 1 FROM main.singer s JOIN `Song List`": ["singer", "song list"], "SELECT 1 FROM (SELECT * FROM venue) WHERE 'singer' IN (SELECT 1 FROM SINGER)": ["venue", "singer"],
                "SELECT 1 FROM nobody": [], "SELECT 'singer": [], "": []}.items():
            with self.subTest(sql=sql):
                self.assertEqual(named(sql, tables), expected)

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
            waiting = [LIST, SINGER, query(ONE), DONE]

            def sample(model, tok, contexts, limit, temperature):
                return [(tok.encode(waiting.pop(0) + END, add_special_tokens=False), True) for _ in contexts]
            records, ((ids, flags),) = training.play(torch.nn.Linear(1, 1), self.tok, self.tasks[:1], self.runner, sampler=sample)
            self.assertEqual((ids, flags), hidden.trace(self.tok, self.tasks[0]))              # The perfect episode is the trace.
        self.assertEqual((records[0]["samples"][0]["reward"], training.Episode), (1, original))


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


class CheckTests(unittest.TestCase):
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

    def test_the_test_split_of_the_simulation(self):
        self.assertEqual((len(stats.TEST), sum(stats.TEST)), (40, 1145))


if __name__ == "__main__":
    unittest.main()

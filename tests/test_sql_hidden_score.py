"""CPU tests of the final scoring of the hidden-schema experiment: the two verdicts, the closed test set, and the way from the Kaggle folder to the
report with a stop in between. Small stand-ins for Spider, its suites and the official evaluator. No data and no download."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e10_data import checksum, read
import spider_data
import sql_agent_check as program
import sql_agent_train as training
import sql_baselines as local
import sql_hidden as hidden
import sql_hidden_full as full
import sql_hidden_pilot as pilot
import sql_hidden_score as scoring
from tests.test_sql_agent import tiny_model
from tests.test_sql_hidden import ONE, SCRIPT, TWO

PLAN, CONFIG = read(full.PLAN), read(scoring.CONFIG)
RULES = CONFIG["rules"]


class VerdictTests(unittest.TestCase):
    """40 databases of 28 questions. An arm is given by its share of right answers, the same in every database and seed, so the interval is a point."""
    databases = [f"db{i // 28}" for i in range(1120)]

    def runs(self, right, seeds=3):
        """`right` of 28 questions of each database."""
        return [[int(i % 28 < right) for i in range(1120)] for _ in range(seeds)]

    def test_the_first_result(self):
        base, official = self.runs(10)[0], self.runs(20)[0]
        for right, verdict in ((9, "not shown"), (10, "not shown"), (11, "some gain"), (12, "learned"), (28, "learned")):               # 3.6 and 7.1 points.
            self.assertEqual(scoring.first_result(self.runs(right), base, official, self.databases, RULES)["verdict"], verdict)
        with patch.object(scoring, "analyze", lambda *_: dict(low=self.low, verdict="x")):
            for self.low, verdict in ((0.05, "some gain"), (0.0501, "learned"), (0.0, "not shown"), (1e-6, "some gain"), (-0.2, "not shown")):
                self.assertEqual(scoring.first_result([[1]], [1], [1], ["a"], RULES)["verdict"], verdict)                              # A limit itself is not above it.
            for self.low, reached in ((-0.03, False), (-0.0299, True), (0.1, True)):
                self.assertEqual(scoring.first_result([[1]], [1], [1], ["a"], RULES)["grpo_minus_official"]["reached"], reached)

    def test_the_second_result(self):
        own = self.runs(14)
        self.assertEqual(scoring.second_result(self.runs(14), own, self.databases, RULES)["verdict"], "equal")
        self.assertEqual(scoring.second_result(self.runs(12), own, self.databases, RULES)["verdict"], "worse")
        for guard, verdict in ((0.0201, "better"), (0.02, "not confirmed"), (0.02 + 1e-13, "not confirmed"), (-0.1, "not confirmed")):
            self.assertEqual(scoring.second_result(self.runs(16), own, self.databases, RULES, guard)["verdict"], verdict)
        with self.assertRaisesRegex(ValueError, "guard is needed"):                          # Better can never be said without it.
            scoring.second_result(self.runs(16), own, self.databases, RULES)
        rng = np.random.default_rng(0)
        wide = [[int(rng.random() < p) for p in np.repeat(rng.uniform(0, 1, 40), 28)] for _ in range(3)]
        found = scoring.second_result(wide, own, self.databases, RULES)
        self.assertEqual(found["verdict"], "inconclusive")
        self.assertTrue(found["grpo_minus_self"]["low"] < 0 < found["grpo_minus_self"]["high"])

    def test_the_guard_cannot_change_another_verdict(self):
        own = self.runs(14)
        for right, needed in ((12, False), (14, False), (16, True)):
            self.assertEqual(scoring.needs_guard(self.runs(right), own, self.databases, RULES), needed)
            if not needed:
                self.assertEqual(*(scoring.second_result(self.runs(right), own, self.databases, RULES, guard)["verdict"] for guard in (None, 0.5)))

    def test_the_rules_are_those_of_the_plan(self):
        import sql_hidden_stats as stats
        self.assertEqual((RULES["bar"], RULES["useful"], RULES["guard"], RULES["reached"]), (stats.BAR, stats.USEFUL, stats.MARGIN, -stats.USEFUL))
        self.assertEqual((CONFIG["expected_questions"]["test"], len(PLAN["seeds"])), (sum(stats.TEST), 3))
        check = read(program.HERE / "sql_hidden_check.json")
        self.assertEqual({k: CONFIG[k] for k in ("settings", "examples", "gpu", "gpu_gib", "gpu_gib_free")}, {k: check[k] for k in ("settings", "examples", "gpu", "gpu_gib", "gpu_gib_free")})

    def test_right_without_an_end(self):
        record = lambda *queries: dict(samples=[dict(queries=[dict(verdict=v, reads_table=r) for v, r in queries])])
        for queries, right in (((), 0), ((("same", True),), 1), ((("same", False),), 0), ((("same", True), ("rows", True)), 0), ((("rows", True), ("same", True)), 1)):
            self.assertEqual(scoring.last_right(record(*queries)), right)


class WholeTests(unittest.TestCase):
    """setup, add, lock, a stop, the rest of the scoring, and the report. The models are real and tiny, and their answers are scripted."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.folder, self.runs, self.spider, self.evaluator = (self.root / n for n in ("scores", "runs", "spider", "evaluator"))
        for name in ("base", "official"):
            (self.root / "models" / name).mkdir(parents=True)
            tiny_model(self.root / "models" / name)
        for name in ("music", "band"):
            path = self.spider / f"data/database/{name}.sqlite"
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path)
            connection.executescript(SCRIPT)
            connection.close()
            (self.spider / "suites" / name).mkdir(parents=True)
            shutil.copyfile(path, self.spider / "suites" / name / f"{name}.sqlite")
        rows = lambda text, *queries: [dict(db_id=db, question=f"{text} {db} {i}?", query=q, sql={}) for db in ("music", "band") for i, q in enumerate(queries)]
        empty = "SELECT name FROM singer WHERE age > 99"
        # On test: two good queries, one in two wordings, one that finds nothing, and one that does not run.
        test = rows("Test", ONE, TWO, ONE, empty, "SELECT nothing FROM singer")
        self.data = {"test.json": test, "dev.json": rows("Dev", ONE, TWO, TWO, empty), "train_spider.json": rows("Train", ONE, TWO)}
        for name, value in self.data.items():
            (self.spider / "data" / name).write_text(json.dumps(value))
        self.evaluator.mkdir()
        (self.evaluator / "exec_eval.py").write_text("postprocess = replace_cur_year = lambda q: q\n"
                                                     "def result_eq(a, b, order_matters):\n    return sorted(map(repr, a)) == sorted(map(repr, b))\n")
        (self.evaluator / "parse.py").write_text("remove_distinct = lambda q: q\n")
        config = dict(CONFIG, examples=["train-0000"], data_sha256={n: checksum(self.spider / "data" / n) for n in self.data}, settings=dict(CONFIG["settings"], sequences=3, dtype="float32"))
        (self.root / "config.json").write_text(json.dumps(config))
        plan = read(program.PLAN)
        plan["models"] = {n: dict(plan["models"][n], files={"config.json": checksum(self.root / "models" / n / "config.json")}) for n in ("base", "official")}
        (self.root / "check.json").write_text(json.dumps(plan))
        pins = dict(evaluator=dict(files={n: checksum(self.evaluator / n) for n in ("exec_eval.py", "parse.py")}))
        self.opened = []
        load = spider_data.load

        def noted(split, **options):
            self.opened.append(split)
            return load(split, **options)
        train = [dict(x, id=f"train-{i:04}") for i, x in enumerate(self.data["train_spider.json"])]
        for target, name, value in ((scoring, "CONFIG", self.root / "config.json"), (program, "PLAN", self.root / "check.json"), (scoring, "MAIN", pins), (spider_data, "load", noted),
                                    (spider_data, "load_part", lambda part: train), (program, "memory_test", lambda: dict(passed=True))):
            self.enterContext(patch.object(target, name, value))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(pilot.on_cpu())
        self.printed = self.enterContext(redirect_stdout(io.StringIO()))
        self.breaks, self.self_right = None, dict(test=0, dev=2)          # How many of the two good queries `self` answers. More on dev, so that the guard fails.

    def finish_seed(self, number, seed, arms=full.ARMS, right=150, steps=26):
        """What download leaves of one session."""
        from sql_train import load_policy
        part = self.runs / f"part-{number}"
        store = part / "output" / full.NAME
        if not hasattr(self, "policy"):
            self.policy = load_policy(self.root / "models/base", None, "float32")
        _, model, _, params = self.policy
        for n, arm in enumerate(arms):
            train = store / f"s{seed}-{arm}/train"
            with torch.no_grad():
                params[0].add_(seed + n)
            model.save_pretrained(train / "adapter", selected_adapters=["default"], save_embedding_layers=False)
            (train / "adapter/progress.json").write_text(json.dumps(dict(adapter_sha256=checksum(train / "adapter/adapter_model.safetensors"))))
            (train / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=360)] * (32 if arm == "grpo" else steps))))
            if arm == "self":
                (store / f"s{seed}-self/rollouts").mkdir()
                for i in range(32):
                    rewards = [int(i * 32 + k < right) for k in range(32)]
                    records = [dict(id=f"q{i}-{q}", samples=[dict(reward=x) for x in rewards[q * 4:q * 4 + 4]]) for q in range(8)]
                    (store / f"s{seed}-self/rollouts/batch-{i + 1:03}.json").write_text(json.dumps(dict(records=records, seconds=300, sequences=[])))
        (store / "full.json").write_text(json.dumps(dict(seed=seed, approval=full.approval())))
        (store / "log.json").write_text(json.dumps([dict(seconds=3600)]))
        (store / pilot.FILES).write_text(json.dumps(pilot.contents(store)))
        (part / "claim.json").write_text(json.dumps(dict(seed=seed)))
        (part / "downloaded.json").write_text(json.dumps(dict(empty=False)))

    def setup(self):
        scoring.setup(self.folder, self.root / "models", self.spider, self.evaluator)

    def generate(self, model, tok, contexts, limit, temperature):
        """`grpo` and the official model are right on both good queries, base on none, and `self` as `self_right` says. On dev the empty one is right for all."""
        self.batches += 1
        if self.model == self.breaks:
            raise RuntimeError("out of memory")
        if self.batches == self.stop_at:
            raise RuntimeError("the owner plays")
        found = []
        for context in contexts:
            text = tok.decode(context).rsplit("Question: ", 1)[-1]
            split, db, number = text.split("?")[0].split()
            query = self.data[f"{split.lower()}.json"][int(number)]["query"]
            wrong = self.model == "base-0" or self.model.endswith("self") and [ONE, TWO, "x"].index(query if query in (ONE, TWO) else "x") >= self.self_right[split.lower()]
            found.append("Done." if "<tool_response>" in text else hidden.call_text("execute_sql", "SELECT city FROM venue" if wrong and query in (ONE, TWO) else query))
        return [(tok.encode(t + "<|im_end|>", add_special_tokens=False), True) for t in found]

    def score(self, stop_at=None):
        self.batches, self.stop_at, self.model, part = 0, stop_at, None, local.score_part

        def named(folder, name, *rest, **more):
            self.model = name.split()[1]
            self.order.append(name)
            return part(folder, name, *rest, **more)
        with patch.object(training, "generate", self.generate), patch.object(local, "score_part", named):
            scoring.score(self.folder, need_gpu=False)

    def test_from_the_sessions_to_the_verdicts(self):
        self.setup()
        self.order = []
        for name in ("CONTINUE.cmd", "PAUSE.cmd", "CONTINUE-HIDDEN.vbs"):
            self.assertIn("sql_hidden_score.py", (self.folder / name).read_text(encoding="oem"))
        # Nothing opens the test before every seed has both arms and the models are locked.
        self.finish_seed(1, 301)
        self.finish_seed(2, 302, arms=("grpo",))
        for more in (False, True):
            scoring.add(self.folder, self.runs)
            with self.assertRaisesRegex(ValueError, "missing. Spider test stays closed"):
                scoring.lock(self.folder)
            with self.assertRaises(PermissionError):
                self.score()
            for split in ("test", "dev"):
                with self.assertRaises(PermissionError):
                    scoring.questions(self.folder, split, None)
            if not more:
                self.finish_seed(3, 302)
        self.finish_seed(4, 303)
        self.assertEqual((self.opened, (self.folder / "results").exists()), ([], False))
        scoring.add(self.folder, self.runs)
        scoring.add(self.folder, self.runs)            # Repeating is harmless.
        scoring.lock(self.folder)
        self.assertEqual(self.opened, [])

        with self.assertRaisesRegex(RuntimeError, "the owner plays"):                        # In the third model.
            self.score(stop_at=6)
        saved = {p: checksum(p) for p in (self.folder / "results").rglob("batch-*.json")}
        self.assertTrue(saved)
        with self.assertRaisesRegex(ValueError, "Not finished"):
            scoring.report(self.folder)
        self.assertEqual(set(self.opened), {"test"})
        self.assertNotRegex(self.printed.getvalue().lower(), "right|reward|accura|verdict")
        self.score()
        self.assertEqual({p: checksum(p) for p in saved}, saved)                              # Nothing was asked twice.
        adapters = [f"s{s}-{a}" for s in PLAN["seeds"] for a in full.ARMS]
        self.assertEqual(self.order[-15:], [f"test {n}" for n in ["base-0", "official-0", *adapters]] + [f"dev {n}" for n in adapters] + ["test official-3"])

        found = read(self.folder / "report.json")
        self.assertEqual(found["questions"], dict(asked=4, databases=2, expected=1145, left_out=4))
        self.assertEqual({n: s for n, s in found["scores"].items() if n in ("base-0", "official-0", "official-3", "s301-grpo", "s303-self")},
                         {"base-0": 0, "official-0": 1, "official-3": 1, "s301-grpo": 1, "s303-self": 0})
        self.assertEqual((found["first"]["verdict"], found["first"]["grpo_minus_official"]["reached"]), ("learned", True))
        self.assertEqual((found["second"]["verdict"], found["second"]["guard"], found["guard_on_dev"]["questions"]), ("not confirmed", 0, 6))
        self.assertAlmostEqual(found["compute"]["runs"]["s301-self"]["hours"], (32 * 300 + 26 * 360) / 3600)
        self.assertAlmostEqual(found["compute"]["self_to_grpo"], (32 * 300 + 26 * 360) / (32 * 360))
        self.assertEqual((found["reason_for_other_code"], found["approved"]), (None, full.approval()))
        self.assertEqual(read(self.folder / "results/test/official-3/settings.json")["examples"], ["train-0000"])

        # After the lock nothing may change.
        before = len(self.opened)
        with patch.object(full, "approval", lambda: "other"), self.assertRaisesRegex(ValueError, "code or the rules changed"):
            self.score()
        weights = self.folder / "adapters/s302-self/adapter_model.safetensors"
        original = weights.read_bytes()
        weights.write_bytes(original + b"x")
        with self.assertRaisesRegex(ValueError, "s302-self changed"):
            self.score()
        weights.write_bytes(original)
        (self.spider / "suites/band/more.sqlite").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "suites changed"):
            self.score()
        self.assertEqual(len(self.opened), before)

    def test_without_a_better_result_dev_stays_closed(self):
        self.setup()
        self.order, self.self_right = [], dict(test=2, dev=0)
        for number, seed in enumerate(PLAN["seeds"], 1):
            self.finish_seed(number, seed, right=20 if seed == 302 else 150, steps=3 if seed == 302 else 26)                          # 3 passes over 20 episodes.
        scoring.add(self.folder, self.runs)
        with patch.object(full, "approval", lambda: "other"):
            with self.assertRaisesRegex(ValueError, "Only --reason"):
                scoring.lock(self.folder)
            scoring.lock(self.folder, "a mistake in the report")
            self.breaks = CONFIG["last"]               # No rule needs this model, so both verdicts are there without it.
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.score()
            partial, self.breaks = read(self.folder / "report.json"), None
            self.score()
        found = read(self.folder / "report.json")
        self.assertEqual((partial["not_finished"], found["not_finished"]), (["official-3"], []))
        self.assertEqual([partial[k] for k in ("first", "second", "questions")], [found[k] for k in ("first", "second", "questions")])
        self.assertEqual((found["second"]["verdict"], found["guard_on_dev"], set(self.opened)), ("equal", None, {"test"}))
        self.assertEqual((found["reason_for_other_code"], found["code"]), ("a mistake in the report", "other"))
        self.assertFalse((self.folder / "results/dev").exists())

    def test_a_wrong_number_of_updates_or_a_damaged_file(self):
        self.setup()
        for number, seed in enumerate(PLAN["seeds"], 1):
            self.finish_seed(number, seed, steps=25 if seed == 303 else 26)
        path = self.runs / "part-1/output" / full.NAME / "s301-grpo/train/metrics.json"
        original = path.read_text()
        path.write_text(original + " ")
        with self.assertRaisesRegex(ValueError, "damaged"):
            scoring.add(self.folder, self.runs)
        path.write_text(original)
        scoring.add(self.folder, self.runs)
        with self.assertRaisesRegex(ValueError, "s303-self does not have 26 updates"):
            scoring.lock(self.folder)
        self.assertEqual(self.opened, [])

    def test_the_folder_does_not_need_the_repository(self):
        """Its copy of the code has the same hash, and other pinned files are refused."""
        self.setup()
        done = subprocess.run([sys.executable, "-c", "import sql_hidden_full as f, sql_hidden_score, sql_agent_train, spider_check, sql_main_score; print(f.approval())"], cwd=self.folder / "code",
                              env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, full.approval()), done.stderr)
        (self.spider / "data/test.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "test.json is not the pinned file"):
            scoring.setup(self.root / "second", self.root / "models", self.spider, self.evaluator)
        self.assertFalse((self.root / "second").exists())


if __name__ == "__main__":
    unittest.main()

"""CPU tests of the final scoring of the hidden-schema experiment: the two verdicts, the closed test set, and the way from the Kaggle folder to the
report with a stop in between. Small stand-ins for Spider, its suites and the official evaluator. No data and no download."""
from contextlib import redirect_stdout
import hashlib
import importlib.metadata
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

from e10_data import checksum, order_hash, read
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
        databases = sorted((p.relative_to(self.spider).as_posix(), checksum(p)) for p in self.spider.rglob("*.sqlite"))
        self.plan = json.loads(json.dumps(PLAN))
        self.plan["questions_sha256"] = {str(s): program.ids_hash([dict(id=f"q{s}-{i}") for i in range(256)]) for s in PLAN["seeds"]}
        (self.root / "plan.json").write_text(json.dumps(self.plan))
        config = dict(CONFIG, examples=["train-0000"], data_sha256={n: checksum(self.spider / "data" / n) for n in self.data}, expected_questions=dict(test=4, dev=6),
                      databases_sha256=hashlib.sha256(json.dumps(databases).encode()).hexdigest(), settings=dict(CONFIG["settings"], sequences=3, dtype="float32"))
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
        for target, name, value in ((full, "PLAN", self.root / "plan.json"), (scoring, "CONFIG", self.root / "config.json"), (program, "PLAN", self.root / "check.json"), (scoring, "MAIN", pins), (spider_data, "load", noted),
                                    (spider_data, "load_part", lambda part: train), (program, "memory_test", lambda: dict(passed=True))):
            self.enterContext(patch.object(target, name, value))
        version = importlib.metadata.version           # The stand-in for the evaluator does not need sqlparse, and CI does not have it.
        self.enterContext(patch.object(importlib.metadata, "version", lambda name: "stand-in" if name == "sqlparse" else version(name)))
        self.enterContext(patch.dict(sys.modules))
        self.enterContext(patch.dict(os.environ))
        self.enterContext(pilot.on_cpu())
        self.printed = self.enterContext(redirect_stdout(io.StringIO()))
        self.breaks, self.self_right = None, dict(test=0, dev=2)          # How many of the two good queries `self` answers. More on dev, so that the guard fails.

    def finish_seed(self, number, seed, arms=full.ARMS, right=150, steps=26, machine="Kaggle"):
        """What download leaves of one session. Another machine than Kaggle has a folder for the seed, and no part."""
        from sql_train import load_policy
        store = (self.runs / f"part-{number}/output" if machine == "Kaggle" else full.elsewhere(self.runs, seed)) / full.NAME
        if not hasattr(self, "policy"):
            self.policy = load_policy(self.root / "models/base", None, "float32")
        _, model, _, params = self.policy
        save = lambda folder: model.save_pretrained(folder, selected_adapters=["default"], save_embedding_layers=False)
        if "self" in arms:
            (store / f"s{seed}-self/rollouts").mkdir(parents=True)
            (store / f"s{seed}-self/rollouts/settings.json").write_text(json.dumps(dict(settings=dict(PLAN["rollouts"], seed=seed), adapter=None, examples=[])))
            for i in range(32):
                records = [dict(id=f"q{seed}-{i * 8 + q}", samples=[dict(reward=int(i * 32 + q * 4 + k < right)) for k in range(4)]) for q in range(8)]
                (store / f"s{seed}-self/rollouts/batch-{i + 1:03}.json").write_text(json.dumps(dict(records=records, seconds=300, sequences=[[[], []]] * 32)))
        for arm in arms:
            run = store / f"s{seed}-{arm}"
            save(run / "start")
            with torch.no_grad():
                params[0].add_(1)
            save(run / "train/adapter")
            tasks, recipe = ([dict(id=f"q{seed}-{i}") for i in range(256)], PLAN["grpo"]) if arm == "grpo" else full.supervised(PLAN, seed, full.right_episodes(run, 4))
            done = 32 if arm == "grpo" else steps
            settings = dict(phase="grpo" if arm == "grpo" else "more", seed=seed, recipe=recipe, limits=[8, 512], order_sha256=order_hash([t["id"] for t in tasks]),
                            start_sha256=checksum(run / "start/adapter_model.safetensors"), model_sha256=checksum(self.root / "models/base/config.json"))
            (run / "train/adapter/progress.json").write_text(json.dumps(dict(settings=settings, updates=done, adapter_sha256=checksum(run / "train/adapter/adapter_model.safetensors"))))
            (run / "train/environment.json").write_text(json.dumps(dict(gpu="Tesla T4", cuda="12", python="3.12", versions=dict(torch="2"), sources={})))
            (run / "train/metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=360)] * done)))
        (store / "full.json").write_text(json.dumps(dict(seed=seed, approval=full.approval(), machine=machine, code=dict(full.hashes(), **{"launcher.py": "of another machine"}))))
        (store / "log.json").write_text(json.dumps([dict(seconds=3600, codes=[0, 0])]))
        self.listed(store)
        if machine != "Kaggle":
            return store
        (store.parents[1] / "claim.json").write_text(json.dumps(dict(seed=seed)))
        (store.parents[1] / "downloaded.json").write_text(json.dumps(dict(empty=False)))
        return store

    def listed(self, store):
        """The list of files as the session would write it now."""
        (store / pilot.FILES).write_text(json.dumps(pilot.contents(store)))

    def all_seeds(self, **more):
        return [self.finish_seed(n, s, **more) for n, s in enumerate(PLAN["seeds"], 1)]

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
        self.finish_seed(4, 303, machine="Modal")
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
        self.assertEqual(found["questions"], dict(asked=4, databases=2, expected=4, left_out={"the correct result is empty, NULL or 0": 2, "the correct query does not run": 2}))
        self.assertEqual({n: s for n, s in found["scores"].items() if n in ("base-0", "official-0", "official-3", "s301-grpo", "s303-self")},
                         {"base-0": 0, "official-0": 1, "official-3": 1, "s301-grpo": 1, "s303-self": 0})
        self.assertEqual((found["first"]["verdict"], found["first"]["grpo_minus_official"]["reached"]), ("learned", True))
        self.assertEqual((found["second"]["verdict"], found["second"]["guard"], found["guard_on_dev"]["questions"]), ("not confirmed", 0, 6))
        self.assertEqual({n: r["machine"] for n, r in found["compute"]["runs"].items()}, {f"s{s}-{a}": dict(place=place, gpu="Tesla T4", cuda="12", python="3.12")
                                                                                          for s, place in ((301, "Kaggle"), (302, "Kaggle"), (303, "Modal")) for a in full.ARMS})
        self.assertAlmostEqual(found["compute"]["runs"]["s301-self"]["hours"], (32 * 300 + 26 * 360) / 3600)
        self.assertAlmostEqual(found["compute"]["self_to_grpo"], (32 * 300 + 26 * 360) / (32 * 360))
        self.assertEqual((found["reason"], found["not_as_planned"], found["other_number_of_questions"], found["approved"]), (None, [], {}, full.approval()))
        self.assertEqual(found["means"], dict(grpo=1, self=0))
        suites = found["guard_on_dev"]
        self.assertEqual((suites["scores_with_the_suites"]["s301-self"], suites["scores_on_one_database"]["s301-self"], suites["grpo_minus_self_on_one_database"]), (1, 1, 0))
        self.assertNotIn("databases_left_out", suites)
        # The report alone, in a new process that knows no folder of Spider, with a part of the official scores missing.
        for path in (self.folder / "results/dev").glob("*/official-band.json"):
            path.unlink()
        with patch.dict(os.environ, SPIDER_DIR=str(self.root / "nowhere")):
            self.assertEqual(scoring.report(self.folder), found)
        # Two answers to one question are never merged.
        extra = self.folder / "results/test/s301-self/batch-009.json"
        again = read(self.folder / "results/test/s301-self/batch-001.json")["records"][:1]
        again[0]["samples"][0]["reward"] = 1
        extra.write_text(json.dumps(dict(records=again)))
        with self.assertRaisesRegex(ValueError, "two answers"):
            scoring.report(self.folder)
        extra.unlink()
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
        config = self.folder / "adapters/s302-self/adapter_config.json"
        original = config.read_bytes()
        config.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "s302-self changed"):
            self.score()
        config.write_bytes(original)
        with patch.object(scoring, "versions", dict), self.assertRaisesRegex(ValueError, "packages changed"):
            self.score()
        self.same_size(self.spider / "suites/band/band.sqlite")
        with self.assertRaisesRegex(ValueError, "not the pinned ones"):
            self.score()
        self.assertEqual(len(self.opened), before)

    def test_without_a_better_result_dev_stays_closed(self):
        self.setup()
        self.order, self.self_right = [], dict(test=2, dev=0)
        for number, seed in enumerate(PLAN["seeds"], 1):
            self.finish_seed(number, seed, right=20 if seed == 302 else 150, steps=3 if seed == 302 else 26)                          # 3 passes over 20 episodes.
        scoring.add(self.folder, self.runs)
        with patch.object(full, "approval", lambda: "other"):
            with self.assertRaisesRegex(ValueError, "not those that were approved.*Only --reason"):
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
        self.assertEqual((found["reason"], found["code"], len(found["not_as_planned"])), ("a mistake in the report", "other", 1))         # The limit of passes is planned.
        cut = {n: (r["planned_updates"], r["cut_by_the_limit_of_passes"]) for n, r in found["compute"]["runs"].items() if n.endswith("self")}
        self.assertEqual(cut, {"s301-self": (26, False), "s302-self": (3, True), "s303-self": (26, False)})
        self.assertFalse((self.folder / "results/dev").exists())

    def same_size(self, path):
        """Change one byte."""
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))

    def refused(self, message, call, *args):
        with self.assertRaisesRegex(ValueError, message):
            call(self.folder, *args)
        self.assertFalse((self.folder / "test-opened.json").exists() or self.opened)

    def test_only_the_right_and_whole_files_are_added(self):
        self.setup()
        first, second, _ = self.all_seeds()
        kept = self.root / "kept"
        shutil.copytree(first, kept)

        def again():
            shutil.rmtree(first)
            shutil.copytree(kept, first)
        grpo = first / "s301-grpo/train"
        (first / pilot.FILES).unlink()                 # Without the list nothing is known about any file.
        (grpo / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=1)] * 32)))
        scoring.add(self.folder, self.runs)
        self.assertFalse((self.folder / "adapters/s301-grpo").exists())
        self.refused("s301-grpo is missing", scoring.lock)
        again()
        (grpo / "failed.json").write_text(json.dumps(dict(error="x")))                       # The list does not have this file.
        self.refused("failed.json is damaged, or not in files.json", scoring.add, self.runs)
        again()
        (grpo / "metrics.json").write_text("{}")
        self.refused("metrics.json is damaged", scoring.add, self.runs)

        other = second / "s302-grpo/train/adapter"
        cases = (("other seed", lambda: [shutil.rmtree(grpo / "adapter"), shutil.copytree(other, grpo / "adapter")]),
                 ("other phase, recipe", lambda: [shutil.rmtree(grpo), shutil.copytree(first / "s301-self/train", grpo)]),
                 ("other start_sha256", lambda: (first / "s301-grpo/start/adapter_model.safetensors").write_text("x")),
                 ("no adapter_config.json", lambda: (grpo / "adapter/adapter_config.json").unlink()),
                 ("do not fit its updates", lambda: (grpo / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=360)] * 31)))),
                 ("have trained seed 302", lambda: (first / "full.json").write_text(json.dumps(dict(seed=302, approval=full.approval())))),
                 ("other code than the approved one: sql_agent_train.py", lambda: (first / "full.json").write_text(
                     json.dumps(dict(read(first / "full.json"), code=dict(full.hashes(), **{"sql_agent_train.py": "x"}))))),
                 ("ran on Kaggle and on another machine", lambda: shutil.copytree(first, full.elsewhere(self.runs, 301) / full.NAME)),
                 ("not sampled the questions", lambda: (first / "s301-self/rollouts/batch-032.json").unlink()),
                 ("sampled with other settings", lambda: (first / "s301-self/rollouts/settings.json").write_text(json.dumps(dict(settings=PLAN["rollouts"], adapter=None, examples=[])))))
        for message, change in cases:
            with self.subTest(message):
                again()
                change()
                self.listed(first)                     # The list fits the files, so only the identity can tell.
                self.refused(message, scoring.add, self.runs)
                shutil.rmtree(full.elsewhere(self.runs, 301), ignore_errors=True)
        again()
        scoring.add(self.folder, self.runs)
        self.assertEqual(len(list((self.folder / "adapters").glob("s*-*"))), 6)

    def test_everything_is_checked_before_the_test_is_opened(self):
        """An adapter that does not load, a changed model and a changed database of the same size, and runs that are not as planned."""
        self.setup()
        self.all_seeds()
        scoring.add(self.folder, self.runs)
        adapter = self.folder / "adapters/s303-grpo"
        original = {p.name: p.read_bytes() for p in adapter.iterdir()}

        def edit(name, change):
            value = json.loads(original[name])
            change(value)
            (adapter / name).write_text(json.dumps(value))
            run = read(adapter / "run.json")
            run["files"].update({p.name: checksum(p) for p in adapter.iterdir() if p.name != "run.json"})
            (adapter / "run.json").write_text(json.dumps(run))
        (adapter / "metrics.json").write_text("{}")
        self.refused("files of s303-grpo have changed", scoring.lock)
        edit("adapter_config.json", lambda c: c.update(r=4))
        edit("metrics.json", lambda m: None)
        self.refused("s303-grpo does not load", scoring.lock)
        edit("adapter_config.json", lambda c: c.update(target_modules=["q_proj"]))
        self.refused("s303-grpo does not load completely", scoring.lock)
        edit("adapter_config.json", lambda c: None)
        for path, message in ((self.spider / "data/database/music.sqlite", "not the pinned ones"), (self.root / "models/official/config.json", "not the pinned file")):
            self.same_size(path)
            self.refused(message, scoring.lock)
            self.same_size(path)

        run = read(adapter / "run.json")
        (adapter / "run.json").write_text(json.dumps(dict(run, machine=dict(run["machine"], place="Colab"))))
        self.refused("The arms of seed 303 ran on different machines. Only --reason", scoring.lock)
        (adapter / "run.json").write_text(json.dumps(run))
        edit("metrics.json", lambda m: m["steps"].pop())
        edit("progress.json", lambda p: p.update(updates=31))
        self.refused("s303-grpo has 31 of 32 updates. Only --reason", scoring.lock)
        (adapter / "failed.json").write_text(json.dumps(dict(error="Nonfinite loss")))
        edit("progress.json", lambda p: p.update(updates=31))
        self.refused("s303-grpo failed: Nonfinite loss; s303-grpo has 31 of 32 updates", scoring.lock)
        scoring.lock(self.folder, "the last weights count")
        value = read(self.folder / "lock.json")
        self.assertEqual((value["reason"], len(value["not_as_planned"])), ("the last weights count", 2))

    def test_another_number_of_questions_stops_before_any_answer(self):
        self.setup()
        self.all_seeds()
        config = read(self.root / "config.json")
        (self.root / "config.json").write_text(json.dumps(dict(config, expected_questions=dict(test=5, dev=6))))
        self.order, self.self_right = [], dict(test=2, dev=0)
        scoring.add(self.folder, self.runs)
        scoring.lock(self.folder)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "has 4 questions and not 5. Nothing was scored"):
                self.score()
        self.assertEqual((self.order, list((self.folder / "results").rglob("batch-*"))), ([], []))
        with self.assertRaisesRegex(ValueError, "Needs --reason"):
            scoring.accept(self.folder, "test", None)
        scoring.accept(self.folder, "test", "another SQLite")
        self.score()
        self.assertEqual(read(self.folder / "report.json")["other_number_of_questions"], dict(test=dict(questions=4, expected=5, reason="another SQLite")))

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

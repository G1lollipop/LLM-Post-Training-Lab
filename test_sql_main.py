"""CPU tests of the main SQL experiment: stopping, moving and resuming, the store, the money limit, the lock, the scores and the decision rule.
Tiny random models and tiny databases. Nothing is downloaded or started."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import types
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import torch

from e10_data import check, checksum, read
import spider_data
from spider_sql import Runner
import sql_agent
import sql_agent_check as program
import sql_agent_train as training
import sql_baselines as local
import sql_main
import sql_main_score as scoring
import sql_main_stats as stats
from test_sql_agent import END, GOLD, ModelFixture, answer_text, call_text, database, items


def small_plan():
    plan = read(stats.PLAN)
    plan.update(seeds=[201, 202], minimum_seeds=2, card="cpu", open={})
    plan["sft"].update(updates=2, batch=2, lr=1e-3)
    plan["grpo"].update(updates=3, batch=2, group=2, sequences=2, lr=1e-3)
    plan["more"].update(updates=3, batch=2, lr=1e-3)
    return plan


class TrainingTests(ModelFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plan = small_plan()
        real = training.environment
        # The memory of the card differs from machine to machine.
        cls.enterClassContext(patch.object(training, "environment", lambda: dict(real(), gpu_memory=int(time.time() * 1000) % 1000)))
        cls.enterClassContext(patch.dict(os.environ, E13_STOP_AT="inf"))
        texts = [call_text(GOLD), answer_text(GOLD), answer_text("SELECT 1")]
        original = training.play

        def sampler(model, tok, contexts, limit, temperature):
            """Random texts that depend on the random state and on the weights, so that any difference would grow."""
            weight = sum(p.detach().double().sum() for n, p in model.named_parameters() if "lora_B" in n).item()
            turn = torch.randint(3, (len(contexts),)).tolist()
            return [(tok.encode(texts[(t + int(abs(weight) * 1e9)) % 3] + END, add_special_tokens=False), True) for t in turn]
        cls.enterClassContext(patch.object(training, "play", lambda *a, **k: original(*a, **dict(k, sampler=sampler))))
        cls.pools = dict(supervised=cls.tasks, rl=cls.tasks)
        cls.whole = cls.store("whole")
        for name in ("s201-sft", "s201-grpo", "s201-more"):
            cls.go(name, "whole-machine", cls.whole)

    @classmethod
    def store(cls, name, session=None):
        folder = cls.root / "stores" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "code.json").write_text("{}")
        return sql_main.Store(folder, session)

    @classmethod
    def go(cls, name, machine, store, plan=None):
        sql_main.train_run(name, cls.root / machine, store, cls.root / "models/base", cls.pools, plan or cls.plan, cls.runner)

    def adapter(self, store, name):
        return (store.folder / name / "adapter/adapter_model.safetensors").read_bytes()

    def begun(self, name, stops, phase="grpo"):
        """A store with a finished SFT run, and one arm that stopped before update `stops` + 1."""
        store = self.store(name)
        shutil.copytree(self.whole.folder / "s201-sft", store.folder / "s201-sft", dirs_exist_ok=True)
        with patch.object(training, "pause_point", side_effect=[None] * stops + [SystemExit(75)]), self.assertRaises(SystemExit) as stop:
            self.go(f"s201-{phase}", f"{name}-machine-1", store)
        self.assertEqual(stop.exception.code, 75)
        return store

    def test_a_run_that_stops_everywhere_and_moves_every_time_gives_the_same_weights(self):
        for phase in ("grpo", "more"):
            with self.subTest(phase=phase):
                store = self.begun(f"moved-{phase}", 1, phase)
                name = f"s201-{phase}"
                self.assertEqual(sql_main.status(store.folder, self.plan)[name]["step"], 1)
                with patch.object(training, "pause_point", side_effect=[None, SystemExit(75)]), self.assertRaises(SystemExit):
                    self.go(name, f"{phase}-2", self.store(f"moved-{phase}"))
                self.go(name, f"{phase}-3", self.store(f"moved-{phase}"))
                self.assertEqual(self.adapter(store, name), self.adapter(self.whole, name))
                replays = read(store.folder / name / "replays.json")
                self.assertEqual([(r["state"], r["error"]) for r in replays], [("state-002.pt", 0.0)])
                self.assertEqual(sql_main.status(store.folder, self.plan)[name], dict(sql_main.status(self.whole.folder, self.plan)[name], at=read(store.folder / name / "manifest.json")["at"]))
                before = self.adapter(store, name)
                self.go(name, f"{phase}-4", self.store(f"moved-{phase}"))      # Finished: nothing is trained again.
                self.assertEqual(self.adapter(store, name), before)

    def test_the_arms_differ_only_after_their_common_start(self):
        self.assertEqual(len({self.adapter(self.whole, f"s201-{a}") for a in ("sft", "grpo", "more")}), 3)
        settings = {a: read(self.whole.folder / f"s201-{a}/settings.json") for a in ("sft", "grpo", "more")}
        self.assertEqual(settings["grpo"]["start_sha256"], settings["more"]["start_sha256"])
        self.assertEqual(settings["grpo"]["order_sha256"], settings["more"]["order_sha256"])
        self.assertEqual(settings["grpo"]["start_sha256"], checksum(self.whole.folder / "s201-sft/adapter/adapter_model.safetensors"))

    def test_a_copy_that_broke_off_goes_on_from_the_state_before(self):
        store = self.begun("broken", 2)
        folder = store.folder / "s201-grpo"
        (folder / "state-002.pt").write_bytes((folder / "state-002.pt").read_bytes()[:1000])
        self.go("s201-grpo", "broken-machine-2", self.store("broken"))
        self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))
        last = folder / "adapter/adapter_model.safetensors"                    # The export is made again from the last state.
        good = last.read_bytes()
        last.write_bytes(good[:100])
        self.go("s201-grpo", "broken-machine-3", self.store("broken"))
        self.assertEqual(last.read_bytes(), good)

    def test_another_machine_must_repeat_the_last_update(self):
        store, real = self.begun("replay", 2), training.trace_update
        name, learn = "s201-grpo", training.learn

        def differs(model, opt, params, phase, sequences, weights, pad):
            stats = learn(model, opt, params, phase, sequences, weights, pad)
            with torch.no_grad():
                for p in params:
                    p.mul_(1.01)
            return stats
        with patch.object(training, "learn", differs), self.assertRaisesRegex(ValueError, "repeats the last update with an error"):
            self.go(name, "replay-machine-2", self.store("replay"))
        self.assertFalse((store.folder / name / "adapter").exists() or (store.folder / name / "failed.json").exists())
        with self.assertRaisesRegex(ValueError, "Needs a T4"):
            self.go(name, "replay-machine-3", self.store("replay"), dict(self.plan, card="T4"))
        environment = training.environment
        with patch.object(training, "environment", lambda: dict(environment(), versions=dict(torch="0"))), self.assertRaisesRegex(ValueError, "environment.json differs"):
            self.go(name, "replay-machine-4", self.store("replay"))
        self.assertIs(training.trace_update, real)

    def test_the_older_of_two_sessions_stops(self):
        store = self.begun("two", 1)
        old = self.store("two", "old")
        target = self.root / "two-old"
        old.pull("s201-grpo", target)
        self.store("two", "new").pull("s201-grpo", self.root / "two-new")
        self.assertRaisesRegex(ValueError, "taken over", old.push, "s201-grpo", target, 2)
        (store.folder / "code.json").write_text('{"x": 1}')
        self.assertRaisesRegex(ValueError, "another code or plan", sql_main.Store(store.folder).pull, "s201-grpo", target)

    def test_a_failure_of_the_training_ends_the_run_with_its_last_weights(self):
        store, learn, calls = self.begun("failed", 1), training.learn, []

        def fails(model, opt, params, *rest):
            calls.append(1)
            with torch.no_grad():
                params[0].fill_(float("nan"))
            raise ValueError("Nonfinite weights")
        with patch.object(training, "learn", fails):
            self.go("s201-grpo", "failed-machine-2", self.store("failed"))
        folder = store.folder / "s201-grpo"
        self.assertEqual((read(folder / "failed.json")["error"], len(calls), len(read(folder / "metrics.json")["steps"])), ("Nonfinite weights", 1, 1))
        from safetensors.torch import load_file
        self.assertTrue(all(v.isfinite().all() for v in load_file(folder / "adapter/adapter_model.safetensors").values()))
        self.assertTrue(sql_main.status(store.folder, self.plan)["s201-grpo"]["failed"])
        other = self.begun("crashed", 1)                # A crash from outside is no result.
        with patch.object(training, "learn", side_effect=RuntimeError("CUDA out of memory")), self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.go("s201-grpo", "crashed-machine-2", self.store("crashed"))
        self.assertFalse((other.folder / "s201-grpo/failed.json").exists())
        self.assertIs(training.learn, learn)

    def test_an_arm_needs_its_finished_start(self):
        with self.assertRaisesRegex(ValueError, "needs the finished run s202-sft"):
            self.go("s202-grpo", "early", self.store("early"))

    def test_order(self):
        tasks = [dict(id=i) for i in range(10)]
        first, again, other = (sql_main.order(tasks, s, 25) for s in (1, 1, 2))
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertEqual(sql_main.order(tasks, 1, 12), first[:12])
        self.assertEqual([sorted(t["id"] for t in first[i:i + 10]) for i in (0, 10)], [list(range(10))] * 2)
        self.assertEqual(len(first), 25)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def finished_plan(self):
        path = self.root / "sql_main_plan.json"
        path.write_text(json.dumps(dict(read(stats.PLAN), open={"bird.databases_sha256": "later"})))
        return patch.object(sql_main, "PLAN", path)

    def test_nothing_is_built_without_a_complete_and_approved_plan(self):
        with patch.object(sql_main, "PLAN", self.root / "open.json"):
            sql_main.PLAN.write_text(json.dumps(dict(read(stats.PLAN), open={"more.updates": "?"})))
            self.assertRaisesRegex(ValueError, "open numbers", sql_main.build, self.root / "x.py", "colab", ["s201-sft"], sql_main.plan_hash())
        with self.finished_plan():
            self.assertRaisesRegex(ValueError, "owner's yes", sql_main.build, self.root / "x.py", "colab", ["s201-sft"], "0")
            good = sql_main.plan_hash()
            for lanes in (["s201-sft", "s202-sft"], ["s1-sft"], ["s201-dpo"], ["s201-sft,s201-sft"]):
                self.assertRaises(ValueError, sql_main.build, self.root / "x.py", "colab", lanes, good)
            self.assertFalse((self.root / "x.py").exists())
            sql_main.build(self.root / "x.py", "colab", ["s201-sft,s201-grpo"], good)
            sql_main.build(self.root / "k", "kaggle", ["s202-sft", "s203-sft"], good, owner="me", after="sql-main-1", part=2)
        script = (self.root / "x.py").read_text(encoding="utf-8")
        compile(script, "x.py", "exec")
        self.assertIn("sql_main.session(Path(tmp), BEGAN, {'store': '/content/drive/MyDrive/sql-main'", script)
        meta = read(self.root / "k/kernel-metadata.json")
        self.assertEqual((meta["id"], meta["kernel_sources"], meta["is_private"]), ("me/sql-main-2", ["me/sql-main-1"], True))

    def test_the_bundle_runs_alone_and_has_no_final_scoring_and_no_task_generator(self):
        with TemporaryDirectory() as tmp:
            zipfile.ZipFile(io.BytesIO(sql_main.bundle())).extractall(tmp)
            names = os.listdir(tmp)
            self.assertFalse({"sql_tasks.py", "sql_structures.py", "sql_main_score.py", "sql_main_modal.py"} & set(names))
            done = subprocess.run([sys.executable, "sql_main.py", "show"], cwd=tmp, capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            self.assertIn(sql_main.plan_hash(), done.stdout)
            code = "import sql_agent_train, e13_kernel, spider_sql, sql_agent_check"
            subprocess.run([sys.executable, "-c", code], cwd=tmp, check=True)

    def test_a_session_runs_every_lane_on_its_own_gpu_and_ends_in_time(self):
        """The real session with a stand-in for the work of a lane."""
        tmp, store = self.root / "tmp", self.root / "store"
        tmp.mkdir()
        (tmp / "sql_main.py").write_text("import json, os, pathlib, sys, time\na = sys.argv\nn = a[a.index('--lanes') + 1]\n"
                                         "pathlib.Path(a[a.index('--store') + 1], n + '.txt').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
                                         "time.sleep(60 if n == 's203-sft' else 0)\nsys.exit(75 if n == 's202-sft' else 0)\n")
        old = self.root / "input/earlier/s201-sft"
        old.mkdir(parents=True)
        (old / "manifest.json").write_text(json.dumps(dict(step=3, files={}, code="", at="")))
        options = dict(store=str(store), hours=1, lanes=[["s201-sft"], ["s202-sft"]], after=str(self.root / "input"))
        with patch.object(sql_main, "inputs_ready", return_value=sys.executable):
            self.assertEqual(sql_main.session(tmp, time.time(), options), [0, 75])
            self.assertEqual([(store / f"s20{i + 1}-sft.txt").read_text() for i in (0, 1)], ["0", "1"])
            self.assertEqual(sql_main.status(store)["s201-sft"]["step"], 3)
            began = time.time()                        # A lane that does not stop is ended.
            with patch.object(sql_main, "RESERVE", 4):
                self.assertEqual(sql_main.session(tmp, time.time(), dict(options, lanes=[["s203-sft"]], until=time.time() + 6)), [75])
            self.assertLess(time.time() - began, 30)

    def test_the_inputs_on_a_plain_machine(self):
        import e13_kernel

        def install(tmp, claim, began):
            self.assertEqual(read(tmp / "sql_probe.json")["models"]["2b"]["repository"], "Qwen/Qwen3.5-2B-Base")
            self.assertGreater(claim["hard"], 0)
            (tmp / "model").mkdir()
            return "python"
        with patch.object(e13_kernel, "install", install), patch.object(program, "fetch") as fetch:
            self.assertEqual(sql_main.inputs_ready(self.root, dict(), time.time() + 100), "python")
        self.assertEqual((list(fetch.call_args[0][1]["models"]), fetch.call_args[0][3]), (["base"], ("supervised", "rl")))
        self.assertTrue((self.root / "models/base").exists())

    def test_only_training_databases_are_unpacked(self):
        parts, archive = read(spider_data.SPLIT)["parts"], self.root / "s.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for name in ["train_spider.json", "dev.json"] + [f"database/{d}/{d}.sqlite" for p in parts.values() for d in p["databases"]] + ["database/dev_only/dev_only.sqlite"]:
                z.writestr("spider/" + name, "x")
        program.unpack_spider(archive, self.root / "s", ("supervised", "rl"))
        self.assertEqual({p.stem for p in (self.root / "s/data/database").iterdir()}, {d for n in ("supervised", "rl") for d in parts[n]["databases"]})
        self.assertEqual([p.name for p in (self.root / "s/data").glob("*.json")], ["train_spider.json"])


def entry(seconds, state="done", owner="a", start=0.0):
    return dict(owner=owner, start=start, beat=start + seconds, state=state)


@unittest.skipUnless(importlib.util.find_spec("modal"), "The Modal client is not installed")
class ModalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import sql_agent_modal
        import sql_main_modal
        cls.cloud, cls.ledger, cls.check = sql_main_modal, sql_main_modal.ledger, sql_agent_modal

    def test_the_check_is_paid_from_the_same_limit_and_keeps_its_own(self):
        self.assertEqual(read(self.check.CONFIG)["run_id"], "check-1")
        self.assertEqual(self.check.hard_seconds("check"), self.ledger.hard_seconds("check"))
        spent = {("check-1", "prepare"): [entry(420)], ("check-1", "check"): [entry(20_000)]}
        self.assertAlmostEqual(self.ledger.charged(spent), self.check.charged(spent))
        left = self.ledger.approve(spent, "main", 10)
        self.assertAlmostEqual((left + self.ledger.overhead()) * self.ledger.job_rate("main", upper=True) + self.ledger.charged(spent) + 0.5, 10)
        for _ in range(12):                            # Whatever the attempts do, the limit holds.
            left = self.ledger.allowed(spent, "main", 10)
            if left < self.cloud.LIMITS["least_seconds"]["main"]:
                break
            spent.setdefault(("main-1", "main"), []).append(entry(left * 0.7))
        self.assertLessEqual(self.ledger.charged(spent) + 0.5, 10 + 1e-9)
        self.assertRaisesRegex(ValueError, "Not started", self.ledger.approve, {}, "main", 0)

    def test_an_attempt_continues_the_same_store(self):
        with TemporaryDirectory() as root:
            memory = io.BytesIO()
            with zipfile.ZipFile(memory, "w") as z:
                z.writestr("sql_main.py", "import json, pathlib, sys\no = json.loads(pathlib.Path(sys.argv[2]).read_text())\np = pathlib.Path(o['store'])\n"
                                          "p.mkdir(parents=True, exist_ok=True)\nopen(p / 'seen', 'a').write(o['lanes'][0][0] + ' ')\nsys.exit(o['lanes'][0][0] == 'bad')\n")
            go = lambda name, owner: self.cloud.run_main(root, memory.getvalue(), [name], "in", usd=10, owner=owner)
            go("one", "a")
            go("two", "b")
            self.assertRaises(RuntimeError, go, "bad", "c")
            self.assertEqual((Path(root) / "main-1/main/store/seen").read_text(), "one two bad ")
            self.assertEqual([e["state"] for e in read(Path(root) / "main-1/main/ledger.json")["attempts"]], ["stopped", "stopped", "failed"])

    def test_a_start_needs_the_approval_the_money_and_a_clean_checkout(self):
        main, ledgers = self.cloud.main.info.raw_f, {("check-1", "check"): [entry(60, "running")]}
        with TemporaryDirectory() as folder, patch.object(sql_main, "PLAN", Path(folder) / "plan.json"), patch.object(self.cloud, "run") as run, \
                patch.object(self.cloud, "saved_ledgers", lambda: ledgers), patch.object(self.cloud, "git_revision", return_value="abc") as revision, redirect_stdout(io.StringIO()):
            sql_main.PLAN.write_text(json.dumps(dict(read(stats.PLAN), open={})))
            good = sql_main.plan_hash()
            self.assertRaisesRegex(ValueError, "owner's yes", main, "s201-sft", "0", 10)
            self.assertRaisesRegex(ValueError, "still running", main, "s201-sft", good, 10)
            ledgers["check-1", "check"] = [entry(60)]
            self.assertRaisesRegex(ValueError, "Not started", main, "s201-sft", good, 0)
            revision.return_value = "abc-dirty"
            self.assertRaisesRegex(ValueError, "Commit", main, "s201-sft", good, 10)
            run.spawn.assert_not_called()
            revision.return_value = "abc"
            main("s201-sft,s201-grpo", good, 10)
            self.assertEqual(run.spawn.call_args[0][1:], (["s201-sft", "s201-grpo"], 10))

    def test_the_image_has_everything_that_the_container_imports(self):
        import e10_data
        with TemporaryDirectory() as folder:
            for name in [f"{n}.py" for n in (*e10_data.SOURCES, "e10_modal", "sql_agent_modal", "sql_main_modal")] + [
                    "e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_main_modal.json"]:
                shutil.copy(program.HERE / name, folder)
            subprocess.run([sys.executable, "-c", "import sql_main_modal"], cwd=folder, check=True)


class ScoreTests(ModelFixture):
    """The whole way from adapters to the reports, with scripted answers and two databases."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.folder, cls.final = cls.root / "scores", cls.root / "final"
        cls.folder.mkdir()
        for name in ("music", "band"):
            database(cls.final, name)
            path = cls.final / "suites" / name / "more.sqlite"
            path.parent.mkdir(parents=True)
            shutil.copyfile(cls.final / f"data/database/{name}.sqlite", path)
        database(cls.root, "band")
        import sqlite3
        connection = sqlite3.connect(cls.final / "suites/band/more.sqlite")    # Here a copied answer is wrong.
        connection.execute("INSERT INTO singer VALUES (9, 'Di', 77)")
        connection.commit()
        connection.close()
        some = items(4) + [dict(x, id=f"train-{i + 4:04}") for i, x in enumerate(items(4, "band"))]
        dev = [{k: x[k] for k in ("db_id", "question", "query", "sql")} for x in some]
        (cls.final / "data/dev.json").write_text(json.dumps(dev))
        plan, config = small_plan(), read(local.CONFIG)
        config.update(questions=8, questions_sha256=program.ids_hash(some), settings=dict(config["settings"], sequences=3))
        cls.files = {n: cls.root / f"{n}.json" for n in ("plan", "config")}
        cls.evaluator = cls.root / "evaluator"
        cls.evaluator.mkdir()
        # Small stand-ins with the names of the official functions.
        (cls.evaluator / "exec_eval.py").write_text("postprocess = replace_cur_year = lambda q: q\n"
                                                    "def result_eq(a, b, order_matters):\n    return a == b if order_matters else sorted(map(repr, a)) == sorted(map(repr, b))\n")
        (cls.evaluator / "parse.py").write_text("remove_distinct = lambda q: q\n")
        plan["evaluator"]["files"] = {n: checksum(cls.evaluator / n) for n in ("exec_eval.py", "parse.py")}
        cls.files["plan"].write_text(json.dumps(plan))
        cls.files["config"].write_text(json.dumps(config))
        shutil.copytree(cls.root / "models", cls.folder / "models")
        check_plan = read(program.PLAN)
        check_plan["examples"] = ["train-0000"]
        cls.files["check"] = cls.root / "check.json"
        cls.files["check"].write_text(json.dumps(check_plan))
        # The store: one tiny adapter for each run, each with other weights.
        cls.store = cls.root / "store"
        for number, name in enumerate(f"s{s}-{a}" for s in plan["seeds"] for a in scoring.ARMS):
            folder = cls.store / name / "adapter"
            model, params = cls().policy()
            with torch.no_grad():
                params[0].add_(number)
            model.save_pretrained(folder)
            (folder / "progress.json").write_text(json.dumps(dict(adapter_sha256=checksum(folder / "adapter_model.safetensors"))))
            (cls.store / name / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=10)] * (4 if name.endswith("more") else 3))))
        for target, name, value in ((stats, "PLAN", cls.files["plan"]), (local, "CONFIG", cls.files["config"]), (program, "PLAN", cls.files["check"]),
                                    (spider_data, "load_part", lambda part: some), (sql_agent, "MAX_PROMPT", 10_000), (program, "memory_test", lambda: dict(passed=True)),
                                    (local, "report", None)):
            cls.enterClassContext(patch.object(target, name, value))
        cls.enterClassContext(patch.dict(sys.modules))

    def runTest(self):
        pass

    def generate(self, model, tok, contexts, limit, temperature):
        """GRPO answers right, the control copies the result of `max(age)`, and the others are wrong."""
        found = []
        for context in contexts:
            text = tok.decode(context)
            question = int(text.rsplit("Question: Question ", 1)[1].split("?")[0]) % 4
            sql = items()[question]["query"]
            if self.model == "grpo" or self.model == "more" and question < 3:
                found.append(answer_text(sql))
            elif self.model == "more":
                found.append(answer_text("SELECT 41 FROM singer LIMIT 1"))
            else:
                found.append("I do not know")
        return [(tok.encode(t + END, add_special_tokens=False), True) for t in found]

    def score(self):
        part = local.score_part

        def named(folder, name, *rest, **more):
            self.model = name.rsplit("-", 1)[1]
            return part(folder, name, *rest, **more)
        with patch.object(training, "generate", self.generate), patch.object(local, "score_part", named), \
                patch.dict(os.environ, SPIDER_DIR=str(self.root)):
            scoring.score(self.folder, need_gpu=False)

    def test_from_the_adapters_to_the_verdict(self):
        self.assertRaises(PermissionError, scoring.final_items, self.folder, "spider_dev")
        self.assertRaisesRegex(ValueError, "Only 0 complete seeds", scoring.lock, self.folder, self.final, self.evaluator)
        scoring.add(self.folder, self.store)
        scoring.add(self.folder, self.store)           # Repeating is harmless.
        self.score()
        self.assertFalse((self.folder / "results/spider_dev").exists())
        held = scoring.report(self.folder, "held_out")
        self.assertNotIn("verdict", held["comparisons"]["grpo minus more"])
        self.assertEqual((held["scores"]["s201-grpo"], held["scores"]["s201-more"]), (1.0, 1.0))       # One database does not see the copied answers.
        self.assertRaises(PermissionError, scoring.report, self.folder, "spider_dev")

        (self.evaluator / "parse.py").write_text("changed")
        self.assertRaisesRegex(ValueError, "official evaluator", scoring.lock, self.folder, self.final, self.evaluator)
        (self.evaluator / "parse.py").write_text("remove_distinct = lambda q: q\n")
        self.assertRaisesRegex(ValueError, "No official test suites", scoring.lock, self.folder, self.root / "nothing", self.evaluator)
        with patch.dict(sys.modules, exec_eval=None):
            self.assertRaisesRegex(ValueError, "does not load", scoring.lock, self.folder, self.final, self.evaluator)
        self.assertFalse((self.folder / "lock.json").exists())
        scoring.lock(self.folder, self.final, self.evaluator)
        self.assertRaisesRegex(ValueError, "Not finished", scoring.report, self.folder, "spider_dev")
        self.score()
        found = scoring.report(self.folder, "spider_dev")
        self.assertEqual(found["scores"]["s202-grpo"], 1.0)
        self.assertEqual(found["scores"]["s202-more"], 7 / 8)                  # The suite of one database notices.
        self.assertEqual(found["scores"]["official-0"], 0.0)
        main = found["comparisons"]["grpo minus more"]
        self.assertAlmostEqual(main["delta"], 1 / 8)
        self.assertEqual((main["databases_up"], main["databases_down"], main["verdict"]), (1, 0, "inconclusive"))
        self.assertIsNone(found["comparisons"]["share of the gap to the official model"])
        self.assertEqual(found["details"]["s201-more"]["one_database"], 1.0)
        self.assertEqual(found["details"]["base-0"]["errors"], dict(no_answer=8))
        self.assertAlmostEqual(found["compute"]["control_to_grpo"], 4 / 3)
        self.assertFalse(found["compute"]["equal"])

        with patch.object(scoring, "final_scores", side_effect=AssertionError):                            # Nothing is computed twice.
            self.assertEqual(scoring.report(self.folder, "spider_dev"), found)
        adapter = self.folder / "adapters/s201-grpo/adapter_model.safetensors"
        good = adapter.read_bytes()
        adapter.write_bytes(good + b"x")
        self.assertRaisesRegex(ValueError, "changed after the lock", scoring.report, self.folder, "spider_dev")
        adapter.write_bytes(good)
        shutil.rmtree(self.folder / "adapters/s202-more")
        self.assertRaisesRegex(ValueError, "No run may be added", scoring.add, self.folder, self.store)

    def test_seeds_count_only_up_to_the_first_gap(self):
        folder, plan = self.root / "gap", dict(seeds=[1, 2, 3, 4])
        for seed in (1, 2, 4):
            for arm in scoring.ARMS:
                path = folder / f"adapters/s{seed}-{arm}/progress.json"
                path.parent.mkdir(parents=True)
                path.touch()
        self.assertEqual(scoring.seeds_of(folder, plan), [1, 2])

    def test_bird(self):
        folder = self.root / "bird"
        (folder / "databases/music").mkdir(parents=True)
        shutil.copyfile(self.root / "data/database/music.sqlite", folder / "databases/music/music.sqlite")
        rows = [dict(question_id=0, db_id="music", question="Who?", evidence="old means age > 30", SQL=GOLD + ";"),
                dict(question_id=1, db_id="music", question="What?", evidence="", SQL="SELECT nope FROM singer")]
        (folder / "questions.jsonl").write_text("\n".join(map(json.dumps, rows)))
        plan = read(stats.PLAN)
        plan["bird"]["questions"] = 2
        (folder / "plan.json").write_text(json.dumps(plan))
        with patch.object(scoring, "locked", lambda f: dict(bird=str(folder))), patch.object(stats, "PLAN", folder / "plan.json"), Runner() as runner:
            task, = scoring.final_tasks(folder, "bird", runner)
            self.assertIn("Question: Who?\nHint: old means age > 30", sql_agent.question_text(task))
            self.assertEqual(read(folder / "bird-questions.json"), dict(questions=["bird-0000"], left_out=["bird-0001"]))
            path = folder / "databases/music/music.sqlite"
            run = lambda sql: runner.run(path, sql)
            self.assertEqual([scoring.bird_right(run(GOLD), run(s)) for s in (GOLD, GOLD + " UNION ALL " + GOLD, "SELECT age FROM singer", "nope")], [1, 1, 0, 0])

    def test_setup_only_reads_the_folder_of_the_baselines(self):
        source, target = self.root / "baselines", self.root / "copied"
        shutil.copytree(self.root / "models", source / "models")
        (source / "spider").mkdir()
        pins = dict(models={"base": dict(files={"config.json": checksum(source / "models/base/config.json")})})
        with patch.object(scoring, "read", lambda p: pins):
            scoring.setup(target, source)
            self.assertRaisesRegex(ValueError, "exists already", scoring.setup, target, source)
        self.assertIn("sql_main_score.py", (target / "CONTINUE.cmd").read_text())
        self.assertNotIn("sql_baselines.py", (target / "PAUSE.cmd").read_text())
        done = subprocess.run([sys.executable, "sql_main_score.py", "--help"], cwd=target / "code", capture_output=True, text=True,
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


class RuleTests(unittest.TestCase):
    def test_the_interval_equals_the_formula(self):
        rng = np.random.default_rng(1)
        arm, other = rng.integers(0, 2, (2, 4, 60))
        names = np.repeat(["a", "b", "c", "d", "e"], [5, 25, 10, 12, 8])
        found = stats.analyze(arm, other, names, 0.03)
        change = arm - other
        delta = change.mean()
        z = np.array([(change[:, names == n].mean(0) - delta).sum() for n in "abcde"]) * 5 / 60
        q, s = z.var(ddof=1) / 5, change.mean(1).var(ddof=1) / 4
        from e10_stats import t_quantile
        width = t_quantile(0.975, round((q + s) ** 2 / (q * q / 4 + s * s / 3), 3)) * (q + s) ** 0.5
        self.assertAlmostEqual(found["delta"], delta)
        self.assertAlmostEqual(found["high"] - found["delta"], width, places=3)

    def test_every_verdict(self):
        names = np.repeat(list("abcdefghij"), 100)
        zero = np.zeros((3, 1000))
        few = zero.copy()
        few[:, ::100] = 1                              # One of a hundred questions in every database.
        self.assertEqual(stats.analyze(few, zero, names, 0.03)["verdict"], "better")
        self.assertEqual(stats.analyze(zero, few, names, 0.03)["verdict"], "worse")
        mixed, other = zero.copy(), zero.copy()
        mixed[:, :5] = other[:, 100:105] = 1
        self.assertEqual(stats.analyze(mixed, other, names, 0.03)["verdict"], "practically equal")
        mixed[:, :100] = other[:, 100:200] = 1
        self.assertEqual(stats.analyze(mixed, other, names, 0.03)["verdict"], "inconclusive")
        self.assertRaises(ValueError, stats.analyze, zero[:1], zero[:1], names, 0.03)
        self.assertRaises(ValueError, stats.analyze, zero, zero[:2], names, 0.03)

    def test_the_saved_simulation_is_that_of_the_code(self):
        saved = read(stats.HERE / "sql_main_simulation.json")
        self.assertEqual(saved["spreads"], {k: list(v) for k, v in stats.SPREADS.items()})
        row = next(r for r in saved["power"] if (r["seeds"], r["spread"], r["effect"]) == (5, "middle", 0.08))
        again = stats.simulate(0.08, "middle", 5)
        for key, value in row.items():
            self.assertAlmostEqual(again[key], value) if isinstance(value, float) else self.assertEqual(again[key], value)
        self.assertLess(max(r["better"] + r["worse"] for r in saved["power"] if r["effect"] == 0), 0.06)
        self.assertEqual(len(stats.dev_like_sizes()), 20)

    def test_the_numbers_of_the_check(self):
        plan = read(stats.PLAN)
        report = dict(plan_sha256=plan["check_plan_sha256"], verdict="go", review=dict(needed=False), rules=dict(mixed_questions=dict(value=0.5)),
                      times=dict(trace_update_seconds=100, sampling_seconds_per_update=60, update_seconds=100))
        found = stats.numbers(plan, report)
        self.assertEqual(found["more"]["updates"], 64)                         # 64 x 110 s against 64 x 1.1 x 100 s.
        times = stats.hours(found)
        self.assertAlmostEqual(times["grpo"], times["more"])
        self.assertTrue(all(k.startswith("bird.") for k in found["open"]))
        self.assertEqual(plan["more"]["updates"], read(stats.PLAN)["more"]["updates"])
        for change in (dict(verdict="no-go"), dict(plan_sha256="0"), dict(review=dict(needed=True))):
            self.assertRaises(ValueError, stats.numbers, plan, dict(report, **change))
        if "time_seconds" in plan["open"]:
            self.assertEqual(plan["more"]["updates"], stats.control_updates(plan))

    def test_the_plan(self):
        plan, before = read(stats.PLAN), read(program.PLAN)
        self.assertEqual(plan["check_plan_sha256"], program.plan_hash())
        for mine, theirs in ((plan["sft"], before["traces"]), ({k: plan["grpo"][k] for k in ("batch", "group", "updates")}, before["run"])):
            self.assertEqual(mine, theirs)             # What the check measures is what runs.
        self.assertEqual((plan["grpo"]["lr"], plan["grpo"]["temperature"], plan["grpo"]["sequences"]),
                         (before["update"]["lr"], before["sampled"]["temperature"], before["sampled"]["sequences"]))
        self.assertGreaterEqual(len(plan["seeds"]), plan["minimum_seeds"])


if __name__ == "__main__":
    unittest.main()

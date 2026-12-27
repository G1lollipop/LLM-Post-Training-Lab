"""CPU tests of the main SQL experiment: stopping, moving and resuming, the store, the money limit, the lock, the scores and the decision rule.
Tiny random models and tiny databases. Nothing is downloaded or started."""
from contextlib import redirect_stdout
import hashlib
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
import sql_main_colab
import sql_main_score as scoring
import sql_main_stats as stats
from test_sql_agent import DONE, END, GOLD, ModelFixture, call_text, database, items


def small_plan():
    plan = read(stats.PLAN)
    plan.update(seeds=[201, 202], minimum_seeds=2, card="cpu", open={})
    plan["sft"].update(updates=2, batch=2, lr=1e-3)
    plan["first_test"].update(updates=2, mixed=0, right_copied=1, wait_seconds=0, sizes=[dict(updates=3, seconds=10 ** 9)])
    plan["held_out"].update(questions=4)
    plan["grpo"].update(updates=3, batch=2, group=2, sequences=2, lr=1e-3)
    plan["same"].update(updates=3, batch=2, lr=1e-3)
    plan["more"].update(updates=4, batch=2, lr=1e-3, seeds=[201, 202])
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
        bad = "SELECT nothing FROM singer"
        original = training.play

        def sampler(model, tok, contexts, limit, temperature):
            """Every second first turn is a failing query, so on every machine GRPO has a signal. The other
            texts depend on the random state and on the weights, so that any difference would grow."""
            weight, found = sum(p.detach().double().sum() for n, p in model.named_parameters() if "lora_B" in n).item(), []
            for number, context in enumerate(contexts):
                text = tok.decode(context)
                gold = next(t["query"] for t in cls.tasks if f"Question: {t['question']}" in text)
                if "<tool_response>" in text:
                    found.append(DONE)
                elif number % 2:
                    found.append(call_text(bad))
                else:
                    found.append("So:\n" * ((torch.randint(2, ()).item() + int(abs(weight) * 1e9)) % 2) + call_text(gold))
            return [(tok.encode(t + END, add_special_tokens=False), True) for t in found]
        cls.enterClassContext(patch.object(training, "play", lambda *a, **k: original(*a, **dict(k, sampler=sampler))))
        cls.pools = dict(supervised=cls.tasks, rl=cls.tasks)
        cls.whole = cls.store("whole")
        for name in ("s201-sft", "s201-grpo", "s201-same", "s201-more"):
            cls.go(name, "whole-machine", cls.whole)

    @classmethod
    def store(cls, name, session=None):
        folder = cls.root / "stores" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "code.json").write_text("{}")
        if name not in ("whole", "new"):               # The first test is done. `whole` has made it itself.
            shutil.copyfile(cls.root / "stores/whole/size.json", folder / "size.json")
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
        for phase in ("grpo", "same"):
            with self.subTest(phase=phase):
                store = self.begun(f"moved-{phase}", 1, phase)
                name = f"s201-{phase}"
                self.assertEqual(sql_main.status(store.folder, self.plan)[name]["step"], 1)
                with patch.object(training, "pause_point", side_effect=[None, SystemExit(75)]), self.assertRaises(SystemExit):
                    self.go(name, f"{phase}-2", self.store(f"moved-{phase}"))
                self.go(name, f"{phase}-3", self.store(f"moved-{phase}"))
                self.assertEqual(self.adapter(store, name), self.adapter(self.whole, name))
                replays = read(store.folder / name / "replays.json")
                self.assertEqual([(r["state"], r["gap"]) for r in replays], [("state-001.pt", None), ("state-002.pt", 0.0)])
                self.assertEqual(sql_main.status(store.folder, self.plan)[name], dict(sql_main.status(self.whole.folder, self.plan)[name], at=read(store.folder / name / "manifest.json")["at"]))
                before = self.adapter(store, name)
                self.go(name, f"{phase}-4", self.store(f"moved-{phase}"))      # Finished: nothing is trained again.
                self.assertEqual(self.adapter(store, name), before)

    def test_the_arms_differ_only_after_their_common_start(self):
        self.assertEqual(len({self.adapter(self.whole, f"s201-{a}") for a in ("sft", "grpo", "same", "more")}), 4)
        settings = {a: read(self.whole.folder / f"s201-{a}/settings.json") for a in ("sft", "grpo", "same", "more")}
        self.assertEqual(len({settings[a]["start_sha256"] for a in ("grpo", "same", "more")}), 1)
        self.assertEqual(settings["grpo"]["order_sha256"], settings["same"]["order_sha256"])               # Exactly the same questions, once.
        self.assertNotEqual(settings["grpo"]["order_sha256"], settings["more"]["order_sha256"])
        self.assertEqual(settings["grpo"]["start_sha256"], checksum(self.whole.folder / "s201-sft/adapter/adapter_model.safetensors"))

    def new_store(self):
        shutil.rmtree(self.root / "stores/new", ignore_errors=True)
        for path in self.root.glob("new-*"):
            shutil.rmtree(path)
        store = self.store("new")
        shutil.copytree(self.whole.folder / "s201-sft", store.folder / "s201-sft")
        shutil.copytree(self.whole.folder / "s201-sft", store.folder / "s202-sft")
        return store

    def changed(self, **rule):
        return dict(self.plan, first_test=dict(self.plan["first_test"], **rule))

    def test_the_first_test_shortens_every_run_in_the_same_way(self):
        found = read(self.whole.folder / "size.json")
        self.assertEqual((found["passed"], found["updates"]), (True, 3))
        store, plan = self.new_store(), self.changed(sizes=[dict(updates=3, seconds=0), dict(updates=2, seconds=10 ** 9)])
        with self.assertRaises(SystemExit) as stop:    # Another seed does not start before the result.
            self.go("s202-grpo", "new-1", store, plan)
        self.assertEqual(stop.exception.code, program.PAUSED)
        for name in ("s201-grpo", "s201-same"):
            self.go(name, "new-1", store, plan)
            self.assertEqual(len(read(store.folder / name / "metrics.json")["steps"]), 2)
        self.assertEqual({n: (s["step"], s["of"]) for n, s in sql_main.status(store.folder, plan).items() if n in ("s201-grpo", "s201-same")}, {"s201-grpo": (2, 2), "s201-same": (2, 2)})
        self.go("s202-grpo", "new-1", store, plan)
        self.assertEqual(len(read(store.folder / "s202-grpo/metrics.json")["steps"]), 2)

    def test_a_failed_first_test_stops_every_seed_and_keeps_the_updates(self):
        store, plan = self.new_store(), self.changed(sizes=[dict(updates=3, seconds=0)])
        for name in ("s201-grpo", "s201-grpo", "s202-grpo", "s201-same"):      # Also when the session is repeated.
            with self.assertRaises(SystemExit) as stop:
                self.go(name, "new-1", store, plan)
            self.assertEqual(stop.exception.code, program.STOP)
        self.assertIn("seconds for each update", read(store.folder / "size.json")["reasons"][0])
        self.assertEqual(sql_main.status(store.folder, plan)["s201-grpo"]["step"], 2)
        for error in ("Nonfinite loss", "CUDA out of memory"):
            store = self.new_store()
            with patch.object(training, "learn", side_effect=RuntimeError(error)), self.assertRaises(SystemExit) as stop:
                self.go("s201-grpo", "new-1", store)
            self.assertEqual((stop.exception.code, read(store.folder / "size.json")["reasons"]), (program.STOP, [error]))
        store = self.new_store()                       # Something else says nothing about the plan.
        with patch.object(training, "learn", side_effect=RuntimeError("driver")):
            self.assertRaisesRegex(RuntimeError, "driver", self.go, "s201-grpo", "new-1", store)
        self.assertFalse((store.folder / "size.json").exists())

    def test_the_first_test_goes_on_after_a_stop(self):
        store = self.new_store()
        with patch.object(training, "pause_point", side_effect=[None, SystemExit(75)]), self.assertRaises(SystemExit):
            self.go("s201-grpo", "new-1", store)
        self.assertFalse((store.folder / "size.json").exists())
        self.go("s201-grpo", "new-2", self.store("new"))
        self.assertEqual(read(store.folder / "size.json")["updates"], 3)
        self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))

    def test_the_worst_batch_comes_before_everything(self):
        store, model = self.new_store().folder, self.root / "models/base"
        asked, generate = [], training.generate

        def short(model, tok, contexts, limit, temperature):
            asked.append((len(contexts), sum(map(len, contexts)), limit))
            return generate(model, tok, contexts, 2, temperature)
        go = lambda plan=self.plan: sql_main.before_the_first_run(store, model, self.tasks, plan)
        with patch.object(training, "generate", short):
            go(dict(self.plan, grpo=dict(self.plan["grpo"], sequences=32)))
            go()                                       # Only once.
        found = read(store / "worst.json")
        shapes = training.largest_batches(32, found["longest"])
        self.assertEqual(asked, [(n, n * width, sql_agent.MAX_NEW) for n, width in shapes])
        self.assertEqual([s["what"] for s in found["steps"]], ["update 1", *(f"sampling {n} x {width}" for n, width in shapes), "update 2"])
        self.assertGreater(found["longest"], 4000)
        self.assertFalse((store / "size.json").exists())
        with patch.object(training, "pause_point", side_effect=[None, None]), self.assertRaises(SystemExit) as stop:                    # The other lane trains `sft` then.
            real = training.learn

            def fails_meanwhile(*a):
                (store / "size.json").write_text('{"passed": false, "updates": null, "reasons": ["memory"]}')
                return real(*a)
            shutil.rmtree(store / "s202-sft")
            with patch.object(training, "learn", fails_meanwhile):
                self.go("s202-sft", "new-lane", self.store("new"))
        self.assertEqual((stop.exception.code, sql_main.status(store, self.plan)["s202-sft"]["step"]), (program.STOP, 1))
        for case, change in (("memory", dict(side_effect=RuntimeError("CUDA out of memory. Tried"))), ("limit", dict(side_effect=lambda path, *_: path.write_text('{"reserved_gib": 14.2}')))):
            (store / "worst.json").unlink(missing_ok=True)
            (store / "size.json").unlink(missing_ok=True)
            with self.subTest(case=case), patch.object(sql_main, "worst_batch", **change), self.assertRaises(SystemExit) as stop:
                go()
            self.assertEqual(stop.exception.code, program.STOP)
            self.assertFalse(read(store / "size.json")["passed"])

    def test_no_model_stays_in_memory(self):
        """Two of 2B in float32 do not fit on a T4. After a failure the traceback must not hold the first one either."""
        import gc
        import weakref
        store, load, models, alive = self.begun("memory", 1), training.load_policy, [], []

        def watched(*a):
            gc.collect()
            alive.append(sum(m() is not None for m in models))
            found = load(*a)
            models.append(weakref.ref(found[1]))
            return found

        def fails(*_):                                 # A Mock would keep the model itself.
            raise ValueError("Nonfinite weights")
        with patch.object(training, "load_policy", watched), patch.object(training, "learn", fails):
            self.go("s201-grpo", "memory-2", self.store("memory"))
        training.release()
        self.assertEqual((alive, [m() for m in models]), ([0, 0], [None, None]))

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

    def test_a_state_without_its_episodes_is_not_used(self):
        for case, spoil in (("torn", lambda p: p.write_text("[")), ("lost", lambda p: p.unlink())):
            with self.subTest(case=case):
                store = self.begun(f"episodes-{case}", 2)
                spoil(store.folder / "s201-grpo/episodes-002.json")
                self.go("s201-grpo", f"episodes-{case}-2", self.store(f"episodes-{case}"))
                self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))
                replays = read(store.folder / "s201-grpo/replays.json")            # Only one state is left. The missing check is visible.
                self.assertEqual([(r["state"], r["gap"]) for r in replays], [("state-001.pt", None)])

    def test_a_manifest_that_broke_off_costs_one_update_at_most(self):
        store = self.begun("manifest", 2)
        folder = store.folder / "s201-grpo"
        whole = (folder / "manifest.json").read_bytes()
        (folder / "manifest.json").write_bytes(whole[:50])
        self.assertEqual(sql_main.status(store.folder, self.plan)["s201-grpo"]["step"], 1)
        self.go("s201-grpo", "manifest-2", self.store("manifest"))
        self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))
        self.assertTrue(sql_main.status(store.folder, self.plan)["s201-grpo"]["finished"])
        store = self.begun("first", 1)                 # The very first copy: nothing is lost, so the run starts again.
        folder = store.folder / "s201-grpo"
        (folder / "manifest.json").write_bytes(b"")
        (folder / "lease.json").write_bytes(b"")       # It belongs to nobody.
        self.assertNotIn("s201-grpo", sql_main.status(store.folder, self.plan))
        self.go("s201-grpo", "first-2", self.store("first"))
        self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))

    def test_a_fault_while_repeating_says_nothing_about_the_run(self):
        store = self.begun("repeat", 2)
        for error in (ValueError("Nonfinite weights"), RuntimeError("CUDA out of memory")):
            with patch.object(training, "learn", side_effect=error), self.assertRaisesRegex(training.ReplayError, "cannot repeat"):
                self.go("s201-grpo", "repeat-2", self.store("repeat"))
            self.assertFalse((store.folder / "s201-grpo/failed.json").exists() or (self.root / "repeat-2/s201-grpo/failed.json").exists())
        self.go("s201-grpo", "repeat-3", self.store("repeat"))                 # Another machine finishes it.
        self.assertEqual(self.adapter(store, "s201-grpo"), self.adapter(self.whole, "s201-grpo"))

    def test_the_tolerance_is_a_share_of_the_update_and_never_below_rounding(self):
        for case, (gap, length, good) in enumerate(((0.019, 1, True), (0.021, 1, False), (5e-7, 0, True), (2e-6, 0, False), (float("nan"), 1, False))):
            store = self.begun(f"tolerance-{case}", 2)
            with patch.object(training, "replay", return_value=(gap, length)), self.subTest(gap=gap, length=length):
                if good:
                    self.go("s201-grpo", f"tolerance-{case}-2", store)
                else:
                    self.assertRaisesRegex(training.ReplayError, "with an error of", self.go, "s201-grpo", f"tolerance-{case}-2", store)

    def test_float32_scores_go_on_after_a_stop(self):
        tasks, store = self.tasks, self.whole
        plan = dict(self.plan, float32=dict(self.plan["float32"], questions=len(tasks)))
        settings = dict(read(local.CONFIG)["settings"], sequences=2)
        config = self.root / "sql_baselines.json"
        config.write_text(json.dumps(dict(settings=settings)))
        real, calls = sql_main.read, []
        generate, play, move = training.generate, training.play, torch.nn.Module.to

        def counted(*a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise SystemExit(75)
            return play(*a, **k)
        go = lambda machine: sql_main.score_float32("s201-float32", self.root / machine, self.store("whole"), self.root / "models/base", tasks, plan, self.runner, float("inf"))
        with patch.object(sql_main, "read", lambda p: real(config if Path(p).name == "sql_baselines.json" else p)), patch.object(training, "play", counted), \
                patch.object(torch.nn.Module, "to", lambda model, *a, **k: model if a == ("cuda",) else move(model, *a, **k)):
            self.assertRaises(SystemExit, go, "float32-1")
            self.assertEqual(sql_main.status(store.folder, plan)["s201-float32"]["finished"], False)
            self.assertIs(training.generate, generate)
            go("float32-2")
        batches = 2 * -(-len(tasks) // 2)
        self.assertEqual(len(calls), batches + 1)      # The finished batch was not played again.
        folder = store.folder / "s201-float32"
        self.assertEqual(sum(len(read(p)["records"]) for p in folder.glob("*/batch-*.json")), 2 * len(tasks))
        self.assertEqual(read(folder / "grpo/settings.json")["settings"]["dtype"], "float32")
        self.assertTrue(sql_main.status(store.folder, plan)["s201-float32"]["finished"])

    def test_another_machine_must_repeat_the_last_update(self):
        store, real = self.begun("replay", 2), training.trace_update
        name, learn = "s201-grpo", training.learn

        def differs(model, opt, params, phase, sequences, weights, pad):
            stats = learn(model, opt, params, phase, sequences, weights, pad)
            with torch.no_grad():
                for p in params:
                    p.mul_(1.01)
            return stats
        with patch.object(training, "learn", differs), self.assertRaisesRegex(training.ReplayError, "repeats the last update with an error"):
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
        new = self.store("two", "new")
        new.pull("s201-grpo", self.root / "two-new")
        self.assertRaisesRegex(ValueError, "taken over", old.push, "s201-grpo", target, 2)
        (store.folder / "code.json").write_text('{"x": 1}')
        self.assertRaisesRegex(ValueError, "another code or plan", sql_main.Store(store.folder).pull, "s201-grpo", target)
        new.push("s201-grpo", self.root / "two-new", 1)                        # The refused session did not stop the one that runs.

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
            for lanes in (["s201-sft", "s202-sft"], ["s1-sft"], ["s201-dpo"], ["s201-more"], ["s202-float32"], ["s201-sft,s201-sft"]):
                self.assertRaises(ValueError, sql_main.build, self.root / "x.py", "colab", lanes, good)
            self.assertFalse((self.root / "x.py").exists())
            sql_main.build(self.root / "x.py", "drive", ["s201-sft,s201-grpo"], good)
            sql_main.build(self.root / "y.py", "colab", ["s201-sft"], good)
            sql_main.build(self.root / "k", "kaggle", ["s202-sft", "s203-sft"], good, owner="me", after=["sql-main-1"], slug="sql-main-2")
        script = (self.root / "x.py").read_text(encoding="utf-8")
        compile(script, "x.py", "exec")
        self.assertIn("sql_main.session(Path(tmp), BEGAN, {'store': '/content/drive/MyDrive/sql-main', 'mount': '/content/drive'", script)
        self.assertIn("{'store': '/content/sql-main', 'hours': 11.5, 'after': '/content/sql-main-input'", (self.root / "y.py").read_text(encoding="utf-8"))
        script = (self.root / "y.py").read_text(encoding="utf-8")
        with patch.object(sql_main, "session", return_value=[75]), patch.dict(sys.modules), patch.object(sys, "path", list(sys.path)), self.assertRaises(SystemExit) as stop:
            exec(compile(script, "y.py", "exec"), {})  # A pause must reach `colab exec` as code 75.
        self.assertEqual(stop.exception.code, 75)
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
            code = "import sql_agent_train, e13_kernel, spider_sql, sql_agent_check, sql_baselines, json; json.load(open('sql_baselines.json'))"
            subprocess.run([sys.executable, "-c", code], cwd=tmp, check=True)

    def test_a_session_runs_every_lane_on_its_own_gpu_and_ends_in_time(self):
        """The real session with a stand-in for the work of a lane."""
        tmp, store = self.root / "tmp", self.root / "store"
        tmp.mkdir()
        (tmp / "sql_main.py").write_text("import json, os, pathlib, sys, time\na = sys.argv\nn = a[a.index('--lanes') + 1]\n"
                                         "pathlib.Path(a[a.index('--store') + 1], n + '.txt').write_text(os.environ['CUDA_VISIBLE_DEVICES'])\n"
                                         "time.sleep(60 if n == 's203-sft' else 0)\nsys.exit(75 if n == 's202-sft' else 0)\n")
        code = {"sql_main.py": checksum(tmp / "sql_main.py")}
        for place, step in (("a", 2), ("b", 3), ("c", 1)):                     # The copy that got furthest counts.
            old = self.root / "input" / place / "s201-sft"
            old.mkdir(parents=True)
            (old / "manifest.json").write_text(json.dumps(dict(step=step, files={}, code=sql_main.code_of(code), at="")))
        options = dict(store=str(store), hours=1, lanes=[["s201-sft"], ["s202-sft"]], after=str(self.root / "input"))
        with patch.object(sql_main, "inputs_ready", return_value=sys.executable):
            self.assertEqual(sql_main.session(tmp, time.time(), options), [0, 75])
            self.assertEqual([(store / f"s20{i + 1}-sft.txt").read_text() for i in (0, 1)], ["0", "1"])
            self.assertEqual(sql_main.status(store)["s201-sft"]["step"], 3)
            packed, further = self.root / "packed", self.root / "further"      # The next session starts from the output of this one.
            packed.mkdir()
            (store / "size.json").write_text('{"passed": true, "updates": 96}')
            self.assertEqual(sql_main.session(tmp, time.time(), dict(options, after=None, pack=str(packed))), [0, 75])
            self.assertEqual(sorted(p.name for p in packed.iterdir()), ["lane-0.log", "lane-1.log", "runs.zip"])
            self.assertEqual(sql_main.session(tmp, time.time(), dict(options, store=str(further), after=str(packed))), [0, 75])
            self.assertEqual((sql_main.status(further)["s201-sft"]["step"], sql_main.size_of(further)), (3, 96))
            self.assertRaisesRegex(ValueError, "should be here with update 4", sql_main.session, tmp, time.time(), dict(options, store=str(further), expect={"s201-sft": 4}))
            self.assertEqual(sql_main.session(tmp, time.time(), dict(options, store=str(further), expect={"s201-sft": 3})), [0, 75])
            self.assertRaisesRegex(ValueError, "size.json differs", sql_main.session, tmp, time.time(), dict(options, store=str(further), size=dict(passed=True, updates=64)))
            began = time.time()                        # A lane that does not stop is ended.
            with patch.object(sql_main, "RESERVE", 4):
                self.assertEqual(sql_main.session(tmp, time.time(), dict(options, lanes=[["s203-sft"]], until=time.time() + 6)), [75])
            self.assertLess(time.time() - began, 30)
            before = (store / "code.json").read_bytes()                        # Other code must not take over the store.
            (tmp / "sql_main.py").write_text("raise SystemExit(0)")
            self.assertRaisesRegex(ValueError, "another code or plan: s201-sft", sql_main.session, tmp, time.time(), options)
            self.assertEqual((store / "code.json").read_bytes(), before)

    def test_colab_needs_a_mounted_drive_with_room(self):
        drive, tmp = self.root / "drive", self.root / "tmp"
        drive.mkdir()
        tmp.mkdir()
        options = dict(store=str(drive / "MyDrive/sql-main"), mount=str(drive), hours=1, lanes=[["s201-sft", "s201-grpo"]])
        with self.assertRaisesRegex(ValueError, "not mounted"):
            sql_main.session(tmp, time.time(), options)
        self.assertFalse((drive / "MyDrive").exists())
        usage = types.SimpleNamespace(free=2 ** 30)
        with patch.object(sql_main.os.path, "ismount", return_value=True), patch.object(sql_main.shutil, "disk_usage", return_value=usage), \
                patch.object(sql_main, "inputs_ready", side_effect=InterruptedError):
            self.assertRaisesRegex(ValueError, "Only 1.0 GiB are free", sql_main.session, tmp, time.time(), options)
            usage.free = 2 ** 31
            self.assertRaises(InterruptedError, sql_main.session, tmp, time.time(), options)

    def test_the_inputs_on_a_plain_machine(self):
        import e13_kernel

        def install(tmp, claim, began):
            self.assertEqual(read(tmp / "sql_probe.json")["models"]["2b"]["repository"], "Qwen/Qwen3.5-2B-Base")
            self.assertGreater(claim["hard"], 0)
            (tmp / "model").mkdir()
            return "python"
        with patch.object(e13_kernel, "install", install), patch.object(program, "fetch") as fetch:
            self.assertEqual(sql_main.inputs_ready(self.root, dict(lanes=[["s201-sft"]]), time.time() + 100), "python")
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


class FakeColab:
    """The `colab` command with a folder in the place of the runtime."""

    def __init__(self, root, job=lambda look: None):
        self.root, self.job, self.log, self.broken = Path(root), job, [], set()

    def at(self, remote):
        return self.root / str(remote).removeprefix("/content/")

    def run(self, args, **_):
        name, _, _, *rest = args[1:]                   # colab NAME -s SESSION ...
        self.log.append(name)
        code, text = 0, ""
        if name in self.broken:
            code, text = 1, "gone"
        elif name == "ls":
            folder = self.at(rest[0])
            code, text = (0, "\n".join(p.name + "/" for p in folder.iterdir())) if folder.exists() else (1, f"File or directory not found: {rest[0]}")
        elif name in ("download", "upload"):
            source, target = (self.at(rest[0]), Path(rest[1])) if name == "download" else (Path(rest[0]), self.at(rest[1]))
            if source.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            else:
                code, text = 1, f"File or directory not found: {rest[0]}"
        return types.SimpleNamespace(returncode=code, stdout=text, stderr="")


class ColabTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.fake = FakeColab(self.root / "runtime")
        for target, name, value in ((sql_main_colab.subprocess, "run", self.fake.run), (sql_main_colab, "command", lambda *a: ["colab", *map(str, a)]),
                                    (sql_main_colab, "there", str), (sql_main_colab, "EVERY", 0)):
            self.enterContext(patch.object(target, name, value))
        remote = self.fake.at(sql_main.COLAB_STORE)
        remote.mkdir(parents=True)
        (remote / "code.json").write_text("{}")
        self.remote, self.run_folder, self.here = sql_main.Store(remote, "there"), self.root / "work", self.root / "here"
        self.remote.pull("s201-grpo", self.run_folder)
        self.run_folder.mkdir()
        self.colab = sql_main_colab.Colab("x")

    def push(self, step):
        (self.run_folder / f"state-{step:03}.pt").write_bytes(b"%d" % step * 100)
        (self.run_folder / f"episodes-{step:03}.json").write_text(str(step))
        for old in self.run_folder.glob("*"):
            if int(old.stem.split("-")[1]) < step - 1:
                old.unlink()
        self.remote.push("s201-grpo", self.run_folder, step)

    def test_every_update_is_copied_and_goes_on_in_another_runtime(self):
        copied = lambda: sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        self.push(1)
        self.assertEqual([copied(), copied()], [1, None])
        self.push(2)
        self.push(3)
        self.assertEqual(copied(), 3)
        (self.remote.folder / "size.json").write_text('{"updates": 96}')       # The result of the first test comes along.
        sql_main_colab.look(self.colab, self.here)
        self.assertEqual(read(self.here / "size.json"), dict(updates=96))
        self.assertEqual(sorted(sql_main.files_of(self.here / "s201-grpo")), sorted(sql_main.files_of(self.run_folder)))
        self.assertEqual(sql_main_colab.pack(self.here, self.root / "runs.zip"), ["s201-grpo", "size.json"])
        with zipfile.ZipFile(self.root / "runs.zip") as z:
            z.extractall(self.root / "next")
        self.assertEqual(sql_main.manifest_of(self.root / "next/s201-grpo")["step"], 3)

    def test_a_session_starts_from_the_uploaded_runs(self):
        tmp, given = self.root / "tmp", self.root / "input"
        tmp.mkdir()
        (self.remote.folder / "code.json").write_text("{}")
        self.push(1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        sql_main_colab.pack(self.here, self.root / "runs.zip")
        with patch.object(sql_main_colab, "PART", 100), patch.object(self.colab, "upload", side_effect=[ValueError("timeout")] + [None] * 99) as upload:
            sql_main_colab.give(self.colab, self.root / "runs.zip")            # A part that fails is sent again.
            size = (self.root / "runs.zip").stat().st_size
            self.assertEqual(upload.call_count, -(-size // 100) + 1)
            upload.side_effect = lambda local, remote: shutil.copyfile(local, self.root / Path(remote).name.replace("sql-main-input", "input"))
            sql_main_colab.give(self.colab, self.root / "runs.zip")
        with patch.object(sql_main, "inputs_ready", side_effect=InterruptedError):
            self.assertRaises(InterruptedError, sql_main.session, tmp, time.time(), dict(store=str(self.root / "new"), hours=1, lanes=[["s201-grpo"]], after=str(given)))
        self.assertEqual(sql_main.manifest_of(self.root / "new/s201-grpo")["step"], 1)

    def test_only_the_needed_files_are_uploaded(self):
        script = self.root / "job.py"
        for lanes, names in (([["s201-grpo", "s201-same"]], {"s201-sft", "s201-grpo", "s201-same"}), ([["s201-float32"]], {"s201-float32", "s201-grpo", "s201-same"})):
            script.write_text(f"session(tmp, {dict(lanes=lanes)!r})")
            self.assertEqual(sql_main_colab.needed(script), names)
        (self.run_folder / "adapter").mkdir()
        (self.run_folder / "adapter/progress.json").write_text("{}")
        (self.run_folder / "state-001.pt").write_text("x")
        self.remote.push("s201-grpo", self.run_folder, 1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        self.assertEqual(sql_main_colab.pack(self.here, self.root / "a.zip", {"s202-grpo"}), [])
        sql_main_colab.pack(self.here, self.root / "a.zip")
        self.assertEqual(sorted(zipfile.ZipFile(self.root / "a.zip").namelist()), ["s201-grpo/adapter/progress.json", "s201-grpo/manifest.json"])

    def test_a_broken_download_leaves_the_last_good_copy(self):
        self.push(1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        self.push(2)
        state = self.remote.folder / "s201-grpo/state-002.pt"
        good = state.read_bytes()
        for spoil in (lambda: state.write_bytes(good[:10]), state.unlink):
            spoil()
            self.assertEqual(sql_main_colab.look(self.colab, self.here), (1, 0))
            self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 1)
        state.write_bytes(good)
        (self.here / ".copying").mkdir(exist_ok=True)  # This computer stopped between the two renames.
        (self.here / "s201-grpo").rename(self.here / ".copying/s201-grpo.old")
        self.assertEqual(sql_main_colab.look(self.colab, self.here), (0, 1))
        self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 2)

    def test_an_older_or_other_run_never_replaces_the_copy(self):
        self.push(1)
        self.push(2)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        path = self.remote.folder / "s201-grpo/manifest.json"
        good = read(path)
        for change, message in ((dict(step=1, at="x"), "at update 1 there and at 2 here"), (dict(code="other", at="x"), "another code")):
            path.write_text(json.dumps(dict(good, **change)))
            self.assertRaisesRegex(ValueError, message, sql_main_colab.mirror, self.colab, "s201-grpo", self.here)
        self.assertEqual(read(self.here / "s201-grpo/manifest.json"), good)

    def job(self, poll, code=0):
        """run() with a stand-in for `colab exec`. Returns its exit code and its text."""
        script, job, text = self.root / "job.py", Mock(poll=poll, returncode=code), io.StringIO()
        script.write_text("pass")
        with patch.object(sql_main_colab.subprocess, "Popen", return_value=job) as start, redirect_stdout(text):
            found = sql_main_colab.run(script, self.here, "x")
        self.assertIs(start.call_args[1]["stdin"], subprocess.DEVNULL)         # It must never wait for an answer.
        self.killed = job.kill.called
        return found, text.getvalue()

    def poll_of(self, *steps, code=75):
        steps = iter(steps)

        def poll():
            step = next(steps, None)
            return code if step is None else self.push(step)
        return poll

    def test_a_job_from_start_to_stop(self):
        self.assertEqual(self.job(self.poll_of(1, 2, 3), 75)[0], 75)
        self.assertEqual((self.fake.log[0], self.fake.log[-1]), ("new", "stop"))
        self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 3)
        self.assertFalse(self.fake.at(sql_main.COLAB_INPUT + ".zip.000").exists())

    def test_a_runtime_without_an_answer_is_given_up(self):
        self.push(1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        self.fake.broken = {"ls"}
        with patch.object(sql_main_colab, "LOST", 0):
            code, text = self.job(lambda: None)
        self.assertEqual((code, self.killed, self.fake.log[-1]), (1, True, "stop"))
        self.assertIn("The runtime gave no answer for", text)
        self.assertTrue(self.fake.at(sql_main.COLAB_INPUT + ".zip.000").exists())                          # There was a copy to go on from.
        self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 1)

    def test_a_job_without_a_new_update_is_ended_with_its_log(self):
        self.push(1)
        (self.remote.folder / "lane-0.log").write_text("waiting")
        clock = iter(range(0, 10 ** 9, 600))           # Ten minutes for each look at the clock.
        with patch.object(sql_main_colab.time, "time", lambda: next(clock)):
            code, text = self.job(lambda: None)
        self.assertEqual((code, self.killed, self.fake.log[-1]), (1, True, "stop"))
        self.assertRegex(text, r"No new update for \d+ minutes. The session ends at 45")
        self.assertRegex(text, r"No new update came for \d+ minutes. This session ends")
        self.assertEqual((self.here / "x-lane-0.log").read_text(), "waiting")
        self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 1)

    def test_one_failed_look_after_a_long_sleep_does_not_end_a_healthy_job(self):
        self.push(1)
        looks = iter((None, None, (0, 1)))
        with patch.object(sql_main_colab, "look", lambda *_: next(looks)), patch.object(sql_main_colab, "LOST", 0):
            polls = iter((None, None, None, 0))
            self.assertIsNone(sql_main_colab.follow(self.colab, self.here, Mock(poll=lambda: next(polls))))

    def test_a_run_without_its_first_update_does_not_hide_the_pause(self):
        (self.remote.folder / "lane-0.log").write_text("paused")
        self.remote.pull("s202-sft", self.root / "other")                      # Only lease.json is there.
        code, text = self.job(self.poll_of(1), 75)
        self.assertEqual((code, (self.here / "x-lane-0.log").read_text()), (75, "paused"))
        self.assertNotIn("Not copied", text)
        self.assertFalse((self.here / "s202-sft").exists())
        (self.remote.folder / "s201-grpo/state-001.pt").unlink()               # A real failure is said, and keeps the code too.
        shutil.rmtree(self.here / "s201-grpo")
        code, text = self.job(self.poll_of(), 75)
        self.assertEqual(code, 75)
        self.assertIn("The last files could not be copied", text)
        self.assertEqual(self.job(self.poll_of(code=0))[0], 1)

    def test_only_one_loop_uses_a_store(self):
        self.push(1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        self.fake.log.clear()
        # The other loop is another process, as in reality. It holds the lock until its input ends.
        code = "import sys, sql_main_colab\nwith sql_main_colab.Lock(sys.argv[1]):\n    print('has it', flush=True)\n    sys.stdin.read()"
        with subprocess.Popen([sys.executable, "-c", code, str(self.here)], cwd=stats.HERE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
            self.assertEqual(other.stdout.readline().strip(), "has it")
            self.assertRaisesRegex(ValueError, "Another loop is using", sql_main_colab.run, "job.py", self.here, "y")
            self.assertEqual(self.fake.log, [])        # No runtime was started, and nothing was touched.
            self.assertEqual(sql_main.manifest_of(self.here / "s201-grpo")["step"], 1)
            other.kill()                               # A crash frees it.
        self.assertEqual(self.job(self.poll_of(code=0))[0], 0)

    def test_a_half_renamed_copy_is_restored_before_the_upload(self):
        self.push(1)
        sql_main_colab.mirror(self.colab, "s201-grpo", self.here)
        (self.here / ".copying").mkdir(exist_ok=True)
        (self.here / "s201-grpo").rename(self.here / ".copying/s201-grpo.old")
        self.assertIn("Gave it s201-grpo", self.job(self.poll_of(code=0))[1])

    def test_the_session_is_stopped_or_the_owner_is_told(self):
        self.fake.broken = {"new"}                     # The name may belong to another session. That one is not stopped.
        self.assertRaisesRegex(ValueError, "colab new failed", self.job, lambda: 0)
        self.assertNotIn("stop", self.fake.log)
        self.fake.broken = {"stop"}
        code, text = self.job(self.poll_of(code=0))
        self.assertEqual((code, self.fake.log.count("stop")), (1, 3))
        self.assertIn("LOOK YOURSELF", text)
        self.fake.broken, real = set(), self.fake.run

        def slow(args, **more):
            if args[1] == "new":
                raise subprocess.TimeoutExpired(args, 300)
            self.assertIs(more["stdin"], subprocess.DEVNULL)
            return real(args, **more)
        self.fake.log.clear()
        with patch.object(sql_main_colab.subprocess, "run", slow):             # Maybe there is a runtime now.
            self.assertRaises(subprocess.TimeoutExpired, self.job, lambda: 0)
        self.assertEqual(self.fake.log, ["stop"])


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
        now = time.time()
        main, ledgers = self.cloud.main.info.raw_f, {("check-1", "check"): [entry(60, "running", start=now - 60)]}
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
            self.assertEqual(run.spawn.call_args[0][1:], (["s201-sft", "s201-grpo"], 10, None))
            ledgers["main-1", "main"] = [entry(60, "running", start=now - 60 - 2 * self.ledger.STALE)]       # Killed without a word. It must not block for ever.
            main("s201-same", good, 10)
            self.assertEqual(run.spawn.call_count, 2)

    def test_other_code_is_refused_before_it_costs_an_attempt(self):
        def packed(text):
            memory = io.BytesIO()
            with zipfile.ZipFile(memory, "w") as z:
                z.writestr("sql_main.py", text)
            return memory.getvalue()
        with TemporaryDirectory() as root:
            store = Path(root) / "main-1/main/store"
            go = lambda text: self.cloud.run_main(root, packed(text), ["s201-sft"], "in", usd=10, owner="a")
            go("pass")
            (store / "s201-sft").mkdir(parents=True)
            (store / "s201-sft/manifest.json").write_text("{}")
            (store / "code.json").write_text(json.dumps({"sql_main.py": hashlib.sha256(b"pass").hexdigest()}))
            ledger = (store.parent / "ledger.json").read_bytes()
            self.assertRaisesRegex(ValueError, "another code or plan", go, "pass # changed")
            self.assertEqual((store.parent / "ledger.json").read_bytes(), ledger)
            go("pass")
            self.assertNotEqual((store.parent / "ledger.json").read_bytes(), ledger)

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
        config.update(settings=dict(config["settings"], sequences=3))
        cls.files = {n: cls.root / f"{n}.json" for n in ("plan", "config")}
        cls.evaluator = cls.root / "evaluator"
        cls.evaluator.mkdir()
        # Small stand-ins with the names of the official functions.
        (cls.evaluator / "exec_eval.py").write_text("postprocess = replace_cur_year = lambda q: q\n"
                                                    "def result_eq(a, b, order_matters):\n    return a == b if order_matters else sorted(map(repr, a)) == sorted(map(repr, b))\n")
        (cls.evaluator / "parse.py").write_text("remove_distinct = lambda q: q\n")
        plan["float32"]["questions"] = 4
        plan["evaluator"]["files"] = {n: checksum(cls.evaluator / n) for n in ("exec_eval.py", "parse.py")}
        shutil.copytree(cls.root / "models", cls.folder / "models")
        check_plan = read(program.PLAN)
        check_plan["examples"] = ["train-0000"]
        check_plan["scores"]["questions"] = 4          # The others are the second test.
        cls.seen = {x["id"] for x in program.hashed(some, check_plan["salt"])[:4]}
        plan["held_out"]["sha256"] = program.ids_hash([x for x in some if x["id"] not in cls.seen])
        config.update(questions=4, questions_sha256=plan["held_out"]["sha256"])
        cls.files["config"].write_text(json.dumps(config))
        cls.files["plan"].write_text(json.dumps(plan))
        cls.files["check"] = cls.root / "check.json"
        cls.files["check"].write_text(json.dumps(check_plan))
        # The store: one tiny adapter for each run, each with other weights.
        cls.store = cls.root / "store"
        for number, name in enumerate(f"s{s}-{a}" for s in plan["seeds"] for a in (*scoring.ARMS, "more")):
            folder = cls.store / name / "adapter"
            model, params = cls().policy()
            with torch.no_grad():
                params[0].add_(number)
            model.save_pretrained(folder)
            (folder / "progress.json").write_text(json.dumps(dict(adapter_sha256=checksum(folder / "adapter_model.safetensors"))))
            (cls.store / name / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=10)] * dict(sft=2, more=4).get(name.split("-")[1], 3))))
        (cls.store / "size.json").write_text('{"passed": true, "updates": 3}')
        moves = [dict(state="state-001.pt", gap=None), dict(state="state-002.pt", gap=0.0)]
        (cls.store / "s201-same/replays.json").write_text(json.dumps(moves))
        for arm, right in (("grpo", 3), ("same", 4)):  # In float32 the copy of `grpo` misses one question.
            folder = cls.store / "s201-float32" / arm
            folder.mkdir(parents=True)
            (folder / "settings.json").write_text(json.dumps(dict(adapter=checksum(cls.store / f"s201-{arm}/adapter/adapter_model.safetensors"))))
            records = [dict(id=q, samples=[dict(reward=int(i < right))]) for i, q in enumerate(sorted(cls.seen))]
            (folder / "batch-001.json").write_text(json.dumps(dict(records=records)))
        (cls.store / "s201-float32/done.json").write_text("{}")
        for target, name, value in ((stats, "PLAN", cls.files["plan"]), (local, "CONFIG", cls.files["config"]), (program, "PLAN", cls.files["check"]),
                                    (spider_data, "load_part", lambda part: some), (sql_agent, "MAX_PROMPT", 10_000), (program, "memory_test", lambda: dict(passed=True)),
                                    (local, "report", None)):
            cls.enterClassContext(patch.object(target, name, value))
        cls.enterClassContext(patch.dict(sys.modules))

    def runTest(self):
        pass

    def generate(self, model, tok, contexts, limit, temperature):
        """`grpo` and `more` answer right, `same` copies the result of `max(age)`, and the others are wrong."""
        found = []
        for context in contexts:
            text = tok.decode(context)
            question = int(text.rsplit("Question: Question ", 1)[1].split("?")[0]) % 4
            sql = items()[question]["query"]
            if "<tool_response>" in text.rsplit("Question: Question ", 1)[1]:
                found.append(DONE)
            elif self.model in ("grpo", "more") or self.model == "same" and question < 3:
                found.append(call_text(sql))
            elif self.model == "same":
                found.append(call_text("SELECT 41 FROM singer LIMIT 1"))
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
        printed = io.StringIO()
        with redirect_stdout(printed):                 # Nobody sees a score of a trained model before the lock.
            self.score()
        self.assertRegex(printed.getvalue(), "s201-grpo")
        self.assertNotRegex(printed.getvalue().lower(), "scor|right|reward|accura|%")
        self.assertFalse(list(self.folder.glob("report*")))
        asked = lambda folder: {r["id"] for p in (self.folder / "results" / folder).glob("batch-*.json") for r in read(p)["records"]}
        self.assertEqual((asked("formats/s201-same"), asked("held_out/s201-same") & self.seen, len(asked("held_out/s201-same"))), (self.seen, set(), 4))
        self.assertEqual({p.name for p in (self.folder / "results/formats").iterdir()}, {"s201-grpo", "s201-same"})
        self.assertFalse((self.folder / "results/spider_dev").exists())
        for name in ("held_out", "spider_dev"):        # The held-out questions are a test too.
            self.assertRaises(PermissionError, scoring.report, self.folder, name)

        (self.evaluator / "parse.py").write_text("changed")
        self.assertRaisesRegex(ValueError, "official evaluator", scoring.lock, self.folder, self.final, self.evaluator)
        (self.evaluator / "parse.py").write_text("remove_distinct = lambda q: q\n")
        suite, hidden = self.final / "suites/band", self.final / "hidden"
        suite.rename(hidden)                           # One of the databases has no suite.
        self.assertRaisesRegex(ValueError, "No official test suite for band", scoring.lock, self.folder, self.final, self.evaluator)
        hidden.rename(suite)
        single = self.final / "data/database/band.sqlite"
        single.rename(hidden)
        self.assertRaisesRegex(ValueError, "database band is missing", scoring.lock, self.folder, self.final, self.evaluator)
        hidden.rename(single)
        with patch.dict(sys.modules, exec_eval=None):
            self.assertRaisesRegex(ValueError, "does not load", scoring.lock, self.folder, self.final, self.evaluator)
        self.assertFalse((self.folder / "lock.json").exists())
        metrics = self.folder / "adapters/s202-same/metrics.json"              # One seed trained for longer than the others.
        good = metrics.read_bytes()
        metrics.write_text(json.dumps(dict(steps=[dict(seconds=10)] * 4)))
        self.assertRaisesRegex(ValueError, "s202-same does not have 3 updates", scoring.lock, self.folder, self.final, self.evaluator)
        metrics.write_bytes(good)
        scoring.lock(self.folder, self.final, self.evaluator)
        self.assertRaisesRegex(ValueError, "Not finished", scoring.report, self.folder, "spider_dev")
        held = scoring.report(self.folder, "held_out")
        self.assertEqual((held["scores"]["s201-grpo"], held["scores"]["s201-same"]), (1.0, 1.0))       # One database does not see the copied answers.
        self.assertEqual(held["questions"], 4)
        self.assertFalse(self.seen & set(read(self.folder / "held_out-questions.json")["questions"]))
        self.assertIn("verdict", held["comparisons"][scoring.MAIN])
        self.assertNotIn("verdict", held["tool_use"]["then_right_grpo_minus_same"])
        self.assertIn("second test", held["role"])
        formats = held["number_formats"]
        self.assertEqual((formats["grpo_minus_same"], formats["scores"]["grpo"]["changed"]), (dict(float32=-0.25, bfloat16=0.0), 1))
        self.assertIn("more than the limit", formats["warning"])
        self.assertEqual(held["moves_without_a_check"], {"s201-same": 1})
        self.score()
        found = scoring.report(self.folder, "spider_dev")
        self.assertEqual(found["scores"]["s202-grpo"], 1.0)
        self.assertEqual(found["scores"]["s202-same"], 7 / 8)                  # The suite of one database notices.
        self.assertEqual(found["scores"]["official-0"], 0.0)
        main = found["comparisons"][scoring.MAIN]
        self.assertAlmostEqual(main["delta"], 1 / 8)
        self.assertEqual((main["databases_up"], main["databases_down"], main["verdict"]), (1, 0, "inconclusive"))
        self.assertNotIn("verdict", found["comparisons"]["grpo minus more, seeds [201, 202]"])
        self.assertEqual([found["comparisons"][f"share of the gap to the official model, {n} examples"] for n in (0, 3)], [None, None])
        self.assertIn("grpo minus official-3", found["comparisons"])
        self.assertEqual((found["details"]["s201-grpo"]["last_query_right"], found["details"]["s201-grpo"]["block_right"]), (1.0, 0.0))
        same = found["details"]["s201-same"]           # The details follow the official score, and show where ours differs.
        self.assertEqual((same["one_database"], same["errors"]), (1.0, {"correct": 7, "wrong: only by the official score": 1}))
        self.assertEqual(found["details"]["base-0"]["errors"], dict(no_query=8))
        self.assertAlmostEqual(found["compute"]["more_to_grpo"], 4 / 3)
        self.assertFalse(found["compute"]["equal_compute"])
        self.assertIn("not for equal compute", found["compute"]["note"])

        with patch.object(scoring, "final_scores", side_effect=AssertionError):                            # Nothing is computed twice.
            self.assertEqual(scoring.report(self.folder, "spider_dev"), found)
        for path, message in ((self.evaluator / "parse.py", "official evaluator"), (self.final / "data/dev.json", "changed after the lock"),
                              (self.final / "suites/music/more.sqlite", "changed after the lock")):
            good = path.read_bytes()
            path.write_bytes(good + b" ")
            self.assertRaisesRegex(ValueError, message, scoring.report, self.folder, "spider_dev")
            path.write_bytes(good)
        adapter = self.folder / "adapters/s201-grpo/adapter_model.safetensors"
        good = adapter.read_bytes()
        adapter.write_bytes(good + b"x")
        self.assertRaisesRegex(ValueError, "changed after the lock", scoring.report, self.folder, "spider_dev")
        adapter.write_bytes(good)
        shutil.rmtree(self.folder / "adapters/s202-same")
        self.assertRaisesRegex(ValueError, "No run may be added", scoring.add, self.folder, self.store)

    def test_a_query_that_the_official_parser_cannot_read_is_wrong(self):
        def remove_distinct(sql):
            if "strange" in sql:
                raise RecursionError("parser")
            return sql
        rule = types.SimpleNamespace(clean=lambda q: q, remove_distinct=remove_distinct, equal=lambda a, b, order_matters: a == b)
        path = self.root / "data/database/music.sqlite"
        sample = lambda sql: dict(status="correct", queries=[dict(sql=sql)])
        with Runner() as runner:
            right = lambda gold, sql: scoring.official_right(rule, runner, dict(query=gold), sample(sql), [path])
            self.assertEqual([right(GOLD, GOLD), right(GOLD, GOLD + " -- strange")], [(1, 0, 0), (0, 0, 1)])
            self.assertRaises(RecursionError, right, GOLD + " -- strange", GOLD)                           # Never hidden for a correct query.
        self.assertRaises(OSError, scoring.official_right, rule, Mock(run=Mock(side_effect=OSError)), dict(query=GOLD), sample(GOLD), [path])

    def test_more_counts_up_to_its_first_gap(self):
        rights = {"s1-more": [], "s2-more": [], "s4-more": []}
        self.assertEqual([scoring.more_seeds(rights, s) for s in ([1, 2, 3, 4], [1, 3], [3, 4], [1, 2])], [[1, 2], [], [], [1, 2]])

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
        rest = np.array([(change[:, names == n] - change[:, names == n].mean(0)).sum(1) for n in "abcde"]).T * 5 / 60
        rest -= (change.mean(1) - delta)[:, None] * np.array([5, 25, 10, 12, 8]) * 5 / 60
        r = (rest ** 2).sum() / (3 * 4) / 20           # Both variances contain the interaction. It counts once.
        total = max(q + s - r, q, s)
        width = t_quantile(0.975, round(total ** 2 / (q * q / 4 + s * s / 3 + r * r / 12), 3)) * total ** 0.5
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
        saved = read(stats.HERE.parent / "reports/sql_main_simulation.json")
        self.assertEqual(saved["spreads"], {k: list(v) for k, v in stats.SPREADS.items()})
        row = next(r for r in saved["power"] if (r["where"], r["seeds"], r["spread"], r["effect"]) == ("spider_dev", 5, "middle", 0.08))
        again = stats.simulate(0.08, "middle", 5)
        for key, value in row.items():
            self.assertAlmostEqual(again[key], value) if isinstance(value, float) else self.assertEqual(again[key], value)
        self.assertLess(max(r["better"] + r["worse"] for r in saved["power"] if r["effect"] == 0), 0.065)
        self.assertGreater(min(r["covered"] for r in saved["power"]), 0.93)
        self.assertEqual(len(stats.dev_like_sizes()), 20)
        held = stats.held_out_sizes()
        self.assertEqual((len(held), held.sum()), (29, read(stats.PLAN)["held_out"]["questions"]))

    def test_simulated_accuracies_stay_between_0_and_1_and_the_mean_change_is_the_effect(self):
        for effect in (0.0, 0.08):
            a, b = stats.rates(np.random.default_rng(3), 4000, 5, 20, "wide", stats.shift_for(effect, "wide"))
            self.assertTrue(min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) <= 1)
            self.assertAlmostEqual((a - b).mean(), effect, delta=0.006)

    def test_the_limits_of_time_follow_from_the_hours(self):
        plan = read(stats.PLAN)
        rule, limit = plan["first_test"], plan["hours"]["limit"]
        self.assertEqual([s["updates"] for s in rule["sizes"]], [128, 96, 64])
        for size in rule["sizes"]:                     # The longest time in steps of 5 seconds with which all seeds fit.
            some = stats.with_updates(plan, size["updates"])
            self.assertLessEqual(stats.hours(some, size["seconds"])["all"], limit)
            self.assertGreater(stats.hours(some, size["seconds"] + 5)["all"], limit)
        self.assertLessEqual(stats.hours(plan)["all"], limit)                  # The planned size fits with the assumed time.
        self.assertLess(limit, plan["hours"]["budget"])

    def test_the_first_test_uses_only_time_memory_and_signal(self):
        plan = read(stats.PLAN)
        good = dict(seconds=150, reserved=12 * 2 ** 30, mixed=0.5, right=20, copied_right=0, grad_norm=1.0, score=0.0)
        judged = lambda **change: stats.judged(plan, [good] * 7 + [dict(good, **change)] + [dict(good, seconds=10 ** 6)])       # Later updates do not count.
        self.assertEqual((judged()["passed"], judged()["updates"]), (True, 128))
        self.assertEqual([stats.judged(plan, [dict(good, seconds=s)] * 8)["updates"] for s in (175, 176, 245, 246, 380, 381)], [128, 96, 96, 64, 64, None])
        for change, reason in ((dict(reserved=14.1 * 2 ** 30), "GiB"), (dict(grad_norm=float("nan")), "finite"), (dict(seconds=10 ** 5), "seconds")):
            self.assertEqual((judged(**change)["passed"], judged(**change)["updates"]), (False, None))
            self.assertIn(reason, judged(**change)["reasons"][0])
        self.assertFalse(stats.judged(plan, [dict(good, mixed=0.19)] * 8)["passed"])
        # Of all right answers together, however they are spread over the updates.
        nothing, one = dict(good, right=0), dict(good, right=1, copied_right=1)
        self.assertEqual(stats.judged(plan, [nothing] * 7 + [dict(good, right=10, copied_right=3)])["right_copied"], 0.3)
        self.assertFalse(stats.judged(plan, [nothing] * 7 + [dict(good, right=10, copied_right=3)])["passed"])
        self.assertTrue(stats.judged(plan, [good] * 7 + [one])["passed"])
        self.assertTrue(stats.judged(plan, [nothing] * 8)["passed"])
        self.assertRaisesRegex(ValueError, "not complete", stats.judged, plan, [good] * 7)

    def test_the_plan(self):
        plan = read(stats.PLAN)
        self.assertFalse([k for k in plan["open"] if not k.startswith("bird.")])                           # One hash can be approved.
        self.assertEqual(plan["prompt_sha256"], hashlib.sha256((sql_agent.SYSTEM + "\n" + sql_agent.DONE).encode()).hexdigest())
        self.assertEqual(sum(plan["held_out"]["sizes"]), plan["held_out"]["questions"])
        for size in plan["first_test"]["sizes"]:
            some = stats.with_updates(plan, size["updates"])
            self.assertEqual(some["grpo"]["updates"] * some["grpo"]["batch"], some["same"]["updates"] * some["same"]["batch"])
            self.assertEqual(plan["same"]["updates"] * size["updates"] % plan["grpo"]["updates"], 0)
        self.assertEqual(plan["first_test"]["run"], f"s{plan['seeds'][0]}-grpo")
        self.assertGreaterEqual(len(plan["seeds"]), plan["minimum_seeds"])
        slowest, rule = plan["first_test"]["sizes"][-1]["seconds"], plan["first_test"]                     # The other lane trains two `sft` meanwhile.
        ahead = plan["time_seconds"]["worst_batch"] + rule["updates"] * (slowest + plan["time_seconds"]["save"]) - plan["sft"]["updates"] * plan["time_seconds"]["trace_update"]
        self.assertGreater(rule["wait_seconds"], 1.5 * ahead)
        lanes = sql_main.lanes_of(plan["kaggle_lanes"], plan)
        self.assertEqual({n for lane in lanes for n in lane}, {f"s{s}-{a}" for s in plan["seeds"][:4] for a in ("sft", "grpo", "same")} | {"s201-float32"})
        for lane in lanes:                             # A run never waits for a later one of its own lane.
            for name in lane:
                if name.endswith(("grpo", "same")):
                    self.assertLess(lane.index(name.split("-")[0] + "-sft"), lane.index(name))


if __name__ == "__main__":
    unittest.main()

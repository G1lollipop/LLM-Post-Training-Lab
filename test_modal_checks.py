"""The two Modal checks on the CPU with a tiny random model. Downloads nothing and never contacts Modal."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

import e10_data
import modal_checks
import shared_check
import sql_probe
import sql_score
import sql_train
from e10_data import read
from test_e12 import tiny_model
from test_sql_probe import tasks_for, write_file, write_hashes

try:
    import modal_checks_app
except ModuleNotFoundError as error:
    if error.name != "modal":
        raise
    modal_checks_app = None


class CostTests(unittest.TestCase):
    def test_all_hard_stops_together_stay_within_five_dollars(self):
        self.assertLessEqual(modal_checks.total_ceiling(), 5)
        for part, jobs in modal_checks.JOBS.items():
            self.assertEqual(read(modal_checks.PLANS[part])["limits"]["total_usd"], 5.0)
            for job in jobs:
                hard = modal_checks.ceiling(part, job)
                modal_checks.approve(part, job, hard + 0.01)
                for amount in (0, hard, 5.01):
                    self.assertRaisesRegex(ValueError, "Not started", modal_checks.approve, part, job, amount)
                seconds, usd = modal_checks.estimate(part, job)
                self.assertLess(usd, hard)
        self.assertRaisesRegex(ValueError, "Not started", modal_checks.run_4b, "x", "fit", approve_usd=0, inputs="x")
        self.assertRaisesRegex(ValueError, "Not started", modal_checks.run_speed, "x", "", approve_usd=0, inputs="x")

    def test_a_larger_plan_is_refused(self):
        with patch.object(modal_checks, "ceiling", lambda part, job: 1.01):
            self.assertRaisesRegex(ValueError, "together", modal_checks.approve, "4b", "fit", 2)

    def test_the_plans_keep_the_recipes_of_the_probe(self):
        probe, speed, large = (read(p) for p in (sql_probe.PLAN, *modal_checks.PLANS.values()))
        self.assertEqual(speed["models"]["2b"], probe["models"]["2b"])
        for key in ("seed", "tasks_sha256", "warmup", "online", "evaluation", "gate"):
            self.assertEqual(large[key], probe[key], key)
        self.assertEqual(large["gate"]["mixed_tasks"], 0.25)
        model = large["models"]["4b"]
        self.assertEqual(len(model["revision"]), 40)
        self.assertEqual({len(h) for h in model["files"].values()}, {64})
        self.assertEqual(sum(n.endswith(".safetensors") for n in model["files"]), 2)

    def test_the_cloud_code_has_no_task_generator(self):
        sent = {*sql_probe.SOURCES, *e10_data.SOURCES, "modal_checks", "modal_checks_app", "shared_check", "e10_modal"}
        self.assertFalse(sent & {"sql_tasks", "sql_structures", "sql_mutations"})
        # The files of the image must be enough to import everything, so no job can fail on a missing one.
        with TemporaryDirectory() as d:
            for name in sent:
                shutil.copy(e10_data.HERE / f"{name}.py", d)
            for name in ("e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_probe.json", "sql_tasks.json",
                         "check_speed.json", "check_4b.json"):
                shutil.copy(e10_data.HERE / name, d)
            code = """
import importlib.util, modal_checks, sql_train
if importlib.util.find_spec("modal"):
    import modal_checks_app
assert not any(importlib.util.find_spec(n) for n in ("sql_tasks", "sql_structures", "sql_mutations"))
"""
            subprocess.run([sys.executable, "-c", code], cwd=d, check=True)


class Tiny(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.stack = stack


class SpeedTests(Tiny):
    def test_the_bundle_runs_once_and_a_finished_result_is_not_paid_again(self):
        shared_check.build(self.root / "built", "nobody", rehearse=True)
        script = (self.root / "built/kernel.py").read_text(encoding="utf-8")
        files = modal_checks.bundle_files(script)
        self.assertIn("shared_check.py", files)
        self.assertFalse({"sql_tasks.py", "sql_structures.py", "sql_mutations.py"} & set(files))
        plan = read(modal_checks.PLANS["speed"])
        plan["models"]["2b"]["files"] = {}             # The rehearsal makes its own tiny model.
        (self.root / "plan.json").write_text(json.dumps(plan))
        self.stack.enter_context(patch.dict(modal_checks.PLANS, speed=self.root / "plan.json"))
        run = lambda: modal_checks.run_speed(self.root / "runs", script, approve_usd=3, inputs=self.root)
        report = run()
        self.assertEqual(report["exit_codes"], [0, 0])
        self.assertEqual({report["update"]["state"], report["sampling"]["state"]} - {"passed", "failed", "incomplete"}, set())
        with patch.object(modal_checks, "supervise", Mock(side_effect=AssertionError("paid twice"))):
            self.assertEqual(run(), report)
        ledger = read(self.root / "runs/speed/ledger.json")
        self.assertEqual([a["state"] for a in ledger["attempts"]], ["done"])

    def test_nothing_starts_without_the_model_or_with_too_little_time_left(self):
        script = 'BEGAN, BUNDLE, DIGEST = time.time(), "", "' + "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" + '"'
        with patch.object(modal_checks, "bundle_files", lambda s: {}):
            run = lambda: modal_checks.run_speed(self.root, script, approve_usd=3, inputs=self.root)
            self.assertRaisesRegex(ValueError, "prepare", run)
            for name in read(modal_checks.PLANS["speed"])["models"]["2b"]["files"]:
                (self.root / ".models/2b").mkdir(parents=True, exist_ok=True)
                (self.root / ".models/2b" / name).touch()
            (self.root / "speed").mkdir()
            (self.root / "speed/ledger.json").write_text(json.dumps(dict(cap=3600, attempts=[
                dict(owner="a", start=0, beat=700, state="failed")])))
            self.assertRaisesRegex(ValueError, "too few", run)
        self.assertEqual(len(read(self.root / "speed/ledger.json")["attempts"]), 1)


class LargeTests(Tiny):
    """The phases of both GPU jobs, run in this process."""
    def setUp(self):
        super().setUp()
        tiny_model(self.root)
        shutil.move(self.root / ".models/Qwen3.5-0.8B", self.root / ".models/4b")
        move = torch.nn.Module.to
        sets = {"warmup:9001": tasks_for("warmup", 4), "online:9001": tasks_for("online", 4),
                "dev_new": tasks_for("dev_new", 4), "dev_seen": [dict(t, set="dev_seen") for t in tasks_for("online", 4)]}
        write_hashes(self.root / "hashes.json", sets)
        plan = read(modal_checks.PLANS["4b"])
        plan.update(tasks_sha256=write_file(self.root / "tasks.json", sets), warmup=dict(batch=2, updates=2, lr=1e-3, micro=2),
                    online=dict(batch=2, group=2, updates=1, lr=1e-4, micro=2, cap=8, temperature=0.8),
                    fit=dict(model="4b", warmup_updates=1), evaluation=dict(group=2, sequences=4, cap=8, temperature=0.8))
        plan["models"]["4b"]["files"] = {}
        (self.root / "plan.json").write_text(json.dumps(plan))

        def here(command, ledger, log):                # The child process, without a second interpreter.
            modal_checks.phase(*command[4:])
            return 0
        for target, name, value in (
                (torch.Tensor, "cuda", lambda t, *a, **k: t), (torch.cuda, "is_available", lambda: False),
                (torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)),
                (sql_score, "SAVED_HASHES", self.root / "hashes.json"), (modal_checks, "supervise", here)):
            self.stack.enter_context(patch.object(target, name, value))
        self.stack.enter_context(patch.dict(modal_checks.PLANS, {"4b": self.root / "plan.json"}))
        self.stack.enter_context(redirect_stdout(io.StringIO()))

    def run_job(self, job, runs="runs"):
        return modal_checks.run_4b(self.root / runs, job, approve_usd=3, inputs=self.root)

    def test_fit_then_learnable_and_no_finished_work_twice(self):
        self.assertRaisesRegex(ValueError, "Run fit first", self.run_job, "learnable-4b")
        fit = self.run_job("fit")
        self.assertTrue(fit["fits"] and fit["learnable_within_cap"])
        self.assertGreater(fit["online_grpo_update_seconds"], 0)
        learnable = self.run_job("learnable-4b")
        self.assertEqual(learnable["all"]["tasks"], 8)
        self.assertIn("reference_2b", learnable)
        with patch.object(modal_checks, "supervise", Mock(side_effect=AssertionError("paid twice"))):
            self.assertEqual(self.run_job("fit"), fit)
            self.assertEqual(self.run_job("learnable-4b"), learnable)

    def test_out_of_memory_is_a_result(self):
        with patch.object(sql_train, "grpo_update", Mock(side_effect=torch.OutOfMemoryError())):
            report = self.run_job("fit")
        self.assertEqual((report["fits"], report["memory_error"]), (False, dict(phase="stress", part="update")))
        self.assertRaisesRegex(ValueError, "must fit", self.run_job, "learnable-4b")


@unittest.skipUnless(modal_checks_app, "The Modal client is not installed")
class AppTests(unittest.TestCase):
    def test_launch_needs_approval_and_a_clean_checkout(self):
        main = modal_checks_app.main.info.raw_f
        with patch.object(modal_checks_app, "fit") as fit, patch.object(modal_checks_app, "speed") as speed, \
                patch.object(modal_checks_app, "git_revision", lambda: "abc"), redirect_stdout(io.StringIO()):
            self.assertRaisesRegex(ValueError, "Not started", main, "4b", "fit", 0.5)
            fit.spawn.assert_not_called()
            main("4b", "fit", 1)
            fit.spawn.assert_called_once_with(1)
            self.assertRaisesRegex(ValueError, "Not started", main, "speed", "speed", 1)
            speed.spawn.assert_not_called()
            with patch.object(modal_checks_app, "git_revision", lambda: "abc-dirty"):
                self.assertRaisesRegex(ValueError, "Commit", main, "4b", "fit", 1)

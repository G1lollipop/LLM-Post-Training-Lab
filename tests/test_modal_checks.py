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
        spent = modal_checks.spent()
        self.assertGreaterEqual(spent["usd"], 18.0511 - 17.5478)       # The first runs, from the billing report.
        self.assertLessEqual(spent["usd"] + modal_checks.total_ceiling() + modal_checks.OUTSIDE_USD, 5)
        self.assertNotEqual(read(modal_checks.PLANS["speed"])["run_id"], "modal-speed-1")      # It has its result.
        for job in modal_checks.JOBS["4b"]:            # Finished. Its hard stops are not in the total, so it must not start.
            self.assertRaisesRegex(ValueError, "finished", modal_checks.approve, "4b", job, 4.99)
        for part, jobs in modal_checks.JOBS.items():
            if part == "4b":
                continue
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
        with patch.object(modal_checks, "ceiling", lambda part, job: 2.0):     # 4.50 with the reserve, 5.01 with the money spent.
            self.assertRaisesRegex(ValueError, "together", modal_checks.approve, "speed", "speed", 3)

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

    def speed_folder(self, **attempt):
        """A runs folder with the model files of prepare and one earlier attempt."""
        for name in read(modal_checks.PLANS["speed"])["models"]["2b"]["files"]:
            (self.root / ".models/2b").mkdir(parents=True, exist_ok=True)
            (self.root / ".models/2b" / name).touch()
        folder = self.root / "speed"
        folder.mkdir()
        (folder / "ledger.json").write_text(json.dumps(dict(cap=3600, attempts=[attempt])))
        self.stack.enter_context(patch.object(modal_checks, "bundle_files", lambda s: {}))
        self.stack.enter_context(patch.object(modal_checks, "supervise", Mock(side_effect=AssertionError("started"))))
        return folder, lambda: modal_checks.run_speed(self.root, "", approve_usd=3, inputs=self.root, owner="new")

    def test_a_lost_attempt_is_charged_before_the_time_check(self):
        folder, run = self.speed_folder(owner="a", start=0, beat=500, state="running")
        with patch("time.time", lambda: 2000.0):       # Recorded 500 s, but it may have run 2000 s.
            self.assertRaisesRegex(ValueError, "Only 1600 s", run)
        first, second = read(folder / "ledger.json")["attempts"]
        self.assertEqual((first["state"], first["beat"]), ("lost", 2000.0))
        self.assertLess(second["beat"] - second["start"], 5)        # The refused attempt costs next to nothing.

    def test_no_second_attempt_after_anything_was_measured(self):
        folder, run = self.speed_folder(owner="a", start=0, beat=350, state="failed")
        (folder / "attempt-1").mkdir()
        (folder / "attempt-1/events-grpo.jsonl").write_text(json.dumps(dict(kind="warmup", arm="grpo")) + "\n")
        self.assertRaisesRegex(ValueError, "new run ID", run)
        self.assertEqual(len(read(folder / "ledger.json")["attempts"]), 1)

    def test_packages_must_match_the_lock(self):
        requirements = e10_data.HERE / "e10_requirements.txt"
        pins = dict(line.split("==") for line in requirements.read_text().splitlines() if "==" in line)
        modal_checks.check_packages(requirements, pins.__getitem__)
        self.assertRaisesRegex(ValueError, "Package versions", modal_checks.check_packages, requirements,
                               dict(pins, peft="0").__getitem__)

    def test_nothing_starts_without_the_model(self):
        with patch.object(modal_checks, "bundle_files", lambda s: {}):
            self.assertRaisesRegex(ValueError, "prepare", modal_checks.run_speed, self.root, "", approve_usd=3, inputs=self.root)
        self.assertFalse((self.root / "speed").exists())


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
        # As before the first run, when the part could still start.
        self.stack.enter_context(patch.object(modal_checks, "spent", lambda: dict(usd=0, finished_parts=[])))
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

    def test_the_optimizer_state_exists_before_the_largest_update(self):
        seen, update = [], sql_train.grpo_update

        def look(model, opt, params, *args, **kwargs):
            seen.append(len(opt.state) == len(params))
            return update(model, opt, params, *args, **kwargs)
        with patch.object(sql_train, "grpo_update", look):
            self.run_job("fit")
        self.assertEqual(seen, [True, False])          # `stress`, then the one online update, which starts as before.

    def test_a_memory_error_names_its_phase_also_at_loading(self):
        with patch.object(sql_train, "load_policy", Mock(side_effect=torch.OutOfMemoryError())):
            self.assertEqual(self.run_job("fit")["memory_error"], dict(phase="warmup", part=None))
        load, calls = sql_train.load_policy, []

        def second(*args, **kwargs):                   # The warm-up loads, `stress` does not.
            calls.append(1)
            if len(calls) > 1:
                raise torch.OutOfMemoryError()
            return load(*args, **kwargs)
        with patch.object(sql_train, "load_policy", second):
            self.assertEqual(self.run_job("fit", "other")["memory_error"], dict(phase="stress", part="load"))

    def test_a_child_killed_from_outside_is_finished_and_not_paid_again(self):
        with patch.object(modal_checks, "supervise", Mock(return_value=-9)) as child:
            report = self.run_job("fit")
            self.assertEqual(report["memory_error"], dict(phase="warmup", part="host"))
            self.assertEqual(self.run_job("fit"), report)
        child.assert_called_once()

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
            self.assertRaisesRegex(ValueError, "finished", main, "4b", "fit", 1)
            fit.spawn.assert_not_called()
            self.assertRaisesRegex(ValueError, "Not started", main, "speed", "speed", 1)
            speed.spawn.assert_not_called()
            with patch.object(modal_checks_app, "git_revision", lambda: "abc-dirty"):
                self.assertRaisesRegex(ValueError, "Commit", main, "speed", "speed", 2)
            speed.spawn.assert_not_called()
            with patch.object(modal_checks_app.shared_check, "build",
                              lambda folder, owner: Path(folder, "kernel.py").write_text("bundle")):
                main("speed", "speed", 2)
            speed.spawn.assert_called_once_with(2, "bundle")

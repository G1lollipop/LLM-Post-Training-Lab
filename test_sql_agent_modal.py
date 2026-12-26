"""The SQL agent check on Modal, without Modal, a GPU or a download: the money limit, lost containers, resuming."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from e10_data import checksum, read
import sql_agent_check as program
import sql_agent_modal as work

RUN = read(work.CONFIG)["run_id"]
LIMITS = read(work.CONFIG)["limits"]


def entry(seconds, state="done", owner="a", start=0.0):
    return dict(owner=owner, start=start, beat=start + seconds, state=state)


class MoneyTests(unittest.TestCase):
    def test_no_order_of_attempts_can_cost_more_than_the_limit(self):
        """Every attempt runs as long as it may, is killed at the end of its slack, and a new run ID is tried, too."""
        for prepares in (1, 2, 3):
            for part in (1.0, 0.5, 0.2):               # Which share of its time an attempt uses before it is lost.
                ledgers, runs, hours = {}, ("check-1", "check-2", "check-3"), 0
                for run in runs:
                    for _ in range(prepares):
                        if work.allowed(ledgers, "prepare", 5) >= LIMITS["least_seconds"]["prepare"]:
                            ledgers.setdefault((run, "prepare"), []).append(entry(work.allowed(ledgers, "prepare", 5) * part))
                    for _ in range(LIMITS["attempts"]["check"]):
                        left = work.allowed(ledgers, "check", 5)
                        if left >= LIMITS["least_seconds"]["check"]:
                            hours += left * part
                            ledgers.setdefault((run, "check"), []).append(entry(left * part))
                self.assertLessEqual(work.charged(ledgers) + LIMITS["outside_usd"], LIMITS["total_usd"] + 1e-9)
                self.assertLessEqual(hours, 6 * 3600 + 1e-6)

    def test_the_rates_and_the_plan(self):
        prices = read(work.CONFIG)["prices_usd_per_second"]
        self.assertAlmostEqual(work.job_rate("check", upper=True), 0.00015 + 2 * 0.0000131 + 20 * 0.00000222)
        self.assertAlmostEqual(work.job_rate("prepare", upper=True), 2 * prices["cpu_core"] + 20 * prices["memory_gib"])
        self.assertEqual((LIMITS["total_usd"], work.hard_seconds("check"), work.STEPS), (5.0, 6 * 3600, len(program.STEPS)))
        # The Modal way changes nothing in the plan that was approved for Kaggle.
        self.assertEqual(program.plan_hash(), "b3694cf0c2acc31335168094f51420f4d32681b96d8da021fa3b8f36fe538c5b")
        first = {(RUN, "prepare"): [entry(1200)]}      # Even after the slowest preparation, one attempt has more than the 5.5 hours of the slowest estimate.
        self.assertGreater(work.allowed(first, "check", 5), 5.8 * 3600)

    def test_refused_without_money_time_or_attempts(self):
        self.assertRaisesRegex(ValueError, "limit is \\$0.00", work.approve, {}, "check", 0)
        self.assertRaisesRegex(ValueError, "Not started", work.approve, {}, "check", 0.3)
        self.assertEqual(work.allowed({}, "check", 1000), work.allowed({}, "check", 5))
        self.assertLess(work.approve({}, "check", 2), 2 * 3600 + 1800)         # A smaller approval gives less time.
        self.assertRaisesRegex(ValueError, "attempts", work.approve, {(RUN, "check"): [entry(1)] * 4}, "check", 5)
        self.assertRaisesRegex(ValueError, "more seconds", work.approve, {("older", "check"): [entry(6 * 3600)]}, "check", 5)
        now = time.time()                              # An attempt that may still run counts with all of its time.
        self.assertRaisesRegex(ValueError, "more seconds", work.approve, {(RUN, "check"): [entry(60, "running", start=now - 60)]}, "check", 5)
        lost = {(RUN, "check"): [entry(3600, "running", start=now - 40_000)]}  # A dead one only until the watchdog must have ended it.
        self.assertAlmostEqual(work.used(lost[RUN, "check"], "check"), 3600 + work.STALE)
        self.assertGreater(work.approve(lost, "check", 5), 4 * 3600)
        self.assertGreater(work.STALE, work.UNSAVED + LIMITS["slack_seconds"])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.claims = Path(folder.name), {}
        self.enterContext(redirect_stdout(io.StringIO()))

    def open(self, owner, job="check", usd=5, commit=lambda: None):
        return work.open_ledger(self.root, job, usd, owner, commit, lambda key: self.claims.setdefault(key, owner) == owner)

    def test_a_moved_container_goes_on_as_a_new_paid_attempt(self):
        self.open("call-1")
        path, now = self.root / RUN / "check/ledger.json", time.time()
        path.write_text(json.dumps(dict(attempts=[entry(100, "running", "call-1", now - 300)])))       # Silent for 200 s.
        self.assertRaisesRegex(ValueError, "still be running", self.open, "call-2")
        second = self.open("call-1")
        self.assertEqual([e["state"] for e in second.entries], ["lost", "running"])
        self.assertAlmostEqual(second.entries[0]["beat"] - second.entries[0]["start"], 300, delta=5)
        paid = (300 + 2 * work.overhead()) * work.job_rate("check", upper=True)
        self.assertAlmostEqual(second.cap - second.used(), (4.75 - paid) / work.job_rate("check", upper=True), delta=5)
        second.close("stopped")
        for _ in range(2):
            self.open("call-3").close("stopped")
        self.assertRaisesRegex(ValueError, "attempts", self.open, "call-4")

    def test_two_calls_cannot_start_the_same_attempt(self):
        self.claims["attempt-1"] = "other"
        self.assertRaisesRegex(ValueError, "just claimed", self.open, "call-1")
        self.assertFalse((self.root / RUN).exists())
        (self.root / RUN / "check").mkdir(parents=True)
        self.assertRaisesRegex(ValueError, "cost is unknown", self.open, "call-1")

    def test_two_run_ids_cannot_start_at_the_same_time(self):
        """Both containers see an empty volume, because neither ledger is saved yet."""
        config = read(work.CONFIG)
        for job in work.JOBS:
            self.claims.clear()
            started = []
            for number, run in enumerate(("check-1", "check-2")):
                path = self.root / f"{run}.json"
                path.write_text(json.dumps(dict(config, run_id=run)))
                with patch.object(work, "CONFIG", path):
                    try:
                        started.append(work.open_ledger(self.root / f"{job}-{number}", job, 5, run, lambda: None,
                                                        lambda key: self.claims.setdefault(key, run) == run))
                    except ValueError as error:
                        self.assertIn("just claimed", str(error))
            self.assertEqual(len(started), 1)

    def test_no_work_starts_and_no_result_is_returned_without_a_saved_ledger(self):
        files, _ = self.bundle()
        self.prepared()
        released, every = [], dict.fromkeys(program.STEPS, "done")
        with patch.object(work.time, "sleep"):
            broken = Mock(side_effect=OSError("outage"))
            self.assertRaisesRegex(OSError, "outage", self.run_check, files, every, commit=broken, release=released.append)
            self.child.assert_not_called()
            self.assertEqual((broken.call_count, released), (3, ["attempt-2"]))
            self.assertRaisesRegex(OSError, "outage", work.prepare, self.root / "p", self.root, files, broken, usd=5, owner="p", commit=broken, claim=lambda key: True)
            shutil.rmtree(self.root / RUN / "check")
            fail = Mock(side_effect=[None] + [OSError("outage")] * 3)          # Only the start is saved.
            self.assertRaisesRegex(OSError, "outage", self.run_check, files, every, commit=fail)
            self.child.assert_called_once()
            shutil.rmtree(self.root / RUN / "check")
            once = Mock(side_effect=[OSError(), None, OSError(), None])        # One failure is tried again.
            self.assertEqual(self.run_check(files, every, commit=once), dict(verdict="go"))

    def test_the_watchdog_ends_a_run_that_is_late_or_not_saved(self):
        dog = work.Watchdog(Mock(side_effect=OSError()))
        dog.save()
        self.assertFalse(dog.late())
        dog.until = time.time() - 1
        self.assertTrue(dog.late())
        dog.until, dog.saved = float("inf"), time.time() - work.UNSAVED - 1
        dog.save()                                     # Fails, so nothing counts as saved.
        self.assertTrue(dog.late())
        dog.commit = lambda: None
        dog.save()
        self.assertFalse(dog.late())
        dog.saved = 0
        with patch.object(os, "_exit", side_effect=SystemExit) as leave, patch.object(dog.stop, "wait", return_value=False):
            self.assertRaises(SystemExit, dog.watch)
        leave.assert_called_once_with(1)

    # ---- Preparation ----

    def bundle(self):
        """A small bundle with a plan whose files exist."""
        source = self.root / "source"
        source.mkdir(exist_ok=True)
        names = dict(base=["b.bin"], official=["o.bin"], data=["spider.zip"])
        for name in ("b.bin", "o.bin", "spider.zip"):
            (source / name).write_text(name)
        sha = lambda n: checksum(source / n)
        plan = dict(models={k: dict(repository=f"Q/{k}", revision="r", files={n: sha(n) for n in names[k]}) for k in ("base", "official")},
                    data=dict(url="https://huggingface.co/datasets/c/spider/resolve/rev/spider.zip", sha256=sha("spider.zip")))
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as archive:
            archive.writestr("sql_agent_plan.json", json.dumps(plan))
        return memory.getvalue(), source

    def test_prepare_checks_every_file_and_runs_once(self):
        files, source = self.bundle()
        calls = []

        def download(*args):
            calls.append(args)
            return source
        options = dict(usd=5, owner="p", commit=lambda: None, claim=lambda key: True)
        go = lambda name="runs": work.prepare(self.root / name, self.root / "in", files, download, **options)
        self.assertIn("ready", go())
        self.assertEqual(calls[-1], ("c/spider", "rev", ["spider.zip"], "dataset"))
        self.assertEqual({p.relative_to(self.root / "in").as_posix() for p in (self.root / "in").rglob("*.*")},
                         {"models/base/b.bin", "models/official/o.bin", "data/spider.zip"})
        self.assertEqual((go(), len(calls)), ("Already finished", 3))
        (source / "o.bin").write_text("changed")
        self.assertRaisesRegex(ValueError, "not the pinned file", go, "other")
        self.assertEqual(read(self.root / f"other/{RUN}/prepare/ledger.json")["attempts"][-1]["state"], "failed")

    # ---- The check ----

    def prepared(self):
        path = self.root / RUN / "prepare/ledger.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(attempts=[entry(300)])))

    def run_check(self, files, outcome=None, **options):
        """run_check with a stand-in for the process. `outcome` gives the steps of the session, or an exit code."""
        def supervise(command, ledger, log):
            log.write_text("the log")
            self.command = command
            self.assertEqual(Path(command[2]).name, "sql_agent_modal.py")
            if isinstance(outcome, int):
                return outcome
            out = Path(command[5]) / program.NAME
            out.mkdir(exist_ok=True)
            (out / "sessions.json").write_text(json.dumps([dict(seconds=1, steps=outcome)]))
            (out / "report.json").write_text(json.dumps(dict(verdict="go")))
            return 0
        with patch.object(work, "supervise", side_effect=supervise) as self.child:
            return work.run_check(self.root, self.root / "in", files, **dict(dict(usd=5, owner="c"), **options))

    def test_a_stopped_check_goes_on_and_a_finished_one_is_not_paid_again(self):
        files, _ = self.bundle()
        every = dict.fromkeys(program.STEPS, "done")
        self.assertRaisesRegex(ValueError, "prepare job", self.run_check, files, every)
        self.prepared()
        states = lambda: [e["state"] for e in read(self.root / RUN / "check/ledger.json")["attempts"]]
        self.run_check(files, dict(memory="done", traces="paused"))
        self.assertRaisesRegex(RuntimeError, "the log", self.run_check, files, 1)
        self.assertRaises(ValueError, self.run_check, files + b"x", every)     # Changed code uses no attempt.
        self.assertEqual(states(), ["stopped", "failed"])
        left = work.allowed(work.ledgers_of(self.root), "check", 5)            # Less than before: two attempts have been paid.
        self.assertLess(left, 5.85 * 3600)
        self.assertEqual(self.run_check(files, every), dict(verdict="go"))
        self.assertAlmostEqual(float(self.command[7]), time.time() + left, delta=30)
        self.assertEqual(states(), ["stopped", "failed", "done"])
        self.assertEqual(self.run_check(files, 1), dict(verdict="go"))
        self.child.assert_not_called()

    def test_the_session_starts_the_real_steps_with_the_time_that_the_ledger_has_left(self):
        """The real bundle in its own process. Only the steps, the package versions and the pinned files are stand-ins."""
        inputs, out = self.root / "in", self.root / "out"
        archive = inputs / "data/spider.zip"
        parts = read(program.HERE / "spider_split.json")["parts"]
        for name in ("base", "official"):
            (inputs / "models" / name).mkdir(parents=True)
            (inputs / "models" / name / "x.bin").write_text(name)
        archive.parent.mkdir()
        with zipfile.ZipFile(archive, "w") as z:
            for name in ["train_spider.json", "dev.json"] + [f"database/{d}/{d}.sqlite" for p in parts.values() for d in p["databases"]]:
                z.writestr("spider/" + name, "x")
        log = out / program.NAME / "sessions.json"
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps([dict(seconds=1000, steps={})]))             # The ledger knows of 5,000 s.
        plan = read(program.PLAN)
        for name, model in plan["models"].items():
            model["files"] = {"x.bin": checksum(inputs / "models" / name / "x.bin")}
        plan["data"]["sha256"] = checksum(archive)
        with TemporaryDirectory() as tmp:
            work.unpack(program.bundle("sql_agent_modal"), tmp)
            tmp = Path(tmp)
            (tmp / program.PLAN.name).write_text(json.dumps(plan))
            (tmp / "run.py").write_text(f"""
import json, os, pathlib, shutil, subprocess, sys, time
import sql_agent_modal as work
work.metadata = type("M", (), dict(version=staticmethod(dict(l.split("==") for l in open("e10_requirements.txt").read().splitlines() if "==" in l).get)))
os.symlink = lambda a, b, target_is_directory: shutil.copytree(a, b)           # Windows needs a permission for links.
real, seen = subprocess.run, []
def run(command, **k):
    if "--name" not in command:
        return
    name = command[command.index("--name") + 1]
    seen.append([name, float(command[command.index("--deadline") + 1]), sorted(p.name for p in pathlib.Path(command[command.index("--models") + 1]).iterdir()),
                 sorted(p.name for p in pathlib.Path(k["env"]["SPIDER_DIR"], "data").iterdir()), k["env"]["PYTHONPATH"]])
    folder = pathlib.Path(command[3], name); folder.mkdir(); (folder / "done.json").write_text("{{}}")
    return subprocess.CompletedProcess(command, 0)
subprocess.run = run
end = time.time() + {6 * 3600 - 5000}
work.session(os.getcwd(), {str(out)!r}, {str(inputs)!r}, str(end))
json.dump(dict(seen=seen, end=end), open({str(self.root / "seen.json")!r}, "w"))
""")
            done = subprocess.run([sys.executable, "run.py"], cwd=tmp, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(tmp)))
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        found, sessions = read(self.root / "seen.json"), read(log)
        self.assertIsNone(sessions[-1]["error"])
        self.assertEqual(sessions[-1]["steps"], dict.fromkeys(program.STEPS, "done"))
        self.assertEqual([s[0] for s in found["seen"]], list(program.STEPS))
        for _, deadline, models, data, _ in found["seen"]:
            self.assertAlmostEqual(deadline, found["end"] - plan["limits"]["reserve_seconds"], delta=0.1)
            self.assertEqual((models, data), (["base", "official"], ["database", "train_spider.json"]))
        self.assertAlmostEqual(sum(s["seconds"] for s in sessions), 5000, delta=60)            # Now the session log knows them, too.


class BundleTests(unittest.TestCase):
    def test_the_kaggle_bundle_has_no_modal_part(self):
        names = lambda files: set(zipfile.ZipFile(io.BytesIO(files)).namelist())
        self.assertEqual(names(program.bundle("sql_agent_modal")) - names(program.bundle()), {"sql_agent_modal.py"})
        self.assertFalse({"sql_tasks.py", "sql_structures.py"} & names(program.bundle("sql_agent_modal")))


@unittest.skipUnless(importlib.util.find_spec("modal"), "The Modal client is not installed")
class AppTests(unittest.TestCase):
    def test_a_start_needs_the_plan_hash_the_money_and_a_clean_checkout(self):
        import sql_agent_modal_app as cloud
        main, ledgers = cloud.main.info.raw_f, {}
        with patch.object(cloud, "prepare") as prepare, patch.object(cloud, "run") as run, patch.object(cloud, "git_revision", lambda: "abc"), \
                patch.object(cloud, "saved_ledgers", lambda: ledgers), patch.object(program, "check_pins") as pins, redirect_stdout(io.StringIO()):
            self.assertRaisesRegex(ValueError, "owner's yes", main)
            self.assertRaisesRegex(ValueError, "owner's yes", main, "0" * 64, 5)
            self.assertRaisesRegex(ValueError, "older prompt", main, program.plan_hash(), 5)
            self.enterContext(patch.object(program, "same_prompt"))            # As before the prompt changed.
            self.assertRaisesRegex(ValueError, "limit is", main, program.plan_hash(), 0)
            with patch.object(cloud, "git_revision", lambda: "abc-dirty"):
                self.assertRaisesRegex(ValueError, "Commit", main, program.plan_hash(), 5)
            ledgers["older", "check"] = [entry(6 * 3600)]
            self.assertRaisesRegex(ValueError, "more seconds", main, program.plan_hash(), 5)
            prepare.remote.assert_not_called()
            run.spawn.assert_not_called()
            ledgers.clear()
            pins.side_effect = ValueError("Wrong pins")
            self.assertRaisesRegex(ValueError, "Wrong pins", main, program.plan_hash(), 5)
            prepare.remote.assert_not_called()
            pins.side_effect = None
            ledgers[RUN, "prepare"] = [entry(22, "failed")]                    # A failed attempt counts, and the next one may start.
            main(program.plan_hash(), 5)
            prepare.remote.assert_called_once()
            run.spawn.assert_called_once()
            ledgers[RUN, "prepare"] = [entry(300)]
            main(program.plan_hash(), 5)
            prepare.remote.assert_called_once()
            ledgers[RUN, "check"] = [entry(300)]
            main(program.plan_hash(), 5)
            self.assertEqual(run.spawn.call_count, 2)

    def test_the_image_has_everything_that_the_containers_import(self):
        import e10_data
        with TemporaryDirectory() as folder:
            for name in (*e10_data.SOURCES, "e10_modal", "sql_agent_modal", "sql_agent_modal_app"):
                shutil.copy(program.HERE / f"{name}.py", folder)
            for name in ("e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_agent_modal.json", "sql_agent_plan.json"):
                shutil.copy(program.HERE / name, folder)
            subprocess.run([sys.executable, "-c", "import sql_agent_modal_app"], cwd=folder, check=True)


if __name__ == "__main__":
    unittest.main()

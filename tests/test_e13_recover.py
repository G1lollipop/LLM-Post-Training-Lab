"""The recovery tool with the real Kaggle client against kaggle_stub.py, on synthetic files. No network."""
from contextlib import redirect_stdout
from datetime import timedelta
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import requests

import e13
import e13_final
import e13_kaggle as owner
import e13_recover as recover
import e13_session as worker
from e10_data import HERE, checksum, freeze, read
from sql_score import task_hash
import test_e13_kaggle as base_tests

SEEDS = worker.PLAN["seeds"]["main"]
TASKS = [dict(id=f"invented-{i}") for i in range(3)]


def prompts(tasks):
    return json.dumps([dict(id=t["id"], messages=[dict(role="user", content="invented")]) for t in tasks]).encode()


def training(root, model, gpu, job, phases, *args):
    base_tests.finished(root, model, gpu, job, phases)
    for phase in phases:
        freeze(root/job/phase/"metrics.json", dict(steps=[dict(applied=True, clipped=False)]))
    return "done"


def answering(batches=10**6):
    """A final lane that writes real answer files and stops like a session at its deadline."""
    written = []

    def lane(root, model, gpu, job, phases, *args):
        payload, ids = checksum(root/"final/tasks.json"), [p["id"] for p in read(root/"final/tasks.json")]
        for phase in phases:
            path = root/"final"/phase/"0000.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                continue
            if len(written) >= batches:
                return "paused"
            written.append(path)
            answers = [dict(id=i, text="SELECT 1", ended=True) for i in ids]
            freeze(path, dict(phase=phase, prompts=payload, answers=answers, sha256=task_hash(answers)))
        return "done"
    return lane


def rehearsing(root, model, claim, began):
    if not claim["parent"]:
        return "paused"
    freeze(root/"restart.json", dict(gpus=[0, 1], max_absolute_difference=0.))
    return "complete"


class Harness(unittest.TestCase):
    """The owner state of a real experiment in a temporary folder: dataset, choice and a passed rehearsal."""
    launch = base_tests.Runner.launch
    settle = base_tests.Runner.settle
    end = base_tests.Runner.end
    run_kernel = base_tests.Runner.run_kernel

    def setUp(self):
        self.out = io.StringIO()
        self.enterContext(redirect_stdout(self.out))
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        for target, name, options in (
                (e13, "practice", dict(side_effect=lambda plan, seed: str(seed).encode())),
                (e13, "verify_tasks", {}), (e13, "verify_training", {}),
                (e13, "selection", dict(return_value={"rate": .001})),
                (e13_final, "final_tasks", dict(side_effect=lambda: list(TASKS))),
                (e13_final, "prompts", dict(side_effect=prompts)),
                (e13_final, "grade", dict(side_effect=lambda tasks, answers: [[1, 1]]*len(tasks))),
                (e13_final, "report", dict(return_value={})),
                (owner, "validate_restart", {}), (worker, "rehearsal", dict(side_effect=rehearsing))):
            self.enterContext(patch.object(target, name, **options))
        self.enterContext(patch.object(e13_final, "REGISTRY", self.tmp/"registry"))
        self.enterContext(patch.object(owner, "HOME", self.tmp/"state"))
        runtime = dict(driver="same", cuda="test", gpu=worker.PLATFORM["gpu_name"],
                       gpu_memory=worker.PLATFORM["gpu_memory_bytes"], platform=worker.PLATFORM,
                       model=e13.PROBE["models"]["2b"])
        self.enterContext(patch.object(worker, "fingerprint", return_value=runtime))
        for name in ("blobs", "user"):
            (self.tmp/name).mkdir()
        self.service = base_tests.kaggle_stub.Service("name", self.tmp/"blobs")
        self.api = base_tests.kaggle_stub.connect(self, self.service, self.tmp/"user")
        self.digest = e13.file_hash(e13.PLAN)
        self.base = owner.HOME/self.digest
        self.base.mkdir(parents=True)
        owner.publish(self.api, self.base, "name", owner.pack_data(self.base))
        owner.check_data(self.api, self.base)
        freeze(self.base/"e13_update.json", base_tests.OLD)
        self.home = self.base/"restart"
        self.home.mkdir()
        for _ in range(2):
            self.run_kernel(self.launch(rehearsal=True))
            self.settle()
        self.home = self.base/"run"
        self.home.mkdir()

    # ---- steps ----

    def train(self, seconds=600, lane=training):
        claim = self.launch()
        with patch.object(worker, "run_lane", lane):
            state = self.run_kernel(claim, seconds=seconds)
        return self.settle()

    def session(self, claim, lane=None, **options):
        with patch.object(worker, "run_lane", lane or answering()):
            self.run_kernel(claim, **options)
        return self.settle()

    def fail_setup(self, claim):
        def install(*args):
            raise RuntimeError("no network")
        return self.session(claim, install=install)

    def lose(self, claim):
        self.end(claim, "ERROR")
        return self.settle(lost=True)

    def newest(self):
        return read(sorted(self.home.glob("session-*"))[-1]/"claim.json")

    def tool(self, case, apply=False, reason="test", **options):
        return recover.recover(case, HERE, options.get("name", "name"), options.get("approved", self.digest), reason,
                               apply=apply, api=self.api)

    def files(self):
        """All state except the tool's own log and lock files."""
        return {p.relative_to(self.tmp).as_posix(): checksum(p) for folder in ("state", "registry")
                for p in (self.tmp/folder).rglob("*")
                if p.is_file() and p.parent.name != "recovery" and p.suffix != ".lock"}

    def refused(self, case, message, apply=True):
        before, pushes = self.files(), self.service.pushes
        with self.assertRaisesRegex(ValueError, message):
            self.tool(case, apply=apply)
        self.assertEqual((self.files(), self.service.pushes), (before, pushes))

    def log(self):
        return [read(p) for p in sorted((self.base/"recovery").glob("*.json"))]

    def finish_normally(self, seeds=SEEDS, departure=False):
        """The unmodified commands accept the state."""
        record = owner.history(self.home)
        self.assertEqual((record["status"], "final" in record["done"]), ("complete", True))
        owner.score(self.home)
        saved, = self.tmp.glob("registry/*/*/e13_result.json")
        self.assertEqual(read(saved)["result"]["report"]["seeds"], seeds)
        self.assertEqual(read(saved)["result"]["report"]["departure_from_plan"], departure)
        self.assertRaisesRegex(ValueError, "Already scored", owner.score, self.home)
        self.refused("f1", "complete")
        self.refused("f2", "complete")


class SetupAndLost(Harness):
    def stuck(self, how):
        self.train()
        how(self.launch(final=True))
        self.assertRaisesRegex(ValueError, "final prompts", self.launch, final=True)

    def recovered(self):
        first = read(self.home/"session-0002/claim.json")
        before, pushes = self.files(), self.service.pushes
        plan = self.tool("f1")
        self.assertEqual((self.files(), self.service.pushes), (before, pushes))           # A dry run changes nothing.
        self.tool("f1", apply=True, reason="the download of the model failed")
        second = self.newest()
        self.assertEqual((second["roster"], second["payloads"], second["reduced"], second["id"]),
                         (first["roster"], first["payloads"], first["reduced"], plan["kernel"]))
        self.assertEqual([e["outcome"] for e in self.log()], ["dry run", "submitting", "submitted"])
        self.assertEqual(self.log()[-1]["reason"], "the download of the model failed")
        self.refused("f1", "Unsettled")                                                   # A repeat.
        self.session(second)
        self.finish_normally()

    def test_failed_setup(self):
        self.stuck(self.fail_setup)
        self.recovered()

    def test_lost(self):
        self.stuck(self.lose)
        self.recovered()

    def test_recovery_session_pauses_and_the_normal_command_continues(self):
        self.stuck(self.fail_setup)
        self.tool("f1", apply=True)
        self.session(self.newest(), answering(10))
        self.refused("f1", "past its setup")
        self.session(self.launch(final=True))
        self.finish_normally()

    def test_two_attempts_stay_the_limit(self):
        self.stuck(self.fail_setup)
        self.tool("f1", apply=True)
        self.fail_setup(self.newest())
        self.refused("f1", "two-attempt limit")

    def test_reduced_roster_stays_the_same(self):
        def lane(root, model, gpu, job, phases, *args):
            return "paused" if job.startswith("pair-") and int(job[5:]) > 62 else training(root, model, gpu, job, phases)
        self.train(lane=lane)
        self.fail_setup(self.launch(final=True, reduced=True))
        self.tool("f1", apply=True)
        self.assertEqual((self.newest()["roster"], self.newest()["reduced"]), ([61, 62], True))
        self.session(self.newest())
        self.finish_normally([61, 62], departure=True)

    def test_before_the_first_launch(self):
        self.refused("f1", "No E13 state")

    def test_records_survive_a_missing_file_and_a_broken_write(self):
        self.train()
        for _ in range(3):
            self.refused("f1", "No final session", apply=False)
        folder = self.base/"recovery"
        (folder/"001.json").unlink()
        self.refused("f1", "No final session", apply=False)
        names = ["000.json", "002.json", "003.json"]
        self.assertEqual(sorted(p.name for p in folder.glob("*.json")), names)
        with patch.object(recover.json, "dump", side_effect=KeyboardInterrupt):
            self.assertRaises(KeyboardInterrupt, self.tool, "f1")
        self.assertEqual(sorted(p.name for p in folder.glob("*.json")), names)   # No half record.
        self.refused("f1", "No final session", apply=False)
        self.assertEqual(len(self.log()), 4)

    def test_nothing_sent(self):
        self.train()
        self.refused("f1", "No final session was sent")
        self.refused("f2", "does not block")

    def test_changed_inputs(self):
        self.stuck(self.fail_setup)
        for path, change, message in (
                (self.home/"inputs/final.json", lambda b: b + b" ", "prompts"),
                (self.home/"prompts.json", lambda b: json.dumps({"final": "0"*64}).encode(), "inputs changed|prompts"),
                (self.home/"roster.json", lambda b: b.replace(b"70", b"69"), "roster"),
                (self.tmp/"registry"/self.digest/"roster.json", lambda b: b.replace(b"70", b"69"), "roster")):
            with self.subTest(path=path.name):
                keep = path.read_bytes()
                path.write_bytes(change(keep))
                self.refused("f1", message)
                path.write_bytes(keep)
        for options, message in ((dict(name="other"), "rehearsal|owner"), (dict(approved="0"*64), "Approval")):
            self.assertRaisesRegex(ValueError, message, self.tool, "f1", True, **options)
        self.assertRaisesRegex(ValueError, "reason", self.tool, "f1", True, " ")
        with patch.object(e13, "manifest", return_value=dict(e13.manifest(), extra="x")):
            self.assertRaisesRegex(ValueError, "not the frozen", self.tool, "f1", True)
        self.tool("f1")

    def test_prompts_that_no_longer_match_the_tasks(self):
        self.stuck(self.fail_setup)
        with patch.object(e13_final, "prompts", return_value=b"[]"):
            self.assertRaisesRegex(ValueError, "Final prompts changed", self.tool, "f1", True)
        self.assertEqual(self.service.pushes, 4)
        self.assertEqual(self.log()[-1]["outcome"], "stopped")
        self.tool("f1", apply=True)

    def test_crash_before_the_claim(self):
        self.stuck(self.fail_setup)
        with patch.object(owner, "build", side_effect=KeyboardInterrupt):
            self.assertRaises(KeyboardInterrupt, self.tool, "f1", True)
        self.assertEqual(len(list(self.home.glob("session-*"))), 2)
        self.tool("f1", apply=True)
        self.session(self.newest())
        self.finish_normally()

    def test_refused_push_then_never_started(self):
        self.stuck(self.fail_setup)
        self.service.fault = lambda method, stage: (400, dict(error="no")) if method == "SaveKernel" else None
        self.assertRaisesRegex(ValueError, "refused", self.tool, "f1", True)
        self.service.fault = lambda method, stage: None
        self.refused("f1", "Unsettled")
        owner.never_started(self.api, self.home)
        self.tool("f1", apply=True)
        self.session(self.newest())
        self.finish_normally()

    def test_answer_to_the_push_lost(self):
        self.stuck(self.fail_setup)

        def fault(method, stage):
            if method == "SaveKernel" and stage == "after":
                raise requests.ConnectionError("cut")
        self.service.fault = fault
        self.assertRaisesRegex(ValueError, "uncertain", self.tool, "f1", True)
        self.service.fault = lambda method, stage: None
        self.refused("f1", "Unsettled")
        self.session(self.newest())                       # Kaggle has it, so the normal download settles it.
        self.finish_normally()

    def test_no_hours_left(self):
        self.stuck(self.lose)
        self.assertGreater(owner.history(self.home)["used"], 11)       # The whole reservation was charged.
        real = owner.stats.planned_stop

        def nearly_used(method, used, week_left, *, final=False):      # As if 11 hours had been the whole limit.
            return 0. if final and used > 11 else real(method, used, week_left, final=final)
        with patch.object(owner.stats, "planned_stop", nearly_used):
            self.refused("f1", "leaves no room")

    def test_little_weekly_quota_is_a_wait(self):
        self.stuck(self.fail_setup)
        self.service.used = timedelta(hours=28)
        self.refused("f1", "Wait for the reset")


class Arithmetic(unittest.TestCase):
    """F3. What the unmodified rules do with a lost final session."""

    def test_a_lost_final_session_can_use_up_the_limit(self):
        stop = owner.stats.planned_stop
        self.assertEqual(stop("old", 34, 30, final=True), 10.5)
        self.assertEqual(stop("old", 34+11, 30, final=True), 0)

    def test_little_weekly_quota_gives_a_small_reservation(self):
        stop = owner.stats.planned_stop
        self.assertEqual(stop("old", 34, 3.2, final=True), 2.7)
        self.assertEqual(stop("old", 34+3.2, 30, final=True), 7.3)


class SpeedGate(Harness):
    def setUp(self):
        super().setUp()
        # Stands for a run that was too slow in its last session. The same for every later read of the history.
        self.enterContext(patch.object(owner, "slow", lambda method, used, finished: used > 1))

    def stuck(self):
        record = self.train(seconds=7200)
        self.assertEqual((record["status"], len(record["done"])), ("slow", 14))
        for reduced in (False, True):
            self.assertRaisesRegex(ValueError, "Speed limit", self.launch, final=True, reduced=reduced)

    def test_recovery(self):
        self.stuck()
        self.refused("f1", "No final session was sent")
        before = self.files()
        self.tool("f2")
        self.assertEqual(self.files(), before)
        self.tool("f2", apply=True, reason="the last session was slow")
        claim = self.newest()
        self.assertEqual((claim["roster"], claim["reduced"]), (SEEDS, False))
        self.refused("f2", "Unsettled")
        self.session(claim)
        self.finish_normally()

    def test_late_quota_debit_after_the_last_session(self):
        self.assertEqual(self.train()["status"], "ready")
        self.service.used = timedelta(hours=2)            # Kaggle posts hours late, or other work used the GPU.
        before = self.files()
        self.assertEqual(self.tool("f2")["status"], "slow")
        self.assertEqual(self.files(), before)
        self.assertRaisesRegex(ValueError, "Speed limit", self.launch, final=True)
        self.tool("f2", apply=True)
        self.session(self.newest())
        self.finish_normally()

    def test_paused_recovery_continues_normally(self):
        self.stuck()
        self.tool("f2", apply=True)
        self.session(self.newest(), answering(10))
        self.refused("f2", "already sent")
        self.session(self.launch(final=True))
        self.finish_normally()

    def test_recovery_session_fails_then_f1(self):
        self.stuck()
        self.tool("f2", apply=True)
        self.fail_setup(self.newest())
        self.refused("f2", "already sent")
        self.tool("f1", apply=True)
        self.session(self.newest())
        self.finish_normally()

    def test_crash_after_the_roster_was_frozen(self):
        self.stuck()
        with patch.object(owner, "build", side_effect=KeyboardInterrupt):
            self.assertRaises(KeyboardInterrupt, self.tool, "f2", True)
        self.assertTrue((self.home/"roster.json").exists())
        self.tool("f2", apply=True)
        self.session(self.newest())
        self.finish_normally()

    def test_fewer_than_ten_pairs(self):
        def lane(root, model, gpu, job, phases, *args):
            return "paused" if job == "pair-70" or job == "pair-69" else training(root, model, gpu, job, phases)
        self.assertEqual(self.train(seconds=7200, lane=lane)["status"], "slow")
        self.refused("f2", "Not all ten")


class Checkout(unittest.TestCase):
    def test_another_code_version_is_refused(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)/"checkout"
            copy.mkdir()
            for path in HERE.iterdir():
                if path.suffix in (".py", ".json", ".txt"):
                    shutil.copyfile(path, copy/path.name)
            with (copy/"e13_stats.py").open("a") as stream:
                stream.write("\n# changed\n")
            result = subprocess.run(
                [sys.executable, "-B", HERE/"e13_recover.py", "f1", "--checkout", copy, "--owner", "name",
                 "--approve-plan", "0"*64, "--reason", "test"], capture_output=True, text=True,
                env=dict(os.environ, HOME=tmp, USERPROFILE=tmp))
            self.assertIn("Refused: --checkout is not the frozen E13 code", result.stderr)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["checkout"])


if __name__ == "__main__":
    unittest.main()

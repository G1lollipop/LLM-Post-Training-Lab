"""Random crashes and wrong answers at every step between claim, push, download and settlement.

CI runs a few seconds. For a long attack: E13_ATTACK_SECONDS=60 E13_ATTACK_SEED=1 python -m unittest test_e13_attack
"""
from collections import Counter
from datetime import timedelta
import os
from pathlib import Path
import random
import shutil
import sys
import time
import unittest
from unittest.mock import patch

import requests

import e13
import e13_kaggle as owner
import e13_session as worker
from e10_data import check, read
import test_e13_kaggle
from test_e13_kaggle import finished

STOPS = ("attempt limit", "review", "Quota", "quota", "Training complete")


class Attack(test_e13_kaggle.Runner):
    def runTest(self):
        rng = random.Random(int(os.environ.get("E13_ATTACK_SEED", 1)))
        seconds = float(os.environ.get("E13_ATTACK_SECONDS", 8))
        self.enterContext(patch.object(owner, "UNCLEAR_SECONDS", 0))
        self.enterContext(patch.object(e13, "selection", return_value={"rate": .001}))
        self.enterContext(patch.object(e13, "verify_training"))
        self.enterContext(patch.object(owner, "FILES", ["e13.py"]))    # Fewer files. The other tests pack all.
        self.enterContext(patch.object(time, "sleep"))
        self.enterContext(patch.object(e13, "manifest", return_value=e13.manifest()))    # The files do not change. Saves time.
        self.seen, end, trial = Counter(), time.time()+seconds, 0
        real = self.service.SaveKernel

        def save(request, body):
            """The one rule that must never break: no second start while earlier work is open."""
            self.assertNotIn(body["slug"], self.service.kernels)
            for ref, kernel in self.service.kernels.items():
                if "/e13-run-" in ref:
                    self.assertTrue((self.home/f"session-{ref[-4:]}/receipt.json").exists(), ref)
            return real(request, body)
        self.service.SaveKernel = save
        while time.time() < end or not trial:
            trial += 1
            self.fresh(f"attack-{trial}")
            self.service.used, self.owed, self.spent = timedelta(), 0., 0.
            for _ in range(12):
                if not self.step(rng):
                    break
            for folder in self.tmp.glob("kernel-*"):
                shutil.rmtree(folder)
            shutil.rmtree(self.home)
        print("Attack", trial, dict(self.seen), file=sys.__stderr__)
        self.assertTrue(self.seen["started"] and self.seen["crash"])
        if seconds > 30:
            for event in ("never started", "lost", "settled", "ready"):
                self.assertTrue(self.seen[event], event)

    def faulty(self, rng, action):
        """Run one owner command with at most a few random faults. Every end is allowed, only not a wrong state."""
        aim = "SaveKernel" if rng.random() < .5 else None
        left = [rng.randrange(1, 20) if not aim and rng.random() < .8 else 10**9, rng.randrange(1, 6) if rng.random() < .5 else 10**9]

        def http(method, stage):
            left[0] = 0 if method == aim and rng.random() < .5 else left[0]-1
            if left[0] != 0:
                return None
            self.seen["bad answer"] += 1
            left[0] = rng.choice((10**9, 3))
            kind = rng.randrange(6)
            if kind < 3:
                raise (requests.ConnectionError(), requests.Timeout(), KeyboardInterrupt())[kind]
            if method in ("File", "Upload"):
                return rng.choice(((500, {}), (200, b"cut")))
            return ((500, {}), self.service.denied("kernels"), (200, {}))[kind-3]

        def crash(function):
            def wrapped(path, target):
                left[1] -= 1
                if left[1] == 0:
                    self.seen["crash"] += 1
                    if rng.random() < .5:
                        function(path, target)
                    raise KeyboardInterrupt
                return function(path, target)
            return wrapped
        self.service.fault = http
        try:
            with patch.object(Path, "replace", crash(Path.replace)), patch.object(Path, "rename", crash(Path.rename)):
                action()
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, AssertionError):
                raise
            self.seen[type(error).__name__] += 1
        self.service.fault = lambda method, stage: None

    def simulate(self, rng, claim):
        """Kaggle runs the session: normal work, failures, killed processes, damaged or missing output."""
        def lane(root, model, gpu, job, phases, *args):
            finished(root, model, gpu, job, phases[:rng.randint(0, len(phases))])
            for phase in phases:
                for old in (root/job/phase).glob("state-*.pt"):
                    step = int(old.stem[6:])+1
                    old.rename(old.with_name(f"state-{step:03}.pt"))
                if not (root/job/phase).exists():
                    (root/job/phase).mkdir()
                    (root/job/phase/"state-001.pt").touch()
            end = rng.random()
            if end < .03:
                raise SystemExit
            if end < .06:
                raise OSError
            return "failed" if end < .1 else "memory" if end < .12 else "paused" if end < .2 else "done"

        def verify(folder, ticket, plan):
            check(rng.random() > .02, "Initial samples or rewards differ")

        def install(*args):
            check(rng.random() > .05, "Packages failed")
            return "python"
        with patch.object(worker, "run_lane", lane), patch.object(e13, "verify_training", verify):
            state = self.run_kernel(claim, install=install, seconds=rng.uniform(1, 60))
        hours = state["hours"]
        if rng.random() < .1:
            del self.service.kernels[claim["id"]]["output"]
            self.service.kernels[claim["id"]]["status"] = "ERROR"
        self.spent += hours
        self.owed += hours
        if rng.random() < .6:                      # Otherwise Kaggle posts the hours later.
            self.post()

    def post(self):
        self.service.used += timedelta(hours=self.owed)
        self.owed = 0.

    def step(self, rng):
        actions = dict(launch=self.launch, settle=self.settle, lost=lambda: self.settle(True),
                       close=lambda: owner.never_started(self.api, self.home))
        for _ in range(rng.randint(1, 3)):
            folder = self.open_session()
            fitting = ("launch" if not folder else
                       "settle" if read(folder/"claim.json")["id"] in self.service.kernels else "close")
            self.faulty(rng, actions[fitting if rng.random() < .8 else rng.choice(list(actions))])
            for claim in self.waiting():
                if self.open_session():            # Before any quota is posted, only Kaggle's answers can prevent it.
                    self.assertRaises(ValueError, owner.never_started, self.api, self.home)
                if rng.random() < .5:
                    self.simulate(rng, claim)
                    self.seen["started"] += 1
        # Without faults, exactly one way out must always work.
        for claim in self.waiting():
            self.simulate(rng, claim)
            self.seen["started"] += 1
        self.post()
        folder = self.open_session()
        if folder:
            name = read(folder/"claim.json")["id"]
            kernel = self.service.kernels.get(name)
            if kernel is None:
                self.assertRaisesRegex(ValueError, "never-started", self.settle)
                owner.never_started(self.api, self.home)
                self.seen["never started"] += 1
            else:
                self.assertRaises(ValueError, owner.never_started, self.api, self.home)
                lost = "output" not in kernel and not (folder/"output").exists()
                self.settle(lost)
                self.seen["lost" if lost else "settled"] += 1
        record = owner.history(self.home)
        self.assertGreaterEqual(record["used"]+1e-3, self.spent)
        for ref in self.service.kernels:
            if "/e13-run-" in ref:
                self.assertFalse((self.home/f"session-{ref[-4:]}/never-started.json").exists())
        try:
            self.launch()
        except ValueError as error:
            self.assertTrue(any(s in str(error) for s in STOPS), str(error))
            self.seen["ready" if record["status"] == "ready" else "stopped"] += 1
            return False
        return True

    def open_session(self):
        for folder in sorted(self.home.glob("session-*"))[-1:]:
            if not any((folder/n).exists() for n in ("receipt.json", "never-started.json")):
                return folder

    def waiting(self):
        """Submitted sessions that have not run, with the claim that the script itself carries."""
        found = [ref for ref, k in self.service.kernels.items() if "/e13-run-" in ref and k["status"] == "QUEUED"]
        self.assertLessEqual(len(found), 1)
        return [read(self.home/f"session-{ref[-4:]}/claim.json") for ref in found]


def load_tests(loader, tests, pattern):
    return unittest.TestSuite([Attack()])          # Not the inherited tests again.


if __name__ == "__main__":
    unittest.main()

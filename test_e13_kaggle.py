"""Private Kaggle runner tests with synthetic files. The real client runs against kaggle_stub.py, without network."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import io
from itertools import product
import json
import lzma
import os
import random
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from contextlib import redirect_stdout
import unittest
from unittest.mock import Mock, patch
import zipfile

import requests

import e13
import e13_kaggle as owner
import e13_session as worker
from e10_data import check, checksum, freeze, read
import kaggle_stub

OLD = {"method": "old"}


def finished(root, model, gpu, job, phases, *args):
    """A lane that finishes at once and leaves what the time estimate counts."""
    for phase in phases:
        folder = root/job/phase
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"result").write_text(phase)
    return "done"


class Runner(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(e13, "practice", side_effect=lambda plan, seed: str(seed).encode()))
        self.enterContext(patch.object(e13, "verify_tasks"))
        self.runtime = dict(driver="same", cuda="test", gpu=worker.PLATFORM["gpu_name"],
                            gpu_memory=worker.PLATFORM["gpu_memory_bytes"], platform=worker.PLATFORM,
                            model=e13.PROBE["models"]["2b"])
        self.enterContext(patch.object(worker, "fingerprint", return_value=self.runtime))
        for name in ("blobs", "user"):
            (self.tmp/name).mkdir()
        self.service = kaggle_stub.Service("name", self.tmp/"blobs")
        self.api = kaggle_stub.connect(self, self.service, self.tmp/"user")
        self.digest = owner.pack_data(self.tmp)
        owner.publish(self.api, self.tmp, "name", self.digest)
        owner.check_data(self.api, self.tmp)
        self.fresh("owner")

    def fresh(self, name):
        self.home = self.tmp/name
        self.home.mkdir()
        for ref in [r for r in self.service.kernels if "/e13-" in r]:
            del self.service.kernels[ref]

    def launch(self, **options):
        owner.launch(self.api, self.home, "name", OLD, **options)
        return read(sorted(self.home.glob("session-*"))[-1]/"claim.json")

    def settle(self, lost=False):
        owner.settle(self.api, self.home, lost)
        return owner.history(self.home)

    def end(self, claim, status="COMPLETE", output=None):
        self.service.kernels[claim["id"]].update(status=status, **(dict(output=output) if output else {}))

    def run_kernel(self, claim, died=None, install=None, seconds=10):
        """Run the submitted script itself. Only the package installation and the process start are replaced."""
        box = self.tmp/f"kernel-{len(list(self.tmp.glob('kernel-*')))}"
        scratch, mounted, out = box/"tmp", box/"input", box/"working"
        for folder in (scratch, mounted, out):
            folder.mkdir(parents=True)
        body = self.service.kernels[claim["id"]]["body"]
        for i, name in enumerate(body.get("kernelDataSources", [])):
            shutil.copytree(self.service.kernels[name]["output"], mounted/str(i))
        for name in body.get("datasetDataSources", []):
            (mounted/"data").mkdir()
            for file, path in self.service.datasets[name]["files"].items():
                shutil.copyfile(path, mounted/"data"/file)

        def start(args, **options):
            _, _, action, target, began, *previous = args
            with patch.object(worker, "HERE", scratch):
                saved = read(scratch/"claim.json")
                if action == "rescue":
                    worker.rescue(saved, target, scratch, float(began))
                else:
                    try:
                        worker.session(saved, target, scratch, None, float(began), *previous)
                    except SystemExit:             # Stands for a killed process.
                        pass
        code = dict(__name__="kernel")
        exec(compile(body["text"], "kernel.py", "exec"), code)
        code.update(INPUT=mounted, OUT=out, install=install or (lambda *args: "python"), subprocess=Mock(run=start, TimeoutExpired=TimeoutError))
        code["main"](scratch, time.time()-seconds)
        self.end(claim, output=out)
        return read(out/"session.json")

    def test_swap_and_download(self):
        visits = {}

        def lane(root, model, gpu, job, phases, *args):
            if job.startswith("pair-"):
                visits.setdefault(job, []).append(gpu)
                marker = root/job/"warmup"/"state-001.pt"
                if marker.exists():
                    self.assertEqual(marker.read_bytes(), b"first")
                elif job in ("pair-61", "pair-62"):
                    marker.parent.mkdir()
                    marker.write_bytes(b"first")
                    return "paused"
            return "done"

        with patch.object(e13, "verify_training"), patch.object(e13, "selection", return_value={"rate":.001}), \
                patch.object(worker, "run_lane", lane):
            first = self.launch()
            self.assertRaisesRegex(ValueError, "Unsettled", self.launch)
            self.assertRaisesRegex(ValueError, "active", self.settle, True)
            state = self.run_kernel(first)
            self.assertEqual((state["status"], state["errors"]), ("paused", []))
            out = self.service.kernels[first["id"]]["output"]
            self.assertEqual({p.name for p in out.iterdir()}, {"session.json", "open.pack"} | {f"job-{j}.pack" for j in state["done"]})
            for name in ("session.json", "job-tune-1.pack"):
                hidden = (out/name).rename(self.tmp/"hidden")
                self.assertRaises(ValueError, self.settle)
                shutil.rmtree(self.home/"session-0001/download", ignore_errors=True)    # It keeps good files.
                hidden.rename(out/name)
            good = (out/"open.pack").read_bytes()
            (out/"open.pack").write_bytes(good[:-1]+b"x")
            self.assertRaisesRegex(ValueError, "damaged", self.settle)
            self.assertRaises(ValueError, self.launch)
            (out/"open.pack").write_bytes(good)
            self.settle()
            self.assertEqual({p.name for p in (self.home/"session-0001/output").iterdir()}, {"session.json", "runs", "e13-run-0001.log"})
            second = self.launch()
            with patch.object(worker, "fingerprint", return_value={"driver":"changed"}):
                changed = self.run_kernel(second)
            self.assertTrue(changed["setup"])
            self.assertIn("fingerprint.json differs", changed["errors"][0]["message"])
            state = self.run_kernel(second)
            self.assertEqual(state["status"], "ready")
            self.assertEqual(visits["pair-61"], [1, 0])
            self.assertEqual(visits["pair-62"], [0, 1])
            self.assertLessEqual(len(list(self.service.kernels[second["id"]]["output"].iterdir())), owner.OUTPUT_FILES)
            self.assertEqual(self.settle()["status"], "ready")

    def test_failed_check_keeps_the_partner(self):
        def verify(folder, ticket, plan):
            check(ticket["job"] != "pair-62", "Initial samples or rewards differ")

        with patch.object(e13, "verify_training", verify), patch.object(e13, "selection", return_value={"rate":.001}), \
                patch.object(worker, "run_lane", finished):
            for attempt in (1, 2):
                state = self.run_kernel(self.launch())
                self.assertEqual((state["status"], state["failed"]), ("failed", ["pair-62"]))
                self.assertEqual(list(state["done"]), ["start", "tune-1", "tune-2", "tune-3", "pair-61"])
                error, = state["errors"]
                self.assertEqual((error["job"], error["message"]), ("pair-62", "Initial samples or rewards differ"))
                record = self.settle()
                self.assertEqual((record["done"], record["failures"]), (state["done"], {"pair-62": attempt}))
                self.assertLess(record["used"], .1)
            self.assertRaisesRegex(ValueError, "attempt limit", self.launch)

    def test_crashes_still_write_a_session(self):
        def dies(root, model, gpu, job, *args):
            if job == "tune-2":
                raise SystemExit
            return finished(root, model, gpu, job, *args)

        def breaks(root, model, gpu, job, *args):
            if job == "tune-2":
                raise OSError("reward 1.0")
            return finished(root, model, gpu, job, *args)

        def no_network(*args):
            raise RuntimeError("Packages failed with code 1")

        with patch.object(e13, "verify_training"), patch.object(e13, "selection", return_value={"rate":.001}):
            for i, (lane, cause) in enumerate(((dies, "Session process died"), (breaks, "OSError"))):
                self.fresh(f"crash-{i}")
                with patch.object(worker, "run_lane", lane):
                    state = self.run_kernel(self.launch())
                self.assertEqual((state["status"], state["failed"], list(state["done"])), ("failed", ["tune-2"], ["start", "tune-1"]))
                self.assertEqual(state["errors"][0]["type"], cause)
                self.assertNotIn("reward", json.dumps(state["errors"]))
                self.assertIn("tune-2", [job for _, job, _ in state["lanes"]])
                self.assertEqual(self.settle()["done"], state["done"])
            before = owner.history(self.home)
            state = self.run_kernel(self.launch(), install=no_network)
            self.assertIn("Packages failed", state["errors"][0]["message"])
            after = self.settle()
            self.assertEqual((after["parent"], after["done"]), (before["parent"], before["done"]))
            self.assertEqual(after["failures"], {"tune-2": 2})

    def test_moved_arm(self):
        def write(places, right):
            folder = self.tmp/f"moved-{len(list(self.tmp.glob('moved-*')))}"
            for arm, place, text in zip(e13.ARMS, places, ("SELECT 1", right)):
                (folder/arm).mkdir(parents=True)
                row = dict(id="q", samples=[dict(text=text), dict(text="same")])
                (folder/arm/"rollout-001.jsonl").write_text(json.dumps(row)+"\n")
                if place:
                    freeze(folder/arm/"placement.json", dict(session=place[0], gpu=place[1]))
            return folder
        for places in ([(1, 0), (1, 0)], [None, (1, 0)]):
            self.assertRaisesRegex(ValueError, "Initial samples", e13.moved_rollouts, write(places, "SELECT 2"))
        for places in ([(1, 0), (1, 1)], [(1, 0), (2, 0)]):
            record = e13.moved_rollouts(write(places, "SELECT 2"))
            self.assertEqual((record["answers"], record["different"]), (2, 1))
        folder = self.tmp/"arm"
        with patch.dict(os.environ, E13_SESSION="3", CUDA_VISIBLE_DEVICES="1"):
            folder.mkdir()
            (folder/"first_tokens.json").write_text("{}")
            worker.place(folder)
            self.assertFalse((folder/"first_tokens.json").exists())
            self.assertEqual(read(folder/"placement.json"), dict(session=3, gpu=1))
            (folder/"state-001.pt").touch()
            os.environ["E13_SESSION"] = "4"
            worker.place(folder)
            self.assertEqual(read(folder/"placement.json")["session"], 3)

    def test_first_rollouts_of_both_arms(self):
        """The whole check of a finished job: only the samples may differ, and only on another T4 or in another session."""
        plan = dict(worker.PLAN, online=dict(worker.PLAN["online"], updates=1))

        def build(job, gpus=(0, 1), texts=("SELECT 1", "SELECT 2"), change=None):
            root = self.tmp/f"check-{len(list(self.tmp.glob('check-*')))}"
            folder = root/job
            kind = job.split("-")[0]
            ticket = dict(job=job, kind=kind, seed=60, rate=1e-5, method="old", payload="p")
            start = (root/"start" if kind == "tune" else folder)/"warmup/adapter/adapter_model.safetensors"
            start.parent.mkdir(parents=True)
            start.write_bytes(b"start")
            folder.mkdir(exist_ok=True)
            tasks = [dict(id=f"q{i}") for i in range(8)]
            freeze(folder/"tasks.json", dict(sets={"online:60": tasks, "dev_new": [], "dev_seen": []}))
            for arm, gpu, text in zip(e13.ARMS, gpus, texts):
                base = folder/arm
                (base/"adapter").mkdir(parents=True)
                recipe = e13.recipe_for(plan, ticket, arm)
                settings = dict(phase=arm, seed=60, recipe=recipe, update=e13.update_settings(arm, recipe), model_sha256="m",
                                order_sha256=e13.order_hash([t["id"] for t in tasks]), start_sha256=checksum(start))
                if arm == "positive":
                    settings.update(change or {})
                freeze(base/"settings.json", settings)
                (base/"adapter/adapter_model.safetensors").write_bytes(b"weights")
                freeze(base/"adapter/progress.json", dict(settings=settings, updates=1,
                       adapter_sha256=checksum(base/"adapter/adapter_model.safetensors")))
                (base/"rollout-001.jsonl").write_text(json.dumps(dict(id="q0", samples=[dict(text=text)]))+"\n")
                freeze(base/"first_tokens.json", dict(sha256=text))
                freeze(base/"metrics.json", dict(steps=[dict(step=1, sha256=checksum(base/"rollout-001.jsonl"))]))
                (base/"state-001.pt").write_bytes(b"state")
                freeze(base/"state-001.sha256", checksum(base/"state-001.pt"))
                freeze(base/"placement.json", dict(session=1, gpu=gpu))
            return folder, ticket, plan

        with patch.object(e13, "checked_summary"), patch.object(e13, "phases", return_value=e13.ARMS):
            for job in ("tune-1", "pair-61"):
                case = build(job)
                e13.verify_training(*case)
                e13.verify_training(*case)         # The owner repeats the check on the same files.
                self.assertEqual(read(case[0]/"first_rollout.json")["different"], 1)
                case = build(job, texts=("SELECT 1",)*2)
                e13.verify_training(*case)
                self.assertFalse((case[0]/"first_rollout.json").exists())
                self.assertRaisesRegex(ValueError, "Initial samples", e13.verify_training, *build(job, gpus=(0, 0)))
                for change, message in ((dict(start_sha256="x"), "Wrong start"), (dict(seed=61), "settings"),
                                        (dict(order_sha256="x"), "settings"), (dict(model_sha256="x"), "different settings")):
                    self.assertRaisesRegex(ValueError, message, e13.verify_training, *build(job, change=change))

    def test_error_causes_have_no_content(self):
        cause = self.tmp/"cause.json"
        for error, code, message in ((ValueError("answer SELECT 1"), 1, None), (MemoryError(), 76, None)):
            with patch.dict(os.environ, E13_CAUSE=str(cause)), patch.object(e13, "run_phase", side_effect=error):
                with self.assertRaises(SystemExit) as stop:
                    worker.phase(self.tmp, None, "warmup")
            self.assertEqual((stop.exception.code, read(cause)["message"]), (code, message))
            self.assertNotIn("SELECT", cause.read_text())
        self.assertTrue(any("e13_session.py" in at for at in read(cause)["at"]))

        def process(args, env, **options):
            Path(env["E13_CAUSE"]).write_text('{"type":"ValueError"}')
            return Mock(returncode=1)
        with patch.object(worker.subprocess, "run", process):
            self.assertEqual(worker.run_lane(self.tmp/"runs", "m", 1, "final", ["pair-61/grpo"], time.time()+9, time.time()+9), "failed")
        saved, = (self.tmp/"errors").glob("*.json")
        self.assertEqual(read(saved), dict(job="final/pair-61/grpo", type="ValueError", code=1))

    def test_full_output_folder_pauses(self):
        with patch.object(worker, "OUTPUT_BYTES", 1), patch.object(worker, "run_lane") as lane:
            state = self.run_kernel(self.launch())
        lane.assert_not_called()
        self.assertEqual((state["status"], state["errors"][0]["type"]), ("paused", "Output folder nearly full"))
        self.assertEqual(self.settle()["status"], "slow")

    def test_missing_kernel_needs_proof(self):
        name = "name/e13-run-0001"
        self.assertTrue(owner.absent(self.api, name, "name"))
        self.assertRaisesRegex(ValueError, "earlier session", owner.absent, self.api, name, "name", ["name/e13-restart-0002"])
        self.assertRaisesRegex(ValueError, "signed-in account", owner.absent, self.api, name, "other")
        self.service.kernels.update({f"name/k{i:05}": dict(status="COMPLETE", version=1) for i in range(150)})
        self.service.kernels[name] = dict(status="COMPLETE", version=1)
        self.service.fault = lambda method, stage: self.service.denied("kernels") if method == "GetKernelSessionStatus" else None
        self.assertRaisesRegex(ValueError, "Sign in", owner.absent, self.api, name, "name")

        def only_new(method, stage):
            if method == "GetKernelSessionStatus" and self.service.requests.count(method) == start+1:
                return self.service.denied("kernels")
        start = self.service.requests.count("GetKernelSessionStatus")
        self.service.fault = only_new
        self.assertFalse(owner.absent(self.api, name, "name"))    # Found on the second page of the list.
        self.service.fault = lambda method, stage: None
        self.service.login = False
        self.assertRaises((ValueError, requests.HTTPError), self.launch)
        self.service.login = True
        self.service.kernels = {}
        self.assertRaisesRegex(ValueError, "No own kernel", self.launch)
        for code in (401, 500):
            self.service.fault = lambda method, stage: (code, {}) if method == "GetKernelSessionStatus" else None
            self.assertRaisesRegex(ValueError, "did not say", self.launch)
        self.assertEqual(self.service.pushes, 0)
        self.assertFalse(list(self.home.glob("session-*")))

    def failing_push(self, stage, result):
        def fault(method, when):
            if method == "SaveKernel" and when == stage:
                if isinstance(result, BaseException):
                    raise result
                return result
        self.service.fault = fault
        self.assertRaises((ValueError, KeyboardInterrupt), self.launch)
        self.service.fault = lambda method, when: None

    def test_never_started(self):
        close = lambda: owner.never_started(self.api, self.home)
        refusals = ((400, {}), (403, {}), (200, dict(error="Maximum weekly GPU quota")))
        for i, result in enumerate((*refusals, requests.ConnectionError(), requests.Timeout(), (500, {}), KeyboardInterrupt())):
            self.fresh(f"push-{i}")
            self.failing_push("before", result)
            self.assertRaisesRegex(ValueError, "never-started", self.launch)
            self.assertRaisesRegex(ValueError, "never-started", self.settle)
            self.assertRaisesRegex(ValueError, "never-started", self.settle, True)
            if i >= len(refusals):
                self.assertRaisesRegex(ValueError, "one hour", close)
            with patch.object(owner, "UNCLEAR_SECONDS", 0):
                close()
                record = owner.history(self.home)
                self.assertEqual((record["used"], record["failures"], record["done"]), (0, {}, {}))
                self.assertRaisesRegex(ValueError, "already closed", close)
                self.assertRaisesRegex(ValueError, "Already settled", self.settle)
                second = self.launch()
            self.assertEqual(second["id"], "name/e13-run-0002")
        # The answer was lost, but the kernel exists.
        self.fresh("exists")
        self.failing_push("after", requests.Timeout())
        with patch.object(owner, "UNCLEAR_SECONDS", 0):
            self.assertRaisesRegex(ValueError, "exists on Kaggle", close)
        self.assertRaisesRegex(ValueError, "Unsettled", self.launch)

    def test_never_started_stays_locked_when_unclear(self):
        close = lambda: owner.never_started(self.api, self.home)
        self.failing_push("before", (400, {}))
        self.service.used = timedelta(hours=.2)
        self.assertRaisesRegex(ValueError, "Quota was used", close)
        self.service.used = timedelta()
        self.service.reserved = timedelta(hours=1)
        self.assertRaisesRegex(ValueError, "holds quota", close)
        self.service.reserved = timedelta()
        self.service.login = False
        self.assertRaises((ValueError, requests.HTTPError), close)
        self.service.login = True
        self.assertFalse((self.home/"session-0001/never-started.json").exists())
        close()
        proof = self.home/"session-0001/never-started.json"
        text = proof.read_text()
        for change in (dict(kernels=[]), dict(absent="name/other"), dict(push=dict(version=1, refused=True))):
            proof.write_text(json.dumps({**json.loads(text), **change}))
            self.assertRaises(ValueError, self.launch)
        proof.write_text(text)
        # A push that shows up after all stops everything.
        self.service.kernels["name/e13-run-0001"] = dict(status="RUNNING", version=1)
        self.assertRaisesRegex(ValueError, "exists now", self.launch)
        self.assertEqual(self.service.pushes, 0)

    def test_refused_inputs(self):
        with patch.object(e13, "verify_training"), patch.object(worker, "run_lane", lambda r, m, g, j, *a: "paused" if j != "start" else "done"):
            self.run_kernel(self.launch())
            self.settle()
            parent = self.service.kernels.pop("name/e13-run-0001")

            def hide(method, stage):
                if method == "SaveKernel":
                    self.service.kernels.pop("name/e13-run-0001", None) if stage == "before" else \
                        self.service.kernels.update({"name/e13-run-0001": parent})
            self.service.kernels["name/e13-run-0001"] = parent
            self.service.fault = hide
            self.assertRaisesRegex(ValueError, "refused the inputs", self.launch)
            self.service.fault = lambda *args: None
            self.assertRaisesRegex(ValueError, "exists on Kaggle", owner.never_started, self.api, self.home)
            claim = read(self.home/"session-0002/claim.json")
            self.service.kernels[claim["id"]]["body"]["kernelDataSources"] = []
            state = self.run_kernel(claim)
            self.assertEqual(state["errors"][0]["message"], "Parent output missing")
            record = self.settle()
            self.assertEqual((record["parent"]["number"], record["status"]), (1, "failed"))

    def test_script_size(self):
        """Practice data must not change the size of the script. The real files have about 10.5 MB and 1.1 MB packed."""
        base = self.tmp/"large"
        noise = random.Random(1)
        with patch.object(e13, "practice", side_effect=lambda plan, seed: noise.randbytes(1_100_000)):
            self.assertRaises(ValueError, owner.publish, self.api, base, "name", owner.pack_data(base)[:-1]+"x")
            digest = owner.pack_data(base)
        owner.publish(self.api, base, "name", digest)
        owner.publish(self.api, base, "name", digest)
        self.assertEqual(self.service.requests.count("CreateDataset"), 2)
        owner.check_data(self.api, base)
        self.assertEqual({d["private"] for d in self.service.datasets.values()}, {True})
        self.home = base/"owner"
        self.home.mkdir()
        self.launch()
        script = self.service.kernels["name/e13-run-0001"]["body"]["text"]
        self.assertLess(len(script), 400_000)
        ref = read(base/"dataset.json")["ref"]
        self.assertEqual(self.service.kernels["name/e13-run-0001"]["body"]["datasetDataSources"], [ref])
        # 972 final questions of realistic length, with random words.
        words = lambda: " ".join(noise.choice(names) for _ in range(150))
        names = ["".join(noise.choices("abcdefghijklmnop", k=7)) for _ in range(2000)]
        prompts = self.tmp/"final.json"
        freeze(prompts, [dict(id=str(i), messages=[dict(role="user", content=words())]) for i in range(972)])
        claim = dict(read(self.home/"session-0001/claim.json"), roster=[61, 62], payloads=dict(final=checksum(prompts)),
                     data=dict(read(base/"dataset.json"), files={}))
        owner.build(self.tmp/"bundle", claim, dict(final=prompts))
        with patch.object(owner, "SCRIPT_BYTES", 100_000):
            self.assertRaisesRegex(ValueError, "Nothing was claimed", owner.build, self.tmp/"big", claim, dict(final=prompts))
            self.fresh("small")
            shutil.copyfile(base/"dataset.json", self.tmp/"other.json")
            pushes = self.service.pushes
            self.assertRaisesRegex(ValueError, "Nothing was claimed", self.launch)
            self.assertFalse(list(self.home.glob("session-*")))
            self.assertEqual(self.service.pushes, pushes)

    def test_dataset_must_match(self):
        ref = read(self.tmp/"dataset.json")["ref"]
        saved = self.service.datasets[ref]
        (self.tmp/"dataset.json").rename(self.tmp/"kept.json")
        for change, message in ((dict(version=2), "another version"), (dict(private=False), "private"),
                                (dict(files={"e13-60.pack": saved["files"]["e13-60.pack"]}), "Wrong files"),
                                (dict(files={n: saved["files"]["e13-60.pack"] for n in saved["files"]}), "differs")):
            self.service.datasets[ref] = {**saved, **change}
            self.assertRaisesRegex(ValueError, message, owner.check_data, self.api, self.tmp)
        self.assertRaises(FileNotFoundError, self.launch)
        self.service.datasets[ref] = saved
        owner.check_data(self.api, self.tmp)
        claim = self.launch()
        self.service.datasets[ref] = {**saved, "files": {n: saved["files"]["e13-60.pack"] for n in saved["files"]}}
        state = self.run_kernel(claim)
        self.assertEqual(state["errors"][0]["message"], "Practice dataset missing or changed")
        self.assertRaisesRegex(ValueError, "exact dataset hash", owner.publish, self.api, self.tmp, "name", None)

    def test_mistyped_owner_does_not_stick(self):
        base = self.tmp/"typo"
        digest = owner.pack_data(base)
        for typo in ("nmae", "Name"):
            self.assertRaisesRegex(ValueError, "signed-in account name", owner.publish, self.api, base, typo, digest)
            self.assertRaisesRegex(ValueError, "signed-in account name", owner.launch, self.api, self.home, typo, OLD)
        self.assertFalse((base/"dataset/request.json").exists() or (self.home/"identity.json").exists())
        owner.publish(self.api, base, "name", digest)
        owner.check_data(self.api, base)
        self.launch()

    def test_client_version(self):
        from importlib.metadata import version
        self.assertEqual({n: version(n) for n in owner.CLIENT}, owner.CLIENT)
        with patch.dict(owner.CLIENT, kaggle="9"):
            self.assertRaisesRegex(ValueError, "requirements-kaggle", owner.client)

    def test_lost_and_limits(self):
        self.service.used = timedelta(hours=29)
        self.assertRaises(ValueError, self.launch)
        self.assertEqual(self.service.pushes, 0)
        self.service.used = timedelta()
        for _ in range(2):
            self.end(self.launch(), "ERROR")
            self.settle(lost=True)
        record = owner.history(self.home)
        self.assertEqual(record["used"], 23.)
        self.assertEqual(record["failures"], {"start":2})
        self.assertRaisesRegex(ValueError, "attempt limit", self.launch)
        self.assertTrue(worker.slow("old", 2., 1.))
        self.assertFalse(worker.slow("fast", 1., 1.))

    def test_choose(self):
        self.assertEqual(owner.choose(None, None, True), {"method":"old"})
        self.assertRaisesRegex(ValueError, "Give both", owner.choose, None, None)
        self.assertRaisesRegex(ValueError, "Give both", owner.choose, self.tmp, None)
        self.assertRaisesRegex(ValueError, "Give both", owner.choose, None, self.tmp/"script.py")
        self.assertRaisesRegex(ValueError, "Use either", owner.choose, self.tmp, None, True)
        script = self.tmp/"script.py"
        script.write_text("BUNDLE = 'not the approved script'")
        self.assertRaisesRegex(ValueError, "Nothing was chosen", owner.choose, self.tmp/"typo", script)
        for name in owner.RAW[:-1]:
            (self.tmp/name).write_text("{}")
        self.assertRaisesRegex(ValueError, "part_b", owner.choose, self.tmp, script)
        (self.tmp/owner.RAW[-1]).write_text("{}")
        self.assertRaisesRegex(ValueError, "Different speed_test", owner.choose, self.tmp, script)
        with patch.object(owner, "evidence", side_effect=owner.NotPassed("part_a did not pass")):
            self.assertEqual(owner.choose(self.tmp, script), {"method":"old"})
        with patch.object(owner, "HOME", self.tmp/"base"), patch.object(sys, "argv", ["e13_kaggle.py", "choose", "--check", str(self.tmp)]):
            self.assertRaises(ValueError, owner.main)
            self.assertFalse(list((self.tmp/"base").rglob("e13_update.json")))

    def test_delayed_quota_and_refresh(self):
        self.service.used = timedelta(hours=28)
        self.end(self.launch(), "ERROR")
        self.settle(lost=True)
        self.assertEqual(owner.history(self.home)["quota"]["available"], 0)
        self.assertRaisesRegex(ValueError, "Quota", self.launch)
        self.assertEqual(self.service.pushes, 1)
        self.service.used = timedelta(hours=29)
        self.assertRaisesRegex(ValueError, "Quota", self.launch)
        self.service.refresh += timedelta(days=7)
        self.assertRaisesRegex(ValueError, "reset", self.launch)
        previous = dict(refresh=10, seen=3, left=12, available=9)
        self.assertEqual(owner.available(previous, dict(refresh=10, seen=5, left=11)), 9)
        self.assertEqual(owner.available(previous, dict(refresh=10, seen=6, left=8)), 8)
        self.assertEqual(owner.available(previous, dict(refresh=20, seen=12, left=30)), 30)

    def checkpoint(self, start, end, steps, hours=.02):
        self.service.used = timedelta(hours=30-start)
        claim = self.launch()
        self.service.used = timedelta(hours=30-end)
        path = self.tmp/f"output-{self.service.pushes}"
        root = self.tmp/f"root-{self.service.pushes}"
        path.mkdir()
        root.mkdir()
        freeze(root/"fingerprint.json", dict(sources=claim["sources"], update=claim["update"], runtime=self.runtime))
        freeze(root/"inputs.json", claim["payloads"])
        freeze(root/"e13_update.json", claim["update"])
        if steps:
            warm = root/"start/warmup"
            warm.mkdir(parents=True)
            (warm/f"state-{steps:03}.pt").write_bytes(b"checkpoint")
        self.write_session(path, root, dict(number=claim["number"], claim=e13.task_hash(claim), done={}, hours=hours,
                                            status="paused" if steps else "failed", failed=[] if steps else ["start"]))
        self.end(claim, output=path)
        return self.settle()

    def write_session(self, path, root, state):
        """Like worker.close, but with chosen values."""
        worker.pack(path/"open.pack", root, worker.files(root))
        state = dict(dict(setup=False, errors=[], lanes=[]), **state, files=worker.files(root),
                     archives={"open.pack": checksum(path/"open.pack")})
        (path/"session.json").write_text(json.dumps(state))

    def test_late_debit_replay(self):
        for i, (reported, posted, expected, status) in enumerate((
            (29.90, 29.90, .12, "slow"), (30, 29.90, .12, "slow"), (29.99, 29.90, .12, "slow"),
            (30, 29.98, .04, "paused")
        )):
            self.fresh(f"case-{i}")
            self.checkpoint(30, reported, 0)
            record = self.checkpoint(posted, posted-.02, 16)
            self.assertEqual((record["used"], record["status"]), (expected, status))
            self.assertEqual(read(self.home/"session-0002/claim.json")["used"], round(expected-.02, 2))

    def test_gate_before_submission_and_no_progress(self):
        self.checkpoint(30, 30, 10, .01)
        self.service.used = timedelta(hours=.1)
        self.assertRaisesRegex(ValueError, "review", self.launch)
        record = owner.history(self.home)
        self.assertEqual((record["used"], record["status"]), (.1, "slow"))
        self.assertEqual(self.service.pushes, 1)
        self.fresh("same")
        self.assertEqual(self.checkpoint(30, 30, 10, .01)["status"], "paused")
        second = self.checkpoint(30, 30, 10, .01)
        self.assertFalse(worker.slow("old", second["used"], second["finished"]))
        self.assertEqual(second["status"], "slow")
        self.assertRaisesRegex(ValueError, "review", self.launch)
        self.assertEqual(self.service.pushes, 3)

    def test_debit_order_and_delay(self):
        # Three sessions. Each debit may become visible at any later reading, including
        # after another debit, the end of the last session, or the weekly refresh.
        for reset in (3, 4, 7, 99):
            for posts in product(range(1, 8), range(3, 8), range(5, 8)):
                record = dict(quota=None, used=0.)
                for at in range(8):
                    week = at >= reset
                    billed = sum(x for x, when in zip((.06, .03, .02), posts)
                                 if when <= at and (when >= reset) == week)
                    reading = dict(refresh=100 if week else reset, seen=at, left=30-billed)
                    record = owner.account(record, reading, .02 if at in (1, 3, 5) else 0.)
                self.assertEqual(record["used"], .11, (reset, posts))
                self.assertTrue(worker.slow("old", record["used"], .07))
                self.assertFalse(worker.slow("old", record["used"], .1))
                room = record["quota"]["available"]
                self.assertEqual(owner.stats.planned_stop("old", record["used"], room), 11)
                self.assertEqual(owner.stats.planned_stop("old", 40.4+record["used"], room), 0)
        # The first main reading inherits a rehearsal hold, never its plan charge.
        record = dict(quota=dict(refresh=10, seen=0, left=30, available=29.9), used=0.)
        record = owner.account(record, dict(refresh=10, seen=1, left=30))
        record = owner.account(record, dict(refresh=10, seen=2, left=29.88), .02)
        self.assertEqual(record["used"], .02)

    def test_missing_restart_and_edited_receipt(self):
        first = self.launch(rehearsal=True)
        source, root = self.tmp/"rehearsal", self.tmp/"runs"
        source.mkdir()
        root.mkdir()
        self.end(first, output=source)
        state = dict(number=1, claim=e13.task_hash(first), done={}, failed=[], status="complete", hours=.1)
        self.write_session(source, root, state)
        slot = self.home/"session-0001"
        self.assertRaisesRegex(ValueError, "Missing run", self.settle)
        self.assertFalse((slot/"receipt.json").exists())
        self.assertFalse((slot/"output").exists())
        folder = root/"restart"
        folder.mkdir()
        freeze(root/"fingerprint.json", dict(sources=first["sources"], update=first["update"], runtime=self.runtime))
        freeze(root/"inputs.json", first["payloads"])
        freeze(root/"e13_update.json", first["update"])
        seed = e13.PROBE["seed"]
        (root/"tasks.json").write_text(str(seed))
        freeze(root/"ticket.json", dict(seed=seed, payload=checksum(root/"tasks.json")))
        settings = dict(seed=seed, phase="warmup", recipe=dict(worker.PLAN["warmup"], updates=2, dtype="float32"))
        freeze(folder/"settings.json", settings)
        freeze(folder/"environment.json", {"driver":"same"})
        (folder/"state-001.pt").write_bytes(b"checkpoint")
        freeze(folder/"state-001.sha256", checksum(folder/"state-001.pt"))
        state.update(status="paused")
        self.write_session(source, root, state)
        self.settle()
        path = slot/"receipt.json"
        receipt = read(path)
        for change in (dict(status="complete"), dict(used=0)):
            path.write_text(json.dumps({**receipt, **change}))
            self.assertRaisesRegex(ValueError, "Receipt", owner.history, self.home)
        path.write_text(json.dumps(receipt))
        second = self.launch(rehearsal=True)
        source = self.tmp/"second"
        source.mkdir()
        self.end(second, output=source)
        shutil.copytree(folder, root/"control")
        for name in ("restart", "control"):
            sub = root/name
            (sub/"state-002.pt").write_bytes(b"checkpoint2")
            freeze(sub/"state-002.sha256", checksum(sub/"state-002.pt"))
            freeze(sub/"metrics.json", dict(steps=[{"step":1},{"step":2}]))
            adapter = sub/"adapter"
            adapter.mkdir()
            (adapter/"adapter_model.safetensors").write_bytes(b"weights")
            freeze(adapter/"progress.json", dict(settings=settings, updates=2,
                   adapter_sha256=checksum(adapter/"adapter_model.safetensors")))
        state.update(number=2, status="complete", claim=e13.task_hash(second))
        self.write_session(source, root, state)
        self.assertRaises(FileNotFoundError, self.settle)
        self.assertFalse((self.home/"session-0002/receipt.json").exists())
        freeze(root/"restart.json", dict(gpus=[0, 1], max_absolute_difference=0.))
        self.write_session(source, root, state)
        self.assertEqual(self.settle()["status"], "complete")

    def test_failed_rehearsal_can_repeat(self):
        with patch.object(worker, "rehearsal", side_effect=ValueError("secret")):
            for attempt in (1, 2):
                state = self.run_kernel(self.launch(rehearsal=True))
                self.assertEqual((state["status"], state["setup"], state["errors"][0]["message"]), ("failed", False, None))
                record = self.settle()
                self.assertEqual((record["parent"], record["failures"]), (None, {"restart": attempt}))
        self.assertRaisesRegex(ValueError, "attempt limit", self.launch, rehearsal=True)

    def test_fast_requires_retained_proof(self):
        forged = dict(method="fast", criteria=owner.PIN["criteria"], events="z"*64)
        self.assertRaises(FileNotFoundError, owner.launch, self.api, self.home, "name", forged, rehearsal=True)
        self.assertEqual(self.service.pushes, 0)

    def test_paused_final_reuses_parent(self):
        import e13_final
        done = {"pair-61":"a", "pair-62":"b", "pair-64":"d"}
        record = dict(done=done, status="paused", used=2, failures={}, number=0, quota=None, parent=None)
        with patch.object(owner, "history", return_value=record), patch.object(e13_final, "REGISTRY", self.tmp/"registry"), \
                patch.object(e13_final, "final_tasks", return_value=[]) as tasks, patch.object(owner, "build", wraps=owner.build) as build:
            first = self.launch(final=True, reduced=True)
            self.assertEqual(first["roster"], [61, 62])
            self.assertEqual(list(build.call_args.args[2]), ["final"])
            self.end(first)
            final = self.home/"session-0001/output/runs/final"
            final.mkdir(parents=True)
            shutil.copyfile(self.home/"inputs/final.json", final/"tasks.json")
            freeze(self.home/"session-0001/receipt.json", {})
            record.update(number=1, id=first["id"], parent=dict(number=1, id=first["id"]))
            second = self.launch(final=True, reduced=True)
            self.assertEqual(build.call_args.args[2], {})
            self.assertEqual(second["payloads"], first["payloads"])
            tasks.assert_called_once()

    def test_memory_and_layout(self):
        with patch.object(worker.subprocess, "run", return_value=Mock(returncode=76)) as run:
            self.assertEqual(worker.run_lane(self.tmp, "m", 1, "pair-62", ["warmup", "grpo"],
                                             time.time()+10, time.time()+20), "memory")
            run.assert_called_once()
        for i in range(3):
            lanes = worker.lanes(worker.PLAN, [f"tune-{i+1}"], 1)
            self.assertEqual(lanes[i % 2][0], 0)
            self.assertEqual(lanes[0][2], ["grpo", "dev-grpo"])
        self.assertEqual([len(phases) for _, _, phases in worker.lanes(worker.PLAN, ["final"], 0)], [15, 15])

    def test_frozen_gap(self):
        record = {"done": {"pair-61":"a", "pair-63":"c"}}
        self.assertRaises(ValueError, owner.freeze_roster, self.home, record, True)
        record["done"].update({"pair-62":"b", "pair-65":"e"})
        self.assertRaises(ValueError, owner.freeze_roster, self.home, record, False)
        self.assertEqual(owner.freeze_roster(self.home, record, True), [61, 62, 63])
        record["done"]["pair-64"] = "d"
        self.assertRaises(ValueError, owner.freeze_roster, self.home, record, True)

    def test_rehearsal_restore(self):
        import torch
        from night_worker import restore, save_state
        params = [torch.nn.Parameter(torch.ones(2))]
        opt = torch.optim.AdamW(params)
        params[0].sum().backward()
        opt.step()
        path = self.tmp/"state-001.pt"
        rng = torch.tensor([3, 4], dtype=torch.uint8)
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "get_rng_state", return_value=rng), patch.object(torch.cuda, "set_rng_state"):
            save_state(path, {}, [{"step":1}], params, opt)
            random.random()
            params[0].data.zero_()
            restore(path, {}, params, opt)
            worker.verify_restore(path, params, opt)
            params[0].data.zero_()
            self.assertRaisesRegex(ValueError, "weights", worker.verify_restore, path, params, opt)

    def test_second_scoring_refused(self):
        import e13_final
        roster = [61, 62]
        names = [n for n in e13.schedule(worker.PLAN) if n in ("start", "pair-61", "pair-62") or n.startswith("tune-")]
        seals = {n:"seal" for n in names}
        root = self.tmp/"runs"
        folder = root/"final"
        folder.mkdir(parents=True)
        choice = {"rate":.0001}
        freeze(root/worker.PLAN["tuning"]["selection_file"], choice)
        freeze(folder/"ticket.json", dict(sources=e13.manifest(), job="final", roster=roster, previous=seals,
                                          selection=e13.task_hash(choice)))
        (folder/"tasks.json").write_bytes(b"[]")
        with patch.object(e13_final, "REGISTRY", self.tmp/"registry"), patch.object(e13, "verify_seal"), \
                patch.object(e13, "selection", return_value=choice), patch.object(e13, "collect", return_value={}), \
                patch.object(e13_final, "final_tasks", return_value=[]) as tasks, patch.object(e13_final, "report", return_value={}):
            result = e13_final.finish(root, dict(seals, final="key"), roster=roster)
            self.assertTrue(result["departure_from_plan"])
            self.assertRaisesRegex(ValueError, "Already scored", e13_final.finish, root, dict(seals, final="key"), roster=roster)
            self.assertRaises(ValueError, e13_final.finish, root, dict(seals, final="other"), roster=roster)
            tasks.assert_called_once()

    def test_private_archive(self):
        prompts = self.tmp/"input"
        freeze(prompts, [{"id":"q", "messages":[{"role":"user", "content":"Question and schema"}]}])
        claim = dict(sources=e13.manifest(), id="owner/test", parent=None, roster=[61, 62], data=dict(ref="owner/data", files={}),
                     payloads={"final":checksum(prompts)})
        folder = self.tmp/"kernel"
        with patch.dict(os.environ, KAGGLE_API_TOKEN="credential-sentinel"):
            owner.build(folder, claim, {"final":prompts})
        meta = read(folder/"kernel-metadata.json")
        self.assertTrue(meta["is_private"])
        values = dict(__name__="kernel")
        exec((folder/meta["code_file"]).read_text(), values)
        blob = base64.b85decode(values["BUNDLE"])
        self.assertEqual(hashlib.sha256(blob).hexdigest(), values["DIGEST"])
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            self.assertEqual(set(z.namelist()), set(owner.FILES) | {"claim.json", "final.json"})
            self.assertFalse(set(z.namelist()) & {"sql_tasks.py", "sql_structures.py", "sql_mutations.py",
                                                 "e13_final.py", "kaggle.json"})
            self.assertEqual(z.read("final.json"), prompts.read_bytes())
            for name in z.namelist():
                self.assertNotIn(b"credential-sentinel", z.read(name))
                self.assertNotIn(b"SELECT secret_gold", z.read(name))
                self.assertNotIn(b"secret-database", z.read(name))
        prompts.write_text('[{"sql":"SELECT secret_gold","databases":["secret-database"]}]')
        self.assertRaises(ValueError, owner.build, self.tmp/"unsafe", claim, {"final":prompts})

"""Private Kaggle runner tests with synthetic files, a fake API and no network."""
import ast
import base64
from datetime import timedelta
import hashlib
import io
import json
import os
import random
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from contextlib import redirect_stdout
import unittest
from unittest.mock import Mock, patch
import zipfile

import e13
import e13_kaggle as owner
import e13_session as worker
from e10_data import checksum, freeze, read


class Runner(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.home = self.tmp/"owner"
        self.home.mkdir()
        self.api = Mock()
        self.api.quota_view.return_value.gpu_quota.total_time_allowed = timedelta(hours=30)
        self.api.quota_view.return_value.gpu_quota.time_used = timedelta()
        self.api.kernels_push.return_value.error = None
        self.statuses = {}

        def status(name):
            if name not in self.statuses:
                error = RuntimeError()
                error.response = Mock(status_code=404)
                raise error
            return Mock(status=self.statuses[name])
        self.api.kernels_status.side_effect = status
        self.enterContext(patch.object(e13, "practice", side_effect=lambda plan, seed: str(seed).encode()))
        self.enterContext(patch.object(e13, "verify_tasks"))
        self.enterContext(patch.object(worker, "fingerprint", return_value={"driver":"same"}))

    def launch(self, **options):
        owner.launch(self.api, self.home, "name", {"method":"old"}, **options)
        folder = sorted(self.home.glob("session-*"))[-1]
        claim = read(folder/"claim.json")
        self.statuses[claim["id"]] = "RUNNING"
        return claim

    def test_swap_and_download(self):
        with patch.object(owner, "build"), patch.object(worker, "HERE", self.home/"inputs"), \
                patch.object(e13, "verify_training"), patch.object(e13, "selection", return_value={"rate":.001}):
            first = self.launch()
            self.assertRaisesRegex(ValueError, "Unsettled", self.launch)
            self.assertRaises(ValueError, owner.settle, self.api, self.home, True)
            a, b = self.tmp/"a", self.tmp/"b"
            a.mkdir()
            b.mkdir()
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

            real = worker.execute
            def execute(*args):
                return real(*args, launch=lane)
            self.enterContext(patch.object(worker, "execute", execute))
            worker.session(first, a, None, time.time()-10)
            self.assertEqual(read(a/"session.json")["status"], "paused")
            self.statuses[first["id"]] = "COMPLETE"
            self.api.kernels_output.side_effect = lambda *args, **kw: None
            self.assertRaises(FileNotFoundError, owner.settle, self.api, self.home)

            def download(name, dest, **kw):
                shutil.copytree(a, dest)
                (Path(dest)/"runs/pair-61/tasks.json").write_bytes(b"bad")
            self.api.kernels_output.side_effect = download
            self.assertRaisesRegex(ValueError, "damaged", owner.settle, self.api, self.home)
            self.assertRaises(ValueError, self.launch)
            self.api.kernels_output.side_effect = lambda name, dest, **kw: shutil.copytree(a, dest)
            owner.settle(self.api, self.home)
            second = self.launch()
            self.assertRaisesRegex(ValueError, "Stale", worker.verify, a, "0"*64)
            with patch.object(worker, "fingerprint", return_value={"driver":"changed"}):
                self.assertRaises(ValueError, worker.session, second, self.tmp/"bad", None, time.time(), a)
            worker.session(second, b, None, time.time()-10, a)
            self.assertEqual(read(b/"session.json")["status"], "ready")
            self.assertEqual(visits["pair-61"], [1, 0])
            self.assertEqual(visits["pair-62"], [0, 1])
            self.assertFalse(read(b/"session.json")["failed"])
            self.statuses[second["id"]] = "COMPLETE"
            self.assertRaisesRegex(ValueError, "Wrong download", owner.settle, self.api, self.home)

    def test_lost_and_limits(self):
        with patch.object(owner, "build"):
            self.api.quota_view.return_value.gpu_quota.time_used = timedelta(hours=29)
            self.assertRaises(ValueError, self.launch)
            self.api.kernels_push.assert_not_called()
            self.api.quota_view.return_value.gpu_quota.time_used = timedelta()
            for _ in range(2):
                claim = self.launch()
                self.statuses[claim["id"]] = "ERROR"
                owner.settle(self.api, self.home, lost=True)
            record = owner.history(self.home)
            self.assertEqual(record["used"], 23.)
            self.assertEqual(record["failures"], {"start":2})
            self.assertRaisesRegex(ValueError, "attempt limit", self.launch)
        self.assertTrue(worker.slow("old", 2., 1.))
        self.assertFalse(worker.slow("fast", 1., 1.))
        self.assertEqual(owner.choose(None, None), {"method":"old"})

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
            tasks.assert_called_once()

    def test_private_archive(self):
        prompts = self.tmp/"input"
        freeze(prompts, [{"id":"q", "messages":[{"role":"user", "content":"Question and schema"}]}])
        claim = dict(sources=e13.manifest(), id="owner/test", parent=None, roster=[61, 62],
                     payloads={"final":checksum(prompts)})
        folder = self.tmp/"kernel"
        with patch.dict(os.environ, KAGGLE_API_TOKEN="credential-sentinel"):
            owner.build(folder, claim, {"final":prompts})
        meta = read(folder/"kernel-metadata.json")
        self.assertTrue(meta["is_private"])
        text = (folder/meta["code_file"]).read_text()
        code = ast.parse(text)
        values = {n.targets[0].id: ast.literal_eval(n.value) for n in code.body if isinstance(n, ast.Assign)}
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

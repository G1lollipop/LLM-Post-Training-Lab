"""Private Kaggle runner tests with synthetic files, a fake API and no network."""
import ast
import base64
from datetime import timedelta, datetime, timezone
import hashlib
import io
from itertools import product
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
        self.api.quota_view.return_value.quota_refresh_time = datetime.now(timezone.utc)+timedelta(days=3)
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
        self.runtime = dict(driver="same", cuda="test", gpu=worker.PLATFORM["gpu_name"],
                            gpu_memory=worker.PLATFORM["gpu_memory_bytes"], platform=worker.PLATFORM,
                            model=e13.PROBE["models"]["2b"])
        self.enterContext(patch.object(worker, "fingerprint", return_value=self.runtime))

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

    def test_delayed_quota_and_refresh(self):
        view = self.api.quota_view.return_value
        view.gpu_quota.time_used = timedelta(hours=28)
        with patch.object(owner, "build"):
            first = self.launch()
            self.statuses[first["id"]] = "ERROR"
            owner.settle(self.api, self.home, lost=True)
            self.assertEqual(owner.history(self.home)["quota"]["available"], 0)
            self.assertRaisesRegex(ValueError, "Quota", self.launch)
            self.api.kernels_push.assert_called_once()
            view.gpu_quota.time_used = timedelta(hours=29)
            self.assertRaisesRegex(ValueError, "Quota", self.launch)
            view.quota_refresh_time += timedelta(days=7)
            self.assertRaisesRegex(ValueError, "reset", self.launch)
        previous = dict(refresh=10, seen=3, left=12, available=9)
        self.assertEqual(owner.available(previous, dict(refresh=10, seen=5, left=11)), 9)
        self.assertEqual(owner.available(previous, dict(refresh=10, seen=6, left=8)), 8)
        self.assertEqual(owner.available(previous, dict(refresh=20, seen=12, left=30)), 30)

    def checkpoint(self, start, end, steps, hours=.02):
        quota = self.api.quota_view.return_value.gpu_quota
        quota.time_used = timedelta(hours=30-start)
        claim = self.launch()
        self.statuses[claim["id"]] = "COMPLETE"
        quota.time_used = timedelta(hours=30-end)

        def download(name, dest, **options):
            path = Path(dest)
            root = path/"runs"
            root.mkdir(parents=True)
            freeze(root/"fingerprint.json", dict(sources=claim["sources"], update=claim["update"], runtime=self.runtime))
            freeze(root/"inputs.json", claim["payloads"])
            freeze(root/"e13_update.json", claim["update"])
            if steps:
                warm = root/"start/warmup"
                warm.mkdir(parents=True)
                (warm/f"state-{steps:03}.pt").write_bytes(b"checkpoint")
            freeze(path/"session.json", dict(number=claim["number"], claim=e13.task_hash(claim), done={}, hours=hours,
                                          files=worker.files(root), status="paused" if steps else "failed",
                                          failed=[] if steps else ["start"]))
        self.api.kernels_output.side_effect = download
        owner.settle(self.api, self.home)
        return owner.history(self.home)

    def test_late_debit_replay(self):
        with patch.object(owner, "build"):
            for i, (reported, posted, expected, status) in enumerate((
                (29.90, 29.90, .12, "slow"), (30, 29.90, .12, "slow"), (29.99, 29.90, .12, "slow"),
                (30, 29.98, .04, "paused")
            )):
                self.home = self.tmp/f"case-{i}"
                self.home.mkdir()
                self.statuses.clear()
                self.checkpoint(30, reported, 0)
                record = self.checkpoint(posted, posted-.02, 16)
                self.assertEqual((record["used"], record["status"]), (expected, status))
                self.assertEqual(read(self.home/"session-0002/claim.json")["used"], round(expected-.02, 2))

    def test_gate_before_submission_and_no_progress(self):
        with patch.object(owner, "build"):
            self.checkpoint(30, 30, 10, .01)
            self.api.quota_view.return_value.gpu_quota.time_used = timedelta(hours=.1)
            self.assertRaisesRegex(ValueError, "review", self.launch)
            record = owner.history(self.home)
            self.assertEqual((record["used"], record["status"]), (.1, "slow"))
            self.api.kernels_push.assert_called_once()
            self.home = self.tmp/"same"
            self.home.mkdir()
            self.statuses.clear()
            self.assertEqual(self.checkpoint(30, 30, 10, .01)["status"], "paused")
            second = self.checkpoint(30, 30, 10, .01)
            self.assertFalse(worker.slow("old", second["used"], second["finished"]))
            self.assertEqual(second["status"], "slow")
            self.assertRaisesRegex(ValueError, "review", self.launch)
            self.assertEqual(self.api.kernels_push.call_count, 3)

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
        with patch.object(owner, "build"):
            first = self.launch(rehearsal=True)
            self.statuses[first["id"]] = "COMPLETE"
            source = self.tmp/"rehearsal"
            source.mkdir()
            self.api.kernels_output.side_effect = lambda name, dest, **kw: shutil.copytree(source, dest)
            state = dict(number=1, claim=e13.task_hash(first), done={}, failed=[], status="complete", files={}, hours=.1)
            freeze(source/"session.json", state)
            slot = self.home/"session-0001"
            self.assertRaisesRegex(ValueError, "Missing run", owner.settle, self.api, self.home)
            self.assertFalse((slot/"receipt.json").exists())
            self.assertFalse((slot/"output").exists())
            root = source/"runs"
            folder = root/"restart"
            folder.mkdir(parents=True)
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
            state.update(status="paused", files=worker.files(root))
            (source/"session.json").write_text(json.dumps(state))
            owner.settle(self.api, self.home)
            path = slot/"receipt.json"
            receipt = read(path)
            for change in (dict(status="complete"), dict(used=0)):
                path.write_text(json.dumps({**receipt, **change}))
                self.assertRaisesRegex(ValueError, "Receipt", owner.history, self.home)
            path.write_text(json.dumps(receipt))
            second = self.launch(rehearsal=True)
            self.statuses[second["id"]] = "COMPLETE"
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
            state.update(number=2, status="complete", claim=e13.task_hash(second), files=worker.files(root))
            (source/"session.json").write_text(json.dumps(state))
            self.assertRaises(FileNotFoundError, owner.settle, self.api, self.home)
            self.assertFalse((self.home/"session-0002/receipt.json").exists())
            freeze(root/"restart.json", dict(gpus=[0, 1], max_absolute_difference=0.))
            state.update(files=worker.files(root))
            (source/"session.json").write_text(json.dumps(state))
            owner.settle(self.api, self.home)
            self.assertEqual(owner.history(self.home)["status"], "complete")

    def test_fast_requires_retained_proof(self):
        forged = dict(method="fast", criteria=owner.PIN["criteria"], events="z"*64)
        self.assertRaises(FileNotFoundError, owner.launch, self.api, self.home, "name", forged, rehearsal=True)
        self.api.kernels_push.assert_not_called()
        script = self.tmp/"script.py"
        script.write_text("BUNDLE = 'not the approved script'")
        self.assertEqual(owner.choose(self.tmp, script), {"method":"old"})

    def test_paused_final_reuses_parent(self):
        import e13_final
        done = {"pair-61":"a", "pair-62":"b", "pair-64":"d"}
        record = dict(done=done, status="paused", used=2, failures={}, number=0, quota=None, parent=None)
        with patch.object(owner, "history", return_value=record), patch.object(e13_final, "REGISTRY", self.tmp/"registry"), \
                patch.object(e13_final, "final_tasks", return_value=[]) as tasks, patch.object(owner, "build") as build:
            first = self.launch(final=True, reduced=True)
            self.assertEqual(first["roster"], [61, 62])
            self.assertEqual(list(build.call_args.args[2]), ["final"])
            self.statuses[first["id"]] = "COMPLETE"
            final = self.home/"session-0001/output/runs/final"
            final.mkdir(parents=True)
            shutil.copyfile(self.home/"inputs/final.json", final/"tasks.json")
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

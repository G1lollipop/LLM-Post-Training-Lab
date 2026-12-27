"""The Kaggle start of the main SQL experiment. The real client runs against kaggle_stub.py, without network. Nothing is trained."""
from contextlib import redirect_stdout
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import zipfile

from e10_data import read
import kaggle_stub
import sql_main
import sql_main_kaggle as cloud


class KaggleTests(unittest.TestCase):
    def setUp(self):
        self.printed = io.StringIO()
        self.enterContext(redirect_stdout(self.printed))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for name in ("blobs", "user"):
            (self.root / name).mkdir()
        self.service = kaggle_stub.Service("secretname", self.root / "blobs")
        self.api = kaggle_stub.connect(self, self.service, self.root / "user")
        self.folder, self.store = self.root / "main", self.root / "main/store"

    def kernel(self, number):
        return f"secretname/sql-main-{hashlib.sha256(sql_main.bundle()).hexdigest()[:8]}-{number}"

    def start(self, **more):
        return cloud.start(self.api, self.folder, sql_main.plan_hash(), more.pop("lanes", None), e13_done=True, **more)

    def end(self, number, step=None, status="COMPLETE", **size):
        """The session ends with one run at this update."""
        output, made = self.root / f"output-{number}", self.root / f"made-{number}"
        output.mkdir()
        if step:
            (made / "s201-grpo").mkdir(parents=True)
            text = b"state %d" % step
            (made / f"s201-grpo/state-{step:03}.pt").write_bytes(text)
            (made / "s201-grpo/manifest.json").write_text(json.dumps(dict(step=step, code="c", at="", files={f"state-{step:03}.pt": hashlib.sha256(text).hexdigest()})))
            if size:
                (made / "size.json").write_text(json.dumps(size))
            sql_main.pack(made, output / "runs.zip")
        self.service.kernels[self.kernel(number)].update(status=status, output=output)
        return output / "runs.zip"

    def test_start_resume_and_download(self):
        self.start()
        body = self.service.kernels[self.kernel(1)]["body"]           # kaggle_stub.py also requires isPrivate.
        self.assertIn("'hours': 11", body["text"])
        self.assertIn(repr([v.split(",") for v in read(sql_main.PLAN)["kaggle_lanes"]]), body["text"])
        self.assertRaisesRegex(ValueError, "is QUEUED", self.start)
        self.assertRaisesRegex(ValueError, "Nothing to download", cloud.download, self.api, self.folder)
        self.end(1, 8, passed=True, updates=96)
        self.assertRaisesRegex(ValueError, "then use download", self.start)
        cloud.download(self.api, self.folder)
        self.assertEqual(sql_main.status(self.store)["s201-grpo"]["step"], 8)
        self.assertIn("passed, 96 GRPO updates for every seed", self.printed.getvalue())
        self.start()
        self.assertEqual(self.service.kernels[self.kernel(2)]["body"]["kernelDataSources"], [self.kernel(1)])
        self.end(2, status="ERROR")                    # Nothing was saved. The third session reads both.
        cloud.download(self.api, self.folder)
        self.start(lanes=["s205-sft,s205-grpo"])
        self.assertEqual(self.service.kernels[self.kernel(3)]["body"]["kernelDataSources"], [self.kernel(1), self.kernel(2)])
        self.end(3, 20)
        cloud.download(self.api, self.folder)
        self.assertEqual(sql_main.status(self.store)["s201-grpo"]["step"], 20)
        cloud.show(self.api, self.folder)
        self.assertNotIn("secretname", self.printed.getvalue())
        self.assertNotIn("0" * 32, self.printed.getvalue())

    def fault(self, name=None, status=500, stage="before"):
        self.service.fault = lambda method, now: (status, dict(error=dict(code=status, message="Permission 'kernels.get' was denied"))) if method == name and now == stage else None

    def test_a_refused_start_is_repeated(self):
        self.fault("SaveKernel", 429)
        self.assertRaisesRegex(ValueError, "refused the session", self.start)
        self.fault()
        self.start()
        self.assertEqual((self.service.pushes, len(list(self.folder.glob("part-*")))), (1, 1))

    def test_an_unclear_start_is_never_repeated_by_itself(self):
        """Kaggle accepts the session, the answer is lost, and then Kaggle denies the status of a kernel that exists."""
        self.fault("SaveKernel", 500, "after")
        self.assertRaisesRegex(ValueError, "did not confirm", self.start)
        self.fault()
        self.assertRaisesRegex(ValueError, "part-1 is QUEUED", self.start)
        claim = self.folder / "part-1/claim.json"
        for status in (403, 404):
            self.fault("GetKernelSessionStatus", status)
            self.assertRaisesRegex(ValueError, "Nobody knows whether part-1 runs", self.start)
            self.assertRaisesRegex(ValueError, "Wait until an hour", self.start, never_started="part-1")
            late = dict(read(claim), at=0)
            before = claim.read_bytes()
            claim.write_text(json.dumps(late))         # Even with the owner's word, the list of kernels still shows it.
            self.assertRaises(ValueError, self.start, never_started="part-1")
            claim.write_bytes(before)
            self.assertRaisesRegex(ValueError, "denied by Kaggle now", cloud.download, self.api, self.folder)
        self.assertEqual((self.service.pushes, claim.exists()), (1, True))
        self.fault()
        self.end(1, 5)
        cloud.download(self.api, self.folder)          # It ran, and nothing is lost.
        self.assertEqual(sql_main.status(self.store)["s201-grpo"]["step"], 5)

    def test_a_confirmed_session_with_a_denied_status_stays(self):
        self.start()
        self.fault("GetKernelSessionStatus", 403)
        for word in (None, "part-1"):
            self.assertRaisesRegex(ValueError, "denies its status now", self.start, never_started=word)
        self.assertIsNone(cloud.show(self.api, self.folder))
        self.assertEqual(self.service.pushes, 1)

    def test_a_start_that_never_arrived_needs_the_owners_word(self):
        self.fault("SaveKernel", 500)
        self.assertRaisesRegex(ValueError, "did not confirm", self.start)
        self.fault()
        self.assertRaisesRegex(ValueError, "--never-started part-1", self.start)
        claim = self.folder / "part-1/claim.json"
        (self.folder / "part-1/push.json").unlink()    # The computer stopped before the answer. Just as unclear.
        self.assertRaisesRegex(ValueError, "--never-started part-1", self.start)
        claim.write_text(json.dumps(dict(read(claim), at=0)))
        self.start(never_started="part-1")
        self.assertEqual(self.service.pushes, 1)

    def test_runs_from_colab_go_along(self):
        self.start()
        self.end(1, 8, passed=True, updates=128)
        cloud.download(self.api, self.folder)
        run = self.store / "s205-sft"                  # Colab has copied it here.
        run.mkdir()
        (run / "state-003.pt").write_bytes(b"colab")
        (run / "manifest.json").write_text(json.dumps(dict(step=3, code="c", at="", files={"state-003.pt": hashlib.sha256(b"colab").hexdigest()})))
        self.start()                                   # The lanes of the plan do not need seed 205.
        self.assertFalse(self.service.datasets)
        self.end(2, 9)
        cloud.download(self.api, self.folder)
        with patch.object(cloud, "DATASET_LOOKS", 0):
            self.fault("GetDatasetMetadata", 500)      # Not ready, or not surely private: nothing starts.
            self.assertRaisesRegex(ValueError, "not ready", self.start, lanes=["s205-sft,s205-grpo"])
            self.fault()
            self.assertEqual(self.service.pushes, 2)
            self.start(lanes=["s205-sft,s205-grpo"])
        (name, data), = self.service.datasets.items()  # Made once, private, with only the run that is needed.
        self.assertTrue(data["private"])
        body = self.service.kernels[self.kernel(3)]["body"]
        self.assertEqual(body["datasetDataSources"], [name])
        self.assertIn("'expect': {'s205-sft': 3}", body["text"])
        with zipfile.ZipFile(data["files"]["runs.zip"]) as archive:
            self.assertEqual({n.split("/")[0] for n in archive.namelist()}, {"s205-sft", "size.json"})
        self.assertNotIn("secretname", self.printed.getvalue())
        target = self.root / "session"                 # What the session does with it.
        target.mkdir()
        source = self.root / "input"
        source.mkdir()
        (source / "runs.zip").write_bytes(data["files"]["runs.zip"].read_bytes())
        sql_main.gather(source, target)
        self.assertEqual(sql_main.status(target)["s205-sft"]["step"], 3)

    def test_no_error_names_the_account(self):
        self.start()
        self.end(1, 8)
        self.api.kernels_output = Mock(side_effect=OSError("https://x/secretname/sql-main-1"))
        with self.assertRaises(ValueError) as error:
            cloud.download(self.api, self.folder)
        self.assertNotIn("secretname", str(error.exception))
        broken = self.root / "runs.zip"
        with zipfile.ZipFile(broken, "w") as archive:
            archive.writestr("s201-grpo/manifest.json", "{}")
        self.assertRaisesRegex(ValueError, "Repeat the download", cloud.whole, broken)
        self.assertFalse(broken.exists())

    def test_nothing_starts_without_approval_e13_hours_or_the_first_test(self):
        self.assertRaisesRegex(ValueError, "owner's yes", cloud.start, self.api, self.folder, "0", None, e13_done=True)
        self.assertRaisesRegex(ValueError, "E13", cloud.start, self.api, self.folder, sql_main.plan_hash(), None)
        self.service.used = timedelta(hours=29)
        self.assertRaisesRegex(ValueError, "Only 1.0 GPU hours", self.start)
        self.service.used = timedelta(hours=24)        # Less than a whole session is left, so the session ends earlier.
        self.start()
        self.assertIn("'hours': 5.75", self.service.kernels[self.kernel(1)]["body"]["text"])
        self.end(1, 8, passed=False, updates=None, reasons=["14.5 GiB of memory"])
        cloud.download(self.api, self.folder)
        self.assertIn("NOT passed: 14.5 GiB of memory", self.printed.getvalue())
        self.assertRaisesRegex(ValueError, "this plan ends here", self.start)
        self.assertEqual(self.service.pushes, 1)

    def test_other_code_or_a_foreign_kernel_is_refused(self):
        self.service.kernels[self.kernel(1)] = dict(status="COMPLETE", version=1)
        self.assertRaisesRegex(ValueError, "another kernel with this name", self.start)
        del self.service.kernels[self.kernel(1)]
        self.start()
        self.end(1, 8)
        cloud.download(self.api, self.folder)
        with patch.object(sql_main, "bundle", return_value=b"changed"):
            self.assertRaisesRegex(ValueError, "changed since the first session", self.start)

    def test_new_code_in_a_new_folder_starts_beside_the_old_kernels(self):
        self.start()
        self.end(1, 8, passed=False, updates=None, reasons=["memory"])
        cloud.download(self.api, self.folder)
        self.folder = self.root / "again"
        with patch.object(sql_main, "bundle", return_value=b"other code"):
            self.start()
            self.assertIn(self.kernel(1), self.service.kernels)
            self.assertEqual(self.service.kernels[self.kernel(1)]["body"].get("kernelDataSources", []), [])
        self.assertEqual(self.service.pushes, 2)

    def test_a_damaged_download_changes_nothing_and_can_be_repeated(self):
        self.start()
        packed = self.end(1, 8)
        good = packed.read_bytes()
        packed.write_bytes(good.replace(b"state 8", b"state 9"))
        self.assertRaisesRegex(ValueError, "damaged", cloud.download, self.api, self.folder)
        self.assertFalse(list(self.store.glob("s*")))
        packed.write_bytes(good)
        cloud.download(self.api, self.folder)
        self.assertEqual(sql_main.status(self.store)["s201-grpo"]["step"], 8)


if __name__ == "__main__":
    unittest.main()

"""The Kaggle start of the main SQL experiment. The real client runs against kaggle_stub.py, without network. Nothing is trained."""
from contextlib import redirect_stdout
from datetime import timedelta
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
        self.service.kernels[f"secretname/sql-main-{number}"].update(status=status, output=output)
        return output / "runs.zip"

    def test_start_resume_and_download(self):
        self.start()
        body = self.service.kernels["secretname/sql-main-1"]["body"]           # kaggle_stub.py also requires isPrivate.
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
        self.assertEqual(self.service.kernels["secretname/sql-main-2"]["body"]["kernelDataSources"], ["secretname/sql-main-1"])
        self.end(2, status="ERROR")                    # Nothing was saved. The third session reads both.
        cloud.download(self.api, self.folder)
        self.start(lanes=["s205-sft,s205-grpo"])
        self.assertEqual(self.service.kernels["secretname/sql-main-3"]["body"]["kernelDataSources"], ["secretname/sql-main-1", "secretname/sql-main-2"])
        self.end(3, 20)
        cloud.download(self.api, self.folder)
        self.assertEqual(sql_main.status(self.store)["s201-grpo"]["step"], 20)
        cloud.show(self.api, self.folder)
        self.assertNotIn("secretname", self.printed.getvalue())
        self.assertNotIn("0" * 32, self.printed.getvalue())

    def test_a_start_that_never_arrived_is_repeated_and_a_lost_answer_is_not(self):
        self.service.fault = lambda method, stage: (429, dict(error=dict(code=429, message="busy"))) if method == "SaveKernel" and stage == "before" else None
        self.assertRaisesRegex(ValueError, "refused the session", self.start)
        self.service.fault = lambda method, stage: None
        self.start()
        self.assertEqual((self.service.pushes, len(list(self.folder.glob("part-*")))), (1, 1))
        self.end(1, 5)
        cloud.download(self.api, self.folder)
        self.service.fault = lambda method, stage: (500, dict(error="lost")) if method == "SaveKernel" and stage == "after" else None
        self.assertRaisesRegex(ValueError, "did not confirm", self.start)      # Kaggle has it, but the answer was lost.
        self.service.fault = lambda method, stage: None
        pushes = self.service.pushes
        self.assertRaisesRegex(ValueError, "part-2 is QUEUED", self.start)
        self.assertEqual(self.service.pushes, pushes)

    def test_nothing_starts_without_approval_e13_hours_or_the_first_test(self):
        self.assertRaisesRegex(ValueError, "owner's yes", cloud.start, self.api, self.folder, "0", None, e13_done=True)
        self.assertRaisesRegex(ValueError, "E13", cloud.start, self.api, self.folder, sql_main.plan_hash(), None)
        self.service.used = timedelta(hours=29)
        self.assertRaisesRegex(ValueError, "Only 1.0 GPU hours", self.start)
        self.service.used = timedelta(hours=24)        # Less than a whole session is left, so the session ends earlier.
        self.start()
        self.assertIn("'hours': 5.75", self.service.kernels["secretname/sql-main-1"]["body"]["text"])
        self.end(1, 8, passed=False, updates=None, reasons=["14.5 GiB of memory"])
        cloud.download(self.api, self.folder)
        self.assertIn("NOT passed: 14.5 GiB of memory", self.printed.getvalue())
        self.assertRaisesRegex(ValueError, "this plan ends here", self.start)
        self.assertEqual(self.service.pushes, 1)

    def test_other_code_or_a_foreign_kernel_is_refused(self):
        self.service.kernels["secretname/sql-main-1"] = dict(status="COMPLETE", version=1)
        self.assertRaisesRegex(ValueError, "another kernel with this name", self.start)
        del self.service.kernels["secretname/sql-main-1"]
        self.start()
        self.end(1, 8)
        cloud.download(self.api, self.folder)
        with patch.object(sql_main, "bundle", return_value=b"changed"):
            self.assertRaisesRegex(ValueError, "changed since the first session", self.start)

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

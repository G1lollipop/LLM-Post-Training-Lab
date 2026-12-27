"""Pause, continue, hard kill and a second start of the local baselines, with real processes and without a GPU or a download."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from e10_data import checksum, read
import spider_data
import sql_agent
import sql_agent_check as program
import sql_agent_train as training
import sql_baselines as job
from test_sql_agent import DONE, END, GOLD, ModelFixture, block_text, call_text, database, items

WINDOWS = unittest.skipUnless(sys.platform == "win32", "The job is only for Windows")


def child(folder, mode):
    """The real job with a tiny model and scripted answers. After some answers it reports `busy` and stays there."""
    class Tiny(ModelFixture):
        pass
    Tiny.setUpClass()
    sys.stdout = sys.stderr                            # The fixture hides the output.
    questions = items(10)
    plan, config = read(program.PLAN), read(job.CONFIG)
    config.update(questions=10, questions_sha256=program.ids_hash(questions), settings=dict(config["settings"], sequences=2),
                  parts={k: config["parts"][k] for k in ("base-0", "base-3")})
    plan["examples"], plan["scores"]["questions"] = ["train-0000"], 3
    if not (folder / "models").exists():
        shutil.copytree(Tiny.root / "models", folder / "models")
        database(folder / "spider")
    for name, value in (("plan", plan), ("config", config)):
        (folder / f"{name}.json").write_text(json.dumps(value))
    program.PLAN, job.CONFIG, sql_agent.MAX_PROMPT = folder / "plan.json", folder / "config.json", 10_000
    spider_data.load_part = lambda part: questions
    job.unseen = lambda tasks, seen: tasks             # These few questions repeat their queries.
    program.memory_test = lambda: dict(passed=True)
    plan["questions_sha256"]["held_out"] = program.ids_hash(program.held_out_items(plan)[:3])
    program.PLAN.write_text(json.dumps(plan))
    processes, start, calls, write = [], job_runner()._start, [], job.durable_json

    def recorded(self):
        start(self)
        processes.append(self.process.pid)
    job_runner()._start = recorded

    def busy():
        (folder / "busy.tmp").write_text(json.dumps(dict(processes=processes)))
        (folder / "busy.tmp").replace(folder / "busy")
        time.sleep(300)

    def generate(model, tok, contexts, limit, temperature):
        """Different texts for different contexts. It uses the whole batch, so a changed batch would change the results."""
        calls.append(1)
        if len(calls) == 6 and mode in ("slow", "hang"):
            busy()
        texts = [call_text(GOLD), call_text("SELECT nope"), call_text("SELECT name FROM singer"), block_text(GOLD), DONE]
        digest = hashlib.sha256(json.dumps(contexts).encode()).digest()
        return [(tok.encode(texts[digest[i] % 5] + END, add_special_tokens=False), True) for i in range(len(contexts))]

    def half(path, value):
        if mode == "write" and path.name == "batch-003.json":
            path.with_name(path.name + ".tmp").write_text(json.dumps(value)[:100])
            busy()
        write(path, value)
    training.generate, job.durable_json = generate, half
    if mode == "late":                                 # Started, but not yet at the lock.
        (folder / "arrived").touch()
        while not (folder / "go").exists():
            time.sleep(0.05)
    if mode == "hang":
        job.watch = lambda *_: None
    sys.exit(job.run(folder, lambda f: job.score(f, need_gpu=False)))


def job_runner():
    from spider_sql import Runner
    return Runner


@WINDOWS
class PauseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root, cls.k = Path(folder.name), job.kernel()
        cls.addClassCleanup(lambda: [p.wait() for p in cls.started])
        cls.started = []
        cls.whole = cls.root / "whole"
        cls.assertEqual(cls(), cls.finish(cls.whole), 0)

    @classmethod
    def start(cls, folder, mode="normal"):
        folder.mkdir(exist_ok=True)
        (folder / "pause.txt").unlink(missing_ok=True)                         # As CONTINUE.cmd does.
        with open(folder / "log.txt", "ab") as log:
            process = subprocess.Popen([sys.executable, __file__, "child", str(folder), mode], stdout=log, stderr=log, cwd=program.HERE,
                                       env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(program.HERE), os.environ.get("PYTHONPATH", "")])))
        cls.started.append(process)
        return process

    @classmethod
    def finish(cls, folder):
        code = cls.start(folder).wait(120)
        if code:
            print((folder / "log.txt").read_text(errors="replace")[-3000:])
        return code

    def busy(self, folder, mode):
        """Start the job, wait until it is in the middle of a batch, and return its process and handles of its query processes."""
        process = self.start(folder, mode)
        end = time.time() + 90
        while not (folder / "busy").exists():
            self.assertLess(time.time(), end, (folder / "log.txt").read_text(errors="replace")[-3000:])
            self.assertIsNone(process.poll(), (folder / "log.txt").read_text(errors="replace")[-3000:])
            time.sleep(0.1)
        handles = [self.k.OpenProcess(0x100000, False, pid) for pid in read(folder / "busy")["processes"]]
        self.assertTrue(handles and all(handles))
        for handle in handles:
            self.assertEqual(self.k.WaitForSingleObject(handle, 0), 0x102)     # Still running.
            self.addCleanup(self.k.CloseHandle, handle)
        (folder / "busy").unlink()
        return process, handles

    def gone(self, process, handles):
        process.wait(5)
        for handle in handles:
            self.assertEqual(self.k.WaitForSingleObject(handle, 3000), 0)

    @staticmethod
    def results(folder):
        """All batches without times."""
        found = {}
        for path in sorted((folder / "results").glob("*/batch-*.json")):
            records = read(path)["records"]
            for query in (q for r in records for s in r["samples"] for q in s["queries"]):
                query.pop("seconds")
            found[path.parent.name, path.name] = records
        return found

    def continued(self, folder):
        self.assertEqual(self.finish(folder), 0)
        self.assertEqual(self.results(folder), self.results(self.whole))
        self.assertEqual(len(self.results(folder)), 10)
        self.assertFalse((folder / "pause.txt").exists())
        report = read(folder / "results/report.json")["parts"]
        self.assertTrue(all(p["finished"] and p["questions"] == 10 for p in report.values()))
        self.assertEqual({k: p["score"] for k, p in report.items()}, {k: p["score"] for k, p in read(self.whole / "results/report.json")["parts"].items()})

    def test_the_answers_are_mixed(self):
        """Otherwise the comparison of two runs would prove little."""
        found = [s["status"] for records in self.results(self.whole).values() for r in records for s in r["samples"]]
        self.assertGreater(len(set(found)), 2)

    def test_pause_in_the_middle_of_a_batch_and_continue(self):
        folder = self.root / "paused"
        process, handles = self.busy(folder, "slow")
        saved = {p: p.read_bytes() for p in (folder / "results").glob("*/batch-*.json")}
        self.assertTrue(saved)
        second = self.start(folder)                    # A second copy is refused and changes nothing.
        self.assertEqual(second.wait(60), job.FAILED)
        self.assertIn("already running", (folder / "log.txt").read_text())
        self.assertIsNone(process.poll())
        began = time.time()
        self.assertEqual(job.pause(folder), 0)
        self.assertLess(time.time() - began, 5)
        self.gone(process, handles)
        self.assertEqual({p: p.read_bytes() for p in saved}, saved)
        self.assertTrue((folder / "pause.txt").exists())
        self.assertEqual(job.pause(folder), 0)         # Harmless if nothing runs.
        self.continued(folder)
        self.assertEqual({p: p.read_bytes() for p in saved}, saved)

    def test_a_pause_wins_against_a_job_that_is_just_starting(self):
        folder = self.root / "late"
        process, end = self.start(folder, "late"), time.time() + 90
        while not (folder / "arrived").exists():
            self.assertLess(time.time(), end)
            time.sleep(0.05)
        self.assertEqual(job.pause(folder), 0)         # Nothing holds the lock, so this reports success at once.
        (folder / "go").touch()
        self.assertEqual(process.wait(30), job.PAUSED)
        self.assertTrue((folder / "pause.txt").exists())
        self.assertFalse((folder / "results").exists() or (folder / "process.json").exists())

    def test_success_is_not_reported_while_the_process_or_no_pause_file_is_there(self):
        folder = self.root / "alive"
        folder.mkdir()
        me = self.k.OpenProcess(0x101000, False, os.getpid())
        self.addCleanup(self.k.CloseHandle, me)
        with patch.object(job, "WAIT", 1), patch.object(job, "job_process", return_value=me), patch.object(job, "PATIENCE", 0):
            real = job.kernel()
            with patch.object(job, "kernel") as kernel:
                kernel.return_value.WaitForSingleObject.side_effect = real.WaitForSingleObject
                kernel.return_value.TerminateProcess.return_value = 0          # Never this test.
                self.assertEqual(job.pause(folder, 0), job.FAILED)
        (folder / "pause.txt").unlink()
        with patch.object(job, "WAIT", 1), patch.object(Path, "write_text", side_effect=OSError):
            self.assertEqual(job.pause(folder, 0), job.FAILED)

    def test_the_two_files_work_from_the_frozen_code_when_the_job_hangs(self):
        folder = self.root / "with space & sign"
        job.setup(folder, download=False)
        self.assertNotIn("sql_tasks.py", os.listdir(folder / "code"))
        code = "import e13_kernel, sql_agent_train, sql_baselines as b, sql_agent_check as c; c.bundle; b.read(b.CONFIG); c.read(c.PLAN); c.spider_data.SPLIT.read_bytes(); print(b.HERE)"
        done = subprocess.run([sys.executable, "-c", code], cwd=folder / "code", capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        self.assertEqual(Path(done.stdout.strip()), (folder / "code").resolve(), done.stderr[-2000:])
        process, handles = self.busy(folder, "hang")
        click = lambda name: subprocess.run(f'cmd /d /s /c ""{folder / name}""', stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, cwd=self.root,
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
        self.assertIn("already running", click("CONTINUE.cmd").stdout)
        self.assertRaisesRegex(ValueError, "is running", job.setup, folder)
        began = time.time()
        shown = click("PAUSE.cmd").stdout
        self.assertLess(time.time() - began, 15)
        self.assertIn("ended by force", shown)
        self.gone(process, handles)
        self.assertIn("No GPU", click("CONTINUE.cmd").stdout)                  # It got as far as it can here.
        self.assertFalse((folder / "pause.txt").exists())                      # Only this file removes it.
        self.continued(folder)

    def test_a_hard_kill_during_a_write(self):
        folder = self.root / "killed"
        process, handles = self.busy(folder, "write")
        handle = job.job_process(folder, self.k)
        self.k.TerminateProcess(handle, 9)
        self.k.CloseHandle(handle)
        self.gone(process, handles)
        self.assertTrue((folder / "results/base-0/batch-003.json.tmp").exists())
        for name in ("base-0/batch-001.json", "base-0/settings.json", "settings.json"):
            (folder / "results" / name).write_bytes(b"\0" * 50)                # What a power cut can leave.
        with patch.object(spider_data, "load_part", lambda part: items(10)):
            job.report(folder)                         # Does not fail either.
        self.continued(folder)

    def test_only_the_process_of_the_job_is_ended(self):
        folder = self.root / "other"
        folder.mkdir()
        bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(bystander.wait)
        self.addCleanup(bystander.kill)
        (folder / "process.json").write_text(json.dumps(dict(pid=bystander.pid, born=1)))      # The number is in use again.
        self.assertIsNone(job.job_process(folder, self.k))
        lock = job.Lock(folder)
        self.assertTrue(lock.take())
        with patch.object(job, "WAIT", 1):
            self.assertEqual(job.pause(folder, 0), job.FAILED)
        lock.free()
        self.assertEqual(job.pause(folder, 0), 0)
        self.assertIsNone(bystander.poll())

    def test_an_interrupted_download_is_repeated(self):
        folder, plan = self.root / "setup", read(program.PLAN)
        name = next(iter(plan["models"]["base"]["files"]))
        for path in (folder / "models/base" / name, folder / "spider/data/old"):
            path.parent.mkdir(parents=True)
            path.write_text("half")

        def fetch(target, found, deadline):
            self.assertEqual((target, found), (folder.resolve(), plan))
            self.assertFalse((folder / "models/base" / name).exists() or (folder / "spider").exists())
        with patch.object(program, "fetch", side_effect=fetch) as called, patch.object(program, "check_pins") as pins, patch.object(subprocess, "Popen", side_effect=AssertionError):
            job.setup(folder)
        called.assert_called_once()
        pins.assert_called_once()

    def test_the_pinned_files_of_an_older_folder_are_used_again(self):
        old, folder, plan = self.root / "old", self.root / "again", read(program.PLAN)
        first, second = list(plan["models"]["base"]["files"])[:2]
        (old / "models/base").mkdir(parents=True)
        (old / "models/base" / first).write_text("good")
        (old / "models/base" / second).write_text("damaged")
        plan["models"]["base"]["files"][first] = checksum(old / "models/base" / first)
        real = job.read
        with patch.object(job, "read", lambda p: plan if p == program.PLAN else real(p)), patch.object(program, "fetch"), patch.object(program, "check_pins"):
            job.setup(folder, source=old)
        self.assertEqual([(folder / "models/base" / n).exists() for n in (first, second)], [True, False])
        self.assertTrue((old / "models/base" / second).exists())

    def test_changed_settings_are_refused(self):
        folder = self.root / "changed"
        shutil.copytree(self.whole, folder)
        settings = read(folder / "results/settings.json")
        (folder / "results/settings.json").write_text(json.dumps(dict(settings, device="another GPU")))
        self.assertEqual(self.start(folder).wait(120), job.FAILED)
        self.assertIn("differs from the earlier attempt", (folder / "log.txt").read_text())


class PartTests(unittest.TestCase):
    def test_a_batch_is_split_by_its_padded_tokens(self):
        seen = []

        def generate(model, tok, contexts, limit, temperature):
            seen.append(len(contexts) * max(map(len, contexts)))
            return [(c[:1], True) for c in contexts]
        contexts = [[i] * n for i, n in enumerate((10, 50, 20, 40, 300, 5, 5))]
        for most in (100, 160, 5_000):
            seen.clear()
            found = job.bounded(generate, most, 301)(None, None, contexts, 5, None)
            self.assertEqual([t[0] for t, _ in found], list(range(7)))
            self.assertLessEqual(max(seen), max(most, 300))
        self.assertEqual(len(seen), 1)
        seen.clear()
        job.bounded(generate, 5_000, 300)(None, None, contexts, 5, None)
        self.assertEqual(len(seen), 7)

    def test_questions_that_the_check_has_scored_are_left_out_in_every_wording(self):
        task = lambda i, db, query: dict(id=i, db_id=db, query=query)
        found = job.unseen([task(1, "a", "x"), task(2, "a", "x"), task(3, "a", "y"), task(4, "b", "x")], [task(1, "a", "x")])
        self.assertEqual([t["id"] for t in found], [3, 4])

    def test_the_setting(self):
        main = read(job.HERE / "sql_main_plan.json")["held_out"]
        self.assertEqual([read(job.CONFIG)[k] for k in ("questions", "questions_sha256")], [main["questions"], main["sha256"]])
        config, plan = read(job.CONFIG), read(program.PLAN)
        self.assertEqual((config["settings"]["dtype"], config["settings"]["seed"]), ("bfloat16", plan["seed"]))
        self.assertEqual({k: (v["model"], v["examples"]) for k, v in config["parts"].items()},
                         {"base-0": ("base", False), "base-3": ("base", True), "official-0": ("official", False), "official-3": ("official", True)})
        self.assertEqual((plan["scores"]["questions"], plan["scores"]["dtype"]), (300, "float32"))     # The check keeps its own.


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

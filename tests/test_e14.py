"""CPU tests for E14. They use a tiny random model, download nothing and never load a final set."""
import ast
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import e14_design as design
import e14_run
import e14_stats as stats
import e14_worker
from e10_data import checksum, read
import sql_data
import sql_score
import sql_tasks
import sql_train
from test_e12 import tiny_model


def fake_data():
    """The shape of the task file without the slow generator."""
    task = lambda name, key, label, *order: dict(id=f"{key}:{name}", structure=name, set=label, databases=[],
                                                 schema_name=design.schema_order(*order)[0])
    counts = {(r, n): design.needed(r, n) for r in range(4) for n in design.allowed()}
    return dict(train={f"{r}:{n}": [task(n, f"{r}:{i}", "e14_train", "train", r, n, i) for i in range(c)] for (r, n), c in counts.items()},
                eval={n: [task(n, f"eval:{i}", "e14_eval", "eval", 0, n, i) for i in range(8)] for n in design.allowed()})


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fake_data()

    def test_only_training_and_development_structures(self):
        splits = sql_tasks.structure_splits()
        self.assertEqual(set(design.allowed()), set(splits["train"] + splits["dev"]))
        self.assertFalse(set(design.allowed()) & set(splits["final"]))
        self.assertRaises(ValueError, design.build_structure, splits["final"][0])

    def test_folds_hold_out_every_structure_once_and_balance_families(self):
        held = [n for f in design.folds() for n in f]
        self.assertEqual(sorted(held), design.allowed())
        self.assertEqual([len(f) for f in design.folds()], [15, 15, 14, 14])
        for groups in (design.folds(), *(design.small_sets(f) for f in range(4))):
            counts = [Counter(map(sql_tasks.family, g)) for g in groups]
            for family in set(map(sql_tasks.family, held)):
                sizes = [c[family] for c in counts]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                self.assertGreater(min(sizes), 0)

    def test_small_sets_split_the_large_one(self):
        for f in range(4):
            parts = [n for s in design.small_sets(f) for n in s]
            self.assertEqual([len(s) for s in design.small_sets(f)], [10] * 4)
            self.assertEqual(len(set(parts)), 40)
            self.assertFalse(set(parts) & set(design.folds()[f]))

    def test_arms_differ_only_as_planned(self):
        self.assertEqual(len(design.runs()), 48)
        self.assertEqual(Counter(r["arm"] for r in design.runs()[::3]), dict(base=6, examples=5, structures=5))
        cells = {}
        for run in design.runs():
            tasks = design.training_tasks(run, self.data)
            self.assertEqual(len(tasks), 320)
            self.assertEqual(design.training_tasks(run, self.data), tasks)
            self.assertFalse({t["structure"] for t in tasks} & {t["structure"] for t in design.evaluation_tasks(run, self.data)})
            cells.setdefault((run["replicate"], run["fold"]), {})[run["arm"]] = (run["seed"], tasks)
        self.assertEqual(len({c["base"][0] for c in cells.values()}), 16)
        for cell in cells.values():
            seeds, (base, more, many) = {s for s, _ in cell.values()}, (cell[a][1] for a in design.ARMS)
            ids = [{t["id"] for t in x} for x in (base, more, many)]
            self.assertEqual((len(seeds), *map(len, ids)), (1, 80, 320, 320))
            self.assertTrue(ids[0] < ids[1] and ids[0] < ids[2])
            self.assertEqual([set(Counter(t["structure"] for t in x).values()) for x in (base, more, many)], [{32}, {32}, {8}])

    def test_a_structure_with_few_questions_keeps_its_weight(self):
        run = next(r for r in design.runs() if r["arm"] == "examples")
        name = design.training_structures(run)[0]
        key = f"{run['replicate']}:{name}"
        data = dict(self.data, train=dict(self.data["train"], **{key: self.data["train"][key][:18]}))
        tasks = [t for t in design.training_tasks(run, data) if t["structure"] == name]
        self.assertEqual((len(tasks), len({t["id"] for t in tasks})), (32, 18))
        repeated = {i for i, c in Counter(t["id"] for t in tasks).items() if c > 1}
        self.assertEqual(len(repeated), 14)
        self.assertNotEqual(repeated, {t["id"] for t in data["train"][key][:14]})   # Not simply the first ones again.

    def test_one_built_structure(self):
        with patch.object(design, "needed", lambda r, n: 8 if r == 0 else 0):
            part = design.build_structure("three_left_condition")
        tasks = part["train"]["0:three_left_condition"] + part["eval"]["three_left_condition"]
        self.assertEqual(len(tasks), 16)
        self.assertTrue(all(len(t["hidden"]) == len(t["databases"]) == 4 for t in tasks[8:]))
        self.assertLessEqual({t["schema_name"] for t in tasks}, set(sql_tasks.SCHEMA_SPLITS["train"]))
        with patch.object(sql_score, "_from_file", set()), patch.object(sql_data, "_messages", {}):
            self.assertRaises(ValueError, sql_score.score, tasks[8:9], [tasks[8]["sql"]])
            design._register(tasks)
            self.assertEqual([r["score"] for r in sql_score.score(tasks[8:10], [tasks[8]["sql"], "SELECT 1"], hidden=True)], [1, 0])
            self.assertEqual(sql_data.messages(tasks[0]), [dict(role="system", content=sql_tasks.SYSTEM), dict(
                role="user", content=sql_tasks.USER.format(schema=tasks[0]["schema"], question=tasks[0]["question"]))])

    def test_schemas_are_equally_common_in_all_arms(self):
        design.check_schemas(self.data)
        for tables, shares in design.schema_shares(self.data).items():
            for schema in sql_tasks.SCHEMA_SPLITS["train"]:
                values = [shares[a][schema] for a in design.ARMS]
                self.assertLessEqual(max(values) - min(values), 0.02, (tables, schema))
        # The first version started every structure at the same schema. That must be refused.
        with patch.object(design, "schema_order", lambda kind, r, name, i: [(s := sql_tasks.schemas_for(name, "train"))[i % len(s)]]):
            self.assertRaisesRegex(ValueError, "The arms differ in their share", design.check_schemas, fake_data())

    def test_training_and_evaluation_start_independently(self):
        for count in (6, 5, 3):
            names = [n for n in design.allowed() if len(sql_tasks.schemas_for(n, "train")) == count]
            starts = [[design.schema_start(kind, n) % count for n in names] for kind in ("train", "eval")]
            for s in starts:                               # Dealt evenly.
                sizes = [s.count(i) for i in range(count)]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
            equal = np.mean([a == b for a, b in zip(*starts)])
            self.assertLess(abs(equal - 1 / count), 0.25)  # As often equal as by chance.

    def test_only_e14_tasks_can_be_registered(self):
        good, final = self.data["eval"][design.allowed()[0]][0], sql_tasks.structure_splits()["final"][0]
        with patch.object(sql_score, "_from_file", set()):
            for change in (dict(structure=final), dict(schema_name="gym"), dict(set="final_new")):
                self.assertRaisesRegex(ValueError, "Only E14 tasks", design._register, [good, dict(good, **change)])
            self.assertFalse(sql_score._from_file)

    def test_task_file_must_match_the_plan(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "tasks.json"
            path.write_text(json.dumps(self.data))
            self.assertRaisesRegex(ValueError, "differs from the hash", design.load, path)
            changed = json.loads(json.dumps(self.data))
            changed["eval"][sql_tasks.structure_splits()["final"][0]] = changed["eval"].pop(design.allowed()[0])
            path.write_text(json.dumps(changed))
            plan = dict(read(design.PLAN), tasks_sha256=checksum(path))
            (Path(d) / "plan.json").write_text(json.dumps(plan))
            with patch.object(design, "PLAN", Path(d) / "plan.json"):
                self.assertRaisesRegex(ValueError, "Unexpected structures", design.load, path)


class StatsTests(unittest.TestCase):
    fold = np.arange(58) % 4

    def test_verdicts(self):
        noise = np.random.default_rng(1).normal(0, 0.05, (4, 58))
        for shift, verdict in ((0.3, "structures help more"), (-0.3, "examples help more"), (0, "practically equal")):
            self.assertEqual(stats.analyze(noise + shift, self.fold)["verdict"], verdict)
        self.assertEqual(stats.analyze(noise * 12, self.fold)["verdict"], "inconclusive")
        flat = stats.analyze(np.zeros((4, 58)), self.fold)
        self.assertEqual((flat["low"], flat["high"], flat["verdict"]), (0, 0, "practically equal"))

    def test_interval_by_hand(self):
        change = np.random.default_rng(2).normal(0, 0.2, (4, 58))
        q = change.mean(0).var(ddof=1) / 58
        s = sum((np.mean(self.fold == f)) ** 2 * change[:, self.fold == f].mean(1).var(ddof=1) / 4 for f in range(4))
        df = (q + s) ** 2 / (q * q / 57 + s * s / 12)
        found = stats.analyze(change, self.fold)
        self.assertAlmostEqual((found["high"] - found["low"]) / 2, float(np.interp(df, *stats.quantiles(0.975))) * (q + s) ** 0.5, 9)

    def test_incomplete_tables_are_refused(self):
        table = np.zeros((4, 58))
        table[1, 3] = np.nan
        self.assertRaises(ValueError, stats.analyze, table, self.fold)
        self.assertRaises(ValueError, stats.analyze, np.zeros((1, 58)), self.fold)

    def test_simulation_covers_the_truth(self):
        found = stats.simulate(0, "middle", trials=600)
        self.assertGreater(found["covered"], 0.94)
        self.assertLess(found["structures help more"] + found["examples help more"], 0.06)

    def test_published_simulation(self):
        saved = read(Path(design.__file__).parents[1] / "reports/e14_simulation.json")
        self.assertEqual(saved["hours"], {k: stats.hours(k) for k in ("expected", "slow")})
        self.assertLess(saved["hours"]["slow"], read(design.PLAN)["limits"]["active_hours"])
        self.assertEqual(saved["power"][12], stats.simulate(0, "middle", 4))


class TinyRunTests(unittest.TestCase):
    """The production training, answering and report on a tiny model, with prompts of a few characters."""
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.tmp = Path(cls.stack.enter_context(TemporaryDirectory()))
        tiny_model(cls.tmp)
        cls.model, cls.data = cls.tmp / ".models/Qwen3.5-0.8B", fake_data()
        for kind in cls.data.values():
            for tasks in kind.values():
                for t in tasks:
                    t["sql"] = "SELECT " + t["structure"][:3]
        plan = read(design.PLAN)
        plan["training"].update(batch=160, updates=2, micro=160, lr=1e-3)
        plan["evaluation"].update(cap=3)
        (cls.tmp / "plan.json").write_text(json.dumps(plan))
        move, generate = torch.nn.Module.to, sql_train._generate
        cls.scored = []

        def fake_score(tasks, answers, hidden=False):
            cls.scored.append(hidden)
            return [dict(score=int(sum(map(ord, t["id"] + a)) % 2), status="fake") for t, a in zip(tasks, answers, strict=True)]
        for target, name, value in (
                (torch.Tensor, "cuda", lambda t, *a, **k: t), (torch.cuda, "is_available", lambda: False),
                (torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)),
                (design, "PLAN", cls.tmp / "plan.json"), (e14_worker, "score", fake_score),
                (sql_train, "messages", lambda t: [dict(role="user", content=t["structure"][:4])]),
                # A random model almost never writes the end token. Every fifth answer stays capped.
                (sql_train, "_generate", lambda *a: [(t, i % 5 > 0) for i, (t, _) in enumerate(generate(*a))])):
            cls.stack.enter_context(patch.object(target, name, value))
        cls.stack.enter_context(redirect_stdout(io.StringIO()))

    def execute(self, folder, run=None, **options):
        e14_worker.execute(folder, run or design.runs()[0], self.data, self.model, "job", **options)

    def test_a_stop_at_any_point_changes_nothing(self):
        self.execute(self.tmp / "whole")
        folder, calls = self.tmp / "parts", []

        def pause():
            calls.append(1)
            if len(calls) % 3 == 0:               # One update or answer batch in each attempt.
                raise SystemExit(75)
        for _ in range(20):
            try:
                self.execute(folder, pause=pause)
                break
            except SystemExit:
                self.assertFalse((folder / "done.json").exists())
        self.assertGreater(len(calls), 8)
        whole, parts = read(self.tmp / "whole/done.json"), read(folder / "done.json")
        self.assertEqual(whole["adapter_sha256"], parts["adapter_sha256"])
        records = [[read(f / n)["records"] for n in whole["answers"]] for f in (self.tmp / "whole", folder)]
        self.assertEqual(*records)
        self.assertEqual(len([r for b in records[0] for r in b]), 120)
        self.assertTrue(all(r["score"] == 0 for b in records[0] for r in b if not r["ended"]))
        self.assertTrue(all(self.scored))              # Always with the hidden databases.
        self.assertFalse(list(folder.glob("state-*")))
        before = {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
        self.execute(folder)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in folder.rglob("*")})
        self.assertRaisesRegex(ValueError, "differs from the earlier attempt", self.changed_job)

    def changed_job(self):
        (self.tmp / "parts/done.json").unlink()
        e14_worker.execute(self.tmp / "parts", design.runs()[0], self.data, self.model, "other job")

    def test_report_needs_complete_replicates(self):
        root = self.tmp / "report"
        root.mkdir()
        (root / "job.json").write_text(json.dumps(e14_run.identity()))
        job, rng = checksum(root / "job.json"), np.random.default_rng(0)
        status = lambda state: (root / "status.json").write_text(json.dumps(dict(state=state)))

        def write(run, chance):
            folder = root / design.run_name(run)
            folder.mkdir()
            (folder / "answers-001.json").write_text(json.dumps(dict(records=[
                dict(id=t["id"], structure=t["structure"], score=int(rng.random() < chance))
                for t in design.evaluation_tasks(run, self.data)])))
            (folder / "done.json").write_text(json.dumps(dict(run=run, job_sha256=job, updates=2, answers={
                "answers-001.json": checksum(folder / "answers-001.json")})))
        self.stack.enter_context(patch.object(design, "load", lambda path: self.data))
        chance = dict(base=0.2, examples=0.3, structures=0.7)
        for run in design.runs()[:23]:
            write(run, chance[run["arm"]])
        write(design.runs()[24], 1)                    # An unfinished third replicate does not count.
        status("time limit")
        self.assertRaisesRegex(ValueError, "Only 1 complete", stats.report, root)
        write(design.runs()[23], chance[design.runs()[23]["arm"]])
        self.assertRaisesRegex(ValueError, "No status.json", self.without_status, root)
        status("stopped")
        self.assertRaisesRegex(ValueError, "Unfinished", stats.report, root)
        status("time limit")
        found = stats.report(root)
        self.assertEqual((found["replicates"], found["primary"]["verdict"]), (2, "structures help more"))
        self.assertAlmostEqual(found["primary"]["delta"], found["means"]["structures"] - found["means"]["examples"])
        self.assertNotIn("verdict", found["secondary"]["examples minus base"])
        folder = root / design.run_name(design.runs()[0])
        answers, done = read(folder / "answers-001.json"), read(folder / "done.json")
        for change, message in ((dict(score=2), "Bad score"), (dict(id="other"), "Wrong tasks")):
            records = [dict(answers["records"][0], **change), *answers["records"][1:]]
            (folder / "answers-001.json").write_text(json.dumps(dict(records=records)))
            (folder / "done.json").write_text(json.dumps(dict(done, answers={"answers-001.json": checksum(folder / "answers-001.json")})))
            self.assertRaisesRegex(ValueError, message, stats.report, root)
        (folder / "done.json").write_text(json.dumps(dict(done, updates=1)))
        self.assertRaisesRegex(ValueError, "Unfinished training", stats.report, root)
        (folder / "done.json").write_text(json.dumps(done))
        (folder / "answers-001.json").write_text("{}")
        self.assertRaisesRegex(ValueError, "Changed answers", stats.report, root)


    def without_status(self, root):
        (root / "status.json").unlink()
        stats.report(root)

    def test_a_training_failure_is_written_down(self):
        folder = self.tmp / "failed"
        folder.mkdir()

        def fail(error):
            raise error
        for error in (ValueError("Nonfinite weights"), ValueError("Zero gradient"),
                      RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped")):
            with patch("traceback.print_exc"), self.assertRaises(SystemExit) as caught:
                e14_worker.guarded(folder, lambda: fail(error))
            self.assertEqual(caught.exception.code, e14_worker.HOPELESS)
            self.assertEqual(read(folder / "failed.json")["error"], str(error))
            (folder / "failed.json").unlink()
        for error in (torch.cuda.OutOfMemoryError("out of memory"), OSError("disk"), ValueError("Changed")):
            self.assertRaises(type(error), e14_worker.guarded, folder, lambda: fail(error))
            self.assertFalse((folder / "failed.json").exists())


SLEEPER = "import sys, time; print('up', flush=True); time.sleep(300)"
WORKER = """
import sys, time
sys.path.insert(0, {here!r})
from e14_worker import Stop
stop = Stop({root!r}, int(sys.argv[1]), {grace})
print("up", flush=True)
while True:
    {body}
    time.sleep(0.1)
"""


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "results/e14-variety/night"
        self.root.mkdir(parents=True)
        for context in (redirect_stdout(io.StringIO()), patch.object(design, "runs", lambda: RUNS)):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def finish(self, index):
        """A worker that finishes at once."""
        folder = self.root / design.run_name(RUNS[index])
        return [sys.executable, "-S", "-c", f"import os; os.makedirs({str(folder)!r}); open({str(folder / 'done.json')!r}, 'w').write('0')"]

    def runner(self, command, **options):
        return e14_run.Runner(self.root, command, **dict(dict(used=lambda: 100), **options))

    def test_all_runs_then_nothing_to_do(self):
        self.assertEqual(self.runner(self.finish).run(), "done")
        self.assertEqual(read(self.root / "status.json")["done"], 2)
        self.assertEqual(self.runner(lambda i: self.fail("started again")).run(), "done")

    def test_refuses_a_busy_gpu(self):
        self.assertEqual(self.runner(lambda i: self.fail("started"), used=lambda: 4000).run(), "GPU in use")

    def test_crashes_end_the_run(self):
        started = []
        self.assertEqual(self.runner(lambda i: started.append(i) or [sys.executable, "-S", "-c", "raise SystemExit(1)"]).run(), "failed")
        self.assertEqual(started, [0, 0, 0])

    def test_a_hopeless_failure_is_not_repeated(self):
        started, folder = [], self.root / design.run_name(RUNS[0])
        code = f"import os; os.makedirs({str(folder)!r}); open({str(folder / 'failed.json')!r}, 'w').write('{{\"error\": \"x\"}}'); raise SystemExit(76)"
        for _ in range(2):                             # Also not after a new start.
            self.assertEqual(self.runner(lambda i: started.append(i) or [sys.executable, "-S", "-c", code]).run(), "failed")
        self.assertEqual(started, [0])

    def test_a_worker_that_ends_during_the_stop(self):
        process = Mock(pid=1, poll=Mock(side_effect=[None, None, None, 0]))
        runner = self.runner(None)
        runner.limits = dict(runner.limits, stop_seconds=0)
        with patch.object(e14_run.psutil, "Process", side_effect=e14_run.psutil.NoSuchProcess(1)):
            runner.end(process)
        process.wait.assert_called_once()

    def test_every_imported_file_is_hashed(self):
        here = Path(e14_run.__file__).parent
        for name in e14_run.SOURCES:
            for node in ast.parse((here / f"{name}.py").read_text(encoding="utf-8")).body:
                names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
                for module in names:
                    self.assertTrue(module in e14_run.SOURCES or not (here / f"{module}.py").exists(), f"{name} imports {module}")

    def test_time_limit_counts_all_sessions(self):
        (self.root / "status.json").write_text(json.dumps(dict(active_seconds=read(design.PLAN)["limits"]["active_hours"] * 3600 - 1)))
        runner = self.runner(lambda i: [sys.executable, "-S", "-c", SLEEPER])
        runner.limits = dict(runner.limits, stop_seconds=1)
        self.assertEqual(runner.run(), "time limit")
        self.assertGreaterEqual(read(self.root / "status.json")["active_seconds"], runner.limits["active_hours"] * 3600)

    def test_stop_file_and_ctrl_c_end_a_deaf_worker(self):
        for way in ("file", "ctrl-c"):
            pids, log = [], self.root / f"{design.run_name(RUNS[0])}.log"

            def sleep(seconds):
                time.sleep(seconds)
                if log.exists() and "up" in log.read_text() and not (self.root / "stop.request").exists():
                    if way == "ctrl-c":
                        raise KeyboardInterrupt
                    (self.root / "STOP").touch()
            runner = self.runner(lambda i: [sys.executable, "-S", "-c", SLEEPER], sleep=sleep)
            runner.limits, end = dict(runner.limits, stop_seconds=1), runner.end
            runner.end = lambda process: (pids.append(process), end(process))
            began = time.time()
            self.assertEqual(runner.run(), "stopped")
            self.assertLess(time.time() - began, 30)
            self.assertIsNotNone(pids[0].poll())
            self.assertEqual(self.runner(lambda i: self.fail("started")).run() if way == "file" else "stopped", "stopped")
            (self.root / "STOP").unlink(missing_ok=True)
            log.unlink()

    def worker(self, body, grace, parent):
        code = WORKER.format(here=str(Path(e14_run.__file__).parent), root=str(self.root), grace=grace, body=body)
        process = subprocess.Popen([sys.executable, "-c", code, str(parent)], stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline().strip(), "up")
        return process

    def test_worker_stops_by_itself(self):
        parent = subprocess.Popen([sys.executable, "-S", "-c", SLEEPER], stdout=subprocess.DEVNULL)
        orphan = self.worker("stop()", 60, parent.pid)             # Clean stop when the runner has died.
        parent.kill()
        parent.wait()
        self.assertEqual(orphan.wait(20), 75)
        stuck = self.worker("pass", 1, os.getpid())                # Never looks, so the watcher ends it.
        self.assertIsNone(stuck.poll())
        (self.root / "STOP").touch()
        self.assertEqual(stuck.wait(20), 75)

    def test_output_folder(self):
        base = Path(self.tmp.name) / "results"
        for bad in (base / "e13-state", base / "e14-variety", base / "e13-state/x", Path(self.tmp.name) / "other/night"):
            self.assertRaisesRegex(ValueError, "below results/e14-variety", e14_run.claim, bad)
            self.assertFalse((bad / "job.json").exists())
        (self.root / "something.txt").write_text("keep")
        self.assertRaisesRegex(ValueError, "not from E14", e14_run.claim, self.root)
        new = self.root.with_name("new")
        self.assertEqual(e14_run.claim(new), new.resolve())
        e14_run.claim(new)
        with patch.object(e14_run, "SOURCES", ("e14_run",)):
            self.assertRaisesRegex(ValueError, "differs", e14_run.claim, new)

    def test_nothing_starts_without_approval(self):
        with patch.object(sys, "argv", ["e14_run.py"]), patch.object(e14_run, "claim", side_effect=AssertionError), \
                patch.object(e14_run, "smi", side_effect=AssertionError), patch.object(design, "runs", list):
            e14_run.main()

    def test_priority_and_cores(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import e14_run, psutil, subprocess; e14_run.be_polite(2); "
                "child = subprocess.run([sys.executable, '-c', 'import psutil; p = psutil.Process(); print(int(p.nice()), len(p.cpu_affinity()))'],"
                " capture_output=True, text=True); print(child.stdout)")
        out = subprocess.run([sys.executable, "-c", code, str(Path(e14_run.__file__).parent)], capture_output=True, text=True).stdout.split()
        import psutil
        self.assertEqual(int(out[0]), int(psutil.BELOW_NORMAL_PRIORITY_CLASS))
        self.assertLessEqual(int(out[1]), 2)


RUNS = design.runs()[:2]

if __name__ == "__main__":
    unittest.main()

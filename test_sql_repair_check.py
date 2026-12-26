"""CPU tests of the second check with a tiny model: every step, stopping anywhere, the limits, the switch and the script for Colab."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import torch

from e10_data import checksum, read
import sql_agent_check as program
import sql_agent_train as training
import sql_main
import sql_repair_check as repair
from test_sql_agent import DONE, END, GOLD, ModelFixture, call_text

BAD = "SELECT nothing FROM singer"


class StepTests(ModelFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.plan = read(repair.PLAN)
        cls.plan.update(card="cpu")
        cls.plan["training"].update(updates=2, batch=2, lr=1e-3)
        cls.plan["questions"].update(held_out=3, attempts=[4, 10])
        for name in ("scores", "attempts"):
            cls.plan[name]["sequences"] = 2
        cls.plan["sampled"].update(sequences=4, group=4)
        cls.plan["update"].update(batch=2)
        cls.plan["go"]["failed_attempts"]["min"] = 1
        cls.plan["go"]["greedy_score"]["min"] = 0
        many = [dict(t, id=f"{t['id']}-{i}") for i in range(3) for t in cls.tasks]
        cls.pools = dict(ordinary=many[:4], attempts=many[4:10], held_out=many[:3])
        cls.path = cls.root / "plan.json"
        cls.write(cls.plan)
        cls.enterClassContext(patch.object(repair, "PLAN", cls.path))
        cls.enterClassContext(patch.object(repair, "questions", lambda *_: cls.pools))
        cls.enterClassContext(patch.object(program, "memory_test", lambda: dict(passed=True)))
        cls.enterClassContext(patch.dict(os.environ))
        original = training.play

        def sampler(model, tok, contexts, limit, temperature):
            """Some first queries fail. After that comes the right one."""
            found = []
            for context in contexts:
                text = tok.decode(context)
                gold = next(t["query"] for t in cls.tasks if f"Question: {t['question']}" in text)
                if "<tool_response>" not in text:
                    found.append(call_text((BAD, gold, "SELECT name FROM singer")[torch.randint(3, ()).item()]))
                else:
                    found.append(call_text(gold) if text.rsplit("<tool_response>", 1)[1].startswith("\nError") else DONE)
            return [(tok.encode(t + END, add_special_tokens=False), True) for t in found]
        cls.sampler = staticmethod(sampler)
        cls.enterClassContext(patch.object(training, "play", lambda *a, **k: original(*a, **dict(k, sampler=k.get("sampler") or sampler))))
        cls.whole = cls.store("whole")
        cls.go("whole-machine", cls.whole)

    @classmethod
    def write(cls, plan):
        cls.path.write_text(json.dumps(plan))

    @classmethod
    def store(cls, name):
        folder = cls.root / "stores" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "code.json").write_text("{}")
        return folder

    @classmethod
    def go(cls, machine, store, deadline=float("inf")):
        repair.work(cls.root / machine, store, cls.root / "models", deadline)

    def test_the_whole_check(self):
        folder = self.whole / repair.RUN
        found = read(folder / "report.json")
        saved = read(folder / "corrections.json")
        self.assertEqual(saved["questions"], [t["id"] for t in self.pools["attempts"]])
        self.assertTrue(saved["failed"] and all(x["sql"] == BAD for x in saved["failed"]))
        self.assertEqual(set(found["rules"]), set(self.plan["go"]))
        self.assertEqual(found["unfinished"], {})
        self.assertFalse([n for n, r in found["rules"].items() if r["verdict"] == "incomplete" and n != "another_query_after_a_failure"])
        first, second = (read(folder / n / "settings.json") for n in repair.TRAININGS)
        self.assertNotIn("attempts_sha256", first)
        self.assertIn("attempts_sha256", second)
        self.assertEqual(second["start_sha256"], checksum(folder / "first/adapter/adapter_model.safetensors"))
        self.assertEqual(read(folder / "trained-greedy/settings.json")["adapter"], checksum(folder / "traces/adapter/adapter_model.safetensors"))
        self.assertEqual((found["scores"]["trained-sampled"]["episodes"], found["update"]["longest"]["episodes"]), (12, 8))
        self.assertFalse(list(folder.glob("*/state-*")) + list(folder.glob("*/episodes-*")))
        self.assertEqual(sql_main.manifest_of(folder)["step"], repair.progress(folder))
        for key in ("trace_update_seconds", "sampling_seconds_per_update", "update_seconds"):              # For sql_main_stats.numbers.
            self.assertGreater(found["times"][key], 0)

    def test_a_stop_after_every_unit_gives_the_same_result(self):
        """Every push may be the last one of a machine. Each new machine only has the store."""
        store, plan = self.store("stops"), dict(self.plan, limits=dict(self.plan["limits"], sessions=100))
        self.write(plan)
        self.addCleanup(self.write, self.plan)
        push, numbers = sql_main.Store.push, []

        def once(store_, name, source, step):
            push(store_, name, source, step)
            numbers.append(step)
            if step > max(numbers[:-1], default=0):    # Something new was finished.
                raise SystemExit(75)
        with patch.object(sql_main.Store, "push", once):
            for machine in range(100):
                try:
                    self.go(f"stops-{machine}", store)
                    break
                except SystemExit as stop:
                    self.assertEqual(stop.code, 75)
        self.assertEqual(numbers, sorted(numbers))     # The loop refuses a copy that goes back.
        self.assertGreater(machine, 10)
        mine, whole = store / repair.RUN, self.whole / repair.RUN
        for path in ("first/adapter/adapter_model.safetensors", "traces/adapter/adapter_model.safetensors", "corrections.json"):
            self.assertEqual((mine / path).read_bytes(), (whole / path).read_bytes())
        self.assertEqual([read(p)["records"] == read(whole / "trained-sampled" / p.name)["records"] or
                          [[s["status"] for s in r["samples"]] for r in read(p)["records"]] == [[s["status"] for s in r["samples"]] for r in read(whole / "trained-sampled" / p.name)["records"]]
                          for p in sorted((mine / "trained-sampled").glob("batch-*.json"))], [True] * 3)

    def test_it_stops_with_too_few_failed_attempts(self):
        plan = json.loads(json.dumps(self.plan))
        plan["go"]["failed_attempts"]["min"] = 100
        self.write(plan)
        self.addCleanup(self.write, self.plan)
        store = self.store("few")
        with self.assertRaises(SystemExit) as stop:
            self.go("few", store)
        found = read(store / repair.RUN / "report.json")
        self.assertEqual((stop.exception.code, found["verdict"], found["rules"]["failed_attempts"]["verdict"]), (program.STOP, "no-go", "fail"))
        self.assertFalse((store / repair.RUN / "traces").exists())

    def test_without_corrections_there_are_no_attempts_and_no_rules_about_the_tool(self):
        plan = json.loads(json.dumps(self.plan))
        plan["corrections"]["on"] = False
        self.write(plan)
        self.addCleanup(self.write, self.plan)
        store = self.store("off")
        self.go("off", store)
        folder = store / repair.RUN
        found = read(folder / "report.json")
        self.assertEqual(found["unfinished"], {})
        self.assertFalse((folder / "attempts").exists() or (folder / "corrections.json").exists() or "attempts_sha256" in read(folder / "traces/settings.json"))
        self.assertEqual((found["corrections"], set(found["rules"])), (False, {"memory_limit", "greedy_score", "mixed_questions", "reserved_gib"}))

    def test_the_sessions_are_limited_and_a_failed_memory_test_ends_it(self):
        for number in range(self.plan["limits"]["sessions"]):
            with patch.object(repair, "steps", side_effect=SystemExit(75)), self.assertRaises(SystemExit):
                self.go(f"limit-{number}", self.root / "stores/limit" if number else self.store("limit"))
        self.assertRaisesRegex(ValueError, "All sessions", self.go, "limit-last", self.store("limit"))
        with patch.object(program, "memory_test", lambda: dict(passed=False)), patch.object(repair, "steps", side_effect=AssertionError), self.assertRaises(SystemExit) as stop:
            self.go("memory", self.store("memory"))
        self.assertEqual(stop.exception.code, program.STOP)
        self.assertEqual(read(self.root / "stores/memory" / repair.RUN / "report.json")["verdict"], "no-go")


class ReportTests(unittest.TestCase):
    def folder(self, *, other=8, right=5, changed=12, greedy=45, mixed=30, reserved=12):
        """100 questions with 4 samples: 100 first queries fail, `other` tenths of them are followed by another query, `right` episodes are repaired."""
        folder = Path(self.enterContext(TemporaryDirectory()))
        plan = read(repair.PLAN)

        def sample(reward, sqls=(GOLD,), change=False):
            queries = [dict(sql=s, status="missing_schema" if s == BAD else "ok", seconds=0, verdict="same" if reward and s != BAD else "different") for s in sqls]
            return dict(status="correct" if reward else "wrong", reward=reward, turns=[["", True, "answer"]], queries=queries, rows=2, columns=1, copied=[],
                        changed=change, tokens=10, length=1000)
        samples = [[sample(0) for _ in range(4)] for _ in range(100)]
        for i in range(100):
            samples[i][0] = sample(int(i < right), (BAD, GOLD if i < other * 10 else BAD), i * 100 < changed * 400)
        for i in range(100):                           # The other changes, and as many mixed groups as wanted.
            if right <= i < mixed:
                samples[i][3] = sample(1)
        parts = {"trained-sampled": samples, "trained-greedy": [[sample(int(i < greedy))] for i in range(100)],
                 "first-greedy": [[sample(0)] for _ in range(100)], "attempts": [[sample(0)] for _ in range(384)]}
        for name, rows in parts.items():
            (folder / name).mkdir()
            (folder / name / "batch-001.json").write_text(json.dumps(dict(records=[dict(id=str(i), samples=s) for i, s in enumerate(rows)], seconds=400, peak=2 ** 30, reserved=reserved * 2 ** 30)))
        for name in repair.TRAININGS:
            (folder / name).mkdir()
            (folder / name / "metrics.json").write_text(json.dumps(dict(steps=[dict(seconds=80, loss=1, peak=1, reserved=1)] * 8)))
        (folder / "update").mkdir()
        (folder / "update/update.json").write_text(json.dumps(dict(longest=dict(episodes=32, seconds=64, all_tokens=64000, peak=1, reserved=1))))
        (folder / "memory.json").write_text(json.dumps(dict(passed=True)))
        (folder / "corrections.json").write_text(json.dumps(dict(questions=[], failed=[{}] * plan["go"]["failed_attempts"]["min"])))
        return folder

    def test_the_agreed_limits(self):
        go = read(repair.PLAN)["go"]
        self.assertEqual({k: r.get("min", r.get("max")) for k, r in go.items()},
                         dict(memory_limit=None, failed_attempts=64, another_query_after_a_failure=0.6, repaired=0.04, later_query_changes_result=0.1,
                              greedy_score=0.4, mixed_questions=0.25, reserved_gib=13.0))
        good = repair.report(self.folder())
        self.assertEqual(good["rules"]["repaired"]["value"], 5 / 400)          # Of all episodes, not of the failed ones.
        self.assertEqual((good["times"]["sampling_seconds_per_update"], good["times"]["update_seconds"]), (32, 32))
        values = lambda **k: {n: r["verdict"] for n, r in repair.report(self.folder(**k))["rules"].items()}
        passing = dict(other=6, right=16, changed=10, greedy=40, mixed=25, reserved=13)
        self.assertEqual(set(values(**passing).values()), {"pass"})
        self.assertEqual(repair.report(self.folder(**passing))["verdict"], "go")
        for change, rule in ((dict(other=5), "another_query_after_a_failure"), (dict(right=15), "repaired"), (dict(changed=9), "later_query_changes_result"),
                             (dict(greedy=39), "greedy_score"), (dict(mixed=24), "mixed_questions"), (dict(reserved=14), "reserved_gib")):
            with self.subTest(rule=rule):
                self.assertEqual([n for n, v in values(**{**passing, **change}).items() if v != "pass"], [rule])

    def test_an_unfinished_check_has_no_verdict(self):
        whole = self.folder(other=6, right=16)
        self.assertEqual((repair.report(whole)["verdict"], repair.report(whole)["unfinished"]), ("go", {}))

        def steps(count):
            return lambda data: dict(data, steps=data["steps"][:count])

        def rows(change):
            return lambda data: dict(data, records=change(data["records"]))
        fewer = rows(lambda r: [dict(x, samples=x["samples"][:2]) for x in r])
        one_short = rows(lambda r: r[:-1] + [dict(r[-1], samples=r[-1]["samples"][:-1])])
        twice = rows(lambda r: r[:-1] + r[:1])
        cases = [(n, f"{n}/metrics.json", steps(count)) for n in repair.TRAININGS for count in (0, 3)]
        cases += [(n, f"{n}/metrics.json", None) for n in repair.TRAININGS]
        cases += [(n, f"{n}/batch-001.json", change) for n in ("first-greedy", "attempts", "trained-greedy", "trained-sampled") for change in (None, one_short, twice)]
        cases += [("trained-sampled", "trained-sampled/batch-001.json", fewer), ("update", "update/update.json", None),
                  ("update", "update/update.json", lambda data: dict(longest=dict(data["longest"], episodes=16))), ("corrections", "corrections.json", None)]
        for number, (name, path, change) in enumerate(cases):
            with self.subTest(name=name, number=number):
                good = (whole / path).read_bytes()
                (whole / path).unlink() if change is None else (whole / path).write_text(json.dumps(change(json.loads(good))))
                found = repair.report(whole)
                self.assertEqual((found["verdict"], list(found["unfinished"])), ("incomplete", [name]))
                (whole / path).write_bytes(good)
        for name in repair.TRAININGS:                  # Also if it failed after its last update.
            for count in (3, 8):
                path = whole / name / "metrics.json"
                good = path.read_bytes()
                path.write_text(json.dumps(steps(count)(json.loads(good))))
                (whole / name / "failed.json").write_text(json.dumps(dict(error="Nonfinite weights")))
                found = repair.report(whole)
                self.assertEqual(found["verdict"], "incomplete")
                self.assertIn("Nonfinite weights", found["unfinished"][name])
                (whole / name / "failed.json").unlink()
                path.write_bytes(good)
        self.assertEqual(repair.report(whole)["verdict"], "go")

    def test_an_empty_folder_has_no_verdict(self):
        found = repair.report(Path(self.enterContext(TemporaryDirectory())))
        self.assertEqual((found["verdict"], len(found["unfinished"])), ("incomplete", 8))


class BuildTests(unittest.TestCase):
    def test_the_script_needs_the_approval_and_runs_alone(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.assertRaisesRegex(ValueError, "Needs the owner's yes", repair.build, folder / "check.py", "no")
        with patch("builtins.print"):
            repair.build(folder / "check.py", repair.plan_hash())
        script = (folder / "check.py").read_text(encoding="utf-8")
        compile(script, "check.py", "exec")
        import sql_main_colab
        self.assertIn(repair.RUN, sql_main_colab.needed(folder / "check.py"))
        self.assertIn("CODES = sql_main.session(", script)
        with zipfile.ZipFile(io.BytesIO(sql_main.bundle("sql_repair_check"))) as archive:
            archive.extractall(folder / "alone")
        self.assertFalse((folder / "alone/sql_main_score.py").exists() or (folder / "alone/sql_tasks.py").exists())
        done = subprocess.run([sys.executable, "sql_repair_check.py", "show"], cwd=folder / "alone", capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=""))
        self.assertIn(repair.plan_hash(), done.stdout, done.stderr)

    def test_a_session_starts_this_program_and_unpacks_the_held_out_databases(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder / "tmp").mkdir()
        (folder / "tmp/fake.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(76)\n")
        parts = []
        with patch.object(sql_main, "inputs_ready", lambda tmp, options, deadline: parts.append(options["parts"]) or sys.executable), patch("builtins.print"):
            codes = sql_main.session(folder / "tmp", sql_main.time.time(), dict(program="fake.py", store=str(folder / "store"), hours=1, parts=("supervised", "held_out"), lanes=[[repair.RUN]]))
        self.assertEqual((codes, parts), ([76], [("supervised", "held_out")]))
        said = json.loads((folder / "store/lane-0.log").read_text())
        self.assertEqual((said[0], said[said.index("--lanes") + 1]), ("work", repair.RUN))

    def test_the_switch_changes_both_plans_and_back(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        paths = []
        for source in (repair.PLAN, sql_main.PLAN):
            paths.append(folder / source.name)
            paths[-1].write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
        before = [p.read_bytes() for p in paths]
        repair.switch(False, *paths)
        small, main = map(read, paths)
        self.assertFalse(small["corrections"]["on"] or main["corrections"]["on"])
        self.assertEqual(main["check_plan_sha256"], checksum(paths[0]))
        self.assertRaises(ValueError, repair.switch, False, *paths)
        repair.switch(True, *paths)
        self.assertEqual([p.read_bytes() for p in paths], before)

    def test_the_plan_fixes_the_prompt(self):
        plan = read(repair.PLAN)
        self.assertEqual(plan["answer"]["prompt_sha256"], repair.prompt_hash())
        with patch.object(program, "load_tasks", lambda *_: dict(held_out=[], traces=[])), patch.object(repair.sql_agent, "SYSTEM", "other"):
            self.assertRaisesRegex(ValueError, "The prompt differs", repair.questions, plan, None, None)

    def test_only_questions_that_the_first_check_has_scored(self):
        """The other held-out questions are the second test of the main experiment."""
        known = dict(held_out=[dict(id=f"h{i}") for i in range(300)], traces=[dict(id=f"t{i}") for i in range(1024)])
        plan = read(repair.PLAN)
        with patch.object(program, "load_tasks", lambda *_: known):
            self.assertRaisesRegex(ValueError, "differ from the plan", repair.questions, plan, None, None)
            with patch.object(program, "ids_hash", lambda tasks: "x"):
                plan["questions"]["sha256"] = dict.fromkeys(plan["questions"]["sha256"], "x")
                found = repair.questions(plan, None, None)
        self.assertEqual({n: (t[0]["id"], len(t)) for n, t in found.items()}, dict(ordinary=("t0", 256), attempts=("t256", 384), held_out=("h0", 100)))


if __name__ == "__main__":
    unittest.main()

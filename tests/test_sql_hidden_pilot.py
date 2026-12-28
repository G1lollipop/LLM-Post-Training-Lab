"""CPU tests of the pilot of the hidden-schema experiment. A tiny model, scripted answers, no download, and nothing is sent to Kaggle."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import torch

from e10_data import checksum, read
import sql_agent_check as program
import sql_agent_train as training
import sql_hidden as hidden
import sql_hidden_kaggle as kaggle
import sql_hidden_pilot as pilot
import sql_main
from tests.test_sql_agent import tiny_model
from tests.test_sql_hidden import ONE, TWO, Fixture as Database

PLAN = read(pilot.PLAN)


def small():
    plan = json.loads(json.dumps(PLAN))
    plan["rollouts"].update(questions=6, least=4, sequences=8, group=4)
    plan["grpo"].update(updates=3, batch=2, sequences=8)
    plan["limits"]["stop_margin_seconds"] = 0
    return plan


class LaneTests(Database):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.models = Path(folder.name) / "models"
        (cls.models / "base").mkdir(parents=True)
        tiny_model(cls.models / "base")
        queries = (ONE, TWO, "SELECT city FROM venue")
        tasks = hidden.prepare([dict(id=f"train-{i:04}", db_id="music", question=f"Number {i}?", query=queries[i % 3], sql={}) for i in range(13)], cls.runner)
        cls.parts = tasks[:6], tasks[6:12], {i: tasks[12] for i in PLAN["prompts"]["examples-3"]}
        cls.tasks_by_question = {t["question"]: t for t in tasks}

    def run_lane(self, store, name="examples-0", plan=None):
        plan, talk = plan or small(), pilot.scripted(plan or small())
        talk.tasks.update(self.tasks_by_question)
        with patch.dict(os.environ, {pilot.DRY: "1"}), patch.object(pilot, "questions", lambda *_: self.parts), talk:
            pilot.lane(name, store / name, self.models, time.time() + 9e4, plan)

    def store(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_both_prompts_to_the_result(self):
        store = self.store()
        with patch.object(pilot, "read", lambda p: small() if p == pilot.PLAN else read(p)):
            for name in PLAN["prompts"]:
                self.run_lane(store, name)
                self.assertEqual(pilot.report(store)["verdict"], "incomplete" if name == "examples-0" else "go")
            found = pilot.report(store)
        settings = {name: read(store / name / "grpo/settings.json") for name in PLAN["prompts"]}
        self.assertEqual({s["limits"][0] for s in settings.values()}, {hidden.MAX_CALLS})      # Of this environment, not the 3 of the old one.
        self.assertEqual([read(store / n / "rollouts/settings.json")["examples"] for n in PLAN["prompts"]], [[], ["train-0012"] * 3])
        self.assertEqual((found["prompts"]["examples-0"]["questions"], found["updates"]), (12, 48))
        step = read(store / "examples-0/grpo/metrics.json")["steps"][0]
        self.assertEqual(step["called"], 1)
        self.assertIn("table_missing", step["lookups"]["failures"])

    def test_a_stopped_lane_goes_on_and_ends_with_the_same_weights(self):
        whole, parts, calls = self.store(), self.store(), []

        def stops():
            calls.append(1)
            if len(calls) == 2:
                raise SystemExit(75)

        def answer(talk, tok, context):
            """Right for every second episode. The choice hangs on the numbers of torch, which a resumed run repeats."""
            after = tok.decode(context).rsplit("Question: ", 1)[-1]
            task, done = self.tasks_by_question.get(after.split("<|im_end|>")[0].strip()), after.count("<|im_start|>assistant") - 1
            if task is None or done and "=execute_sql>" in after:
                return "Done."
            return hidden.call_text("execute_sql", task["query"] if torch.rand(1) < .5 else "SELECT id FROM singer")
        with patch.object(pilot.scripted, "answer", answer):
            with patch.object(training, "pause_point", stops), self.assertRaises(SystemExit):
                self.run_lane(parts)
            self.assertEqual(len(list((parts / "examples-0/grpo").glob("rollout-*.jsonl"))), 1)
            batches = {p.name: checksum(p) for p in (parts / "examples-0/rollouts").glob("batch-*.json")}
            self.run_lane(parts)
            self.run_lane(whole)
        self.assertEqual({p.name: checksum(p) for p in (parts / "examples-0/rollouts").glob("batch-*.json")}, batches)      # Played once.
        steps = [read(s / "examples-0/grpo/metrics.json")["steps"] for s in (whole, parts)]
        self.assertTrue(any(s["applied"] for s in steps[0]))
        self.assertEqual(*([(s["score"], s["grad_norm"]) for s in run] for run in steps))
        self.assertEqual(*(checksum(s / "examples-0/grpo/adapter/adapter_model.safetensors") for s in (whole, parts)))

    def test_the_updates_keep_their_time(self):
        """Without time for all rollouts the lane goes on with the updates, but not with too few questions."""
        plan, store = small(), self.store()
        real = program.play_all

        def slow(*args, **more):
            clock = args[5]
            enter, seen = type(clock).__enter__, []

            def limited(self):
                seen.append(1)
                if len(seen) > allowed:
                    raise SystemExit(program.PAUSED)
                return enter(self)
            with patch.object(program.Clock, "__enter__", limited):
                return real(*args, **more)
        allowed = 1
        with patch.object(program, "play_all", slow), self.assertRaises(SystemExit):
            self.run_lane(store, plan=plan)
        self.assertFalse((store / "examples-0/grpo").exists())
        allowed = 1                                    # One more batch of two questions, so four in all.
        with patch.object(program, "play_all", slow):
            self.run_lane(store, plan=plan)
        self.assertEqual(len(program.batches(store / "examples-0", "rollouts")), 2)
        self.assertTrue((store / "examples-0/grpo/adapter/progress.json").exists())

    def test_too_much_memory_ends_only_this_prompt(self):
        store = self.store()
        with patch.object(pilot, "worst_batch", lambda *_: dict(reserved_gib=14.5)), self.assertRaises(SystemExit) as stopped:
            self.run_lane(store)
        self.assertEqual(stopped.exception.code, program.STOP)
        self.assertIn("14.5 GiB", read(store / "examples-0/failed.json")["error"])
        with self.assertRaises(SystemExit):            # It does not start again.
            self.run_lane(store)
        with patch.object(pilot, "read", lambda p: small() if p == pilot.PLAN else read(p)):
            self.run_lane(store, "examples-3")
            found = pilot.report(store)
        self.assertEqual((found["verdict"], found["prompt"]), ("go", "examples-3"))

    def test_the_longest_episode_really_is_the_longest(self):
        """Every observation as long as possible, and all generated tokens used."""
        tok, task = training_tokenizer(self.models), self.parts[0][1]
        longest = pilot.longest_episode(tok, [task], [])
        episode, length = hidden.HiddenEpisode(task, self.runner), len(hidden.prompt_ids(tok, task)) + sql_agent_limit()
        rows = ", ".join(["'" + "9" * 90 + "'"] * 8)
        for i in range(hidden.MAX_CALLS):              # One token for each byte, as this tokenizer always has it.
            length += len(tok.encode(sql_text(episode.step(hidden.call_text("execute_sql", f"SELECT {i}, {rows} FROM singer, singer AS b"), True)), add_special_tokens=False))
        self.assertLessEqual(length, longest)
        self.assertGreater(length, longest - 600)

    def test_the_sqlite_of_this_system(self):
        pilot.runner_test()
        with patch("sql_hidden_runner.HiddenRunner.run", lambda *_: SimpleNamespace(ok=True, tables=("other",), closed=False)), self.assertRaises(ValueError):
            pilot.runner_test()


def training_tokenizer(models):
    from sql_train import load_tokenizer
    return load_tokenizer(models / "base")


def sql_agent_limit():
    from sql_agent import MAX_NEW
    return MAX_NEW


def sql_text(observation):
    from sql_agent import observation_text
    return observation_text(observation)


class RuleTests(unittest.TestCase):
    def values(self, mixed=0.4, **other):
        ids = [f"train-{i}" for i in range(100)]
        gates = dict(dict(table_missing=.33, different_tables=.4, mixed=mixed, guesses=.1, repeated=.3, reserved_gib=12.1, update_seconds=340), **other)
        return dict(gates=gates, asked=ids, mixed_questions=ids[:round(100 * mixed)])

    def test_every_gate(self):
        self.assertTrue(all(pilot.judged(self.values(), PLAN).values()))
        for gate, value in dict(table_missing=.19, different_tables=.19, mixed=.29, guesses=.21, repeated=.46, reserved_gib=14.1, update_seconds=451).items():
            self.assertEqual([k for k, ok in pilot.judged(self.values(**{gate: value}) if gate != "mixed" else self.values(value), PLAN).items() if not ok], [gate])
            self.assertTrue(pilot.judged(self.values(**({gate: PLAN["gates"][gate][1]})), PLAN)[gate])           # The limit itself passes.

    def test_the_prompt(self):
        good, bad, failed = self.values(), self.values(.1), dict(error="x")
        for none, three, expected in ((good, self.values(.49), "examples-0"), (good, self.values(.5), "examples-3"), (self.values(.5), good, "examples-0"), (bad, good, "examples-3"),
                                      (good, bad, "examples-0"), (bad, bad, None), (failed, good, "examples-3"), (good, failed, "examples-0"), (failed, failed, None)):
            self.assertEqual(pilot.choose({"examples-0": none, "examples-3": three}, PLAN), expected)

    def test_the_settings_fit_together(self):
        limits, sizes = PLAN["limits"], PLAN["full_run"]["sizes"]
        self.assertLessEqual(limits["hours"] * 3600, limits["hard_seconds"])
        self.assertEqual(sizes[-1]["seconds"], PLAN["gates"]["update_seconds"][1])
        self.assertEqual(len({s["updates"] * s["seconds"] for s in sizes}), 1)                 # Every size costs the same time.
        for part in ("rollouts", "grpo"):
            self.assertRegex(PLAN["questions_sha256"][part], "^[0-9a-f]{64}$")


class KernelTests(unittest.TestCase):
    def folder(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def test_nothing_is_built_without_the_hash(self):
        target = self.folder() / "kernel"
        for value in (None, "", sql_main.plan_hash()):
            with self.assertRaises(ValueError):
                kaggle.build(target, value, "owner")
        self.assertFalse(target.exists())

    def test_the_kernel_is_private_and_runs_alone(self):
        target = self.folder()
        kaggle.build(target / "kernel", pilot.plan_hash(), "owner")
        meta, script = read(target / "kernel/kernel-metadata.json"), (target / "kernel/kernel.py").read_text(encoding="utf-8")
        self.assertEqual((meta["is_private"], meta["machine_shape"], meta["kernel_sources"]), (True, "NvidiaTeslaT4", []))
        self.assertIn("sql_hidden_pilot.session(Path(tmp), BEGAN, {'store': '/kaggle/working/hidden-pilot'", script)
        compile(script, "kernel.py", "exec")
        with zipfile.ZipFile(io.BytesIO(pilot.packed())) as archive:
            names = archive.namelist()
            archive.extractall(target / "code")
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse({"sql_main_score.py", "sql_tasks.py", "sql_hidden_stats.py", "e13_kaggle.py"} & set(names))
        code = "import sql_hidden_pilot as p, sql_hidden, sql_hidden_runner, sql_hidden_check, sql_agent_train; p.runner_test(); print(p.plan_hash())"
        done = subprocess.run([sys.executable, "-c", code], cwd=target / "code", env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, pilot.plan_hash()), done.stderr)

    def test_all_sessions_together_have_one_time_limit(self):
        folder, asked = self.folder(), []
        code, inputs = folder / "code", folder / "input"
        code.mkdir()
        shutil.copyfile(pilot.PLAN, code / pilot.PLAN.name)
        fake = lambda tmp, began, options: asked.append(options) or [0, 0]
        options = lambda name, **more: dict(store=str(folder / name / "hidden-pilot"), after=str(inputs), **more)
        with patch.object(sql_main, "session", fake):
            pilot.session(code, time.time() - 3600, options("first"))
            self.assertAlmostEqual(asked[0]["hours"], PLAN["limits"]["hours"], 3)
            self.assertEqual((asked[0]["lanes"], asked[0]["program"]), ([["examples-0"], ["examples-3"]], "sql_hidden_pilot.py"))
            with self.assertRaises(ValueError):        # The output of the first one is missing.
                pilot.session(code, time.time(), options("second", goes_on=True))
            shutil.copytree(folder / "first", inputs / "kernel")
            pilot.session(code, time.time(), options("second", goes_on=True))
            self.assertAlmostEqual(asked[1]["hours"], PLAN["limits"]["hours"] - 1, 2)
            (code / "more.py").write_text("")
            with self.assertRaises(ValueError):        # Other code.
                pilot.session(code, time.time(), options("third", goes_on=True))
            (code / "more.py").unlink()
            log = inputs / "kernel/hidden-pilot/log.json"
            log.write_text(json.dumps([dict(seconds=2.4 * 3600)]))
            with self.assertRaises(ValueError):
                pilot.session(code, time.time(), options("fourth", goes_on=True))
        self.assertEqual(len(asked), 2)


class Kaggle:
    """Stands for the client. Nothing leaves this computer."""
    config_values = dict(username="owner")

    def __init__(self, answer):
        self.answer, self.pushed = answer, []

    def kernels_push(self, folder, timeout, acc):
        self.pushed.append((timeout, acc))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class StartTests(unittest.TestCase):
    def test_a_session_is_submitted_only_once(self):
        with TemporaryDirectory() as folder, patch("e13_kaggle.quota", lambda api: dict(left=9.2)), patch("e13_kaggle.absent", lambda *_: True):
            api = Kaggle(SimpleNamespace(version_number=1, error=None))
            with self.assertRaises(ValueError):
                kaggle.start(api, folder, "wrong")
            self.assertEqual(api.pushed, [])
            kaggle.start(api, folder, pilot.plan_hash())
            self.assertEqual(api.pushed, [("9000", "NvidiaTeslaT4")])
            with patch("e13_kaggle.status", lambda *_: "RUNNING"), self.assertRaises(ValueError):
                kaggle.start(api, folder, pilot.plan_hash())
            self.assertEqual(len(api.pushed), 1)

    def test_an_unclear_answer_never_leads_to_a_second_one(self):
        with TemporaryDirectory() as folder, patch("e13_kaggle.quota", lambda api: dict(left=9.2)), patch("e13_kaggle.absent", lambda *_: True):
            api = Kaggle(OSError("no answer"))
            with self.assertRaises(ValueError):
                kaggle.start(api, folder, pilot.plan_hash())
            with patch("sql_main_kaggle.state_of", lambda *_: None), self.assertRaises(ValueError):
                kaggle.start(api, folder, pilot.plan_hash())
            self.assertEqual(len(api.pushed), 1)

    def test_a_week_without_enough_hours(self):
        api = Kaggle(None)
        with TemporaryDirectory() as folder, patch("e13_kaggle.quota", lambda api: dict(left=2.6)), self.assertRaises(ValueError):
            kaggle.start(api, folder, pilot.plan_hash())
        self.assertEqual(api.pushed, [])


if __name__ == "__main__":
    unittest.main()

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
    plan["rollouts"].update(questions=6, sequences=8, group=4)
    plan["grpo"].update(updates=3, batch=2, sequences=8)
    plan["least"] = dict(questions=8, updates=2)
    plan["limits"]["stop_margin_seconds"] = 0
    return plan


class Lanes(Database):
    COUNTS = 6, 6

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.models = Path(folder.name) / "models"
        (cls.models / "base").mkdir(parents=True)
        tiny_model(cls.models / "base")
        queries = (ONE, TWO, "SELECT city FROM venue")
        tasks = hidden.prepare([dict(id=f"train-{i:04}", db_id="music", question=f"Number {i}?", query=queries[i % 3], sql={}) for i in range(sum(cls.COUNTS) + 1)], cls.runner)
        cls.parts = tasks[:cls.COUNTS[0]], tasks[cls.COUNTS[0]:-1], {i: tasks[-1] for i in PLAN["prompts"]["examples-3"]}
        cls.tasks_by_question = {t["question"]: t for t in tasks}

    def store(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)


class LaneTests(Lanes):
    def run_lane(self, store, name="examples-0", plan=None):
        plan, talk = plan or small(), pilot.scripted(plan or small())
        talk.tasks.update(self.tasks_by_question)
        with patch.dict(os.environ, {pilot.DRY: "1"}), patch.object(pilot, "questions", lambda *_: self.parts), talk:
            pilot.lane(name, store / name, self.models, time.time() + 9e4, plan)

    def test_both_prompts_to_the_result(self):
        store = self.store()
        with patch.object(pilot, "read", lambda p: small() if p == pilot.PLAN else read(p)):
            for name in PLAN["prompts"]:
                self.run_lane(store, name)
                self.assertEqual(pilot.report(store)["unknown"], ["examples-3"] if name == "examples-0" else [])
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
        with patch.object(pilot.scripted, "answer", answer), patch.object(pilot, "worst_batch", lambda *_: dict(reserved_gib=12.0)):
            with patch.object(training, "pause_point", stops), self.assertRaises(SystemExit):
                self.run_lane(parts)
            self.assertEqual(len(list((parts / "examples-0/grpo").glob("rollout-*.jsonl"))), 1)
            batches = {p.name: checksum(p) for p in (parts / "examples-0/rollouts").glob("batch-*.json")}
            self.run_lane(parts)
            self.run_lane(whole)
        self.assertEqual({p.name: checksum(p) for p in (parts / "examples-0/rollouts").glob("batch-*.json")}, batches)      # Played once.
        steps = [read(s / "examples-0/grpo/metrics.json")["steps"] for s in (whole, parts)]
        self.assertEqual(read(parts / "examples-0/grpo/steps.json")["steps"], steps[1])
        self.assertTrue(any(s["applied"] for s in steps[0]))
        self.assertEqual(*([(s["score"], s["grad_norm"]) for s in run] for run in steps))
        self.assertEqual(*(checksum(s / "examples-0/grpo/adapter/adapter_model.safetensors") for s in (whole, parts)))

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


class SessionTests(Lanes):
    """The real session(), lane(), train() and report() with the limits of the plan. The clock is set by hand: the lanes begin after 700 seconds, and each
    batch and each update takes a given time. A batch has 1 question instead of 8. The weights do not change, which LaneTests covers."""
    COUNTS = 12, 8

    def play(self, *sessions, setup=(700, 700)):
        """`sessions`: for each session {prompt: (seconds of a batch, seconds of an update, the update that crashes)}. Returns the store and the report."""
        plan, folder, now = json.loads(json.dumps(PLAN)), self.store(), [1e6]
        plan["rollouts"].update(questions=12, sequences=4)
        plan["grpo"].update(batch=1, sequences=4)
        plan["least"]["questions"] = 10
        code, store, real = folder / "code", folder / "hidden-pilot", training.play
        code.mkdir()
        shutil.copyfile(pilot.PLAN, code / pilot.PLAN.name)

        def lanes(tmp, began, options):
            codes = []
            for name, in options["lanes"]:
                batch, update, crash = self.now[name]
                now[0], played = began + self.setup, []

                def play(*args, **more):
                    if "examples" not in more:         # Of an update.
                        played.append(1)
                        if len(played) == crash:
                            raise RuntimeError("CUDA error: the card is gone")
                    now[0] += batch if "examples" in more else update
                    return real(*args, **more)
                try:
                    with patch.object(training, "play", play):
                        pilot.lane(name, store / name, self.models, began + options["hours"] * 3600 - sql_main.RESERVE, plan)
                    codes.append(0)
                except SystemExit as error:
                    codes.append(error.code)
                except Exception:                      # The process of this card ends with a traceback.
                    codes.append(1)
                self.ends.append((now[0] - began) / 3600)
            now[0] = began + max(self.ends[-2:]) * 3600
            return codes
        talk, self.ends = pilot.scripted(plan), []
        talk.tasks.update(self.tasks_by_question)
        # Every second episode is right, so that every gate but that of the time passes.
        answers = lambda talk, tok, context: self.half(tok.decode(context))
        with (patch.object(pilot, "questions", lambda *_: self.parts), patch.object(pilot, "read", lambda p: plan if Path(p).name == pilot.PLAN.name else read(p)),
              patch("time.time", lambda: now[0]), patch("time.perf_counter", lambda: now[0]), patch.object(sql_main, "session", lanes), patch.object(pilot.scripted, "answer", answers),
              patch.object(pilot, "worst_batch", lambda *_: dict(reserved_gib=12.0)), patch.object(training, "learn", lambda *_: dict(grad_norm=0., applied=False, trained=0, entropy=0.)),
              patch.dict(os.environ), talk):
            for self.now, self.setup in zip(sessions, setup):
                pilot.session(code, now[0], dict(store=str(store), after=str(folder / "none")))
            return store, pilot.report(store)

    def half(self, text):
        after = text.rsplit("Question: ", 1)[-1]
        task, done = self.tasks_by_question.get(after.split("<|im_end|>")[0].strip()), after.count("<|im_start|>assistant") - 1
        if task is None:
            return "Done."
        if done == 0:                                  # One of two episodes looks at the right tables, the other one at nothing.
            self.turn = getattr(self, "turn", 0) + 1
            return hidden.call_text("list_tables", None) if self.turn % 2 else hidden.call_text("execute_sql", "SELECT 1")
        ways = [(tool, value) for tool, value, _ in hidden.trace_calls(task)]
        return "Done." if "=execute_sql>" in after or done >= len(ways) else hidden.call_text(*ways[done])

    def test_a_slow_prompt_fails_and_the_other_one_keeps_its_answer(self):
        """The example of the review. There 500 seconds for an update left one out, and nobody got an answer. A reserve alone does not help at (500, 600)."""
        for batch, update, finished, out in ((340, 450, 8, False), (340, 500, 8, False), (500, 600, 7, True), (900, 1000, 5, True)):
            with self.subTest(batch=batch, update=update):
                store, found = self.play({"examples-0": (300, 380, None), "examples-3": (batch, update, None)})
                three = found["prompts"]["examples-3"]
                self.assertEqual((found["verdict"], found["prompt"], found["updates"], found["unknown"]), ("go", "examples-0", 32, []))
                self.assertEqual((three["updates"], bool(three.get("out_of_time"))), (finished, out))
                self.assertEqual(three["passed"]["update_seconds"], update <= 450)
                self.assertEqual({k for k, ok in three["passed"].items() if not ok}, set() if update <= 450 else {"update_seconds"})
                self.assertAlmostEqual(three["gates"]["update_seconds"], update)
                self.assertLessEqual(found["hours"], PLAN["limits"]["hours"])
                self.assertEqual(set(read(store / pilot.FILES)), set(pilot.contents(store)))

    def test_a_crashed_card_does_not_cost_the_other_answer(self):
        good, first, sixth = (300, 380, None), (300, 380, 1), (300, 380, 6)
        _, found = self.play({"examples-0": good, "examples-3": first})
        self.assertEqual((found["verdict"], found["prompt"], found["unknown"], found["prompts"]["examples-3"]), ("go", "examples-0", ["examples-3"], None))
        _, found = self.play({"examples-0": first, "examples-3": good})
        self.assertEqual((found["verdict"], found["prompt"], found["unknown"]), ("go", "examples-3", ["examples-0"]))
        _, found = self.play({"examples-0": sixth, "examples-3": good})                      # Five updates are enough.
        self.assertEqual((found["verdict"], found["prompt"], found["unknown"], found["prompts"]["examples-0"]["updates"]), ("go", "examples-0", [], 5))
        store, found = self.play({"examples-0": first, "examples-3": (300, 700, None)})      # The other one is too slow, so nothing is decided.
        self.assertEqual((found["verdict"], found["prompt"], found["unknown"]), ("incomplete", None, ["examples-0"]))
        self.assertEqual(read(store / "log.json")[0]["codes"], [1, program.PAUSED])

    def test_a_later_session_has_less_time(self):
        """That is not the fault of a prompt, so the finished updates decide. A finished prompt gets no more episodes."""
        crash, slow = (300, 380, 2), (300, 440, None)
        store, found = self.play(dict.fromkeys(PLAN["prompts"], crash), dict.fromkeys(PLAN["prompts"], slow), setup=(700, 2500))
        self.assertEqual([s["codes"] for s in read(store / "log.json")], [[1, 1], [program.PAUSED] * 2])
        self.assertLessEqual(found["hours"], PLAN["limits"]["hours"])
        self.assertEqual((found["verdict"], found["prompts"]["examples-0"]["updates"]), ("go", PLAN["least"]["updates"]))
        store, found = self.play({"examples-0": (300, 460, None), "examples-3": crash}, dict.fromkeys(PLAN["prompts"], slow))
        self.assertEqual(found["prompts"]["examples-0"]["questions"], len(program.batches(store / "examples-0", "rollouts")) + 8)
        self.assertEqual(read(store / "log.json")[1]["codes"][0], 0)


class RuleTests(unittest.TestCase):
    def values(self, mixed=0.4, **other):
        ids = [f"train-{i}" for i in range(100)]
        gates = dict(dict(table_missing=.33, different_tables=.4, mixed=mixed, guesses=.1, repeated=.3, reserved_gib=12.1, update_seconds=340), **other)
        return dict(gates=gates, asked=ids, mixed_questions=ids[:round(100 * (mixed or 0))])

    def test_every_gate(self):
        self.assertTrue(all(pilot.judged(self.values(), PLAN).values()))
        for gate, value in dict(table_missing=.19, different_tables=.19, mixed=.29, guesses=.21, repeated=.46, reserved_gib=14.1, update_seconds=451).items():
            self.assertEqual([k for k, ok in pilot.judged(self.values(**{gate: value}) if gate != "mixed" else self.values(value), PLAN).items() if not ok], [gate])
            self.assertTrue(pilot.judged(self.values(**({gate: PLAN["gates"][gate][1]})), PLAN)[gate])           # The limit itself passes.
            self.assertFalse(pilot.judged(self.values(**({gate: None})), PLAN)[gate])
        self.assertEqual([k for k, ok in pilot.judged(dict(self.values(), out_of_time=True), PLAN).items() if not ok], ["update_seconds"])

    def test_the_prompt(self):
        good, bad, failed = self.values(), self.values(.1), dict(error="x")
        for none, three, expected in ((good, self.values(.49), "examples-0"), (good, self.values(.5), "examples-3"), (self.values(.5), good, "examples-0"), (bad, good, "examples-3"),
                                      (good, bad, "examples-0"), (bad, bad, None), (failed, good, "examples-3"), (good, failed, "examples-0"), (failed, failed, None)):
            self.assertEqual(pilot.choose({"examples-0": none, "examples-3": three}, PLAN), expected)

    def test_the_settings_fit_together(self):
        limits, sizes = PLAN["limits"], PLAN["full_run"]["sizes"]
        self.assertLessEqual(limits["hours"] * 3600, limits["hard_seconds"])
        self.assertEqual(sizes[-1]["seconds"], PLAN["gates"]["update_seconds"][1])
        self.assertGreater(limits["update_reserve_seconds"], sizes[-1]["seconds"])             # So a prompt that passes has the time for all updates.
        self.assertLessEqual(PLAN["least"]["updates"], PLAN["grpo"]["updates"])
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
        self.assertLess(len(script), 700_000)          # Kaggle took 604,000 before.
        self.assertEqual({n: (target / "code" / n).read_bytes() for n in names if n.endswith(".json")},
                         {n: (pilot.HERE / n).read_bytes().replace(b"\r\n", b"\n") for n in names if n.endswith(".json")})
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
            pilot.session(code, time.time(), options("second", goes_on=True, lost=360))
            self.assertAlmostEqual(asked[1]["hours"], PLAN["limits"]["hours"] - 1.1, 2)
            self.assertAlmostEqual(pilot.spent(folder / "second/hidden-pilot") / 3600, 1.1, 2)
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

    def session(self, folder, files, state="COMPLETE", pages=1, damaged=(), log=None):
        """A folder with one session that has ended, and a client that gives its `files` in pages."""
        api, rows = Kaggle(SimpleNamespace(version_number=1, error=None)), sorted(files.items())
        kaggle.start(api, folder, pilot.plan_hash())
        size = -(-len(rows) // pages)

        def output(kernel, path, quiet, page_token, page_size):
            at = int(page_token or 0)
            for name, data in rows[at:at + size]:
                target = Path(path, pilot.NAME, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"error page" if name in damaged else data)
            if log and not page_token:
                Path(path).mkdir(parents=True, exist_ok=True)
                Path(path, kernel.split("/")[1] + ".log").write_text(log)
            return [], str(at + size) if at + size < len(rows) else ""
        api.kernels_output = output
        return api, patch("sql_main_kaggle.state_of", lambda *_: state)

    def files(self, folder, seconds=600):
        """What a session leaves whose cards both ran out of memory: a finished pilot without a prompt."""
        store = Path(folder) / "store"
        for name in PLAN["prompts"]:
            (store / name).mkdir(parents=True)
            (store / name / "failed.json").write_text('{"error": "out of memory"}')
        (store / "pilot.json").write_text("{}")
        (store / pilot.FILES).write_text(json.dumps(pilot.contents(store)))
        (store / "log.json").write_text(json.dumps([dict(seconds=seconds, codes=[76, 76])]))
        return {p.relative_to(store).as_posix(): p.read_bytes() for p in store.rglob("*") if p.is_file()}

    def test_a_download_is_whole_and_a_finished_pilot_never_starts_again(self):
        with patch("e13_kaggle.quota", lambda api: dict(left=9.2)), patch("e13_kaggle.absent", lambda *_: True):
            with TemporaryDirectory() as folder, TemporaryDirectory() as other:
                api, ended = self.session(folder, self.files(other), pages=3)
                with ended:
                    self.assertEqual(kaggle.download(api, folder)["verdict"], "stop")
                    with self.assertRaisesRegex(ValueError, "has its answer"):
                        kaggle.start(api, folder, pilot.plan_hash())
                self.assertEqual(len(api.pushed), 1)
            for missing, damaged in (("examples-3/failed.json", ()), (None, ("examples-0/failed.json",))):
                with TemporaryDirectory() as folder, TemporaryDirectory() as other:
                    api, ended = self.session(folder, {k: v for k, v in self.files(other).items() if k != missing}, damaged=damaged)
                    with ended, self.assertRaisesRegex(ValueError, "missing or damaged"):
                        kaggle.download(api, folder)
                    self.assertFalse((Path(folder) / "part-1/downloaded.json").exists())

    def test_a_session_that_broke_off_goes_on(self):
        with patch("e13_kaggle.quota", lambda api: dict(left=9.2)), patch("e13_kaggle.absent", lambda *_: True), TemporaryDirectory() as folder, TemporaryDirectory() as other:
            files = {k: v for k, v in self.files(other).items() if not k.endswith("failed.json") and k != pilot.FILES}
            api, ended = self.session(folder, files, "ERROR")
            with ended:
                self.assertEqual(kaggle.download(api, folder)["verdict"], "incomplete")
                kaggle.start(api, folder, pilot.plan_hash())
            first, second = (read(Path(folder) / f"part-{i}/kernel-metadata.json") for i in (1, 2))
            self.assertEqual(second["kernel_sources"], [first["id"]])
            self.assertAlmostEqual(read(Path(folder) / "part-2/claim.json")["hours"], PLAN["limits"]["hours"] - 1 / 6, 3)

    def test_a_session_without_results(self):
        """Its time is that of Kaggle's log. If nobody knows the time, it counts as a whole session, so the approved hours are never exceeded."""
        log = json.dumps([dict(stream_name="stderr", time=t, data="x") for t in (12.5, 90.0)])
        with patch("e13_kaggle.quota", lambda api: dict(left=9.2)), patch("e13_kaggle.absent", lambda *_: True):
            with TemporaryDirectory() as folder:
                api, ended = self.session(folder, {}, "ERROR", log=log)
                with ended:
                    kaggle.download(api, folder)
                    kaggle.start(api, folder, pilot.plan_hash())
                self.assertEqual(len(api.pushed), 2)
                first, second = (read(Path(folder) / f"part-{i}/kernel-metadata.json") for i in (1, 2))
                self.assertNotEqual(first["id"], second["id"])
                self.assertEqual(second["kernel_sources"], [])
                self.assertIn("'goes_on': False, 'lost': 90.0", (Path(folder) / "part-2/kernel.py").read_text(encoding="utf-8")[-400:])
                self.assertAlmostEqual(read(Path(folder) / "part-2/claim.json")["hours"], PLAN["limits"]["hours"] - 90 / 3600)
            for state, message in (("ERROR", "used up"), ("COMPLETE", "Repeat the download")):
                with TemporaryDirectory() as folder:
                    api, ended = self.session(folder, {}, state)
                    with ended, self.assertRaisesRegex(ValueError, message):
                        kaggle.download(api, folder)
                        kaggle.start(api, folder, pilot.plan_hash())
                    self.assertEqual(len(api.pushed), 1)

    def test_a_week_without_enough_hours(self):
        api = Kaggle(None)
        with TemporaryDirectory() as folder, patch("e13_kaggle.quota", lambda api: dict(left=2.6)), self.assertRaises(ValueError):
            kaggle.start(api, folder, pilot.plan_hash())
        self.assertEqual(api.pushed, [])


if __name__ == "__main__":
    unittest.main()

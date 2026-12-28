"""CPU tests of the full run of the hidden-schema experiment: both arms, their sessions, and the Kaggle commands. A tiny model, scripted answers, no
download, and nothing is sent to Kaggle. sql_hidden_full_dry.py rehearses whole sessions with real processes."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from e10_data import checksum, read
import spider_data
import sql_agent_check as program
import sql_agent_train as training
import sql_hidden as hidden
import sql_hidden_full as full
import sql_hidden_full_kaggle as kaggle
import sql_hidden_pilot as pilot
import sql_main
from tests.test_sql_agent import tiny_model
from tests.test_sql_hidden import ONE, TWO, Fixture as Database
from tests.test_sql_hidden_pilot import Kaggle

PLAN = read(full.PLAN)


def small(**own):
    plan = json.loads(json.dumps(PLAN))
    plan["grpo"].update(updates=3, batch=2, sequences=4, group=2)
    plan["rollouts"].update(sequences=4, group=2)
    plan["self"].update(dict(updates=3, batch=4), **own)
    plan["longest_episode"], plan["limits"]["stop_margin_seconds"] = 10 ** 6, 0
    return plan


class Folders(unittest.TestCase):
    def folder(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)


class RuleTests(unittest.TestCase):
    def test_the_settings_fit_together(self):
        grpo, own, times, limits = PLAN["grpo"], PLAN["self"], PLAN["pilot_times"], PLAN["limits"]
        first = read(pilot.PLAN)
        self.assertEqual((PLAN["seeds"], grpo["updates"]), ([301, 302, 303], 32))
        self.assertEqual({k: v for k, v in grpo.items() if k != "updates"}, {k: v for k, v in first["grpo"].items() if k != "updates"})       # As in the pilot.
        self.assertEqual({k: PLAN["rollouts"][k] for k in ("sequences", "group", "temperature", "dtype")}, {k: grpo[k] for k in ("sequences", "group", "temperature", "dtype")})
        self.assertEqual(PLAN["rollouts"]["sequences"], grpo["batch"] * grpo["group"])       # One batch has the questions of one update.
        hours = full.expected(PLAN)
        self.assertLessEqual(hours["self"], hours["grpo"])                                  # The compute rule, and one update more would break it.
        left = (hours["grpo"] - hours["self"]) * 3600
        self.assertLess(left, own["batch"] * times["right_episode_tokens"] / 1000 * times["training_of_1000_tokens"])
        self.assertLess(hours["session"], limits["hours"])
        self.assertLessEqual(limits["hours"] * 3600, limits["hard_seconds"])
        self.assertLessEqual(len(PLAN["seeds"]) * limits["hours"], limits["all_hours"])
        self.assertLessEqual(limits["all_hours"] + 2.2, 15 + 1e-9)                           # With the pilot, as the owner was told.

    def test_the_updates_of_self(self):
        for right, updates in ((0, 0), (1, 0), (5, 0), (6, 1), (138, 25), (139, 26), (240, 26), (1024, 26)):
            tasks, recipe = full.supervised(PLAN, 301, [dict(id=str(i)) for i in range(right)])
            self.assertEqual((recipe["updates"], len(tasks)), (updates, updates * 16))
            seen = [sum(t["id"] == str(i) for t in tasks) for i in range(right)]
            self.assertLessEqual(max(seen, default=0), PLAN["passes"])
            self.assertLessEqual(max(seen, default=0) - min(seen, default=0), 1)            # No episode twice before every one was seen.
        self.assertNotEqual(*([t["id"] for t in full.supervised(PLAN, s, [dict(id=str(i)) for i in range(200)])[0]] for s in (301, 302)))

    def test_no_question_twice_and_none_of_the_pilot(self):
        items = [dict(id=f"train-{i:04}", db_id=f"db{i % 7}", query=f"SELECT {i // 2}", question=f"{i}?") for i in range(4000)]       # Two wordings for each query.
        for i, x in enumerate(items):
            x["db_id"] = f"db{i // 2 % 7}"
        key = lambda x: (x["db_id"], x["query"])
        with patch.object(spider_data, "load_part", lambda part: items):
            found = full.unused(PLAN)
            first = read(pilot.PLAN)
            import sql_hidden_check as before
            seen = {key(x) for x in before.one_wording(items, read(before.CONFIG)["salt"])[:before.LOOKED_AT]}
            fresh = [x for x in before.one_wording(items, first["salt"]) if key(x) not in seen]
            seen |= {key(x) for x in fresh[:160]}
            self.assertEqual((len(seen), len(found), len({key(x) for x in found})), (360, 1640, 1640))
            self.assertFalse(seen & {key(x) for x in found})
            plan = json.loads(json.dumps(PLAN))
            plan["questions_sha256"] = {str(s): program.ids_hash(found[i * 256:(i + 1) * 256]) for i, s in enumerate(PLAN["seeds"])}
            parts = [full.items_of(plan, s) for s in PLAN["seeds"]]
            self.assertEqual(len({key(x) for part in parts for x in part}), 768)
            with self.assertRaisesRegex(ValueError, "differ from the plan"):
                full.items_of(PLAN, 301)

    def test_only_known_runs(self):
        self.assertEqual(full.split("s302-self"), (302, "self"))
        for name in ("s302-same", "x302-self", "s-self", "s302"):
            with self.assertRaises(ValueError):
                full.split(name)

    def test_the_hash_covers_the_archive_the_scoring_and_the_verdicts(self):
        with zipfile.ZipFile(io.BytesIO(full.packed())) as archive:
            self.assertEqual(set(archive.namelist()) - set(full.files()), set())
            self.assertFalse({"sql_hidden_score.py", "sql_hidden_full_dry.py", "e13_kaggle.py", "sql_tasks.py"} & set(archive.namelist()))
        self.assertLessEqual({"sql_hidden_score.py", "sql_hidden_score.json", "sql_main_stats.py", "sql_main_score.py", "sql_baselines.py", "sql_hidden_full_kaggle.py", "e13_stats.py",
                              "spider_check.py"}, set(full.files()))
        before = full.approval()
        original = Path.read_bytes
        for name in ("sql_hidden_score.json", "sql_main_stats.py", "sql_hidden_full.json"):
            with patch.object(Path, "read_bytes", lambda path: original(path) + (b" " if path.name == name else b"")):
                self.assertNotEqual(full.approval(), before)
        with patch.object(Path, "read_bytes", lambda path: original(path).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
            self.assertEqual(full.approval(), before)  # The same on every system.


class LaneTests(Database, Folders):
    """The real lane() and train() of both arms. The answers hang on the random numbers of torch, which a resumed run repeats."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.models = Path(folder.name) / "models"
        (cls.models / "base").mkdir(parents=True)
        tiny_model(cls.models / "base")
        cls.store, cls.ended = Path(folder.name) / "whole", set()

    def whole(self, arm):
        """One run without any trouble. The tests share it."""
        if arm not in self.ended:
            self.play(self.store, f"s301-{arm}")
            self.ended.add(arm)
        return self.store / f"s301-{arm}"

    def asked(self, other=False):
        """`other`: correct queries with the same results, but with another text."""
        queries = [(ONE, "SELECT name FROM singer WHERE NOT age <= 30"), (TWO, TWO.replace("count(*)", "count(T2.title)"))]
        return [dict(id=f"train-{i:04}", db_id="music", question=f"Number {i}?", query=queries[i % 2][other], sql={}) for i in range(6)]

    def answer(self, tok, context):
        after = tok.decode(context).rsplit("Question: ", 1)[-1]
        number, done = int(after.split("?")[0].split()[-1]), after.count("<|im_start|>assistant") - 1
        if done == 0:
            return hidden.call_text("list_tables")
        if done == 1 and torch.rand(1) < self.chance:
            return hidden.call_text("execute_sql", (ONE, TWO)[number % 2])
        return hidden.call_text("execute_sql", "SELECT id FROM singer") if done == 1 else "Done."

    def play(self, store, name, plan=None, chance=.5, other=False):
        self.chance = chance
        generate = lambda model, tok, contexts, limit, temperature: [(tok.encode(self.answer(tok, c) + "<|im_end|>", add_special_tokens=False), True) for c in contexts]
        machine = training.environment
        with (patch.dict(os.environ), patch.object(full, "items_of", lambda plan, seed: self.asked(other)), pilot.on_cpu(), patch.object(training, "generate", generate),
              patch.object(training, "environment", lambda: dict(machine(), gpu=PLAN["card"])), patch.object(hidden, "trace", None), redirect_stdout(io.StringIO())):
            full.lane(name, store / name, self.models, time.time() + 9e4, plan or small())     # `trace` writes a correct query. Nobody may call it.
        return store / name

    def weights(self, run):
        self.assertTrue(full.finished(run))
        return checksum(run / "train/adapter/adapter_model.safetensors")

    def test_a_correct_query_reaches_the_training_only_as_right_or_wrong(self):
        """Other texts of the correct queries with the same results give the same weights in both arms."""
        for arm in full.ARMS:
            one, other = self.whole(arm), self.play(self.folder(), f"s301-{arm}", other=True)
            self.assertEqual(self.weights(one), self.weights(other))
            self.assertNotEqual(self.weights(one), checksum(one / "start/adapter_model.safetensors"))

    def test_self_learns_only_its_own_right_episodes_on_the_same_questions(self):
        grpo, own = map(self.whole, full.ARMS)
        self.assertEqual(*(checksum(r / "start/adapter_model.safetensors") for r in (grpo, own)))
        asked = [json.loads(line)["id"] for p in sorted((grpo / "train").glob("rollout-*.jsonl")) for line in p.read_text(encoding="utf-8").splitlines()]
        batches = program.batches(own, "rollouts")
        self.assertEqual([r["id"] for b in batches for r in b["records"]], asked)
        self.assertEqual({len(r["samples"]) for b in batches for r in b["records"]}, {2})
        settings = read(own / "rollouts/settings.json")
        self.assertEqual((settings["adapter"], settings["examples"], settings["temperature"]), (None, [], 0.8))
        right = full.right_episodes(own, 2)
        samples = {f"{r['id']}#{k}": s for b in batches for r in b["records"] for k, s in enumerate(r["samples"])}
        self.assertEqual({e["id"] for e in right}, {k for k, s in samples.items() if s["reward"]})
        self.assertTrue(0 < len(right) < len(samples))
        tok = training_tokenizer(self.models)
        for episode in right:                          # Flag 1 marks exactly the text of the model.
            tokens, flags = episode["sequence"]
            written = tok.decode([t for t, f in zip(tokens, flags) if f])
            self.assertEqual(written, "".join(text + "<|im_end|>" for text, _, _ in samples[episode["id"]]["turns"]))
        saved = read(max((own / "train").glob("episodes-*.json")))["sequences"]
        self.assertTrue(all(s in [e["sequence"] for e in right] for s in saved))
        self.assertEqual({s["step"]: s["tokens"] > 0 for s in read(own / "train/steps.json")["steps"]}, {1: True, 2: True, 3: True})

    def test_a_stopped_arm_ends_with_the_same_weights(self):
        for arm in full.ARMS:
            calls, parts = [], self.folder()

            def stops():
                calls.append(1)
                if len(calls) == 2:
                    raise SystemExit(program.PAUSED)
            with patch.object(training, "pause_point", stops), self.assertRaises(SystemExit):
                self.play(parts, f"s301-{arm}")
            self.assertFalse(full.finished(parts / f"s301-{arm}"))
            self.assertEqual(self.weights(self.play(parts, f"s301-{arm}")), self.weights(self.whole(arm)))

    def test_few_or_no_right_episodes(self):
        run = self.play(self.folder(), "s301-self", chance=0)
        self.assertEqual((read(run / "train/metrics.json")["steps"], full.right_episodes(run, 2)), ([], []))
        self.assertEqual(self.weights(run), checksum(run / "start/adapter_model.safetensors"))
        run = self.play(self.folder(), "s301-self", small(updates=9, batch=16), chance=.99)
        self.assertEqual(len(read(run / "train/metrics.json")["steps"]), 3 * len(full.right_episodes(run, 2)) // 16)

    def test_a_training_that_fails_keeps_its_last_weights(self):
        real, calls = training.learn, []

        def learn(*args):
            calls.append(1)
            if len(calls) == 3:                        # The third update. After it only the second one is repeated, which works.
                raise ValueError("Nonfinite loss")
            return real(*args)
        with patch.object(training, "learn", learn):
            run = self.play(self.folder(), "s301-grpo")
        self.assertEqual((read(run / "train/failed.json")["error"], len(read(run / "train/metrics.json")["steps"])), ("Nonfinite loss", 2))
        self.weights(run)
        with patch.object(training, "learn", side_effect=RuntimeError("CUDA error: the card is gone")), self.assertRaises(RuntimeError):
            self.play(store := self.folder(), "s301-grpo")                                  # From outside, so the next session goes on.
        self.assertFalse((store / "s301-grpo/train/failed.json").exists())
        self.weights(self.play(store, "s301-grpo"))

    def test_the_memory_test_of_self_changes_nothing(self):
        """Real passes of the tiny model. No optimizer exists, the random numbers go on as before, and the run ends with the same weights as without the test."""
        run, states = self.whole("self"), lambda: (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist())
        found, start = read(run / "memory.json"), run / "start/adapter_model.safetensors"
        self.assertEqual(set(found), {"longest", "reserved_gib", "seconds"})
        self.assertFalse((self.whole("grpo") / "memory.json").exists())
        real, seen, before, weights = training.completion_loss, [], states(), checksum(start)

        def loss(hidden, labels, *args):
            seen.append((labels.shape[1], int((labels != -100).sum())))
            return real(hidden, labels, *args)
        task = dict(id="x", db_id="music", question="Number 1?", query="", sql={}, schema="")
        with pilot.on_cpu(), patch.object(training, "completion_loss", loss), patch.object(torch.optim, "AdamW", side_effect=AssertionError), redirect_stdout(io.StringIO()) as printed:
            full.memory_of_self(self.models / "base", run / "start", task, 900, small())
        self.assertEqual((seen, states(), checksum(start)), ([(900, 512)], before, weights))
        self.assertIn("reserved_gib", printed.getvalue())
        with patch.object(full, "memory_of_self", lambda *_: {}):
            self.assertEqual(self.weights(self.play(self.folder(), "s301-self")), self.weights(run))

    def test_a_lack_of_memory_ends_self_before_the_sampling(self):
        store = self.folder()
        with patch.object(training, "hidden_states", side_effect=RuntimeError("CUDA out of memory. Tried to allocate")), self.assertRaisesRegex(SystemExit, "memory of this card is not enough"):
            self.play(store, "s301-self")
        self.assertEqual(sorted(p.name for p in (store / "s301-self").iterdir()), ["start"])
        with patch.object(training, "hidden_states", side_effect=RuntimeError("another fault")), self.assertRaisesRegex(RuntimeError, "another fault"):
            self.play(store, "s301-self")

    def test_an_episode_longer_than_the_tested_memory_stops_the_run(self):
        with self.assertRaisesRegex(ValueError, "tested the memory"):
            self.play(self.folder(), "s301-grpo", dict(small(), longest_episode=100))

    def test_the_status_shows_no_score(self):
        self.whole("self")
        found = full.status(self.store)["s301-self"]
        self.assertEqual(set(found), {"sampled_batches", "updates", "finished", "failed", "hours"})
        self.assertEqual((found["sampled_batches"], found["updates"], found["finished"], found["failed"]), (3, 3, True, False))


def training_tokenizer(models):
    from sql_train import load_tokenizer
    return load_tokenizer(models / "base")


class SessionTests(Folders):
    def test_one_seed_goes_on_and_another_one_or_other_code_is_refused(self):
        folder, asked = self.folder(), []
        code, inputs = folder / "code", folder / "input"
        code.mkdir()
        (code / "a.py").write_text("")

        def fake(tmp, began, options):
            asked.append(options)
            (Path(options["store"]) / f"part-{len(asked)}.json").write_text("{}")
            return [0, 75]
        options = lambda name, **more: dict(dict(store=str(folder / name / full.NAME), after=str(inputs), seed=301, hours=4.0, approval="x", machine="here"), **more)
        with patch.object(sql_main, "session", fake):
            full.session(code, time.time() - 3600, options("first"))
            self.assertEqual((asked[0]["lanes"], asked[0]["program"], asked[0]["hours"]), ([["s301-grpo"], ["s301-self"]], "sql_hidden_full.py", 4.0))
            store = folder / "first" / full.NAME
            self.assertEqual((read(store / "log.json")[0]["codes"], set(read(store / pilot.FILES))), ([0, 75], {"full.json", "part-1.json"}))
            with self.assertRaisesRegex(ValueError, "missing"):
                full.session(code, time.time(), options("second", goes_on=True))
            shutil.copytree(folder / "first", inputs / "kernel")
            with self.assertRaisesRegex(ValueError, "several"):                              # A start that forgot them.
                full.session(code, time.time(), options("second"))
            full.session(code, time.time(), options("second", goes_on=True, lost=360))
            store = folder / "second" / full.NAME
            self.assertAlmostEqual(pilot.spent(store) / 3600, 1.1, 2)
            self.assertEqual(set(read(store / pilot.FILES)), {"full.json", "part-1.json", "part-2.json"})
            for number, more in enumerate((dict(seed=302), dict(approval="y"), dict(machine="there"))):
                with self.assertRaises(ValueError):
                    full.session(code, time.time(), options(f"other-{number}", goes_on=True, **more))
            (code / "a.py").write_text("changed")
            with self.assertRaises(ValueError):
                full.session(code, time.time(), options("third", goes_on=True))
        self.assertEqual(len(asked), 2)

    def test_a_session_that_dies_leaves_its_time_and_no_list_of_files(self):
        store = self.folder() / full.NAME
        code = self.folder()

        def dies(tmp, began, options):
            time.sleep(0.2)
            self.asked = options
            self.log, self.listed = read(store / "log.json"), (store / pilot.FILES).exists()
            return [0, 0]
        with patch.object(sql_main, "session", dies), patch.object(pilot, "LOG_SECONDS", 0.05):
            full.session(code, time.time(), dict(store=str(store), after=str(code / "none"), seed=301, hours=1, approval="x", machine="here", arms=["self"], until=5.0, inputs="files"))
        self.assertEqual((self.asked["lanes"], self.asked["until"], self.asked["inputs"], read(store / "full.json")["machine"]), ([["s301-self"]], 5.0, "files", "here"))
        self.assertGreater(self.log[0]["seconds"], 0.05)
        self.assertEqual((self.log[0]["codes"], self.listed), (None, False))


class KernelTests(Folders):
    def test_the_kernel_is_private_and_runs_alone(self):
        target = self.folder()
        with self.assertRaises(ValueError):
            kaggle.build(target / "kernel", "wrong", "owner", 301, 4.15)
        self.assertFalse((target / "kernel").exists())
        kaggle.build(target / "kernel", full.approval(), "owner", 301, 4.15)
        meta, script = read(target / "kernel/kernel-metadata.json"), (target / "kernel/kernel.py").read_text(encoding="utf-8")
        self.assertEqual((meta["is_private"], meta["machine_shape"], meta["kernel_sources"]), (True, "NvidiaTeslaT4", []))
        self.assertIn("sql_hidden_full.session(Path(tmp), BEGAN, {'store': '/kaggle/working/hidden-full', 'seed': 301, 'hours': 4.15, 'goes_on': False", script)
        compile(script, "kernel.py", "exec")
        self.assertLess(len(script), 700_000)          # Kaggle took 604,000 before.
        with zipfile.ZipFile(io.BytesIO(full.packed())) as archive:
            names = archive.namelist()
            archive.extractall(target / "code")
        self.assertEqual(len(names), len(set(names)))
        code = {n: checksum(target / "code" / n) for n in names if n.endswith((".py", ".json"))}                # As a session writes them, and as the scoring compares them.
        self.assertEqual(code, {n: full.hashes()[n] for n in code})
        code = "import sql_hidden_full as f, sql_hidden, sql_hidden_runner, sql_hidden_check, sql_agent_train, json; print(json.dumps(f.read(f.PLAN) == json.load(open(f.PLAN))))"
        done = subprocess.run([sys.executable, "-c", code], cwd=target / "code", env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "true"), done.stderr)


class StartTests(Folders):
    """All commands with a client that answers here. Every session is one folder `part-N`."""

    def setUp(self):
        self.runs, self.api, self.hours, self.state = self.folder() / "runs", Kaggle(SimpleNamespace(version_number=1, error=None, invalid_kernel_sources=[])), 30.0, "COMPLETE"
        for target, value in (("e13_kaggle.quota", lambda api: dict(left=self.hours, refresh=0)), ("e13_kaggle.absent", lambda *_: True), ("sql_main_kaggle.state_of", lambda *_: self.state),
                              ("sql_hidden_full_kaggle.packed", lambda: b"stand-in")):      # KernelTests builds the real archive.
            self.enterContext(patch(target, value))
        self.printed = self.enterContext(redirect_stdout(io.StringIO()))

    def start(self, **more):
        kaggle.start(self.api, self.runs, full.approval(), **more)
        part = sorted(self.runs.glob("part-*"))[-1]
        return read(part / "claim.json"), read(part / "kernel-metadata.json"), (part / "kernel.py").read_text(encoding="utf-8")[-500:]

    def output(self, seed, done=full.ARMS, seconds=3.5 * 3600, listed=True, damaged=None, updates=(0, 0), batches=0, codes=(0, 0)):
        """The files that a session leaves, in a folder of the test. updates, batches: what is saved of `grpo` and `self`."""
        store = self.folder() / full.NAME
        for arm in full.ARMS:
            adapter = store / f"s{seed}-{arm}/train/adapter"
            adapter.mkdir(parents=True)
            (adapter / "adapter_model.safetensors").write_text(f"{seed} {arm}")
            if arm in done:
                (adapter / "progress.json").write_text(json.dumps(dict(adapter_sha256=checksum(adapter / "adapter_model.safetensors"))))
        for arm, step in zip(full.ARMS, updates):
            for at in range(1, step + 1):
                (store / f"s{seed}-{arm}/train/state-{at:03}.pt").write_text("x")
        (store / f"s{seed}-self/rollouts").mkdir()
        for at in range(1, batches + 1):
            (store / f"s{seed}-self/rollouts/batch-{at:03}.json").write_text('{"seconds": 1}')
        (store / "full.json").write_text(json.dumps(dict(seed=seed, approval=full.approval())))
        for gpu in range(2):
            (store / f"lane-{gpu}.log").write_text('{"step": 1, "seconds": 5, "tokens": 77}\n' + "old line\n" * 20 + f"RuntimeError: broken {gpu}\n")
        if listed:
            (store / pilot.FILES).write_text(json.dumps(pilot.contents(store)))
        (store / "log.json").write_text(json.dumps([dict(seconds=seconds, codes=codes)]))
        files = {p.relative_to(store).as_posix(): p.read_bytes() for p in store.rglob("*") if p.is_file()}

        def give(kernel, path, quiet, page_token, page_size):
            rows, at = sorted(files.items()), int(page_token or 0)
            for name, data in rows[at:at + 3]:
                target = Path(path, full.NAME, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"error page" if name == damaged else data)
            return [], str(at + 3) if at + 3 < len(rows) else ""
        self.api.kernels_output = give

    def test_every_seed_once_in_order(self):
        with self.assertRaisesRegex(ValueError, "owner's yes"):
            kaggle.start(self.api, self.runs, "wrong")
        for number, seed in enumerate(PLAN["seeds"], 1):
            claim, meta, script = self.start()
            self.assertEqual((claim["seed"], claim["hours"], meta["kernel_sources"], len(self.api.pushed)), (seed, 4.15, [], number))
            self.assertIn(f"'seed': {seed}, 'hours': 4.15, 'goes_on': False", script)
            for state in ("RUNNING", "QUEUED", None):  # Also when Kaggle denies the status.
                self.state = state
                with self.assertRaises(ValueError):
                    self.start()
            self.state = "COMPLETE"
            with self.assertRaisesRegex(ValueError, "use download"):
                self.start()
            self.output(seed)
            kaggle.download(self.api, self.runs)
            self.assertEqual(len(self.api.pushed), number)
        self.assertEqual(self.api.pushed, [("15300", "NvidiaTeslaT4")] * 3)
        with self.assertRaisesRegex(ValueError, "All seeds are finished"):
            self.start()
        self.assertNotRegex(self.printed.getvalue().lower(), "score|reward|right")

    def test_a_broken_seed_goes_on_before_the_next_one(self):
        self.start()
        self.state = "ERROR"                           # Cut off: no list of files, and one arm is finished.
        self.output(301, done=("self",), seconds=3600, listed=False)
        kaggle.download(self.api, self.runs)
        first = read(self.runs / "part-1/kernel-metadata.json")["id"]
        claim, meta, script = self.start()
        self.assertEqual((claim["seed"], meta["kernel_sources"]), (301, [first]))
        self.assertNotEqual(meta["id"], first)
        self.assertIn("'goes_on': True, 'lost': 0", script)
        self.state = "COMPLETE"
        self.output(301, seconds=2 * 3600)
        kaggle.download(self.api, self.runs)
        self.assertEqual(self.start()[0]["seed"], 302)

    def test_a_seed_without_its_list_of_files_is_not_finished(self):
        """Both arms are there, but the session was cut off before it wrote the list. The scoring cannot check such files, so a short session writes it."""
        self.start()
        self.state = "ERROR"
        self.output(301, listed=False)
        kaggle.download(self.api, self.runs)
        claim, _, script = self.start()
        self.assertEqual(claim["seed"], 301)
        self.assertIn("'goes_on': True", script)

    def test_a_session_without_results_counts_its_time(self):
        self.start()
        self.state = "ERROR"
        log = json.dumps([dict(stream_name="stderr", time=90.0, data="x")])

        def nothing(kernel, path, quiet, page_token, page_size):
            Path(path).mkdir(parents=True, exist_ok=True)
            Path(path, kernel.split("/")[1] + ".log").write_text(log)
            return [], ""
        self.api.kernels_output = nothing
        kaggle.download(self.api, self.runs)
        claim, meta, script = self.start()
        self.assertEqual((claim["seed"], meta["kernel_sources"]), (301, []))
        self.assertIn("'goes_on': False, 'lost': 90.0", script)

    def test_a_download_must_be_whole(self):
        self.start()
        self.output(301, damaged="s301-grpo/train/adapter/adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "missing or damaged"):
            kaggle.download(self.api, self.runs)
        self.output(301, listed=False)                 # Kaggle says that it ended well, so the list must be there.
        shutil.rmtree(self.runs / "part-1/output")
        with self.assertRaisesRegex(ValueError, "Repeat the download"):
            kaggle.download(self.api, self.runs)
        self.assertFalse((self.runs / "part-1/downloaded.json").exists())
        with self.assertRaises(ValueError):
            self.start()
        self.assertEqual(len(self.api.pushed), 1)

    def test_the_hours(self):
        self.hours = 4.4                               # The hard limit and a quarter of an hour do not fit.
        with self.assertRaisesRegex(ValueError, "GPU hours are left"):
            self.start()
        self.hours = 6.3                               # What is left before the first reset.
        self.start()
        self.output(301, done=(), seconds=10 * 3600, batches=1)
        kaggle.download(self.api, self.runs)
        self.hours = 30.0
        self.assertAlmostEqual(self.start()[0]["hours"], 2.7)                                # 6 minutes before the end that Kaggle forces.
        self.assertEqual(self.api.pushed[-1][0], str(round(2.8 * 3600)))
        self.output(301, done=(), seconds=12.6 * 3600, batches=2)
        kaggle.download(self.api, self.runs)
        with self.assertRaisesRegex(ValueError, "approved hours are used up"):
            self.start()

    def session(self, **more):
        """Start one, and download what it leaves."""
        found = self.start(**{k: more.pop(k) for k in ("reason",) if k in more})
        self.output(301, **more)
        kaggle.download(self.api, self.runs)
        return found

    def test_a_continuation_asks_only_for_the_rest(self):
        self.session(done=("self",), updates=(31, 26), batches=32)
        self.hours = 1.3                               # A whole session would need 4.5.
        claim, _, _ = self.start()
        self.assertAlmostEqual(claim["hours"], 4.15 - 3.4951 + 480 / 3600 + 378.2 / 3600, 3)                    # One update, the start and the same spare time.
        self.assertEqual(self.api.pushed[-1][0], str(round((claim["hours"] + .1) * 3600)))

    def test_saved_work_is_never_thrown_away(self):
        """The next session takes the output with the most work. One that trained nothing is no input, but its time counts."""
        self.state = "ERROR"
        self.session(done=(), seconds=100, codes=None, listed=False)
        _, meta, script = self.session(done=(), seconds=1000, updates=(3, 0), batches=3, codes=(9, 75))
        self.assertEqual(meta["kernel_sources"], [])
        self.assertIn("'goes_on': False, 'lost': 100", script)
        second = read(self.runs / "part-2/kernel-metadata.json")["id"]
        _, meta, _ = self.session(done=(), seconds=1200, updates=(3, 0), batches=4, codes=None, listed=False)   # Cut off, but with one more batch.
        self.assertEqual(meta["kernel_sources"], [second])
        third = read(self.runs / "part-3/kernel-metadata.json")["id"]
        _, meta, _ = self.session(done=(), seconds=50, updates=(1, 0), codes=(75, 75), reason="x")              # Cut off while it copied the work before it.
        self.assertEqual(meta["kernel_sources"], [third])
        _, meta, script = self.start()
        self.assertEqual(meta["kernel_sources"], [third])
        self.assertIn("'goes_on': True, 'lost': 50", script)

    def test_the_same_crash_twice_needs_a_reason(self):
        self.session(done=(), updates=(4, 0), batches=5, codes=(1, 75), seconds=60)
        self.session(done=(), updates=(5, 0), batches=6, codes=(1, 75), seconds=60)          # At another update.
        self.session(done=(), updates=(5, 0), batches=7, codes=(1, 75), seconds=60)
        with self.assertRaisesRegex(ValueError, "grpo crashed twice at the same place"):
            self.start()
        with self.assertRaisesRegex(ValueError, "--reason"):
            self.start(reason=" ")
        self.assertEqual(len(self.api.pushed), 3)
        self.assertEqual(self.session(done=(), updates=(5, 0), batches=8, codes=(75, 75), seconds=60, reason="Kaggle had a fault")[0]["reason"], "Kaggle had a fault")
        self.start()                                   # The last one did not crash.

    def test_sessions_that_fail_before_the_arms_run_need_a_reason_too(self):
        self.state = "ERROR"
        for _ in range(2):
            self.session(done=(), codes=None, seconds=60)
        with self.assertRaisesRegex(ValueError, "grpo and self crashed twice"):
            self.start()

    def test_the_download_shows_how_the_arms_ended(self):
        self.session(done=("self",), updates=(4, 0), batches=5, codes=(1, 0))
        shown = self.printed.getvalue()
        self.assertRegex(shown, "grpo: exit code 1, crashed(.|\n)*RuntimeError: broken 0(.|\n)*self: exit code 0, finished")
        self.assertEqual((shown.count("old line"), "tokens" in shown, "broken 1" in shown), (14, False, False))
        self.assertNotRegex(shown.lower(), "score|reward|right")

    def test_a_seed_on_another_machine_is_left_out(self):
        full.elsewhere(self.runs, 302).mkdir(parents=True)
        self.session(updates=(32, 26), batches=32)
        self.assertEqual(self.start()[0]["seed"], 303)
        self.output(303)
        kaggle.download(self.api, self.runs)
        with self.assertRaisesRegex(ValueError, "run on another machine"):
            self.start()

    def test_two_starts_at_the_same_moment_do_not_train_a_seed_twice(self):
        with patch("e13_kaggle.absent", lambda *_: full.elsewhere(self.runs, 301).mkdir() or True), self.assertRaisesRegex(ValueError, "just started on another machine"):
            self.start()
        self.assertEqual((self.api.pushed, list(self.runs.glob("part-*"))), ([], []))

    def test_a_refused_input_is_said(self):
        self.session(done=(), updates=(1, 0), codes=(75, 75))
        self.api.answer = SimpleNamespace(version_number=1, error=None, invalid_kernel_sources=["x"])
        with self.assertRaisesRegex(ValueError, "refused the output of the session before"):
            self.start()
        self.assertTrue((self.runs / "part-2/push.json").exists())
        with self.assertRaisesRegex(ValueError, "use download"):
            self.start()                               # It may still run.

    def test_an_unclear_answer_never_leads_to_a_second_session(self):
        self.api.answer, self.state = OSError("no answer"), None
        with self.assertRaisesRegex(ValueError, "It may run"):
            self.start()
        with self.assertRaisesRegex(ValueError, "Nobody knows"):
            self.start()
        with self.assertRaisesRegex(ValueError, "Wait until an hour"):
            self.start(never_started="part-1")
        self.assertEqual(len(self.api.pushed), 1)

    def test_another_plan_does_not_go_on(self):
        self.start()
        self.output(301)
        kaggle.download(self.api, self.runs)
        with patch.object(kaggle, "approval", lambda: "0" * 64), self.assertRaisesRegex(ValueError, "another plan or code"):
            kaggle.start(self.api, self.runs, "0" * 64)


if __name__ == "__main__":
    unittest.main()

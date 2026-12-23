"""Sampling with a shared prompt against the old sampler, and the measurement script. CPU, random two-layer hybrid model."""
from contextlib import ExitStack, redirect_stdout
import copy
import io
import json
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import shared_check
import sql_data
import sql_shared
import sql_train
from e10_data import read
from e12_rollout import _generate
from e12_train import TEMP
from test_e12 import tiny_model

ONLINE = dict(batch=2, group=4, updates=2, cap=8, lr=1e-3, temperature=TEMP)
RECIPE = dict(ONLINE, update=dict(sql_shared.UPDATE, diagnosed=[1]), sampler=sql_shared.SAMPLER)


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.root, move = Path(cls.stack.enter_context(TemporaryDirectory())), torch.nn.Module.to
        tiny_model(cls.root)
        cls.path = cls.root / ".models/Qwen3.5-0.8B"
        for target, name, value in (
                (torch.Tensor, "cuda", lambda t, *a, **k: t), (torch.cuda, "is_available", lambda: False),
                (torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)),
                (sql_train, "messages", lambda t: [dict(role="user", content=t["prompt"])]), (sql_data, "guard", lambda *a: None),
                (sql_train, "guard", lambda *a: None),
                (sql_data, "score", lambda tasks, answers, hidden=False: [dict(score=sum(map(ord, a)) % 2, status="") for a in answers])):
            cls.stack.enter_context(patch.object(target, name, value))
        cls.stack.enter_context(redirect_stdout(io.StringIO()))


class SameSamples(Tiny):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch.manual_seed(0)
        cls.tok, cls.model, _, _ = sql_train.load_policy(cls.path, None, "float32")
        for name, p in cls.model.named_parameters():
            if "lora_B" in name:                       # Strong enough to change the answers.
                torch.nn.init.normal_(p, std=0.3)

    def both(self, prompts, group, cap, state=None):
        """Old and new sampler from one random state: the same answers, log-probabilities and random state afterwards."""
        if state is None:
            state = torch.random.get_rng_state()
        found = []
        for model in (self.model, sql_shared.SharedPrompt(self.model, group)):
            torch.random.set_rng_state(state)
            rows = [p for p in prompts for _ in range(group)]
            answers, logps = shared_check.record(lambda: _generate(model, self.tok, rows, cap, TEMP))
            found.append((answers, torch.stack(logps), torch.random.get_rng_state()))
        old, new = found
        self.assertEqual(old[0], new[0])
        self.assertLessEqual((old[1] - new[1]).abs().max().item(), 1e-3)
        self.assertTrue(torch.equal(old[2], new[2]))
        return new

    def prompts(self, *sizes):
        return [torch.randint(3, 90, (n,)).tolist() for n in sizes]

    def test_different_lengths_and_padding(self):
        torch.manual_seed(1)
        self.both(self.prompts(70, 1, 64, 130), 8, 12)     # Around the block of 64 of the linear attention.
        self.both(self.prompts(65, 2), 3, 12)

    def test_single_task_and_smallest_sizes(self):
        torch.manual_seed(2)
        for size, group, cap in ((40, 8, 10), (1, 8, 10), (2, 2, 1), (64, 1, 5)):
            self.both(self.prompts(size), group, cap)

    def test_early_stops_and_the_cap(self):
        seen = set()
        for seed in range(6):
            torch.manual_seed(seed)
            answers = self.both(self.prompts(30, 12), 8, 60)[0]
            seen |= {(ended, len(tokens) < 60) for tokens, ended in answers}
        self.assertLessEqual({(True, True), (False, False)}, seen)

    def test_restart_from_a_saved_random_state(self):
        torch.manual_seed(3)
        prompts = self.prompts(20, 50)
        self.both(prompts, 4, 9)
        saved = torch.random.get_rng_state()
        first = self.both(prompts, 4, 9)
        torch.manual_seed(99)
        self.assertEqual(first[0], self.both(prompts, 4, 9, saved)[0])

    def test_the_adapter_is_used(self):
        torch.manual_seed(4)
        prompts, state = self.prompts(30, 45), torch.random.get_rng_state()
        new = self.both(prompts, 4, 12, state)
        with self.model.disable_adapter():
            self.assertGreater((new[1][0] - self.both(prompts, 4, 12, state)[1][0]).abs().max().item(), 1e-2)

    def test_random_inputs(self):
        rng = random.Random(5)
        torch.manual_seed(5)
        for _ in range(40):
            sizes = [rng.choice((1, 2, 63, 64, 65, rng.randint(1, 150))) for _ in range(rng.randint(1, 4))]
            self.both(self.prompts(*sizes), rng.choice((2, 3, 8)), rng.randint(1, 20))

    def cache(self):
        ids = torch.randint(3, 90, (2, 70)).repeat_interleave(3, 0)
        mask = torch.ones_like(ids)
        mask[3:, :25] = 0
        with torch.no_grad():
            return ids, mask, sql_shared.shared_cache(self.model, ids, mask, 3)

    def test_copies_share_no_state(self):
        ids, mask, cache = self.cache()

        def tensors(cache):
            found = []
            for layer in cache.layers:
                for value in vars(layer).values():
                    found += [v for v in (value if isinstance(value, (list, tuple)) else value.values() if isinstance(value, dict)
                                          else [value]) if isinstance(v, torch.Tensor) and v.ndim > 1]
            return found
        states = tensors(cache)
        self.assertGreaterEqual(len(states), 4)            # Convolution and recurrent state, keys and values.

        def continued(cache):
            with torch.no_grad():
                return self.model(input_ids=ids[:, -1:], attention_mask=mask, position_ids=mask.sum(1, keepdim=True) - 1,
                                  cache=cache, use_cache=True).logits
        clean = continued(copy.deepcopy(cache))
        for state in states:
            self.assertEqual(state.shape[0], 6)
            self.assertEqual(min(s for s, n in zip(state.stride(), state.shape) if n > 1) > 0, True)  # No expanded view.
            before = state.clone()
            state[1] += 1
            others = [0, 2, 3, 4, 5]
            self.assertTrue(torch.equal(state[others], before[others]))
        changed = continued(cache)
        self.assertTrue(torch.equal(clean[others], changed[others]))
        self.assertFalse(torch.equal(clean[1], changed[1]))

    def test_each_prompt_is_computed_once(self):
        sizes, forward = [], self.model.get_base_model().model.forward

        def count(*args, **options):
            sizes.append(tuple(options["input_ids"].shape))
            return forward(*args, **options)
        torch.manual_seed(6)
        with patch.object(self.model.get_base_model().model, "forward", count):
            _generate(sql_shared.SharedPrompt(self.model, 8), self.tok, [p for p in self.prompts(50, 20) for _ in range(8)], 3, TEMP)
        self.assertEqual(sizes[:2], [(2, 49), (16, 1)])
        self.assertTrue(all(s == (16, 1) for s in sizes[1:]))

    def test_unequal_rows_are_refused(self):
        ids = torch.randint(3, 90, (4, 9)).repeat_interleave(2, 0)
        mask = torch.ones_like(ids)
        for change, group in ((ids, 2), (mask, 2), (None, 3)):
            a, b = ids.clone(), mask.clone()
            if change is not None:
                (a if change is ids else b)[3, 0] = 0
            with self.assertRaisesRegex(ValueError, "same prompt"):
                sql_shared.shared_cache(self.model, a, b, group)


class SharedTraining(Tiny):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tasks = [dict(id=str(i), prompt="x" * (5 + 30 * i), sql="SELECT 1", set="online", structure="s") for i in range(4)]
        warmup = dict(batch=2, updates=1, micro=2, lr=1e-4, dtype="float32")
        # A random model almost never writes the end token.
        generate = sql_train._generate
        cls.stack.enter_context(patch.object(sql_train, "_generate", lambda *a: [(t, True) for t, _ in generate(*a)]))
        sql_train.train(cls.root / "warmup", "warmup", cls.path, 7, cls.tasks, warmup)
        cls.start = cls.root / "warmup/adapter"

    def run_arm(self, folder, arm="grpo", recipe=RECIPE, train=sql_shared.train):
        train(self.root / folder, arm, self.path, 7, self.tasks, recipe, self.start)
        return (self.root / folder / "adapter/adapter_model.safetensors").read_bytes()

    def test_same_training_as_with_the_old_sampler_and_after_a_restart(self):
        save, old = sql_train.save_state, {k: v for k, v in RECIPE.items() if k != "sampler"}

        def interrupt(*args):
            save(*args)
            raise KeyboardInterrupt
        for arm in sql_train.ARMS:
            whole = self.run_arm(f"whole-{arm}", arm)
            self.assertEqual(whole, self.run_arm(f"old-{arm}", arm, old, sql_train.train))
            with patch.object(sql_train, "save_state", interrupt), self.assertRaises(KeyboardInterrupt):
                self.run_arm(f"parts-{arm}", arm)
            self.assertEqual(whole, self.run_arm(f"parts-{arm}", arm))
            for path in (self.root / f"whole-{arm}").glob("rollout-*.jsonl"):
                for other in ("old", "parts"):
                    self.assertEqual(path.read_bytes(), (self.root / f"{other}-{arm}" / path.name).read_bytes())
        settings = read(self.root / "whole-grpo/settings.json")
        self.assertEqual((settings["recipe"]["sampler"], settings["update"]["dtype"]), ("shared_prompt", "float32"))
        shutil.copytree(self.root / "old-grpo", self.root / "changed")
        (self.root / "changed/adapter/progress.json").unlink()
        with self.assertRaisesRegex(ValueError, "settings.json differs"):   # No change of the sampler within a run.
            self.run_arm("changed")

    def test_the_new_sampler_is_used_only_here(self):
        used, shared = [], sql_shared.shared_cache

        def spy(*args):
            used.append(1)
            return shared(*args)
        with patch.object(sql_shared, "shared_cache", spy):
            self.run_arm("spy")
            self.assertEqual(len(used), RECIPE["updates"])
            with patch.object(sql_train, "save_state", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                self.run_arm("broken")
            self.assertIs(sql_train.sample, sql_shared._sample)
            used.clear()
            self.run_arm("unused", recipe=dict(ONLINE, micro=4, dtype="float32"), train=sql_train.train)
        self.assertFalse(used)

    def test_both_parts_must_be_asked_for(self):
        for wrong in (dict(sampler="other"), dict(sampler=None), dict(update={}), dict(update=dict(RECIPE["update"], dtype="bfloat16")),
                      dict(update=dict(RECIPE["update"], method="old"))):
            with self.assertRaisesRegex(ValueError, "must ask for"):
                self.run_arm("refused", recipe=dict(RECIPE, **wrong))
        with self.assertRaisesRegex(ValueError, "online arms"):
            self.run_arm("refused", "warmup")
        self.assertFalse((self.root / "refused").exists())


def good_events():
    """What a run writes when everything is well."""
    c, gib = shared_check, 2 ** 30
    events = [dict(kind="sampling", batch=n, seconds=dict(old=37, new=24), peak=dict(old=5 * gib, new=5 * gib), difference=1e-5,
                   compared=999, tokens=1000, diverged=1) for n in range(c.BATCHES)]
    for arm in c.ARMS:
        events += [dict(kind="start", arm=arm, memory=15 * gib), dict(kind="cap", arm=arm, seconds=30, peak=9 * gib)]
        events += [dict(kind="gradient", arm=arm, number=n, seconds=dict(old=90, fast=15), peak=dict(old=9 * gib, fast=12 * gib),
                        difference={"clipped": 1e-4, "before clipping": 1e-4}) for n in range(c.GRADIENTS)]
        events += [dict(kind="step", arm=arm, step=n, seconds=dict(old=90, old8=90, fast=15), distance=dict(old8=6e-4, fast=7e-4),
                        peak=dict(old=9 * gib, old8=5 * gib, fast=12 * gib)) for n in range(1, c.MATCHED + 1)]
    return events


class Verdict(unittest.TestCase):
    def states(self, change=None, kind=None):
        events = good_events()
        if change:
            change([e for e in events if e["kind"] == kind] if kind else events)
        result = shared_check.verdict(events)
        json.dumps(result)
        return result["update"]["state"], result["sampling"]["state"]

    def test_good_run_passes(self):
        self.assertEqual(self.states(), ("passed", "passed"))

    def test_every_limit(self):
        def put(value, *keys, at=-1):
            def change(events):
                target = events[at]
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
            return change
        gib = 2 ** 30
        for kind, change, expected in (
                ("gradient", put(0.0011, "difference", "clipped"), ("failed", "passed")),
                ("gradient", put(0.0011, "difference", "before clipping", at=0), ("failed", "passed")),
                ("step", put(7.6e-4, "distance", "fast"), ("failed", "passed")),
                ("step", put(14.6 * gib, "peak", "fast", at=0), ("failed", "passed")),
                ("step", put(15.1 * gib, "peak", "fast", at=0), ("failed", "passed")),
                ("sampling", put(0.0011, "difference", at=3), ("passed", "failed")),
                ("sampling", put(200, "seconds", "new", at=3), ("passed", "failed")),
                ("sampling", put(900, "compared", at=3), ("passed", "incomplete")),
                ("step", put(0, "distance", "old8"), ("incomplete", "passed"))):
            self.assertEqual(self.states(change, kind), expected, (kind, expected))
            for bad in (math.nan, math.inf, None):
                self.assertNotIn("passed", self.states(put(bad, "distance", "fast"), "step")[:1])
                self.assertEqual(self.states(put(bad, "difference"), "sampling"), ("passed", "incomplete"))

    def test_no_event_may_be_missing_or_repeated(self):
        events = good_events()
        for i, event in enumerate(events):
            if event["kind"] == "start":
                continue
            for changed in (events[:i] + events[i + 1:], events + [event]):
                result = shared_check.verdict(changed)
                self.assertIn("incomplete", (result["update"]["state"], result["sampling"]["state"]), event)
        result = shared_check.verdict([])
        self.assertEqual((result["update"]["state"], result["sampling"]["state"]), ("incomplete", "incomplete"))

    def test_memory_error_fails_the_part_that_ran(self):
        for doing, expected in (("fast", ("failed", "passed")), ("new", ("passed", "failed")), ("old", ("passed", "passed"))):
            self.assertEqual(self.states(lambda e: e.append(dict(kind="error", arm="grpo", doing=doing, type="OutOfMemoryError"))), expected)

    def test_half_written_lines_are_ignored(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "events.jsonl"
            self.assertEqual(shared_check.load(path), [])
            path.write_text('{"kind": "start"}\n{"kind": "st', encoding="utf-8")
            self.assertEqual(shared_check.load(path), [dict(kind="start")])

    def test_samples_are_compared_up_to_the_first_different_token(self):
        def result(answers, rows):
            return (None, [([9, 9] + a, [0, 0] + [1] * len(a)) for a in answers]), [torch.tensor(r) for r in rows]
        old = result([[1, 2, 3], [4, 5]], [[-1., -1], [-1, -2], [-1, 0]])
        new = result([[1, 7], [4, 5]], [[-1., -1], [-9, -2.5], [-9, 0]])
        self.assertEqual(shared_check.compare_samples(old, new), dict(difference=0.5, compared=3, tokens=5, diverged=1))


class Build(unittest.TestCase):
    def test_bundle_has_no_generator_or_final_task_and_a_private_kernel(self):
        import base64
        import re
        import zipfile

        def fake(name, seed):
            self.assertEqual(seed, 0)                      # E13 uses 60 to 70 and 9001.
            tasks = [dict(id=f"{name}{i}", sql="SELECT 1") for i in range(300)]
            return tasks, {t["id"]: [dict(role="user", content="q")] for t in tasks}
        with TemporaryDirectory() as folder, patch.object(sql_data, "build_set", fake), redirect_stdout(io.StringIO()):
            shared_check.build(folder, "someone")
            meta = read(Path(folder) / "kernel-metadata.json")
            script = (Path(folder) / "kernel.py").read_text(encoding="utf-8")
        self.assertEqual((meta["is_private"], meta["machine_shape"]), (True, "NvidiaTeslaT4"))
        compile(script, "kernel.py", "exec")
        with zipfile.ZipFile(io.BytesIO(base64.b85decode(re.search('BUNDLE, DIGEST = time.time\\(\\), "([^"]+)"', script)[1]))) as z:
            names = set(z.namelist())
            self.assertEqual(len(json.loads(z.read("tasks.json"))["sets"]["online:0"]), 80)
            self.assertEqual(len(json.loads(z.read("warmup.json"))), 256)
        self.assertFalse({"sql_tasks.py", "sql_structures.py", "sql_mutations.py", "tiny.py"} & names)
        self.assertLessEqual({"sql_shared.py", "sql_update.py", "shared_check.py", "e13_kernel.py"}, names)


if __name__ == "__main__":
    unittest.main()

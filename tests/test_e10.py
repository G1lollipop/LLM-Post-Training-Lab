"""CPU tests for E10. They use a tiny random model and never contact Modal."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import e10_data
import e10_eval
import e10_job
import e10_modal
import e10_report
import e10_stats
import e10_train
import preference_data
import train_grpo
from evaluate_gsm8k import _question_hash
from e10_data import read


class DataTests(unittest.TestCase):
    ids = read(e10_data.IDS)
    plan = read(e10_data.PLAN)

    def test_committed_ids_match_plan_and_e8(self):
        self.assertEqual({k: len(v) for k, v in self.ids.items()},
                         dict(seen=3128, train=1024, dev=256, fresh=2048))
        hashes = {k: e10_data.order_hash(v) for k, v in self.ids.items()}
        self.assertEqual(hashes, self.plan["data"]["order_sha256"])
        recorded = read("reports/night_results.json")
        self.assertEqual({k: hashes[k] for k in ("train", "dev")}, recorded["order_sha256"])
        self.assertEqual(self.plan["data"]["dataset_sha256"], recorded["dataset"])
        self.assertEqual(self.plan["model"]["sft_files"]["adapter_model.safetensors"], recorded["sft"]["3000"][0])
        weights = {k: v for k, v in self.plan["model"]["files"].items() if k.endswith(".safetensors")}
        self.assertEqual(weights, recorded["base"])

    def test_evaluation_never_overlaps_training(self):
        sets = {k: set(v) for k, v in self.ids.items()}
        self.assertEqual(sum(map(len, sets.values())), len(set().union(*sets.values())))

    @unittest.skipUnless(Path(".data/gsm8k/train.jsonl").is_file(), "GSM8K train file not downloaded")
    def test_ids_rebuild_from_the_pinned_file(self):
        self.assertEqual(len(e10_data.load(".data/gsm8k/train.jsonl")["reserve"]), 1005)

    def test_split_ignores_file_order_and_drops_rewordings(self):
        rows = examples()
        sizes = dict(candidates=64, train=32, fresh=40)
        a, b = e10_data.split(rows, **sizes), e10_data.split(rows[::-1], **sizes)
        self.assertEqual(a, b)
        used = "Tom has 3 red apples and buys 4 more at the market. How many does he have?"
        near = "Tom has 9 red apples and buys 12 more at the market. How many does he have?"
        other = "A train travels for two hours at a steady speed before it stops."
        self.assertEqual(e10_data.near_duplicates([near, other], [used]), {near})


class StatsTests(unittest.TestCase):
    def test_quantiles_and_interval(self):
        for df, expected in ((2, 4.303), (4, 2.776), (30, 2.042), (1e9, 1.960)):
            self.assertAlmostEqual(e10_stats.t_quantile(0.975, df), expected, places=3)
        reference = [1, 0] * 50
        same = e10_stats.analyze(reference, [reference] * 3)
        self.assertEqual((same["delta"], same["low"], same["high"]), (0, 0, 0))
        better = e10_stats.analyze([0] * 100, [[1] * 50 + [0] * 50] * 5)
        self.assertEqual(better["verdict"], "replicated")
        self.assertAlmostEqual(better["delta"], 0.5)
        self.assertEqual([e10_stats.verdict(*x) for x in ((-.03, -.01), (-.01, .01), (-.01, .03))],
                         ["worse", "useful gain ruled out", "inconclusive"])

    def test_rule_is_stricter_than_the_old_one(self):
        r = e10_stats.simulate(seeds=3, questions=512, trials=400)
        self.assertLess(r["pass_rate"], 0.06)
        self.assertGreater(r["old_rule_pass_rate"], 0.3)
        self.assertGreater(e10_stats.simulate(seeds=5, questions=2048, effect=0.05, trials=50)["pass_rate"], 0.9)

    def test_committed_simulation_supports_the_plan(self):
        rows = read("reports/e10_simulation.json")
        chosen = [r for r in rows if (r["seeds"], r["questions"], r["effect"]) == (5, 2048, 0)]
        self.assertEqual(len(chosen), 4)
        self.assertLess(max(r["pass_rate"] for r in chosen), 0.03)


class JobTests(unittest.TestCase):
    def test_ledger_limits_survive_restarts(self):
        with TemporaryDirectory() as d:
            now = [0.0]
            make = lambda owner="a": e10_job.Ledger(Path(d) / "l.json", owner, 100, 3, clock=lambda: now[0])
            first = make()
            now[0] = 60
            first.beat()
            with self.assertRaisesRegex(ValueError, "still running"):
                make("b")
            second = make()  # Same call ID: a preempted input that restarted.
            self.assertEqual([e["state"] for e in second.entries], ["lost", "running"])
            now[0] = 101
            with self.assertRaisesRegex(ValueError, "Time cap"):
                second.beat()
            second.close("failed")
            with self.assertRaisesRegex(ValueError, "Time cap"):
                make()
        with TemporaryDirectory() as d:
            for _ in range(3):
                e10_job.Ledger(Path(d) / "l.json", "a", 100, 3).close("failed")
            with self.assertRaisesRegex(ValueError, "Attempt limit"):
                e10_job.Ledger(Path(d) / "l.json", "a", 100, 3)

    def test_job_resumes_after_finished_parts_and_stops_at_the_cap(self):
        def steps(job, folder):
            write = "import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.write_text(p.name)"
            fail = "import pathlib,sys; sys.exit(0 if pathlib.Path(sys.argv[1]).exists() else 3)"
            return [(folder / "one", [sys.executable, "-c", write, str(folder / "one")]),
                    (folder / "two", [sys.executable, "-c", fail, str(folder / "allow")])]
        with TemporaryDirectory() as d, patch.object(e10_job, "commands", steps), \
                patch.object(e10_job, "verify_model"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Exit code 3"):
                e10_job.run_job(d, "sft")
            stamp = (Path(d) / "sft/one").stat().st_mtime_ns
            (Path(d) / "sft/allow").touch()
            self.assertEqual(e10_job.run_job(d, "sft")["attempts"], 2)
            self.assertEqual((Path(d) / "sft/one").stat().st_mtime_ns, stamp)
            self.assertEqual(e10_job.run_job(d, "sft")["attempts"], 2)  # Finished jobs use no attempt.
        with TemporaryDirectory() as d, patch.object(e10_job, "BEAT", 0.1):
            ledger = e10_job.Ledger(Path(d) / "l.json", "a", 0.5, 1)
            with self.assertRaisesRegex(ValueError, "Time cap"):
                e10_job.supervise([sys.executable, "-c", "import time; time.sleep(60)"], ledger, Path(d) / "log")

    def test_seed_jobs_keep_e8_process_boundaries_and_score_step_64(self):
        steps = e10_job.commands("seed-43", Path("run"))
        self.assertEqual([c[c.index("--until") + 1] for _, c in steps[:-1]], ["8", "16", "32", "64"])
        self.assertTrue(all(c[c.index("--training-seed") + 1] == "43" for _, c in steps[:-1]))
        self.assertIn(str(Path("run/train/step-64")), steps[-1][1])
        self.assertEqual(steps[-1][1][-3:], ["fresh", "dev192", "dev64"])
        self.assertNotIn("fresh", sum((c for _, c in e10_job.commands("smoke", Path("run"))), []))

    def test_modal_limits_and_explicit_approval(self):
        self.assertEqual(e10_modal.select("full", ""), ["sft"] + [f"seed-{s}" for s in range(43, 48)])
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Not started"):
                e10_modal.approve(e10_modal.select("full", ""), 13.71)
            e10_modal.approve(e10_modal.select("full", ""), 13.72)
            e10_modal.approve(["smoke"], 1.32)
        for bad in ("seed-42", "sft,sft"):
            with self.assertRaises(ValueError):
                e10_modal.select("full", bad)
        with patch.object(e10_modal, "job") as job, redirect_stdout(io.StringIO()):
            e10_modal.launch("r", ["sft", "seed-43"], "abc")  # One call, so a disconnect loses no job.
            job.spawn_map.assert_called_once_with(["r", "r"], ["sft", "seed-43"], ["abc", "abc"])
            job.spawn.assert_not_called()
            e10_modal.launch("r", ["smoke"], "abc")
            job.spawn.assert_called_once_with("r", "smoke", "abc")
        limits = e10_modal.LIMITS
        self.assertEqual(limits["parallel_jobs"], 2)
        self.assertAlmostEqual(e10_job.worst_case(e10_job.job_names("full")), 13.72, places=2)
        pins = {line.strip() for line in Path("src/e10_requirements.txt").read_text().splitlines()}
        for name, version in read("reports/night_results.json")["versions"].items():
            self.assertIn(f"{name}=={version}", pins)


def examples(count=420):
    words = "red blue green small large old new round flat tall short warm cold loud quiet fast slow".split()
    rng = random.Random(0)
    return [dict(question=f"{i} " + " ".join(rng.choices(words, k=12)), answer=f"work\n#### {i}") for i in range(count)]


def tiny_model(root):
    """Save a random two-layer Qwen3.5 text model, a character tokenizer and an SFT-3000 stand-in."""
    from peft import LoraConfig, get_peft_model
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM, Qwen3_5TextConfig
    characters = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {c: i for i, c in enumerate(["<pad>", "<eos>", "<unk>"] + characters)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        eos_token_id=1, pad_token_id=0, tie_word_embeddings=True)
    model = Qwen3_5ForCausalLM(config).to(torch.bfloat16)
    base, sft = root / ".models/Qwen3.5-0.8B", root / "results/sft/3000"
    model.save_pretrained(base)
    tok.save_pretrained(base)
    adapter = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                               target_modules="all-linear", lora_dropout=0.0))
    adapter.save_pretrained(sft, save_embedding_layers=False)
    sha = e10_data.checksum(sft / "adapter_model.safetensors")
    (sft / "progress.json").write_text(json.dumps(dict(examples=3000, adapter_sha256=sha)))
    return sha


class TinyRunTests(unittest.TestCase):
    """Train, resume, evaluate and report on the CPU with the production functions."""
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.root = Path(cls.stack.enter_context(TemporaryDirectory()))
        cls.stack.callback(os.chdir, os.getcwd())
        sha = tiny_model(cls.root)
        cls.parts = e10_data.split(examples(), candidates=128, train=32, fresh=4)
        ids = e10_data.identifiers(cls.parts)
        plan = read(e10_data.PLAN)
        plan["training"].update(seeds=[43, 44], milestones=[1, 2], scored_step=2)
        plan["model"]["sft_files"]["adapter_model.safetensors"] = sha
        plan["data"]["order_sha256"] = {k: e10_data.order_hash(v) for k, v in ids.items()}
        (cls.root / "plan.json").write_text(json.dumps(plan))
        (cls.root / "ids.json").write_text(json.dumps(ids))
        os.chdir(cls.root)

        from transformers import BatchEncoding
        original = train_grpo.outcome
        # A random model never solves a question. Reward some samples so that updates happen.
        def outcome(text, ended, gold):
            original(text, ended, gold)
            return "correct" if sum(map(ord, text)) % 2 else "wrong"
        for target, name, value in (
                (torch.Tensor, "cuda", lambda t, *a, **k: t), (torch.nn.Module, "cuda", lambda m, *a, **k: m),
                (BatchEncoding, "to", lambda b, *a, **k: b), (torch.cuda, "is_available", lambda: False),
                (preference_data, "load_policy", None), (train_grpo, "CAP", 6), (train_grpo, "outcome", outcome),
                (e10_data, "PLAN", cls.root / "plan.json"), (e10_job, "PLAN", cls.root / "plan.json"),
                (e10_report, "PLAN", cls.root / "plan.json"), (e10_report, "IDS", cls.root / "ids.json")):
            if value is not None:
                cls.stack.enter_context(patch.object(target, name, value))
        move = torch.nn.Module.to
        cls.stack.enter_context(patch.object(
            torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)))
        cls.stack.enter_context(redirect_stdout(io.StringIO()))
        cls.jobs = cls.root / "run"
        cls.whole = cls.root / "whole"
        e10_train.train(cls.whole, 43, 2, cls.parts["train"], (1, 2))
        for seed in (43, 44):  # Two segments per seed, as in the real jobs.
            for until in (1, 2):
                e10_train.train(cls.jobs / f"seed-{seed}/train", seed, until, cls.parts["train"], (1, 2))

    def rollouts(self, folder):
        return [json.loads(line) for p in sorted(folder.glob("rollout-*.jsonl")) for line in p.read_bytes().splitlines()]

    def test_training_seed_changes_samples_but_not_questions(self):
        a, b = (self.rollouts(self.jobs / f"seed-{s}/train") for s in (43, 44))
        expected = [_question_hash(r["question"]) for r in self.parts["train"]]
        self.assertEqual([r["question_sha256"] for r in a], expected)
        self.assertEqual([r["question_sha256"] for r in b], expected)
        self.assertNotEqual([r["samples"] for r in a], [r["samples"] for r in b])
        self.assertTrue(all(s["applied"] for s in read(self.jobs / "seed-43/train/metrics.json")["steps"]))

    def test_seed_42_keeps_every_recorded_e8_setting(self):
        recipe = e10_train.settings(42, read(e10_data.IDS)["train"])
        recorded = json.loads((e10_data.HERE.parent / "reports/night_results.json").read_bytes())
        for key, value in recorded["settings"].items():
            if key != "sft_sha256":  # The tiny adapter stands in for SFT-3000 here.
                self.assertEqual(recipe[key], value, key)
        self.assertEqual(recipe["order_sha256"], recorded["order_sha256"]["train"])
        self.assertEqual(recipe["beta"], 0)
        self.assertEqual({s["micro"] for s in recorded["training"]["control"]["curve"]}, {recipe["micro"]})

    def test_resume_matches_an_uninterrupted_run(self):
        resumed = self.jobs / "seed-43/train"
        self.assertEqual(self.rollouts(self.whole), self.rollouts(resumed))
        names = ("adapter_model.safetensors",)
        for name in names:
            self.assertEqual((self.whole / "step-2" / name).read_bytes(), (resumed / "step-2" / name).read_bytes())
        copy = self.root / "copy"
        shutil.copytree(resumed, copy)
        with self.assertRaisesRegex(ValueError, "settings.json differs"):
            e10_train.train(copy, 44, 2, self.parts["train"], (1, 2))

    def test_training_to_report(self):
        sets = {k: v for k, v in e10_eval.question_sets(self.parts).items() if k != "timing"}
        jobs = {"sft": Path("results/sft/3000"), **{f"seed-{s}": self.jobs / f"seed-{s}/train/step-2" for s in (43, 44)}}
        for name, adapter in jobs.items():
            out = self.jobs / name / "eval"
            e10_eval.evaluate(out, adapter, sets, device="cpu", cap=4)
            (self.jobs / name / "job.json").write_text(json.dumps(dict(
                job=name, revision="test", plan_sha256=e10_data.plan_hash(), sources=e10_data.source_hashes())))
            e10_job.Ledger(self.jobs / name / "ledger.json", "a", 100, 3).close("done")
        # A lost batch is regenerated. Finished batches are reused.
        folder = self.jobs / "sft/eval/dev192"
        before = {p.name: read(p)["rows"] for p in folder.glob("batch-*.json")}
        kept = (folder / "batch-001.json").stat().st_mtime_ns
        (folder / "batch-002.json").unlink()
        e10_eval.evaluate(self.jobs / "sft/eval", jobs["sft"], sets, device="cpu", cap=4)
        self.assertEqual(before, {p.name: read(p)["rows"] for p in folder.glob("batch-*.json")})
        self.assertEqual(kept, (folder / "batch-001.json").stat().st_mtime_ns)

        data = e10_report.report(self.jobs)
        self.assertEqual({k: v["sft"]["questions"] for k, v in data["results"].items()},
                         dict(fresh=4, dev192=192, dev64=64))
        self.assertEqual(data["verdict"], data["results"]["fresh"]["verdict"])
        self.assertNotIn("verdict", data["results"]["dev192"])
        row = data["results"]["dev192"]["runs"]["seed-43"]
        self.assertTrue({"valid", "capped", "tokens", "gains", "losses"} <= set(row))
        path = folder / "batch-001.json"
        saved = path.read_bytes()
        path.write_bytes(saved.replace(b'"tokens": 4', b'"tokens": 3', 1))
        with self.assertRaisesRegex(ValueError, "Changed predictions"):
            e10_report.report(self.jobs)
        path.write_bytes(saved)
        shutil.move(self.jobs / "seed-44/ledger.json", self.root / "ledger.json")
        with self.assertRaisesRegex(ValueError, "No verdict"):
            e10_report.report(self.jobs)
        shutil.move(self.root / "ledger.json", self.jobs / "seed-44/ledger.json")


if __name__ == "__main__":
    unittest.main()

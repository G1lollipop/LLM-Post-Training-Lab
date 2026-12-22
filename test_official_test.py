"""CPU tests for the official test evaluation. All questions are synthetic and nothing is downloaded."""
from contextlib import ExitStack, redirect_stdout
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import e10_data
import e10_stats
import official_test
import official_test_modal
import official_test_report as reporting
from e10_data import read
from evaluate_gsm8k import _question_hash
from test_e10 import tiny_model

PLAN = read(official_test.PLAN)
NAMES = list(PLAN["models"])
SYNTHETIC = [dict(question=f"Synthetic {i}: a baker sells {i} rolls and then {i + 1} more. How many rolls?",
                  answer=f"add\n#### {2 * i + 1}") for i in range(70)]


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class PlanTests(unittest.TestCase):
    def test_document_and_machine_plan_agree(self):
        text = Path("OFFICIAL_TEST_PLAN.md").read_text(encoding="utf-8")
        self.assertIn(official_test.plan_hash(), text)
        for value in (PLAN["test_file"]["git_blob_sha1"], PLAN["test_file"]["revision"], PLAN["run_id"]):
            self.assertIn(value, text)
        for stage in official_test.STAGES:
            self.assertIn(f"--stage {stage} --approve-usd {official_test.ceiling(stage) + 0.005:.2f}", text)

    def test_models_are_the_recorded_ones(self):
        self.assertEqual([m["role"] for m in PLAN["models"].values()],
                         ["original", "sft"] + ["grpo"] * 5 + ["descriptive"])
        recorded = read("e10_results.json")
        for seed in range(43, 48):
            self.assertEqual(PLAN["models"][f"grpo-seed-{seed}"]["files"]["adapter_model.safetensors"],
                             recorded["jobs"][f"seed-{seed}"]["training"]["adapter_sha256"])
        e10 = read("e10_plan.json")["model"]["sft_files"]
        self.assertLessEqual(e10.items(), PLAN["models"]["sft-3000"]["files"].items())
        self.assertEqual({k: recorded["environment"][k] for k in PLAN["environment"]}, PLAN["environment"])
        self.assertEqual(recorded["environment"]["sources"], PLAN["e10_sources"])
        self.assertEqual((PLAN["generation"]["cap"], PLAN["generation"]["seed"]), (official_test.CAP, official_test.SEED))
        official_test.sources()  # Fails if a file that E10 hashed has changed.

    def test_committed_simulation_supports_the_plan(self):
        rows = read("official_test_simulation.json")
        self.assertEqual(len(rows), len(reporting.scenarios()))
        self.assertTrue(all((r["seeds"], r["questions"]) == (5, 1319) for r in rows))
        self.assertLess(max(r["pass_rate"] for r in rows if r["effect"] == 0), 0.03)
        self.assertGreater(min(r["pass_rate"] for r in rows if r["effect"] >= 0.04), 0.9)


class ResultTests(unittest.TestCase):
    def test_published_tables_match_the_recorded_run(self):
        data = read("official_test_results.json")
        self.assertEqual((data["stage"], data["plan_sha256"], list(data["models"])),
                         ("final", official_test.plan_hash(), NAMES))
        reference, labels = data["models"]["sft-3000"]["correct"], {"original": "| Original Qwen3.5-0.8B |",
                                                                  "sft-3000": "| SFT-3000 |"}
        labels.update({f"grpo-seed-{s}": f"| GRPO, seed {s} |" for s in range(43, 48)})
        cards = {p.name: p for p in Path("model_cards").glob("*.md")}
        sft, grpo = (cards[f"Qwen3.5-0.8B-GSM8K-{k}-LoRA.md"] for k in ("SFT", "GRPO"))
        published, ours = "grpo-e8-seed-42", "| **This adapter ("
        names = {Path("README.md"): dict(labels, **{published: "| Published GRPO adapter"}),
                 Path("EXPERIMENTS.md"): dict(labels, **{published: "| Published GRPO adapter"}),
                 grpo: dict(labels, **{published: ours}), sft: {"original": labels["original"], "sft-3000": ours}}
        primary = data["primary"]
        for path, rows in names.items():
            text = path.read_text(encoding="utf-8")
            self.assertIn(f"{100 * primary['low']:+.2f} to {100 * primary['high']:+.2f}", text)
            table = text.split("| Model | Correct (of 1,319)")[1].splitlines()
            for name, start in rows.items():
                with self.subTest(path.name, row=name):
                    m, pair = data["models"][name], data["models"][name]["against_sft"]
                    change = ["reference", ""] if pair is None else [
                        f"{100 * (m['correct'] - reference) / data['questions']:+.2f}", f"{pair['gains']} / {pair['losses']}"]
                    line = next(s for s in table if s.startswith(start))
                    self.assertEqual([c.strip() for c in line.split("|")[2:-1]], [
                        f"{m['correct']:,} ({m['accuracy']:.1%})", *change, f"{m['lenient_correct']:,}", f"{m['valid']:,}",
                        str(m["capped"]), f"{m['mean_tokens']:.1f}", f"{m['correct_per_1000_tokens']:.2f}"])
        for path in ("README.md", "EXPERIMENTS.md"):
            text = Path(path).read_text(encoding="utf-8")
            for r in (*data["secondary"].values(), *data["lenient_descriptive"].values()):
                self.assertIn(f"{100 * r['low']:+.2f} to {100 * r['high']:+.2f}", text)


class ImageTests(unittest.TestCase):
    def test_the_container_files_are_enough_to_run_and_report(self):
        """Import everything from a folder that holds only the files in the Modal image."""
        with TemporaryDirectory() as d:
            for name in (*e10_data.SOURCES, *official_test.SOURCES):
                shutil.copy(official_test.HERE / f"{name}.py", d)
            for name in ("e10_plan.json", "e10_ids.json", "official_test_plan.json"):
                shutil.copy(official_test.HERE / name, d)
            environment = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            for command in (["official_test_modal.py"], ["official_test_report.py", "--help"],
                            ["official_test.py", "--help"]):
                result = subprocess.run([sys.executable, *command], cwd=d, env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


class AccessTests(unittest.TestCase):
    def test_the_file_stays_closed_without_an_approved_run(self):
        with patch.object(official_test, "urlopen") as web:
            for value in ("", "wrong"):
                with patch.dict(os.environ, {official_test.APPROVED: value}):
                    with self.assertRaisesRegex(ValueError, "approved final run"):
                        official_test.questions("final")
            web.assert_not_called()

    def test_only_the_pinned_file_is_accepted(self):
        data = "".join(json.dumps(r) + "\n" for r in SYNTHETIC).encode()
        with TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            plan = dict(PLAN, test_file=dict(PLAN["test_file"], bytes=len(data), git_blob_sha1=blob(data)))
            path.write_text(json.dumps(plan))
            with patch.object(official_test, "PLAN", path), patch.object(official_test, "urlopen") as web:
                read_data = web.return_value.__enter__.return_value.read
                read_data.return_value = data
                self.assertEqual(official_test.with_approval("final", official_test.fetch_test), SYNTHETIC)
                self.assertNotIn(official_test.APPROVED, os.environ)
                read_data.return_value = data.replace(b"baker", b"cook!")
                with self.assertRaisesRegex(ValueError, "pinned blob"):
                    official_test.with_approval("final", official_test.fetch_test)
                with self.assertRaisesRegex(ValueError, "approved final run"):  # A rehearsal cannot open it.
                    official_test.with_approval("rehearsal", official_test.fetch_test)

    def test_nothing_starts_without_enough_approval(self):
        with patch.object(official_test_modal, "job") as job, redirect_stdout(io.StringIO()), \
                patch.object(official_test_modal, "git_revision", lambda: "abc"):
            main = official_test_modal.main.info.raw_f
            for stage in official_test.STAGES:
                for amount in (0.0, official_test.ceiling(stage) - 0.01):
                    with self.assertRaisesRegex(ValueError, "Not started"):
                        main(stage=stage, approve_usd=amount)
                    with TemporaryDirectory() as d:  # The container checks again.
                        with self.assertRaisesRegex(ValueError, "Not started"):
                            official_test.run_job(d, stage, "original", approve_usd=amount)
                        self.assertEqual(list(Path(d).iterdir()), [])
            with self.assertRaisesRegex(ValueError, "Bad rehearsal ID"):
                main(stage="rehearsal", approve_usd=100.0, rehearsal_id="final-1")
            with patch.object(official_test_modal, "git_revision", lambda: "abc-dirty"):
                with self.assertRaisesRegex(ValueError, "Commit or discard"):
                    main(stage="final", approve_usd=100.0)
            job.spawn_map.assert_not_called()
            main(stage="final", approve_usd=100.0)
            job.spawn_map.assert_called_once_with(
                ["final-1"] * 8, ["final"] * 8, NAMES, ["abc"] * 8, [100.0] * 8)

    def test_ceiling_covers_every_limit(self):
        limits, second = PLAN["limits"], 0.000275 + 4 * 0.0000131 + 16 * 0.00000222
        self.assertAlmostEqual(official_test.ceiling("final"), 8 * (900 + 120 + 3 * (180 + 30)) * second)
        self.assertLess(sum(map(official_test.ceiling, official_test.STAGES)), 10)
        self.assertEqual(limits["parallel_jobs"], 2)


class ScoringTests(unittest.TestCase):
    def test_strict_and_lenient_scores(self):
        for text, strict, lenient in (
                ("2 + 3 = 5\n#### 5", True, True), ("The answer is **5**.", False, True), ("It costs $5.00", False, True),
                ("#### 5 dollars", False, True), ("#### 5\nWe used 2 steps", False, False), ("5kg", False, False),
                ("#### 6", False, False), ("no number", False, False), ("so 5 / 6", False, False)):
            result = reporting.score(text, Decimal(5))
            self.assertEqual((result["strict"], result["lenient"]), (strict, lenient), text)
        self.assertEqual(reporting.score("#### 5", None), dict(valid=True, strict=False, lenient=False))

    def test_gold_answers_have_one_fixed_fallback(self):
        for answer, value in (("x\n#### 1,200", 1200), ("x\n#### $18", 18), ("x\n####7", 7), ("x\n#### ten", None)):
            self.assertEqual(reporting.gold_value(answer), None if value is None else Decimal(value))

    def test_overlap_flags_rewordings_and_removes_nothing(self):
        train = [r["question"] for r in SYNTHETIC[:3]]
        test = [train[0], train[1].replace("1 rolls", "9 rolls"), "A train leaves town at noon and stops twice."]
        result = reporting.overlap(test, train, {_question_hash(train[0])}, 0.5)
        self.assertEqual(result["exact"], [True, False, False])
        self.assertEqual(result["near_train"], [True, True, False])
        self.assertEqual(len(result["near_trained"]), len(test))

    def test_intervals(self):
        rng = np.random.default_rng(0)
        reference, runs = rng.integers(0, 2, 300), rng.integers(0, 2, (5, 300))
        ours, e10 = reporting.paired(reference, runs, 0.025), e10_stats.analyze(reference, runs)
        self.assertEqual([ours[k] for k in ("delta", "low", "high")], [e10[k] for k in ("delta", "low", "high")])
        self.assertLess(reporting.paired(reference, runs, 0.0125)["low"], ours["low"])
        one = reporting.paired([0, 0, 1, 1], [[1, 0, 1, 1]], 0.025)  # Mean 0.25, standard error 0.25, 3 df.
        self.assertAlmostEqual(one["high"], 0.25 + 3.182446 * 0.25, places=5)

    def flags(self, rates):
        rng = np.random.default_rng(1)
        models = {}
        for name in NAMES:
            strict = (rng.random(1319) < rates[PLAN["models"][name]["role"]]).tolist()
            models[name] = dict(strict=strict, lenient=strict, valid=[True] * 1319, capped=[False] * 1319,
                                tokens=[100] * 1319)
        overlap = dict(exact=[False] * 1319, near_train=[True] * 9 + [False] * 1310, near_trained=[False] * 1319)
        return dict(models=models, overlap=overlap, unreadable_gold=0)

    def test_the_published_adapter_cannot_move_the_mean(self):
        flags = self.flags(dict(original=.35, sft=.45, grpo=.6, descriptive=.6))
        before = reporting.summarize(flags)
        self.assertEqual(before["verdict"], "replicated")
        self.assertEqual({r["reading"] for r in before["secondary"].values()}, {"higher"})
        flags["models"]["grpo-e8-seed-42"]["strict"] = [False] * 1319
        after = reporting.summarize(flags)
        for key in ("primary", "secondary", "verdict", "lenient_descriptive"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(after["models"]["grpo-e8-seed-42"]["correct"], 0)
        self.assertEqual(after["questions"], 1319)
        del flags["models"]["grpo-seed-47"]
        with self.assertRaisesRegex(ValueError, "every planned model"):
            reporting.summarize(flags)


class TinyRunTests(unittest.TestCase):
    """Generate, resume and report with the production functions, a random tiny model and synthetic questions."""
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.callback(os.chdir, os.getcwd())
        sha = tiny_model(self.root)
        plan = json.loads(json.dumps(PLAN))
        for model in plan["models"].values():
            if "path" in model:
                model.update(path="results/sft/3000", files={"adapter_model.safetensors": sha})
        plan["generation"].update(cap=4, batch=32)
        path = self.root / "plan.json"
        path.write_text(json.dumps(plan))
        os.chdir(self.root)
        self.opened = 0

        def questions(stage):
            self.opened += 1
            return SYNTHETIC

        def supervise(command, ledger, log):  # Runs the real worker function in this process.
            arguments = dict(zip(command[3::2], command[4::2]))
            official_test.run_model(arguments["--output"], arguments["--model"], questions("final"), device="cpu", cap=4)
            return 0

        for target, name, value in (
                (official_test, "PLAN", path), (reporting, "PLAN", path), (official_test, "verify_inputs", lambda n: None),
                (official_test, "supervise", supervise), (reporting, "questions", questions),
                (reporting, "load_training_examples", lambda p: (SYNTHETIC[:5], ""))):
            stack.enter_context(patch.object(target, name, value))
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))
        self.run_root = self.root / "run"

    def job(self, name):
        return official_test.run_job(self.run_root, "final", name, approve_usd=100)

    def test_run_resume_and_report(self):
        for name in NAMES[:-1]:
            self.job(name)
        self.assertIn("1 models unfinished", official_test.finish(self.run_root, "final"))
        with self.assertRaisesRegex(ValueError, "Missing: grpo-e8-seed-42"):
            reporting.write(self.run_root, "final")
        self.assertFalse((self.run_root / "report.json").exists())
        # Neither the saved batches nor the output show a score before the report.
        batch = self.run_root / "original/batch-001.json"
        self.assertEqual(set(read(batch)["rows"][0]),
                         {"question_sha256", "prompt_sha256", "completion", "tokens", "capped"})
        self.assertNotRegex(self.output.getvalue(), r"correct|valid|baker")

        # An interrupted model keeps its finished batches.
        real, calls = official_test.generate, []

        def interrupted(*args):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*args)
        with patch.object(official_test, "generate", interrupted), self.assertRaises(KeyboardInterrupt):
            self.job(NAMES[-1])
        folder = self.run_root / NAMES[-1]
        self.assertEqual(read(folder / "ledger.json")["attempts"][-1]["state"], "failed")
        kept = (folder / "batch-001.json").stat().st_mtime_ns
        self.job(NAMES[-1])
        self.assertEqual((folder / "batch-001.json").stat().st_mtime_ns, kept)
        self.assertEqual(len(read(folder / "ledger.json")["attempts"]), 2)
        opened = self.opened
        self.job(NAMES[-1])  # A finished model is skipped and opens nothing.
        self.assertEqual(self.opened, opened)

        reporting.write(self.run_root, "final")
        report = read(self.run_root / "report.json")
        self.assertEqual(report["questions"], 70)
        self.assertEqual(list(report["models"]), NAMES)
        self.assertEqual(report["overlap_descriptive"]["exact"], 5)
        self.assertNotIn("baker", (self.run_root / "report.json").read_text() + (self.run_root / "flags.json").read_text())
        reporting.show(self.run_root)
        path, text = self.run_root / "report.json", (self.run_root / "report.json").read_text()

        def show_changed(change):
            data = json.loads(text)
            change(data)
            path.write_text(json.dumps(data))
            reporting.show(self.run_root)
        # A report written on Linux may differ in the last digit. Any real change must still fail.
        show_changed(lambda d: d["primary"].update(high=d["primary"]["high"] + 1e-16))
        for change in (lambda d: d["primary"].update(high=d["primary"]["high"] + 1e-6),
                       lambda d: d["models"]["original"].update(correct=d["models"]["original"]["correct"] + 1),
                       lambda d: d.update(verdict="replicated" if d["verdict"] != "replicated" else "worse")):
            with self.assertRaisesRegex(ValueError, "differs from its flags"):
                show_changed(change)
        path.write_text(text)
        saved = batch.read_bytes()
        batch.write_bytes(re.sub(rb'"tokens": \d+', b'"tokens": 99', saved, count=1))
        with self.assertRaisesRegex(ValueError, "Changed answers"):
            reporting.write(self.run_root, "final")
        batch.write_bytes(saved)
        with patch.object(official_test, "sources", lambda: {}), self.assertRaisesRegex(ValueError, "changed after"):
            self.job("original")

    def test_original_model_has_no_trace_of_the_adapter(self):
        from transformers import AutoModelForCausalLM
        _, model, _ = official_test.load_model(official_test.adapter_path("original"), "cpu")
        model = model.unload()
        base = AutoModelForCausalLM.from_pretrained(official_test.DEFAULT_MODEL, dtype=torch.bfloat16)
        a, b = model.state_dict(), base.state_dict()
        self.assertEqual(a.keys(), b.keys())
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        ids = torch.arange(3, 40)[None]
        self.assertTrue(torch.equal(model(ids).logits, base.eval()(ids).logits))

    def test_report_starts_only_after_the_last_model(self):
        with patch.object(official_test.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertIn("8 models unfinished", official_test.finish(self.run_root, "final"))
            run.assert_not_called()
            with patch.object(official_test, "unfinished", lambda root: []):
                self.run_root.mkdir()
                official_test.finish(self.run_root, "final")
            self.assertEqual(run.call_args.args[0][0], sys.executable)
            self.assertEqual(run.call_args.kwargs["timeout"], 120)


if __name__ == "__main__":
    unittest.main()

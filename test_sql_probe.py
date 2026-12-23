"""CPU tests for the SQL trainer and its probe. They use a tiny random model, download nothing and never contact Modal."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import e10_data
import sql_data
import sql_probe
import sql_probe_modal
import sql_score
import sql_tasks
import sql_train
from e10_data import checksum, read
from e12_train import collate
from sql_train import weights
from test_e12 import tiny_model
from train_grpo import advantages, surrogate, token_stats

REWARDS = torch.tensor([[1., 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])


def tasks_for(name, count):
    """Real tasks with a short prompt, because the tiny tokenizer works on characters."""
    structures = sql_tasks.structure_splits()["dev" if name == "dev_new" else "train"]
    schemas = [sql_tasks.schemas_for(s, "train")[0] for s in structures]
    return [dict(sql_tasks.make_task(s, schema, f"test:{name}:{i}", hidden=name.startswith("dev")), set=name,
                 messages=[dict(role="user", content=f"{name} {'x' * i}")])
            for i, (s, schema) in enumerate(zip(structures[:count], schemas))]


class WeightTests(unittest.TestCase):
    def test_grpo_weights_are_the_existing_ones(self):
        self.assertTrue(torch.equal(weights(REWARDS, "grpo"), advantages(REWARDS)))

    def test_positive_weights(self):
        w = weights(REWARDS, "positive")
        self.assertFalse(w[REWARDS == 0].any())
        torch.testing.assert_close(w.sum(1), torch.tensor([4., 4., 0., 4.]))  # The same total for 1, 3 or 4 correct answers.
        self.assertEqual(w[1].tolist(), [w[1, 0].item()] * 3 + [0])
        self.assertRaises(ValueError, weights, REWARDS, "other")

    def test_weight_sums_in_the_document(self):
        for right, total in ((1, 2.47), (4, 3.74), (7, 2.47)):
            w = weights(torch.tensor([[1.] * right + [0.] * (8 - right)]), "grpo")
            self.assertAlmostEqual(w.clamp(min=0).sum().item(), total, 2)
            self.assertAlmostEqual(w.sum().item(), 0, 4)

    def test_positive_loss_is_the_mean_log_likelihood_of_correct_answers_per_question(self):
        torch.manual_seed(0)
        lengths = torch.tensor([2, 3, 1, 4] * 4)
        logps = torch.randn(int(lengths.sum()), requires_grad=True)
        surrogate(logps, lengths, weights(REWARDS, "positive").flatten()).backward()
        found = logps.grad.clone()
        logps.grad = None
        answers = torch.stack([p.mean() for p in logps.split(lengths.tolist())]).view(4, 4)
        loss = -sum((answers[q] * REWARDS[q]).sum() / REWARDS[q].sum() for q in (0, 1, 3)) / 4
        loss.backward()
        torch.testing.assert_close(found, logps.grad)


class RefusalTests(unittest.TestCase):
    def test_final_tasks_are_refused_everywhere(self):
        final = [dict(id="a", set="final_new", messages=[])]
        for name in ("final_new", "final_seen", "other"):
            self.assertRaises(ValueError, sql_data.build_set, name, 1)
            self.assertRaises(ValueError, sql_data.tasks_from, "missing", name, "x")
        for call in (lambda: sql_data.grade(final, [], 1), lambda: sql_data.guard(final, "final_new"),
                     lambda: sql_train.train("x", "warmup", "x", 1, final, {}),
                     lambda: sql_train.train("x", "grpo", "x", 1, final, {}, "start"),
                     lambda: sql_train.evaluate("x", "x", "x", final, {}, 1)):
            self.assertRaisesRegex(ValueError, "Only tasks from", call)
        with TemporaryDirectory() as d:
            path = Path(d) / "tasks.json"
            path.write_text(json.dumps(dict(dev_new=final)))
            self.assertRaisesRegex(ValueError, "Only tasks", sql_data.tasks_from, path, "dev_new", checksum(path))
            for expected in (None, "0"):
                self.assertRaisesRegex(ValueError, "differs", sql_data.tasks_from, path, "dev_new", expected)
                self.assertRaisesRegex(ValueError, "plan says", sql_data.build, path, 1, expected)

    def test_training_and_development_sets_do_not_mix(self):
        for name, phase, start in (("online", "warmup", None), ("warmup", "grpo", "s"), ("dev_new", "positive", "s")):
            self.assertRaises(ValueError, sql_train.train, "x", phase, "x", 1, [dict(set=name)], {}, start)
        self.assertRaises(ValueError, sql_train.evaluate, "x", "x", "x", [dict(set="online")], {}, 1)

    def test_the_cloud_code_runs_without_the_task_generator(self):
        sent = {*sql_probe.SOURCES, *e10_data.SOURCES, "e10_modal", "sql_probe_modal"}
        self.assertFalse(sent & {"sql_tasks", "sql_structures", "sql_mutations"})
        with TemporaryDirectory() as d:
            for name in sent:
                shutil.copy(e10_data.HERE / f"{name}.py", d)
            for name in ("e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_probe.json"):
                shutil.copy(e10_data.HERE / name, d)
            code = ("import sql_probe_modal, sql_train, sql_score, importlib.util as u; "
                    "assert not u.find_spec('sql_tasks') and not u.find_spec('sql_structures'); print(sql_score.score([], []))")
            subprocess.run([sys.executable, "-c", code], cwd=d, check=True, capture_output=True)


class CostTests(unittest.TestCase):
    def test_approval_covers_the_ceiling_and_all_stages_stay_below_the_cap(self):
        total = sum(map(sql_probe.ceiling, sql_probe.STAGES))
        self.assertLess(total, 4)
        for stage in sql_probe.STAGES:
            hard = sql_probe.ceiling(stage)
            sql_probe.approve(stage, hard + 0.01)
            for amount in (0, hard, 4.01):
                self.assertRaisesRegex(ValueError, "Not started", sql_probe.approve, stage, amount)
            self.assertRaises(ValueError, sql_probe.run_job, "x", sql_probe.STAGES[stage][-1], approve_usd=hard)

    def test_estimates_fit_in_the_time_caps(self):
        plan = read(sql_probe.PLAN)
        for seconds in plan["estimate_seconds"].values():
            for job, value in seconds.items():
                self.assertLess(value, plan["limits"]["seconds"][job])

    def test_launch_needs_approval_and_a_task_hash(self):
        main = sql_probe_modal.main.info.raw_f
        with patch.object(sql_probe_modal, "job") as job, patch.object(sql_probe_modal, "prepare") as prepare, \
                patch.object(sql_probe_modal, "git_revision", lambda: "abc"), redirect_stdout(io.StringIO()):
            self.assertRaisesRegex(ValueError, "Not started", main, "fit", 0.1)
            job.spawn_map.assert_not_called()
            main("learnable", 2)
            job.spawn_map.assert_called_once_with(["learnable-0.8b", "learnable-2b"], [2, 2])
            self.assertRaises(ValueError, main, "prepare", 1)  # No task file, or no fixed hash for it.
            prepare.remote.assert_not_called()
            with patch.object(sql_probe_modal, "git_revision", lambda: "abc-dirty"):
                self.assertRaisesRegex(ValueError, "Commit", main, "fit", 2)

    def test_interrupted_call_does_not_restart_itself(self):
        with TemporaryDirectory() as d:
            saved, folder = [], Path(d)
            sql_probe.open_ledger(folder, "call-1", 100, lambda: None)
            with self.assertRaisesRegex(RuntimeError, "Repeat the command"):
                sql_probe.open_ledger(folder, "call-1", 100, lambda: saved.append(1))
            self.assertTrue(saved)
            sql_probe.open_ledger(folder, "call-2", 100, lambda: None).close("failed")
            sql_probe.open_ledger(folder, "call-3", 100, lambda: None).close("failed")
            with self.assertRaisesRegex(ValueError, "Attempt limit"):
                sql_probe.open_ledger(folder, "call-4", 100, lambda: None)


class ReportTests(unittest.TestCase):
    def report(self, *patterns):
        rows = [dict(id=str(i), set="dev_new", structure=f"s{i}", samples=[dict(score=int(c), status="x") for c in p])
                for i, p in enumerate(patterns)]
        greedy = [dict(r, samples=r["samples"][:1]) for r in rows]
        return sql_probe.learnable_report(dict(greedy=greedy, sampled=rows), dict(mixed_tasks=0.25, structures_with_mixed=2))

    def test_shares_and_flags(self):
        report = self.report("10", "01", "11", "00")
        self.assertEqual(report["flag"], "go")
        self.assertEqual(report["all"], dict(tasks=4, greedy=0.5, sampled=0.5, mixed=0.5, always_right=0.25, always_wrong=0.25))
        self.assertEqual(report["structures"]["s0"]["mixed"], 1)
        self.assertEqual(self.report("10", "11", "00", "00")["flag"], "mixed in too few structures")
        self.assertEqual(self.report("11", "11", "00")["flag"], "too easy")
        self.assertEqual(self.report("11", "00", "00")["flag"], "too hard")


class GradeTests(unittest.TestCase):
    def test_real_scoring(self):
        task = tasks_for("dev_new", 1)[0]
        texts = [(task["sql"], True), ("SELECT 1", True), (task["sql"], False), (f"```sql\n{task['sql']}\n```", True)]
        answers = [dict(text=t, ended=e) for t, e in texts]
        record, = sql_data.grade([task], answers, 4, hidden=True)
        self.assertEqual([a["score"] for a in record["samples"]], [1, 0, 0, 1])
        self.assertEqual([a.get("hidden") for a in record["samples"]], [1, None, None, 1])
        self.assertEqual(record["samples"][2]["status"], "capped")


class TinyRunTests(unittest.TestCase):
    """Every phase of both stages with the production code, a tiny model and a stand-in for the scoring."""
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.root = Path(cls.stack.enter_context(TemporaryDirectory()))
        tiny_model(cls.root)
        for name in ("0.8b", "2b"):
            shutil.copytree(cls.root / ".models/Qwen3.5-0.8B", cls.root / ".models" / name)
        (cls.root / "tasks.json").write_text(json.dumps({n: tasks_for(n, 4) for n in sql_data.ALLOWED}))
        plan = read(sql_probe.PLAN)
        plan["warmup"].update(batch=2, updates=2, micro=2)
        plan["online"].update(batch=2, group=4, updates=2, micro=4, cap=8, lr=1e-3)
        plan["fit"]["warmup_updates"] = 1
        plan["evaluation"].update(group=4, sequences=8, cap=8)
        plan["tasks_sha256"] = checksum(cls.root / "tasks.json")
        for model in plan["models"].values():
            model["files"] = {"config.json": checksum(cls.root / ".models/2b/config.json")}
        (cls.root / "plan.json").write_text(json.dumps(plan))
        cls.plan, move, generate = plan, torch.nn.Module.to, sql_train._generate

        def fake_score(tasks, answers, hidden=False):
            return [dict(score=int(sum(map(ord, a)) % 2), status="fake") for a in answers]
        for target, name, value in (
                (torch.Tensor, "cuda", lambda t, *a, **k: t), (torch.cuda, "is_available", lambda: False),
                (torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k)),
                (sql_score, "score", fake_score), (sql_probe, "PLAN", cls.root / "plan.json"),
                # A random model almost never writes the end token.
                (sql_train, "_generate", lambda *a: [(t, True) for t, _ in generate(*a)])):
            cls.stack.enter_context(patch.object(target, name, value))
        cls.stack.enter_context(redirect_stdout(io.StringIO()))

        def in_process(command, ledger, log):
            options = dict(zip(command[3::2], command[4::2]))
            sql_probe.run_phase(options["--folder"], options["--job"], options["--phase"], options["--inputs"])
        cls.stack.enter_context(patch.object(sql_probe, "supervise", in_process))
        cls.runs = cls.root / "runs"
        with cls.failing(), unittest.TestCase().assertRaisesRegex(ValueError, "Run fit first"):
            sql_probe.run_job(cls.runs, "learnable-2b", approve_usd=3, inputs=cls.root)
        cls.fit = sql_probe.run_job(cls.runs, "fit", approve_usd=3, inputs=cls.root)
        cls.learnable = sql_probe.run_job(cls.runs, "learnable-0.8b", approve_usd=3, inputs=cls.root)

    @staticmethod
    def failing():
        return patch.object(sql_probe, "supervise", side_effect=AssertionError)

    def steps(self, arm):
        return read(self.runs / f"fit/{arm}/metrics.json")["steps"]

    def test_only_answers_are_trainable(self):
        tok, model, _, _ = sql_train.load_policy(self.root / ".models/2b", None)
        task = tasks_for("online", 1)[0]
        prompt = sql_train.prompt_ids(tok, task)
        ids, flags = sql_train.demonstration(tok, task)
        self.assertEqual(ids[:len(prompt)], prompt)
        self.assertEqual(ids[-1], tok.eos_token_id)
        self.assertEqual(flags, [0] * len(prompt) + [1] * (len(ids) - len(prompt)))
        answers, sequences = sql_train.sample(model, tok, [task], group=3, cap=8, temperature=0.8)
        for answer, (ids, flags) in zip(answers, sequences, strict=True):
            self.assertEqual((ids[:len(prompt)], sum(flags)), (prompt, answer["tokens"]))
            self.assertEqual(answer["text"], tok.decode(ids[len(prompt):], skip_special_tokens=True))
        labels = collate(sequences, tok.pad_token_id)[2]
        self.assertTrue((labels[:, :len(prompt)] == -100).all())

    def test_zero_weight_answers_have_no_gradient(self):
        torch.manual_seed(0)
        hidden, head = torch.randn(4, 5, 8, requires_grad=True), torch.nn.Linear(8, 20, bias=False)
        labels = collate([([1, 2, 3, 4, 5], [0, 0, 1, 1, 1])] * 4, 0)[2]
        logps, lengths, _, _ = token_stats(hidden, hidden.detach(), labels, head)
        surrogate(logps, lengths, weights(torch.tensor([[1., 0, 0, 1]]), "positive")[0]).backward()
        self.assertEqual(hidden.grad.abs().sum((1, 2)).gt(0).tolist(), [True, False, False, True])

    def test_arms_differ_only_in_the_weights(self):
        a, b = (read(self.runs / f"fit/{arm}/settings.json") for arm in sql_train.ARMS)
        self.assertEqual({k for k in a if a[k] != b[k]}, {"phase"})
        first = [(self.runs / f"fit/{arm}/rollout-001.jsonl").read_bytes() for arm in sql_train.ARMS]
        self.assertEqual(first[0], first[1])  # The same samples before the first update.
        self.assertEqual(self.steps("grpo")[0]["kl"], self.steps("positive")[0]["kl"])
        moved = [self.steps(arm)[-1]["moved"] for arm in sql_train.ARMS]
        self.assertTrue(all(moved) and moved[0] != moved[1])

    def test_every_update_is_recorded(self):
        for arm in sql_train.ARMS:
            for i, s in enumerate(self.steps(arm), 1):
                rows = [json.loads(line) for line in (self.runs / f"fit/{arm}/rollout-{i:03}.jsonl").read_text().splitlines()]
                rewards = torch.tensor([[x["score"] for x in r["samples"]] for r in rows], dtype=torch.float)
                w = weights(rewards, arm)
                self.assertAlmostEqual(s["weight_positive"], w.clamp(min=0).sum().item(), 5)
                self.assertAlmostEqual(s["weight_negative"], w.clamp(max=0).sum().item(), 5)
                self.assertEqual(s["mixed"] + s["all_correct"] + s["all_wrong"], 2)
                self.assertEqual(s["tokens"], sum(x["tokens"] for r in rows for x in r["samples"]))
                self.assertEqual(s["step_norm"] > 0, s["grad_norm"] > 0)
                self.assertTrue({"sample_s", "score_s", "train_s", "clipped", "moved"} <= set(s))

    def test_resume_matches_an_uninterrupted_run(self):
        get = lambda name: read(self.root / "tasks.json")[name]
        model, start, save = self.root / ".models/2b", self.runs / "fit/warmup/adapter", sql_train.save_state

        def interrupt(*args):
            save(*args)
            raise KeyboardInterrupt
        for phase in ("warmup", *sql_train.ARMS):
            args = ((phase, model, 7, get("warmup"), self.plan["warmup"]) if phase == "warmup" else
                    (phase, model, 7, get("online"), self.plan["online"], start))
            whole, parts = self.root / f"whole-{phase}", self.root / f"parts-{phase}"
            sql_train.train(whole, *args)
            with patch.object(sql_train, "save_state", interrupt):
                self.assertRaises(KeyboardInterrupt, sql_train.train, parts, *args)
            sql_train.train(parts, *args)
            name = "adapter/adapter_model.safetensors"
            self.assertEqual((whole / name).read_bytes(), (parts / name).read_bytes())
            for path in whole.glob("rollout-*.jsonl"):
                self.assertEqual(path.read_bytes(), (parts / path.name).read_bytes())
        (parts / "adapter/progress.json").unlink()
        with self.assertRaisesRegex(ValueError, "settings.json differs"):
            sql_train.train(parts, "positive", model, 8, *args[3:])

    def test_evaluation_resumes_by_batch(self):
        folder = self.runs / "learnable-0.8b/evaluate"
        path = folder / "sampled-002.json"
        saved = read(path)["records"]
        path.unlink()
        tasks = read(self.root / "tasks.json")
        args = (self.root / ".models/0.8b", self.runs / "learnable-0.8b/warmup/adapter", tasks["dev_new"] + tasks["dev_seen"],
                self.plan["evaluation"], self.plan["seed"])
        result = sql_train.evaluate(folder, *args)
        self.assertEqual(read(path)["records"], saved)
        self.assertEqual((len(result["greedy"]), len(result["sampled"])), (8, 8))

    def test_reports_and_finished_jobs(self):
        self.assertEqual(self.fit["stress"]["sequences"], 8)
        self.assertGreater(self.fit["five_seeds"]["usd"], 0)
        self.assertEqual(self.learnable["all"]["tasks"], 8)
        self.assertEqual(read(self.runs / "fit/ledger.json")["attempts"][-1]["state"], "done")
        with self.failing():
            self.assertEqual(sql_probe.run_job(self.runs, "fit", approve_usd=3, inputs=self.root), self.fit)


if __name__ == "__main__":
    unittest.main()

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
from sql_score import score
from sql_train import weights
from test_e12 import tiny_model
from train_grpo import advantages, surrogate, token_stats

REWARDS = torch.tensor([[1., 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])


def tasks_for(name, count):
    """Real tasks that belong to no saved set."""
    structures = sql_tasks.structure_splits()["dev" if name == "dev_new" else "train"]
    schemas = [sql_tasks.schemas_for(s, "train")[0] for s in structures]
    return [dict(sql_tasks.make_task(s, schema, f"test:{name}:{i}", hidden=name.startswith("dev")), set=name)
            for i, (s, schema) in enumerate(zip(structures[:count], schemas))]


def write_file(path, sets):
    """A task file with short prompts, because the tiny tokenizer works on characters."""
    prompts = {t["id"]: [dict(role="user", content=f"{t['set']} {'x' * i}")] for v in sets.values() for i, t in enumerate(v)}
    path.write_text(json.dumps(dict(sets=sets, messages=prompts)))
    return checksum(path)


def write_hashes(path, sets):
    path.write_text(json.dumps(dict(sets={k: dict(sha256=sql_tasks.set_hash(v)) for k, v in sets.items()})))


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
        final = [dict(id="a", set="final_new")]
        for name in ("final_new", "final_seen", "other"):
            self.assertRaises(ValueError, sql_data.build_set, name, 1)
            self.assertRaises(ValueError, sql_data.tasks_from, "missing", name, "x")
        for call in (lambda: sql_data.grade(final, [], 1), lambda: sql_data.guard(final, "final_new"),
                     lambda: sql_train.train("x", "warmup", "x", 1, final, {}),
                     lambda: sql_train.train("x", "grpo", "x", 1, final, {}, "start"),
                     lambda: sql_train.evaluate("x", "x", "x", final, {}, 1)):
            self.assertRaisesRegex(ValueError, "Only tasks from", call)
        self.assertRaisesRegex(ValueError, "Only tasks from the task file", sql_data.messages, final[0])

    def test_task_file_accepts_only_saved_practice_sets(self):
        """A wrong file hash, a final set, a relabelled final task or another change is refused, and nothing gets registered."""
        with TemporaryDirectory() as d, patch.object(sql_score, "_from_file", set()):
            path = Path(d) / "tasks.json"
            final = [dict(sql_tasks.make_task("filter_and", "hotels", "t", hidden=True), set="final_new")]
            relabelled = [dict(final[0], set="dev_new")]
            for sets, message in ((dict(final_new=final), "may not come from a file"), (dict(dev_new=final), "saved hash"),
                                  (dict(dev_new=relabelled), "saved hash"), ({"online:1": relabelled}, "saved hash")):
                self.assertRaisesRegex(ValueError, message, sql_score.load_file, path, write_file(path, sets))
                for expected in (None, "0"):
                    self.assertRaisesRegex(ValueError, "expected hash", sql_score.load_file, path, expected)
                    self.assertRaisesRegex(ValueError, "plan says", sql_data.build, path, 1, expected)
            # Even a final set with a correct saved hash is refused by name.
            write_hashes(Path(d) / "hashes.json", dict(final_new=final))
            with patch.object(sql_score, "SAVED_HASHES", Path(d) / "hashes.json"):
                self.assertRaisesRegex(ValueError, "may not", sql_score.load_file, path, write_file(path, dict(final_new=final)))
            self.assertFalse(sql_score._from_file)
            for task in (final[0], relabelled[0]):
                self.assertRaisesRegex(ValueError, "Unknown or altered", score, [task], [task["sql"]])

    def test_a_changed_task_from_the_file_is_not_scored(self):
        with TemporaryDirectory() as d, patch.object(sql_score, "_from_file", set()), \
                patch.object(sql_score, "SAVED_HASHES", Path(d) / "hashes.json"):
            tasks = tasks_for("online", 1)
            write_hashes(sql_score.SAVED_HASHES, {"online:1": tasks})
            sql_score.load_file(Path(d) / "tasks.json", write_file(Path(d) / "tasks.json", {"online:1": tasks}))
            self.assertEqual(score(tasks, [tasks[0]["sql"]])[0]["score"], 1)
            for change in (dict(sql="SELECT 1"), dict(set="dev_new"), dict(databases=[])):
                self.assertRaisesRegex(ValueError, "Unknown or altered", score, [dict(tasks[0], **change)], ["SELECT 1"])

    def test_probe_seed_has_saved_hashes(self):
        plan, saved = read(sql_probe.PLAN), read(sql_tasks.PLAN)["sets"]
        self.assertIn(plan["seed"], sql_tasks.SEEDS)
        self.assertTrue({f"warmup:{plan['seed']}", f"online:{plan['seed']}"} <= set(saved))
        self.assertEqual(plan["projection"]["dev_tasks"], saved["dev_new"]["tasks"] + saved["dev_seen"]["tasks"])
        self.assertEqual(plan["projection"]["final_tasks"], saved["final_new"]["tasks"] + saved["final_seen"]["tasks"])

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
            root, tasks = Path(d), tasks_for("dev_new", 1)
            write_hashes(root / "sql_tasks.json", dict(dev_new=tasks))
            sha = write_file(root / "file.json", dict(dev_new=tasks))
            code = """
import importlib.util, sys, sql_probe_modal, sql_train, sql_data, sql_score
assert not any(importlib.util.find_spec(n) for n in ("sql_tasks", "sql_structures", "sql_mutations"))
task, = sql_data.tasks_from("file.json", "dev_new", sys.argv[1])
assert sql_data.messages(task)
print([r["score"] for r in sql_score.score([task] * 2, [task["sql"], "SELECT 1"], hidden=True)])
try:
    sql_score.score([dict(task, set="final_new")], ["SELECT 1"])
except ValueError as error:
    print(error)
"""
            # The verifier pin must hold for Linux and for Windows line endings.
            text = (root / "sql_verifier.py").read_bytes().replace(b"\r\n", b"\n")
            for content in (text, text.replace(b"\n", b"\r\n")):
                (root / "sql_verifier.py").write_bytes(content)
                out = subprocess.run([sys.executable, "-c", code, sha], cwd=d, check=True, capture_output=True, text=True).stdout
                self.assertIn("[1, 0]", out)
                self.assertIn("Unknown or altered task", out)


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

    def test_launch_needs_approval_and_the_right_task_file(self):
        main = sql_probe_modal.main.info.raw_f
        with patch.object(sql_probe_modal, "job") as job, patch.object(sql_probe_modal, "prepare") as prepare, \
                patch.object(sql_probe_modal, "git_revision", lambda: "abc"), redirect_stdout(io.StringIO()):
            self.assertRaisesRegex(ValueError, "Not started", main, "fit", 0.1)
            job.spawn_map.assert_not_called()
            main("learnable", 2)
            job.spawn_map.assert_called_once_with(["learnable-0.8b", "learnable-2b"], [2, 2])
            with TemporaryDirectory() as d, patch.object(sql_probe_modal, "HERE", Path(d)):
                self.assertRaisesRegex(ValueError, "Build the task file", main, "prepare", 1)
                (Path(d) / "results/sql-probe").mkdir(parents=True)
                (Path(d) / "results/sql-probe/tasks.json").write_text("{}")
                self.assertRaisesRegex(ValueError, "plan says", main, "prepare", 1)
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
    def report(self, *patterns, **kinds):
        rows = [dict(id=f"{name}{i}", set=name, structure=f"s{i}", samples=[dict(score=int(c), status="x") for c in p])
                for name, group in (kinds or dict(dev_new=patterns)).items() for i, p in enumerate(group)]
        greedy = [dict(r, samples=r["samples"][:1]) for r in rows]
        return sql_probe.learnable_report(dict(greedy=greedy, sampled=rows), dict(mixed_tasks=0.25, structures_with_mixed=2))

    def test_shares_and_flags(self):
        report = self.report("10", "01", "11", "00")
        self.assertEqual(report["flag"], "pass on the total")
        self.assertEqual(report["all"], dict(tasks=4, greedy=0.5, sampled=0.5, mixed=0.5, always_right=0.25, always_wrong=0.25))
        self.assertEqual(report["structures"]["s0"]["mixed"], 1)
        self.assertEqual((report["new_structures"]["structures_with_mixed"], report["new_structures"]["enough_mixed"]), (2, True))
        self.assertEqual(self.report("10", "11", "00", "00")["flag"], "mixed in too few structures")
        self.assertEqual(self.report("11", "11", "00")["flag"], "too easy")
        self.assertEqual(self.report("11", "00", "00")["flag"], "too hard")

    def test_a_pass_on_the_total_warns_about_a_weak_kind(self):
        new, seen = ("10", "01", "10"), ("11", "00", "11")
        for kinds, warned in ((dict(dev_new=new, dev_seen=seen), "seen"), (dict(dev_new=seen, dev_seen=new), "new"),
                              (dict(dev_new=new, dev_seen=new), None)):
            report = self.report(**kinds)
            self.assertEqual(report["flag"], "pass on the total")
            self.assertEqual([w.split(" on their own")[0] for w in report["warnings"]],
                             [f"WARNING: {warned} structures are below the 25% gate"] if warned else [])
            self.assertEqual((report["new_structures"]["tasks"], report["seen_structures"]["tasks"]), (3, 3))

    def test_projection_checks_the_cap_of_each_model(self):
        plan = read(sql_probe.PLAN)
        self.assertEqual({k: plan["limits"]["seconds"][k] for k in sql_probe.STAGES["learnable"]}, {"learnable-0.8b": 1200, "learnable-2b": 1800})
        slow = sql_probe.project_learnable(plan, 10, 50)  # Fits only the larger cap.
        self.assertEqual({k: (v["seconds"], v["within_cap"]) for k, v in slow["jobs"].items()},
                         {"learnable-0.8b": (1480, False), "learnable-2b": (1480, True)})
        self.assertEqual((slow["seconds"], slow["cap"], slow["within_caps"]), (2960, 3000, False))
        self.assertTrue(sql_probe.project_learnable(plan, 10, 12)["within_caps"])
        plan["limits"]["seconds"].update({"learnable-0.8b": 1800, "learnable-2b": 1200})
        self.assertFalse(sql_probe.project_learnable(plan, 10, 50)["within_caps"])


class GradeTests(unittest.TestCase):
    def test_real_scoring(self):
        task = tasks_for("dev_new", 1)[0]
        sql_tasks.allow_for_tests_only([task])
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
        cls.tasks = {n: tasks_for(n, 4) for n in sql_data.ALLOWED}
        sets = {n if n.startswith("dev") else f"{n}:9001": v for n, v in cls.tasks.items()}
        write_file(cls.root / "tasks.json", sets)
        write_hashes(cls.root / "hashes.json", sets)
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
                (sql_data, "score", fake_score), (sql_score, "SAVED_HASHES", cls.root / "hashes.json"),
                (sql_score, "_from_file", set()), (sql_probe, "PLAN", cls.root / "plan.json"),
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
        task = self.tasks["online"][0]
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

    def test_longest_tasks_are_ranked_by_tokens(self):
        tok = sql_train.load_tokenizer(self.root / ".models/2b")
        prompts = dict(a="x" * 9, b="x" * 5, c="x" * 7)  # One token per character.
        tasks = [dict(id="b", sql="q" * 20), dict(id="a", sql="q"), dict(id="c", sql="q")]
        with patch.object(sql_train, "messages", lambda t: [dict(role="user", content=prompts[t["id"]])]):
            self.assertEqual([t["id"] for t in sql_train.longest(tok, tasks, 2)], ["a", "c"])
            self.assertEqual([t["id"] for t in sql_train.longest(tok, tasks, 2, with_query=True)], ["b", "a"])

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
        get = self.tasks.get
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
        tasks = self.tasks
        args = (self.root / ".models/0.8b", self.runs / "learnable-0.8b/warmup/adapter", tasks["dev_new"] + tasks["dev_seen"],
                self.plan["evaluation"], self.plan["seed"])
        result = sql_train.evaluate(folder, *args)
        self.assertEqual(read(path)["records"], saved)
        self.assertEqual((len(result["greedy"]), len(result["sampled"])), (8, 8))

    def test_reports_and_finished_jobs(self):
        self.assertEqual(self.fit["stress"]["sequences"], 8)
        self.assertGreater(self.fit["five_seeds"]["usd"], 0)
        self.assertEqual([self.learnable[k]["tasks"] for k in ("all", "new_structures", "seen_structures")], [8, 4, 4])
        self.assertEqual(read(self.runs / "fit/ledger.json")["attempts"][-1]["state"], "done")
        with self.failing():
            self.assertEqual(sql_probe.run_job(self.runs, "fit", approve_usd=3, inputs=self.root), self.fit)


if __name__ == "__main__":
    unittest.main()

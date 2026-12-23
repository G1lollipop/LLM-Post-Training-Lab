"""Offline rehearsal. No real tasks, pretrained weights or network calls."""
from contextlib import ExitStack, nullcontext, redirect_stdout
import hashlib
import io
import json
import pickle
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

import e13
import e13_final
import e13_stats as stats
import sql_data
import sql_score
import sql_tasks
import sql_train
import sql_update
from sql_method import PROPOSED
from e10_data import checksum, read
from sql_score import task_hash
from test_e12 import tiny_model
from test_sql_probe import write_file, write_hashes


class Store(dict):
    def put(self, key, value, skip_if_exists):
        if key in self and skip_if_exists:
            return False
        self[key] = value
        return True


class Journal(dict):
    def listdir(self, path):
        return [Mock(path=name) for name in self]

    def batch_upload(self):
        return nullcontext(self)

    def put_file(self, data, path):
        name = path.lstrip("/")
        if name in self:
            raise FileExistsError(name)
        self[name] = data.read()

    def read_file(self, name):
        return [self[name]]


def submit(rows, name, month, **options):
    return e13.preflight(stats, rows, name, month, stats.COST["hard_limit_usd"][month],
                         options.get("spent", 0), options.get("sources", {}))


def complete(ticket, seconds=1, done=True):
    return ticket, dict(ticket=task_hash(ticket), seconds=seconds, total=seconds, done=done, seal="digest")


class ModalFixture(unittest.TestCase):
    """Keep the historical queue and ledger tests offline after the plan moved to Kaggle."""
    def setUp(self):
        limits = dict(attempts=2, startups_per_attempt=2, startup_seconds=120, slack_seconds=60,
                      seconds=dict(start=900, tune=5100, pair=4500, final=4800))
        cost = dict(limits=limits, cpu=[2, 4], memory_gib=[8, 16], hard_limit_usd=dict(december=12, january=12), stop_if_slower_than=1.25)
        seeds = stats.PLAN["seeds"]
        self.enterContext(patch.dict(stats.PLAN, cost=cost, seeds=dict(seeds, december=seeds["main"][:5],
                                                                    january=seeds["main"][5:])))

        def ceiling(job, used=0, attempts=2):
            return (limits["seconds"][job]-used+attempts*300)*.0003

        def may_start(month, job, charged, **left):
            reserve = ceiling("final") if month == "january" and job != "final" else 0
            return charged + ceiling(job, **left) + reserve <= cost["hard_limit_usd"][month]
        self.enterContext(patch.multiple(stats, create=True, COST=cost, seconds=lambda job: 100,
                                         price=lambda upper: .0003, ceiling=ceiling, may_start=may_start))


class Guards(ModalFixture):
    def claimed(self, started=True):
        try:
            import e13_modal as app
        except ModuleNotFoundError as error:
            if error.name == "modal":
                self.skipTest("Modal client not installed")
            raise
        stack = self.enterContext(ExitStack())
        stack.enter_context(redirect_stdout(io.StringIO()))
        for name, value in dict(queue=Store(), journal=Journal(), runs=Mock(), start=Mock(),
                                git_revision=lambda: "clean").items():
            stack.enter_context(patch.object(app, name, value))
        stack.enter_context(patch.object(e13, "practice", return_value=b"x"))
        call = stack.enter_context(patch.object(app.modal, "FunctionCall")).from_id.return_value
        call.object_id = "call"
        app.runs.listdir.return_value = []
        digest = e13.file_hash(e13.PLAN)
        app.initialize(digest)
        self.args = ("start", "december", digest, stats.COST["hard_limit_usd"]["december"])

        def spawn(ticket, payload):
            self.assertEqual(app.read_queue()[f"claim-{ticket['index']}"], ticket)
            return call
        app.start.with_options.return_value.spawn.side_effect = spawn
        self.assertRaises(ValueError, app.main, *self.args, 100.)
        app.main(*self.args, 0.)
        self.assertRaises(ValueError, app.main, *self.args, 0.)
        app.start.with_options.assert_called_once_with(timeout=stats.COST["limits"]["seconds"]["start"])
        app.start.with_options.return_value.spawn.assert_called_once()
        if started:
            app.checkpoint(app.read_queue(), "started-0", "call")
        return app, call

    def test_recovery_needs_positive_proof(self):
        app, call = self.claimed()
        now = app.read_queue()["claim-0"]["submitted"]
        entry = dict(owner="call", state="running", start=now-5, beat=now)
        original = app.read_queue()
        for state in ("missing", "running", "failed", "done"):
            entry["state"] = state
            app.runs.read_file.side_effect = FileNotFoundError if state == "missing" else None
            app.runs.read_file.return_value = [json.dumps(dict(attempts=[entry])).encode()]
            for error in (TimeoutError(), ValueError("local"), FileNotFoundError("client"),
                          json.JSONDecodeError("local", "", 0), app.modal.exception.OutputExpiredError("expired")):
                call.get.side_effect = error
                self.assertRaises(type(error), app.reconcile, 0, "call")
                self.assertEqual(original, app.read_queue())
                self.assertRaises(ValueError, app.main, *self.args, 0.)
        call.object_id = "another"
        self.assertRaisesRegex(ValueError, "Wrong call", app.reconcile, 0, "call")
        call.object_id = "call"
        call.get.side_effect = None
        entry["state"] = "running"
        app.runs.read_file.return_value = [json.dumps(dict(attempts=[entry])).encode()]
        self.assertRaisesRegex(ValueError, "without a completed", app.reconcile, 0, "call")
        call.get.side_effect = app.modal.exception.FunctionTimeoutError("timeout")
        app.reconcile(0, "call")
        rows = e13.history(app.read_queue())
        self.assertGreaterEqual(rows[0][1]["seconds"], 5)
        retry = submit(rows, "start", "december", sources=e13.manifest())
        app.main(*self.args, 0.)
        app.start.with_options.assert_called_with(timeout=int(retry["remaining"]))

    def test_two_missing_ledgers(self):
        app, call = self.claimed()
        app.runs.read_file.side_effect = FileNotFoundError
        call.get.side_effect = app.modal.exception.FunctionCallError("before ledger")
        now = app.read_queue()["claim-0"]["submitted"]
        with patch.object(app.time, "time", return_value=now+5):
            app.reconcile(0, "call")
            app.main(*self.args, 0.)
        for owner in ("unstarted", "call-2"):
            with self.subTest(owner=owner), patch.object(app, "journal", Journal(app.journal)), \
                    patch.object(app, "queue", Store(app.queue)), patch.object(app.time, "time", return_value=now+8):
                if owner != "unstarted":
                    call.object_id = owner
                    app.checkpoint(app.read_queue(), "started-1", owner)
                app.reconcile(1, owner)
                rows = e13.history(app.read_queue())
                result = rows[-1][1]
                self.assertEqual(result["lost"]["owner"], owner)
                self.assertEqual(result["seconds"], 0 if owner == "unstarted" else 3)
                self.assertEqual(result["total"], 5 + result["seconds"])
                self.assertRaisesRegex(ValueError, "Attempt or time limit", app.main, *self.args, 0.)
        self.assertEqual(app.start.with_options.return_value.spawn.call_count, 2)

    def test_no_eligible_rate_blocks_retry(self):
        app, _ = self.claimed()
        ticket = app.read_queue()["claim-0"]
        for i in range(1, len(stats.PLAN["tuning"]["rates"])+1):
            app.settle(ticket, [dict(owner="call", state="done", start=0, beat=1, seal="digest")])
            job = f"tune-{i}"
            ticket = submit(e13.history(app.read_queue()), job, "december", sources=e13.manifest())
            ticket.update(payload=hashlib.sha256(b"x").hexdigest(), submitted=app.time.time())
            app.checkpoint(app.read_queue(), f"claim-{i}", ticket)
            app.checkpoint(app.read_queue(), f"started-{i}", "call")

        def no_rate(*_):
            return stats.pick_shared([[0.] * i] * 2, 1.)

        with TemporaryDirectory() as tmp, patch.object(e13, "verify_tasks"), patch.object(e13, "verify_seal"), \
                patch.object(e13, "verify_training"), patch.object(e13, "selection", no_rate):
            self.assertRaises(stats.NoEligibleRate, e13.run_job, stats, Path(tmp), "model", ticket, b"x", "call",
                              Mock(), Mock(), Mock(return_value=0))
            app.settle(ticket, read(Path(tmp) / job / "ledger.json")["attempts"])
        self.assertRaisesRegex(ValueError, "No eligible learning rate", app.main, job, *self.args[1:], 0.)

    def test_unstarted_and_expired_owner(self):
        app, call = self.claimed(started=False)
        app.runs.read_file.side_effect = FileNotFoundError
        app.reconcile(0, "unstarted")
        self.assertFalse(app.queue.put("started-0", "late", True))
        call.get.assert_not_called()
        self.assertEqual(e13.history(app.read_queue())[0][1]["lost"]["state"], "lost")
        del app.queue["started-0"]
        self.assertRaisesRegex(ValueError, "Missing queue locks", app.reconcile, 0, "unstarted")

    def test_restart_from_durable_history(self):
        app, call = self.claimed()
        content = b"sealed"
        digest = hashlib.sha256(content).hexdigest()
        ledger = dict(attempts=[dict(owner="call", state="done", start=0, beat=4, seal=digest)])
        app.runs.read_file.side_effect = lambda name: [content if name.endswith("seal.json") else json.dumps(ledger).encode()]
        app.reconcile(0, "call")
        call.get.assert_called_once_with(timeout=0)
        before = app.read_queue()
        self.assertEqual(before["result-0"]["seal"], digest)
        del app.queue["claim-0"]
        self.assertRaisesRegex(ValueError, "Missing queue locks", app.main, *self.args, 0.)
        app.queue.clear()
        self.assertRaisesRegex(ValueError, "Missing queue locks", app.main, *self.args, 0.)
        self.assertRaises(ValueError, app.initialize, e13.file_hash(e13.PLAN))
        self.assertEqual(app.read_queue(restore=True), before)
        self.assertEqual(e13.next_job(stats.PLAN, e13.history(app.read_queue()), e13.manifest()), "tune-1")
        app.start.with_options.return_value.spawn.assert_called_once()
        app.queue["claim-0"] = "different"
        self.assertRaisesRegex(ValueError, "conflict", app.read_queue, restore=True)
        del app.journal[sorted(app.journal)[1]]
        self.assertRaisesRegex(ValueError, "Missing queue history", app.read_queue)

    def test_restarted_owner(self):
        app, call = self.claimed()
        ticket = app.read_queue()["claim-0"]
        with patch.object(app.modal, "current_function_call_id", return_value="call"), \
                patch.object(app, "signal"), patch.dict(app.os.environ):
            with self.assertRaisesRegex(app.modal.exception.FunctionCallError, "Slot already claimed") as error:
                app.execute(ticket, b"x", "start")
        app.runs.reload.assert_not_called()
        call.get.side_effect = pickle.loads(pickle.dumps(error.exception))
        content = b"sealed"
        for state in ("running", "done"):
            with self.subTest(state=state), patch.object(app, "journal", Journal(app.journal)), \
                    patch.object(app, "queue", Store(app.queue)):
                entry = dict(owner="call", state=state, start=1, beat=5, seal=hashlib.sha256(content).hexdigest())
                ledger = json.dumps(dict(attempts=[entry])).encode()
                app.runs.read_file.side_effect = lambda name: [content if name.endswith("seal.json") else ledger]
                app.reconcile(0, "call")
                result = app.read_queue()["result-0"]
                self.assertEqual(result["done"], state == "done")
                self.assertEqual(bool(result["lost"]), state == "running")

    def test_interrupted_publication(self):
        app, call = self.claimed()
        app.settle(app.read_queue()["claim-0"], [dict(owner="call", state="failed", start=1, beat=5)])
        records = app.read_queue()
        for i, (key, value) in enumerate(records.items()):
            before = dict(list(records.items())[:i])
            after = {**before, key: value}
            files = Journal((k, v) for k, v in app.journal.items() if int(k.removeprefix("pending-")[:4]) < i)
            locks = Store((k, app.queue[k]) for k in before)
            for stop in ("saved", "locked", "published"):
                with self.subTest(key=key, stop=stop), patch.object(app, "journal", Journal(files)), \
                        patch.object(app, "queue", Store(locks)):
                    def interrupt(name, data):
                        if stop != "locked" or name.startswith("pending-"):
                            save(name, data)
                        if name.startswith("pending-") == (stop == "saved"):
                            raise InterruptedError
                    save = app.save_snapshot
                    with patch.object(app, "save_snapshot", interrupt):
                        self.assertRaises(InterruptedError, app.checkpoint, before, key, value)
                    if stop == "saved":
                        self.assertNotIn(key, app.queue)
                        if i:
                            self.assertEqual(app.read_queue(restore=True), before)
                            app.checkpoint(before, key, value)
                        else:
                            app.initialize(value)
                    if stop == "locked":
                        self.assertRaises(ValueError, app.read_queue)
                        with patch.dict(app.queue, clear=True):
                            self.assertRaises(ValueError, app.read_queue, restore=True)
                        pending = f"pending-{i:04}-{app.queue[key]}.json"
                        with patch.dict(app.journal, {pending: json.dumps({**after, key: "wrong"}).encode()}):
                            self.assertRaisesRegex(ValueError, "Pending snapshot", app.read_queue, restore=True)
                        self.assertRaises(ValueError, app.read_queue)
                    self.assertEqual(app.read_queue(restore=True), after)
                    self.assertEqual(app.read_queue(restore=True), after)
        app.start.with_options.return_value.spawn.assert_called_once()
        call.get.assert_not_called()

    def test_competing_settlement(self):
        app, call = self.claimed()
        entry = dict(owner="call", state="failed", start=1, beat=5)
        app.runs.read_file.return_value = [json.dumps(dict(attempts=[entry])).encode()]

        def competing(timeout):
            app.settle(app.read_queue()["claim-0"], [entry])
            raise app.modal.exception.FunctionCallError("remote failure")
        call.get.side_effect = competing
        self.assertRaisesRegex(ValueError, "Slot changed", app.reconcile, 0, "call")
        self.assertEqual(len(e13.history(app.read_queue())), 1)

    def test_append_training_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hashes.json"
            path.write_text('{"sets":{"warmup:1":"keep","final_new":"sealed"}}')

            def describe(name, seed):
                self.assertIn(name, sql_tasks.TRAINING)
                return seed
            with patch.object(sql_tasks, "SEEDS", (1, 2)), patch.object(sql_tasks, "describe", describe):
                sql_tasks.append_practice(path)
                sql_tasks.append_practice(path)
            self.assertEqual(read(path)["sets"], {"warmup:1":"keep", "final_new":"sealed",
                                                  "online:1":1, "online:2":2, "warmup:2":2})
        saved = read(sql_tasks.PLAN)["sets"]
        for _, seed, _ in e13.schedule(stats.PLAN).values():
            if seed is not None:
                for name in sql_tasks.TRAINING:
                    self.assertEqual(saved[f"{name}:{seed}"]["seed"], seed)

    def test_global_claim_and_limits(self):
        store = Store(plan=e13.file_hash(e13.PLAN))
        start = submit([], "start", "december")
        store["claim-0"] = start
        self.assertRaises(ValueError, e13.history, store)
        self.assertRaises(ValueError, submit, [], "tune-1", "december")
        self.assertRaises(ValueError, submit, [], "start", "december", spent=100)
        cap = stats.COST["limits"]["seconds"]["start"]
        self.assertRaises(ValueError, submit, [complete(start, cap, False)], "start", "december")
        rows = [complete(start)]
        slow = submit(rows, "tune-1", "december")
        self.assertRaises(ValueError, submit, rows+[complete(slow, stats.seconds("tune")*1.3, False)],
                          "tune-1", "december")
        rows.append(complete(slow, stats.seconds("tune")*1.3))
        self.assertRaises(ValueError, submit, rows, "tune-2", "december")
        self.assertRaises(ValueError, submit, rows, "tune-2", "december", sources={"new": 1})

    def test_rollover(self):
        rows = []
        for name, (month, _, _) in e13.schedule(stats.PLAN).items():
            if month == "january":
                break
            ticket = submit(rows, name, month)
            rows.append(complete(ticket, stats.seconds(ticket["kind"])*1.1))
        rows[-1] = complete(ticket, 100, False)
        retry = submit(rows, ticket["job"], "january")
        self.assertEqual(retry["remaining"], ticket["remaining"]-100)
        self.assertEqual(retry["attempt"], 2)
        self.assertRaises(ValueError, submit, rows, ticket["job"], "january",
                          spent=stats.COST["hard_limit_usd"]["january"]-stats.ceiling("final"))
        rows.append(complete(retry, 100, False))
        self.assertRaises(ValueError, submit, rows, ticket["job"], "january")

    def test_structure_weighting_and_hidden_failures(self):
        rows = [dict(set="dev_new", structure=s, samples=[dict(score=1, hidden=x)])
                for s, x in zip("abbb", [1, 0, 0, 0])]
        with patch.dict(stats.PLAN["tuning"], samples=1, tasks=4, structures=2):
            self.assertEqual(e13.development(dict(sampled=rows))["sampled"]["all"], .5)
        with patch.object(e13_final, "score", side_effect=lambda t, a, hidden: [
                dict(status="none", score=int(not hidden)) for _ in t]):
            self.assertEqual(e13_final.grade([dict(id=1), dict(id=2)], [dict(ended=True, text="x"), dict(ended=False)]),
                             [[1, 0], [0, 0]])

    def test_development_batches(self):
        with TemporaryDirectory() as tmp, patch.dict(stats.PLAN["tuning"], samples=2, tasks=4, structures=2), \
                patch.dict(e13.PROBE["evaluation"], sequences=4):
            root = Path(tmp)
            base = root / "dev-grpo"
            base.mkdir()
            tasks = [dict(id=i, structure=i//2, set="dev_new") for i in range(4)]
            records = {}
            for mode, count in (("greedy", 1), ("sampled", 2)):
                records[mode] = [dict(t, samples=[dict(score=1, hidden=int(t["id"]%2 == 0), ended=True)]*count)
                                 for t in tasks]

            def save(name, rows):
                digest = task_hash([root.name, base.name, name, rows])
                (base / name).write_text(json.dumps(dict(records=rows, sha256=digest)))

            def check():
                return e13.checked_summary(root, "grpo", tasks, stats.PLAN)
            save("greedy-001.json", records["greedy"])
            rows = records["sampled"]
            save("sampled-001.json", rows[:2])
            save("sampled-002.json", rows[2:])
            (base / "summary.json").write_text(json.dumps(e13.development(records)))
            self.assertEqual(check()["sampled"]["all"], .5)
            save("sampled-001.json", [rows[0], rows[0]])
            self.assertRaisesRegex(ValueError, "roster", check)
            save("sampled-001.json", rows[2:])
            save("sampled-002.json", rows[:2])
            self.assertRaisesRegex(ValueError, "roster", check)
            save("sampled-001.json", rows[:2])
            save("sampled-002.json", rows[2:])
            (base / "summary.json").write_text("{}")
            self.assertRaisesRegex(ValueError, "summary", check)


class Rehearsal(ModalFixture):
    def test_full_chain(self):
        self.rehearse(None)

    def test_full_chain_with_shared_prompts(self):
        self.rehearse(dict(PROPOSED, max_tokens=200, diagnosed=[1], dtype="float32"))

    def rehearse(self, method):
        with ExitStack() as stack:
            patching = lambda obj, key, value: stack.enter_context(patch.object(obj, key, value))
            home = Path(stack.enter_context(TemporaryDirectory()))
            patching(e13_final, "REGISTRY", home / "registry")
            stack.enter_context(redirect_stdout(io.StringIO()))
            move, generate = torch.nn.Module.to, sql_train._generate
            patching(torch.Tensor, "cuda", lambda t, *a, **k: t)
            patching(torch.cuda, "is_available", lambda: False)
            patching(torch.nn.Module, "to", lambda m, *a, **k: m if a and a[0] == "cuda" else move(m, *a, **k))
            tiny_model(home)
            model = home / ".models/Qwen3.5-0.8B"
            model_hash = checksum(model / "config.json")
            plan = json.loads(json.dumps(stats.PLAN))
            plan["warmup"].update(batch=1, updates=1, micro=1)
            plan["online"].update(batch=1, updates=2, group=2, micro=2, cap=2)
            if method:
                plan["online"].update(update=method)
                self.assertRaisesRegex(ValueError, "does not use micro", e13.schedule, plan)
                del plan["online"]["update"]
                plan["update_choice"]["fast"] = method
            plan["tuning"].update(samples=2, tasks=4, structures=4)
            plan["final"].update(structures=6, tasks_per_structure=1)
            path = home / "plan.json"
            path.write_text(json.dumps(plan))
            patching(e13, "PLAN", path)
            patching(stats, "PLAN", plan)
            stack.enter_context(patch.dict(e13.PROBE["evaluation"], sequences=4, cap=2))
            patching(sql_score, "SAVED_HASHES", home / "hashes.json")
            patching(sql_score, "_from_file", set())
            patching(sql_data, "_messages", {})
            patching(sql_train, "_generate", lambda *a: [(t, True) for t, _ in generate(*a)])
            # Deterministic mixed groups, including the warm-up and tuning development evaluations.
            patching(sql_data, "score", lambda t, a, hidden=False: [
                dict(status="synthetic", score=int(hidden or i%2 == 0)) for i in range(len(a))])

            def fixture(name, count):
                return [dict(id=f"{name}-{i}", set=name, structure=f"{name}-{i}",
                             sql="SECRET", question="Q", schema="T", databases=["PRIVATE"]) for i in range(count)]

            sets, payloads = {}, {}
            for seed in {s for _, s, _ in e13.schedule(plan).values()} - {None}:
                part = {f"{n}:{seed}": fixture(n, 2) for n in sql_tasks.TRAINING}
                if seed == plan["seeds"]["tuning"]:
                    part.update({n: fixture(n, 2) for n in plan["tuning"]["sets"]})
                sets.update(part)
                write_file(home / "tasks.json", part)
                payloads[seed] = (home / "tasks.json").read_bytes()
            write_hashes(sql_score.SAVED_HASHES, sets)
            digest = checksum(home / "tasks.json")
            self.assertRaises(ValueError, e13.verify_tasks, home / "tasks.json", digest, -1, plan)
            (home / "tasks.json").write_bytes(payloads[seed].replace(b"user", b"other"))
            self.assertRaises(ValueError, e13.verify_tasks, home / "tasks.json", digest, seed, plan)
            fake = fixture("final_new", 6) + fixture("final_seen", 2)
            patching(e13_final, "final_tasks", lambda: fake)
            patching(sql_tasks, "messages", lambda t: [dict(role="user", content=t["question"]+t["schema"])])
            patching(sql_tasks, "NOVELTY", {t["structure"]: n for t, n in zip(fake, list(plan["final"]["classes"])*2)})
            patching(e13_final, "score", lambda t, a, hidden: [dict(status="none", score=0) for _ in t])
            sources = e13.manifest()
            root, rows = home / "runs", []

            def verify(base, name):
                self.assertEqual(checksum(base / "config.json"), model_hash)

            def execute(command, ledger, log):
                e13.run_phase(*command[-3:])

            def run(job, month):
                ticket = submit(rows, job, month, sources=sources)
                ticket["method"] = "fast" if method else "old"
                if job == "final":
                    pairs_only = [row for row in rows if row[0]["job"] != "final"]
                    self.assertRaises(ValueError, e13_final.export, pairs_only[:-1], sources)
                    payload = e13_final.export(rows, sources)
                    self.assertNotIn(b"SECRET", payload)
                    self.assertNotIn(b"PRIVATE", payload)
                else:
                    payload = payloads[ticket["seed"]]
                ticket["payload"] = hashlib.sha256(payload).hexdigest()
                folder = root / job
                try:
                    e13.run_job(stats, root, model, ticket, payload, str(len(rows)), lambda: None, verify, execute)
                finally:
                    entries = read(folder / "ledger.json")["attempts"]
                    last = entries[-1]
                    done = last["state"] == "done"
                    rows.append((ticket, dict(ticket=task_hash(ticket), seconds=last["beat"]-last["start"], done=done,
                                              total=sum(e["beat"]-e["start"] for e in entries),
                                              seal=checksum(folder / "seal.json") if done else None)))

            prune = sql_train.prune
            first = next(j for j in e13.schedule(plan) if j.startswith("pair-"))

            def interrupt(folder, *args):
                prune(folder, *args)
                if folder.name == "grpo":
                    raise InterruptedError

            for job, (month, _, _) in e13.schedule(plan).items():
                if job == "tune-1":
                    # One ineligible rate. The first rollout still has to match its paired arm.
                    module, name = (sql_update, "online_update") if method else (sql_train, "grpo_update")
                    update = getattr(module, name)
                    failures = [True]

                    def diverge(*args, **options):
                        if failures:
                            failures.pop()
                            raise ValueError("Nonfinite loss")
                        return update(*args, **options)
                    with patch.object(module, name, diverge):
                        run(job, month)
                    self.assertEqual(read(root / job / "grpo/adapter/progress.json")["updates"], 0)
                    continue
                if job == first:
                    with patch.object(sql_train, "prune", interrupt):
                        self.assertRaises(InterruptedError, run, job, month)
                    state = root / job / "grpo/state-001.pt"
                    recorded = read(root / job / "grpo/settings.json")["update"]
                    self.assertEqual(recorded, method or dict(method="grpo_update", dtype="float32", micro=2))
                    before = checksum(state)
                    self.assertNotEqual(read(root / plan["tuning"]["selection_file"])["rate_index"], 0)
                if job == "final":
                    calls = []

                    def fail_batch(*args):
                        calls.append(1)
                        if len(calls) == 2:
                            raise InterruptedError
                        return generate(*args)
                    with patch("e12_rollout._generate", fail_batch):
                        self.assertRaises(InterruptedError, run, job, month)
                    self.assertFalse((root / "e13_result.json").exists())
                    self.assertRaises(ValueError, e13.collect, root / job, plan, read(root / job / "ticket.json"))
                    saved_batch = root / job / first / "warmup/0000.json"
                    modified = saved_batch.stat().st_mtime_ns
                run(job, month)
                if job == "final":
                    self.assertEqual(saved_batch.stat().st_mtime_ns, modified)
                if job == first:
                    self.assertEqual(checksum(state), before)
                    self.assertEqual(e13.phases(plan, job)[1], "grpo")
                    self.assertEqual(e13.phases(plan, f"pair-{plan['seeds']['december'][1]}")[1], "positive")
            self.assertEqual(len(rows), len(e13.schedule(plan))+2)
            queue = Store(plan=e13.file_hash(e13.PLAN))
            for i, (ticket, result) in enumerate(rows):
                queue[f"claim-{i}"], queue[f"started-{i}"], queue[f"result-{i}"] = ticket, str(i), result
            copy = home / "copy"
            shutil.copytree(root, copy)
            with patch.object(e13_final, "grade", side_effect=[[[0, 0]]*4, InterruptedError]), \
                    redirect_stdout(io.StringIO()) as output:
                self.assertRaises(InterruptedError, e13_final.finish, root, queue)
                self.assertEqual(output.getvalue(), "")
            self.assertFalse(list(home.rglob("e13_result.json")))
            with patch.object(e13_final, "grade", wraps=e13_final.grade) as grade:
                report = e13_final.finish(copy, queue)
                self.assertEqual(grade.call_count, len(e13.phases(plan, "final"))*2-1)
            self.assertEqual(report["final_new/all_eight"]["grpo_minus_positive"]["verdict"], "practically equal")
            with patch.object(e13_final, "grade", side_effect=AssertionError):
                self.assertEqual(e13_final.finish(root, queue), report)
            seal = copy / "final/seal.json"
            seal.write_bytes(seal.read_bytes()+b" ")
            self.assertRaises(ValueError, e13_final.finish, copy, queue)
            state.write_bytes(b"corrupt")
            self.assertRaises(ValueError, e13_final.finish, root, queue)

"""CPU tests for a seed of the hidden-schema experiment on Modal or Colab: the claims, the money, the jobs and the result. No login, no GPU, no download."""
from contextlib import redirect_stdout
import importlib.util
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

from e10_data import checksum, read
import sql_hidden_colab as colab
import sql_hidden_full as full
import sql_hidden_other as other
import sql_hidden_pilot as pilot
import sql_hidden_score as scoring
import sql_main
import sql_main_colab
from tests.test_sql_main import FakeColab

SEED = 302


def put(path, text):
    """Whole or not at all, as the real session writes. Windows refuses it while another thread reads the file."""
    part = path.with_name(path.name + ".tmp")
    part.write_text(text)
    for _ in range(100):
        try:
            part.replace(path)
            return
        except PermissionError:
            time.sleep(0.02)
    raise PermissionError(path)


def leave(store, arm, updates=26, done=True, batches=32, machine="Colab", seed=SEED):
    """What a session with one arm leaves."""
    store, run = Path(store), Path(store) / f"s{seed}-{arm}"
    (run / "train/adapter").mkdir(parents=True, exist_ok=True)
    put(store / "full.json", json.dumps(dict(seed=seed, approval="x", machine=machine, code={})))
    if arm == "self":
        (run / "rollouts").mkdir(exist_ok=True)
        for at in range(1, batches + 1):
            put(run / f"rollouts/batch-{at:03}.json", '{"seconds": 1}')
    for at in range(max(1, updates - 1), updates + 1):
        put(run / f"train/state-{at:03}.pt", str(at))
    if done:
        put(run / "train/adapter/adapter_model.safetensors", arm)
        put(run / "train/adapter/README.md", "text")
        put(run / "train/adapter/progress.json", json.dumps(dict(adapter_sha256=checksum(run / "train/adapter/adapter_model.safetensors"))))
    put(store / "log.json", json.dumps([dict(seconds=60, codes=[0 if done else 75])]))
    put(store / pilot.FILES, json.dumps(pilot.contents(store)))


class Folders(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runs = self.root / "runs"
        self.printed = self.enterContext(redirect_stdout(io.StringIO()))

    def part(self, seed, number=1, **push):
        part = self.runs / f"part-{number}"
        part.mkdir(parents=True)
        (part / "claim.json").write_text(json.dumps(dict(seed=seed)))
        if push:
            (part / "push.json").write_text(json.dumps(push))


class ClaimTests(Folders):
    def test_a_seed_has_one_machine(self):
        self.part(301, version=1, refused=False)
        self.part(303, 2, version=0, refused=True)     # Kaggle refused it, so nothing runs there.
        with self.assertRaisesRegex(ValueError, "Kaggle has begun or finished seed 301"):
            other.claim_seed(self.runs, 301, "Modal")
        self.assertFalse(full.elsewhere(self.runs, 301).exists())
        for _ in range(2):                             # Going on is allowed.
            other.claim_seed(self.runs, 302, "Modal")
        with self.assertRaisesRegex(ValueError, "machine.json differs"):
            other.claim_seed(self.runs, 302, "Colab")
        with patch.object(full, "approval", lambda: "other"), self.assertRaisesRegex(ValueError, "machine.json differs"):
            other.claim_seed(self.runs, 302, "Modal")
        self.assertEqual(read(full.elsewhere(self.runs, 302) / "machine.json")["place"], "Modal")
        other.claim_seed(self.runs, 303, "Colab")
        with self.assertRaisesRegex(ValueError, "Unknown seed"):
            other.claim_seed(self.runs, 304, "Modal")

    def test_kaggle_claims_first_at_the_same_moment(self):
        real = Path.mkdir

        def mkdir(path, *args, **more):                # The Kaggle start writes its claim just after this one has looked at nothing yet.
            real(path, *args, **more)
            if path.name == "seed-302" and not (self.runs / "part-1").exists():
                self.part(302)
        with patch.object(Path, "mkdir", mkdir), self.assertRaisesRegex(ValueError, "Kaggle has begun"):
            other.claim_seed(self.runs, 302, "Modal")
        self.assertFalse(full.elsewhere(self.runs, 302).exists())


class MergeTests(Folders):
    def test_both_arms_become_one_output_for_the_scoring(self):
        for arm in full.ARMS:
            with self.assertRaisesRegex(ValueError, "does not have both arms"):
                other.merge(self.runs, SEED)
            leave(other.arm_store(self.runs, SEED, arm), arm)
        (other.arm_store(self.runs, SEED, "grpo") / f"s{SEED}-grpo/train/adapter/README.md").unlink()       # Colab does not copy it.
        self.assertEqual(scoring.stores_of(self.runs), {})
        for _ in range(2):
            other.merge(self.runs, SEED)
        store = scoring.stores_of(self.runs)[SEED]
        listed = read(store / pilot.FILES)
        for path in (p for a in full.ARMS for p in (store / f"s{SEED}-{a}").rglob("*") if p.is_file()):
            self.assertEqual(listed[path.relative_to(store).as_posix()], checksum(path))
        self.assertEqual(read(store / "full.json")["machine"], "Colab")

    def test_damaged_or_different_arms_are_refused(self):
        for arm in full.ARMS:
            leave(other.arm_store(self.runs, SEED, arm), arm)
        store = other.arm_store(self.runs, SEED, "self")
        (store / f"s{SEED}-self/rollouts/batch-003.json").write_text("x")
        with self.assertRaisesRegex(ValueError, "damaged"):
            other.merge(self.runs, SEED)
        leave(store, "self", machine="Modal")
        with self.assertRaisesRegex(ValueError, "different code, plans or machines"):
            other.merge(self.runs, SEED)
        self.assertFalse((full.elsewhere(self.runs, SEED) / full.NAME).exists())


class JobTests(Folders):
    def test_the_archive_is_that_of_kaggle_and_one_file_more(self):
        kaggle, ours = (zipfile.ZipFile(io.BytesIO(data)) for data in (full.packed(), other.bundle()))
        self.assertEqual(set(ours.namelist()) - set(kaggle.namelist()), {"sql_hidden_other.py"})
        self.assertTrue(all(ours.read(n) == kaggle.read(n) for n in kaggle.namelist()))
        ours.extractall(self.root / "code")
        done = subprocess.run([sys.executable, "sql_hidden_other.py", "merge", "nowhere", "--seed", "302"], cwd=self.root / "code", env=dict(os.environ, PYTHONPATH=""), capture_output=True, text=True)
        self.assertIn("does not have both arms", done.stderr)

    def test_the_launchers_are_not_part_of_the_approval(self):
        self.assertEqual([n for n in full.files() if n.startswith(("sql_hidden_other", "sql_hidden_modal", "sql_hidden_colab"))], [])


class ColabTests(Folders):
    """run() with a folder in the place of the runtime, and the real job in a thread of the test."""

    def setUp(self):
        super().setUp()
        self.fake = FakeColab(self.root / "runtime")
        for target, name, value in ((sql_main_colab.subprocess, "run", self.fake.run), (sql_main_colab, "command", lambda *a: ["colab", *map(str, a)]), (sql_main_colab, "there", str),
                                    (sql_main_colab, "EVERY", 0), (other, "LOOK", 0.05), (full, "packed", lambda: self.archive())):
            self.enterContext(patch.object(target, name, value))
        self.sessions = []

    def archive(self):
        memory = io.BytesIO()
        zipfile.ZipFile(memory, "w").close()
        return memory.getvalue()

    def job(self, arm, *steps, code=0, seed=SEED):
        """steps: how many updates the session has saved, one after another."""
        def session(tmp, began, options):
            self.sessions.append((options, sorted(p.name for p in Path(options["store"]).rglob("state-*.pt"))))
            for at, updates in enumerate(steps):
                leave(options["store"], arm, updates, done=not code and at == len(steps) - 1)
                put(Path(options["store"]) / "lane-0.log", "end of the log")
                time.sleep(0.2)
            return [code]

        def popen(args, **more):
            script = Path(args[args.index("-f") + 1]).read_text(encoding="utf-8")
            compile(script, "job.py", "exec")
            options = eval(script.split("BEGAN, ")[-1].split(")\n")[0], {})
            options["store"] = str(self.root / f"work-{len(self.sessions)}")
            at = self.fake.at
            with TemporaryDirectory() as tmp, patch.object(full, "session", session):
                found = other.colab_session(Path(tmp), time.time(), options, at(sql_main.COLAB_INPUT), at(sql_main.COLAB_STORE))
            return SimpleNamespace(poll=lambda: 0, returncode=other.code_of(found), kill=lambda: None)
        with patch.object(sql_main_colab.subprocess, "Popen", popen):
            return colab.run(self.runs, seed, arm, full.approval())

    def test_both_arms_with_a_lost_runtime_in_between(self):
        with self.assertRaisesRegex(ValueError, "owner's yes"):
            colab.run(self.runs, SEED, "grpo", "wrong")
        self.assertEqual(self.job("grpo", 1, 2, 3, code=75), 75)
        self.assertFalse(other.finished(self.runs, SEED, "grpo"))
        shutil.rmtree(self.fake.root)                  # The next runtime is empty.
        self.assertEqual(self.job("grpo", 4, 32), 0)
        self.assertEqual(self.sessions[1][1], ["state-001.pt", "state-002.pt", "state-003.pt"])             # It went on from the last copy.
        self.assertEqual((self.sessions[1][0]["arms"], self.sessions[1][0]["machine"], self.sessions[1][0]["approval"]), (["grpo"], "Colab", full.approval()))
        self.assertEqual(self.fake.log.count("new"), self.fake.log.count("stop"))
        self.assertEqual(self.fake.log[-1], "stop")
        self.assertTrue(set(self.fake.log) <= {"new", "ls", "upload", "download", "stop"})   # Nothing is bought, and no `ssh`.
        shutil.rmtree(self.fake.root)
        self.assertEqual(self.job("self", 26), 0)
        self.assertEqual(list(scoring.stores_of(self.runs)), [SEED])
        self.assertEqual(self.job("self", 26), 0)      # Finished, so no runtime is taken.
        self.assertEqual(len(self.sessions), 3)
        self.assertNotRegex(self.printed.getvalue().lower(), "reward|right|accura")

    def test_a_seed_of_kaggle_takes_no_runtime(self):
        self.part(SEED, version=1)
        with self.assertRaisesRegex(ValueError, "Kaggle has begun"):
            self.job("grpo", 32)
        self.assertEqual(self.fake.log, [])

    def test_a_copy_during_the_training(self):
        """The first update can be downloaded while the job still runs, and a half uploaded copy is refused."""
        seen, push = [], sql_main.Store.push
        with patch.object(sql_main.Store, "push", lambda place, name, source, step: seen.append(step) or push(place, name, source, step)):
            self.job("grpo", 1, 2, 32)
        self.assertTrue(seen[0] < 32 and set(seen) <= {1, 2, 32, 33})          # 32: the last update is there, and the adapter not yet.
        self.assertEqual(seen[-1], 33)
        given = self.fake.at(sql_main.COLAB_INPUT)
        shutil.copytree(other.arm_store(self.runs, SEED, "grpo"), given / other.STORE)
        next((given / other.STORE).rglob("state-032.pt")).unlink()
        with self.assertRaisesRegex(ValueError, "not whole"):
            other.colab_session(self.root / "tmp", 0, dict(seed=SEED, arms=["grpo"], store=str(self.root / "w"), approval="x"), given, self.root / "shown")


@unittest.skipUnless(importlib.util.find_spec("modal"), "The Modal client is not installed")
class ModalTests(Folders):
    @classmethod
    def setUpClass(cls):
        import sql_hidden_modal
        cls.cloud, cls.ledger = sql_hidden_modal, sql_hidden_modal.ledger

    def found(self, /, **arms):
        """{arm: its ledgers} from (seconds, state) for each attempt."""
        return {a: {(self.cloud.RUN_ID, a): [dict(owner="x", start=0.0, beat=float(s), state=state) for s, state in arms.get(a, [])]} for a in self.cloud.ARMS}

    def test_no_order_of_attempts_can_cost_more_than_the_limit(self):
        """Random attempts of both arms, which always run as long as they may, finish or crash. What Modal can bill is the upper rate of start, run and slack."""
        rng, limits, rate = random.Random(0), self.cloud.LIMITS, self.ledger.job_rate("grpo", upper=True)
        self.assertEqual((limits["total_usd"], self.cloud.ARMS), (6.75, full.ARMS))
        most = 0
        for _ in range(300):
            found, usd = self.found(), 0
            for _ in range(20):
                arm = rng.choice(self.cloud.ARMS)
                entries = found[arm][self.cloud.RUN_ID, arm]
                if self.ledger.finished(entries):
                    continue
                try:
                    left = self.ledger.approve(found[arm], arm, self.cloud.cap_of(arm, found, 99))
                except ValueError:
                    continue
                seconds = rng.choice((1, 1, rng.random())) * left
                entries.append(dict(owner="x", start=0.0, beat=seconds, state=rng.choice(("done", "stopped", "failed", "lost"))))
                usd += (limits["startup_seconds"] + seconds + limits["slack_seconds"]) * rate
            most = max(most, usd)
            self.assertLessEqual(usd + len(self.cloud.ARMS) * limits["outside_usd"], limits["total_usd"] + 1e-9)
        self.assertGreater(most, 6)                    # The limit is really reached.

    def test_a_finished_arm_leaves_its_money_to_the_other(self):
        cap = lambda **arms: self.cloud.cap_of("grpo", self.found(**arms), 6.75)
        self.assertEqual((cap(), cap(self=[(9000, "stopped")])), (3.375, 3.375))
        self.assertAlmostEqual(cap(self=[(9000, "done")]), 6.75 - 0.12 - 9180 * self.ledger.job_rate("self", upper=True))

    def test_the_time_is_enough_and_the_settings_fit(self):
        config, times, plan = read(self.ledger.CONFIG), full.expected(read(full.PLAN)), read(full.PLAN)
        for arm in full.ARMS:
            self.assertAlmostEqual(config["expected_seconds"][arm], times[arm] * 3600, delta=2)
            seconds = self.ledger.allowed({}, arm, 6.75 / 2)
            self.assertGreater(seconds, 1.1 * (times[arm] * 3600 + config["expected_seconds"]["rest"]))    # A tenth more than expected, and the end of the session.
            self.assertGreater(config["limits"]["attempt_seconds"], seconds)   # So the money ends a first attempt, and not Modal.
        self.assertEqual((config["limits"]["gpu"], plan["card"]), ("T4", "T4"))
        # Even if both containers hang and nothing in them ends anything.
        limits, rate = config["limits"], self.ledger.job_rate("grpo", upper=True)
        self.assertLess(2 * (limits["startup_seconds"] + self.cloud.TIMEOUT) * rate, limits["total_usd"])
        self.assertEqual(self.cloud.TIMEOUT, limits["attempt_seconds"] + limits["slack_seconds"])
        lost = dict(owner="x", start=0.0, beat=100.0, state="running")         # A crash costs until its last sign of life, not until the next start.
        self.assertEqual(self.ledger.end_of(lost, "grpo", 9e4, True), 100 + self.ledger.STALE)

    def test_the_bill_must_have_room(self):
        room, found = self.cloud.room, self.found()
        bill = lambda usd, month="2026-12": dict(month=month, usd=usd)
        self.assertAlmostEqual(room(bill(20.97), None, found), 9.03)
        with self.assertRaisesRegex(ValueError, r"may still cost \$6.75, and the free credit of 2026-12 has \$6.70"):
            room(bill(23.3), None, found)
        found = self.found(grpo=[(9000, "stopped")])   # $2.03. The bill comes late and does not show it yet.
        self.assertAlmostEqual(room(bill(23), bill(23), found), 30 - 23 - 9180 * self.ledger.job_rate("grpo", upper=True))
        with self.assertRaisesRegex(ValueError, "Not started"):
            room(bill(26), bill(20), found)            # The other project has used it.
        self.assertAlmostEqual(room(bill(1, "2027-01"), bill(23), found), 29)
        with patch.object(self.cloud.modal, "Workspace", create=True) as workspace:
            workspace.from_context.side_effect = RuntimeError("no login")
            with self.assertRaisesRegex(ValueError, "bill could not be read"):
                self.cloud.bill_now()

    def test_a_start_checks_everything_before_it_claims_the_seed(self):
        main, hash_, state = self.cloud.main.info.raw_f, full.approval(), SimpleNamespace(found=self.found(), bill=20.97)
        go = lambda seed=SEED, approve=hash_, usd=6.75: main(str(self.runs), seed, approve, usd)
        with patch.object(self.cloud, "run") as run, patch.object(self.cloud, "git_revision", lambda: "abc"), patch.object(self.cloud, "saved_ledgers", lambda seed: state.found), \
                patch.object(self.cloud, "bill_now", lambda: dict(month="2026-12", usd=state.bill)), patch.object(other, "bundle", lambda: b"x"):
            for message, call in (("owner's yes", lambda: go(approve="x")), ("accept this limit", lambda: go(usd=5))):
                self.assertRaisesRegex(ValueError, message, call)
            with patch.object(self.cloud, "git_revision", lambda: "abc-dirty"):
                self.assertRaisesRegex(ValueError, "Commit", go)
            state.bill = 25
            self.assertRaisesRegex(ValueError, "free credit", go)
            self.assertFalse(self.runs.exists())
            state.bill = 20.97
            self.part(301, version=1)
            self.assertRaisesRegex(ValueError, "Kaggle has begun", go, 301)
            run.spawn.assert_not_called()
            go()
            self.assertEqual([c.args[1:4] for c in run.spawn.call_args_list], [(SEED, "grpo", hash_), (SEED, "self", hash_)])
            state.found = self.found(grpo=[(100, "running")])
            state.found["grpo"][self.cloud.RUN_ID, "grpo"][0]["beat"] = time.time()
            self.assertRaisesRegex(ValueError, "grpo may still be running", go)
            state.found = self.found(grpo=[(12000, "done")], self=[(9000, "stopped")])
            go()
            self.assertEqual((run.spawn.call_count, run.spawn.call_args.args[2]), (3, "self"))
            state.found = self.found(grpo=[(12000, "done")], self=[(9000, "done")])
            self.assertRaisesRegex(ValueError, "Both arms are finished", go)

    def files(self, script):
        """An archive whose job is this script. It gets the options as OPTIONS."""
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as archive:
            archive.writestr("sql_hidden_other.py", "import json, sys\nfrom pathlib import Path\nOPTIONS = json.loads(Path(sys.argv[2]).read_text())\nSTORE = Path(OPTIONS['store'])\n" + script)
        return memory.getvalue()

    def test_an_arm_goes_on_and_a_finished_one_is_not_paid_again(self):
        script = "STORE.mkdir(parents=True, exist_ok=True)\nn = len(list(STORE.iterdir()))\n(STORE / str(n)).write_text(sys.argv[2])\n(STORE / 'options.txt').write_text(json.dumps(OPTIONS))\n" \
                 "print('job', n)\nsys.exit((75, 7, 0)[min(n, 2) if n < 2 else 2])\n"
        script = script.replace("n = len(list(STORE.iterdir()))", "n = len([p for p in STORE.iterdir() if p.name.isdigit()])")
        go = lambda arm="grpo", **more: self.cloud.run_arm(self.root, self.files(script), SEED, arm, "hash", "files", usd=6.75, owner="me", **more)
        with patch("time.sleep", lambda s, real=time.sleep: real(min(s, 0.05))):
            self.assertEqual(go(), "stopped")
            with self.assertRaisesRegex(RuntimeError, "job 1"):
                go()
            self.assertEqual([go(), go()], ["done", "Already finished"])
            entries = read(self.root / f"seed-{SEED}/grpo/hidden-1/grpo/ledger.json")["attempts"]
            self.assertEqual([e["state"] for e in entries], ["stopped", "failed", "done"])
            options = read(self.root / f"seed-{SEED}/grpo/hidden-1/grpo/store/options.txt")
            self.assertEqual({k: options[k] for k in ("seed", "arms", "machine", "approval", "inputs")}, dict(seed=SEED, arms=["grpo"], machine="Modal", approval="hash", inputs="files"))
            self.assertAlmostEqual(options["until"] - time.time(), self.ledger.allowed({}, "grpo", 3.375) - 2 * self.ledger.overhead(), delta=60)            # The two attempts before are paid.
            taken = set()
            claim = lambda key: key not in taken and not taken.add(key)
            self.assertEqual(go("self", claim=claim), "stopped")
            shutil.rmtree(self.root / f"seed-{SEED}/self")                     # Another call that does not see the first one yet.
            with self.assertRaisesRegex(ValueError, "just claimed attempt-1"):
                go("self", claim=claim)

    def test_only_finished_arms_are_copied(self):
        volume, done = self.root / "volume", self.found(grpo=[(1, "done")], self=[(1, "stopped")])
        for arm in full.ARMS:
            leave(volume / f"seed-{SEED}/{arm}/{self.cloud.RUN_ID}/{arm}/store", arm, machine="Modal")
        kind = self.cloud.modal.volume.FileEntryType
        fake = SimpleNamespace(read_file=lambda path: [(volume / path).read_bytes()], listdir=lambda path, recursive: [
            SimpleNamespace(path=p.relative_to(volume).as_posix(), type=kind.FILE if p.is_file() else kind.DIRECTORY) for p in (volume / path).rglob("*")])
        with patch.object(self.cloud, "volume", fake), patch.object(self.cloud, "saved_ledgers", lambda seed: done):
            self.cloud.fetch.info.raw_f(str(self.runs), SEED)
            self.assertEqual((other.finished(self.runs, SEED, "grpo"), other.finished(self.runs, SEED, "self")), (True, False))
            done.update(self.found(grpo=[(1, "done")], self=[(1, "done")]))
            self.cloud.fetch.info.raw_f(str(self.runs), SEED)
        self.assertEqual(list(scoring.stores_of(self.runs)), [SEED])

    def test_the_image_has_everything_that_the_containers_import(self):
        import e10_data
        for name in (*e10_data.SOURCES, "e10_modal", "sql_agent_modal", "sql_hidden_modal"):
            shutil.copy(e10_data.HERE / f"{name}.py", self.root)
        for name in ("e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_hidden_modal.json"):
            shutil.copy(e10_data.HERE / name, self.root)
        subprocess.run([sys.executable, "-c", "import sql_hidden_modal"], cwd=self.root, check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if "site-packages" in p)))


if __name__ == "__main__":
    unittest.main()

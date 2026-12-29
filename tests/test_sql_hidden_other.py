"""CPU tests for a seed of the hidden-schema experiment on Modal or Colab: the claims, the money, the jobs and the result. No login, no GPU, no download."""
from contextlib import redirect_stdout
from datetime import datetime
from decimal import Decimal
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

from e10_data import checksum, freeze, read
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
    put(run / "system.json", json.dumps(other.SYSTEM))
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

    def earlier(self):
        """A downloaded Kaggle session of seed 301."""
        self.part(301, version=1)
        (self.runs / "part-1/downloaded.json").write_text(json.dumps(dict(empty=True, seconds=1)))


class ClaimTests(Folders):
    def setUp(self):
        super().setUp()
        self.part(301, version=1, refused=False)

    def test_a_folder_without_the_kaggle_sessions_is_refused(self):
        for runs in (self.root / "typo", self.root):
            with self.assertRaisesRegex(ValueError, "has no Kaggle session"):
                other.claim_seed(runs, 302, "Modal")
        self.assertFalse((self.root / "typo").exists() or (self.root / "seed-302").exists())

    def test_only_a_seed_without_any_training_is_given_back(self):
        folder = other.claim_seed(self.runs, SEED, "Colab")
        with self.assertRaisesRegex(ValueError, "Release it there"):
            other.release(self.runs, SEED, "Modal")
        store = other.arm_store(self.runs, SEED, "self")
        (store / f"s{SEED}-self").mkdir(parents=True)
        (store / f"s{SEED}-self/system.json").write_text("{}")                 # A session that has only begun.
        with sql_main_colab.Lock(store.parent), self.assertRaisesRegex(ValueError, "Another loop"):
            other.release(self.runs, SEED, "Colab")
        for name in ("rollouts/batch-001.json", "train/state-001.pt"):
            (path := store / f"s{SEED}-self" / name).parent.mkdir()
            path.write_text("x")
            with self.assertRaisesRegex(ValueError, "self of seed 302 has saved work"):
                other.release(self.runs, SEED, "Colab")
            path.unlink()
        for number in (1, 2):
            other.release(self.runs, SEED, "Colab")
            self.assertFalse(folder.exists())
            self.assertTrue((self.runs / f"released-{SEED}-{number}/machine.json").exists())                # Nothing is deleted.
            other.claim_seed(self.runs, SEED, "Colab")

    def test_a_seed_has_one_machine(self):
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
            if path.name == "seed-302" and not (self.runs / "part-2").exists():
                self.part(302, 2)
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
        leave(store, "self")
        for text in (json.dumps(dict(other.SYSTEM, sqlite="3.40.1")), None):
            path = store / f"s{SEED}-self/system.json"
            path.write_text(text) if text else path.unlink()
            put(store / pilot.FILES, json.dumps(pilot.contents(store)))
            with self.assertRaisesRegex(ValueError, "self ran with another Python or SQLite"):
                other.merge(self.runs, SEED)
        self.assertFalse((full.elsewhere(self.runs, SEED) / full.NAME).exists())


class JobTests(Folders):
    def test_a_job_begins_only_with_the_python_and_sqlite_of_kaggle(self):
        """The version that counts is that of the Python which trains, and not that of the session."""
        store, asked = self.root / "store", []
        options, found = dict(seed=SEED, arms=["self"], store=str(store)), dict(python="3.12.16", sqlite="3.40.1")

        def python(args, **more):
            asked.append(args[0])
            return SimpleNamespace(stdout=json.dumps(found))
        full_session = lambda tmp, began, options: sql_main.inputs_ready(tmp, options, 0) and [0]
        with patch.object(full, "session", full_session), patch.object(sql_main, "inputs_ready", lambda *a: Path("env/bin/python")), patch.object(other.subprocess, "run", python):
            with self.assertRaisesRegex(ValueError, "Not started. Kaggle has .*3.55.0.*3.40.1"):
                other.session(self.root, 0, options)
            self.assertFalse(store.exists())
            found["sqlite"] = "3.55.0"
            for _ in range(2):                         # Also when it goes on.
                self.assertEqual(other.session(self.root, 0, options), [0])
        self.assertEqual(set(asked), {str(Path("env/bin/python"))})
        self.assertEqual(read(store / f"s{SEED}-self/system.json"), other.SYSTEM)
        self.assertIn(f"s{SEED}-self/system.json", pilot.contents(store))      # So it is in the list of files, and the copy from Colab has it.

    def test_the_selfcheck_finds_what_differs(self):
        inputs, pins = self.root / "inputs", dict(models=dict(base=dict(files={"model.bin": None})), data=dict(url="https://host/spider.zip", sha256=None))
        for name in ("models/base/model.bin", "data/spider.zip"):
            (inputs / name).parent.mkdir(parents=True)
            (inputs / name).write_text(name)
        pins["models"]["base"]["files"]["model.bin"], pins["data"]["sha256"] = checksum(inputs / "models/base/model.bin"), checksum(inputs / "data/spider.zip")
        locked = {line for line in (other.HERE / "e10_requirements.txt").read_text(encoding="utf-8").splitlines() if "==" in line}
        module, state = SimpleNamespace(__version__="1"), dict(memory=True, packages=locked)
        read_ = lambda path: pins if path == other.program.PLAN else read(path)
        with patch.dict(sys.modules, torch=module, peft=module, transformers=module), patch.object(other, "packages", lambda: state["packages"]), patch.object(other, "read", read_), \
                patch.object(other.program, "memory_test", lambda: dict(passed=state["memory"])), patch.object(other.platform, "python_version", lambda: "3.12.16"):
            with patch.object(other.sqlite3, "sqlite_version", "3.40.1"), self.assertRaisesRegex(ValueError, "this is .*3.40.1"):
                other.selfcheck(inputs)
            with patch.object(other.sqlite3, "sqlite_version", "3.55.0"), patch.object(other, "runner_test") as runner:
                self.assertTrue(other.selfcheck(inputs)["passed"])
                runner.assert_called_once_with()
                state["packages"] = locked - {next(iter(locked))}
                self.assertRaisesRegex(ValueError, "Other packages", other.selfcheck, inputs)
                state.update(packages=locked, memory=False)
                self.assertRaisesRegex(ValueError, "memory limit", other.selfcheck, inputs)
                state["memory"] = True
                (inputs / "data/spider.zip").write_text("damaged")
                (inputs / "models/base/model.bin").unlink()
                self.assertRaisesRegex(ValueError, "model.bin, spider.zip", other.selfcheck, inputs)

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
        self.earlier()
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
        self.part(SEED, 2, version=1)
        with self.assertRaisesRegex(ValueError, "Kaggle has begun"):
            self.job("grpo", 32)
        self.assertEqual(self.fake.log, [])

    def test_a_seed_without_a_t4_is_free_again(self):
        """But not if something was trained before."""
        call = sql_main_colab.Colab.call

        def refused(colab, action, *args, **more):
            if action == "new":
                raise ValueError("no T4 is free")
            return call(colab, action, *args, **more)
        with patch.object(sql_main_colab.Colab, "call", refused), self.assertRaisesRegex(ValueError, "no T4"):
            self.job("grpo", 1)
        self.assertFalse(full.elsewhere(self.runs, SEED).exists())
        self.assertEqual(self.job("grpo", 1, code=75), 75)
        with patch.object(sql_main_colab.Colab, "call", refused), self.assertRaisesRegex(ValueError, "no T4"):
            self.job("self", 1)
        self.assertTrue(full.elsewhere(self.runs, SEED).exists())
        self.assertIn("grpo of seed 302 has saved work", self.printed.getvalue())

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


class FakeClaims(dict):
    """modal.Dict."""

    def put(self, key, value, skip_if_exists=False):
        if skip_if_exists and key in self:
            return False
        self[key] = value
        return True


@unittest.skipUnless(importlib.util.find_spec("modal"), "The Modal client is not installed")
class ModalTests(Folders):
    @classmethod
    def setUpClass(cls):
        import sql_hidden_modal
        cls.cloud, cls.ledger, cls.job = sql_hidden_modal, sql_hidden_modal.ledger, sql_hidden_modal.run.local

    def setUp(self):
        """A folder in the place of the volume, a dictionary for the claims, and `run` only notes what is submitted."""
        super().setUp()
        self.earlier()
        self.volume, self.claims, self.used, self.calls = self.root / "volume", FakeClaims(), 5.0, []
        self.volume.mkdir()
        kind = self.cloud.modal.volume.FileEntryType

        def listdir(path, recursive):
            if not (self.volume / path).exists():
                raise self.cloud.modal.exception.NotFoundError(path)
            return [SimpleNamespace(path=p.relative_to(self.volume).as_posix(), type=kind.FILE if p.is_file() else kind.DIRECTORY) for p in (self.volume / path).rglob("*")]
        disk = SimpleNamespace(read_file=lambda path: [(self.volume / path).read_bytes()], listdir=listdir, reload=lambda: None, commit=lambda: None)
        variant = lambda timeout: SimpleNamespace(spawn_map=lambda *columns: self.calls.append((timeout, list(zip(*columns)))))
        run = SimpleNamespace(spawn_map=variant(self.cloud.TIMEOUT).spawn_map, with_options=lambda *, timeout: variant(timeout))         # No `spawn`: it would lose an arm.
        for name, value in dict(volume=disk, claims=self.claims, run=run, git_revision=lambda: "abc", bill_now=lambda: dict(month="2026-12", usd=self.used)).items():
            self.enterContext(patch.object(self.cloud, name, value))
        self.enterContext(patch.object(other, "bundle", lambda: b"x"))
        freeze(self.folder("checks") / f"{self.cloud.key_of(b'x')}.json", dict(passed=True))

    def folder(self, name):
        (self.volume / name).mkdir(parents=True, exist_ok=True)
        return self.volume / name

    def found(self, /, **arms):
        """{arm: its ledgers} from (seconds, state) for each attempt."""
        return {a: {(self.cloud.RUN_ID, a): [dict(owner="x", start=0.0, beat=float(s), state=state) for s, state in arms.get(a, [])]} for a in self.cloud.ARMS}

    def write(self, beat=None, /, **arms):
        """The same as files on the volume, with one container for each attempt."""
        for arm, ledgers in self.found(**arms).items():
            entries = [dict(e, beat=beat or e["beat"], start=(beat or 0) + e["start"]) for es in ledgers.values() for e in es]
            if entries:
                (self.folder(f"seed-{SEED}/{arm}/{self.cloud.RUN_ID}/{arm}") / "ledger.json").write_text(json.dumps(dict(attempts=entries)))
            self.claims.update({f"s{SEED}-{arm}-boot-{n + 1}": 0.0 for n in range(len(entries))})

    def main(self, seed=SEED, approve=None, usd=6.75):
        self.cloud.main.info.raw_f(str(self.runs), seed, approve or full.approval(), usd)

    # ---- Money ----

    def test_no_order_of_starts_can_cost_more_than_the_limit(self):
        """Random starts of what may start. Each container finishes, stops, crashes, dies before its ledger, or hangs until Modal ends it."""
        rng, limits, rate = random.Random(0), self.cloud.LIMITS, self.ledger.job_rate("grpo", upper=True)
        self.assertEqual((limits["total_usd"], self.cloud.ARMS), (6.75, full.ARMS))
        start, slack, boot = (limits[f"{n}_seconds"] for n in ("startup", "slack", "boot"))
        most, one_arm, short = 0, 0, 0
        for _ in range(400):
            found, boots, usd = self.found(), dict.fromkeys(self.cloud.ARMS, 0), 0
            for _ in range(20):
                ready, refused = self.cloud.startable(found, boots, 99)
                if not ready:
                    break
                timeout = self.cloud.timeout_of(ready, found, boots, 99)
                if timeout - slack < min(limits["least_seconds"].values()):
                    break
                one_arm += bool(refused)
                short += timeout < self.cloud.TIMEOUT
                self.assertLessEqual(usd + len(ready) * (start + timeout) * rate, limits["total_usd"])       # All of them hang, and only Modal ends them.
                for arm in rng.sample(list(ready), len(ready)):
                    boots[arm] += 1
                    if rng.random() < 0.2:
                        usd += (start + boot) * rate
                        continue
                    left = min(self.ledger.approve(found[arm], arm, self.cloud.cap_of(arm, found, dict(boots, **{arm: boots[arm] - 1}), 99)), timeout - slack)
                    seconds, state = rng.choice((1, 1, rng.random())) * left, rng.choice(("done", "stopped", "stopped", "failed", "lost"))
                    found[arm][self.cloud.RUN_ID, arm].append(dict(owner="x", start=0.0, beat=seconds, state=state))
                    usd += (start + seconds + slack) * rate
            most = max(most, usd)
            self.assertLessEqual(usd + len(self.cloud.ARMS) * limits["outside_usd"], limits["total_usd"] + 1e-9)
        self.assertGreater(most, 6)                    # The limit is really reached.
        self.assertTrue(one_arm and short)

    def test_a_finished_arm_leaves_its_money_to_the_other(self):
        none, rate = dict(grpo=0, self=1), self.ledger.job_rate("self", upper=True)
        cap = lambda boots=none, **arms: self.cloud.cap_of("grpo", self.found(**arms), boots, 6.75)
        self.assertEqual((cap(dict(grpo=0, self=0)), cap(self=[(9000, "stopped")])), (3.375, 3.375))
        self.assertAlmostEqual(cap(self=[(9000, "done")]), 6.75 - 0.12 - 9180 * rate)
        self.assertAlmostEqual(cap(dict(grpo=2, self=1), self=[(9000, "stopped")]), 3.375 - 2 * 420 * rate)  # Two containers of its own died before their ledger.
        self.assertAlmostEqual(cap(dict(grpo=0, self=2), self=[(9000, "done")]), 6.75 - 0.12 - (9180 + 420) * rate)

    def test_the_time_is_enough_and_the_settings_fit(self):
        config, times, plan = read(self.ledger.CONFIG), full.expected(read(full.PLAN)), read(full.PLAN)
        ready, _ = self.cloud.startable(self.found(), dict.fromkeys(full.ARMS, 0), 6.75)
        for arm in full.ARMS:
            self.assertAlmostEqual(config["expected_seconds"][arm], times[arm] * 3600, delta=2)
            self.assertGreater(ready[arm], 1.1 * (times[arm] * 3600 + config["expected_seconds"]["rest"]))   # A tenth more than expected, and the end of the session.
        self.assertEqual((config["limits"]["gpu"], plan["card"]), ("T4", "T4"))
        self.assertEqual(self.cloud.timeout_of(ready, self.found(), dict.fromkeys(full.ARMS, 0), 6.75), self.cloud.TIMEOUT)
        lost = dict(owner="x", start=0.0, beat=100.0, state="running")         # A crash costs until its last sign of life, not until the next start.
        self.assertEqual(self.ledger.end_of(lost, "grpo", 9e4, True), 100 + self.ledger.STALE)
        self.assertLess(self.cloud.check_usd(), self.cloud.CHECK["usd"])

    def test_the_bill_must_have_room(self):
        room = self.cloud.room
        bill = lambda usd, month="2026-12": dict(month=month, usd=usd)
        self.assertAlmostEqual(room(bill(8), None, 0, 6.75), 22)
        with self.assertRaisesRegex(ValueError, r"may still cost \$6.75, and the free credit of 2026-12 has \$6.70"):
            room(bill(23.3), None, 0, 6.75)
        self.assertAlmostEqual(room(bill(20), bill(20), 2, 4.75), 8)           # The bill comes late and does not show the 2 yet.
        with self.assertRaisesRegex(ValueError, "Not started"):
            room(bill(26), bill(20), 2, 4.75)          # The other project has used it.
        self.assertAlmostEqual(room(bill(1, "2027-01"), bill(23), 2, 4.75), 29)

    # ---- Start ----

    def test_one_call_starts_all_open_arms(self):
        self.main()
        (timeout, jobs), = self.calls
        self.assertEqual((timeout, [j[1:4] for j in jobs]), (self.cloud.TIMEOUT, [(SEED, "grpo", full.approval()), (SEED, "self", full.approval())]))
        self.assertEqual({j[6] for j in jobs}, {self.claims[f"s{SEED}-start"]})
        self.assertEqual({j[5] for j in jobs}, {self.cloud.LIMITS["attempt_seconds"]})
        self.assertEqual(read(self.runs / f"seed-{SEED}/bill.json")["usd"], 5)
        self.write(grpo=[(12000, "done")], self=[(9000, "stopped")])
        self.main()
        timeout, jobs = self.calls[1]                  # One arm is left, with less time.
        self.assertEqual([j[2] for j in jobs], ["self"])
        self.assertTrue(timeout < self.cloud.TIMEOUT and jobs[0][5] == timeout - 60)
        self.write(grpo=[(12000, "done")], self=[(9000, "done")])
        self.assertRaisesRegex(ValueError, "Both arms are finished", self.main)
        self.assertEqual(len(self.calls), 2)

    def test_an_arm_without_money_does_not_stop_the_other(self):
        self.write(grpo=[(13800, "failed")], self=[(9000, "stopped")])
        self.main()
        self.assertEqual([j[2] for j in self.calls[0][1]], ["self"])
        self.assertIn("grpo may run only", self.printed.getvalue())
        self.write(grpo=[(13800, "failed")], self=[(13800, "stopped")])
        self.assertRaisesRegex(ValueError, "grpo may run only .* self may run only", self.main)
        self.claims.update({f"s{SEED}-{a}-boot-{n}": 0.0 for a in full.ARMS for n in range(1, 13)})
        self.assertRaisesRegex(ValueError, "12 containers of grpo have begun", self.main)

    def test_a_start_checks_everything_before_it_claims_the_seed(self):
        self.assertRaisesRegex(ValueError, "owner's yes", self.main, approve="x")
        self.assertRaisesRegex(ValueError, "accept this limit", self.main, usd=5)
        with patch.object(self.cloud, "git_revision", lambda: "abc-dirty"):
            self.assertRaisesRegex(ValueError, "Commit", self.main)
        with patch.object(self.cloud, "key_of", lambda files: "changed"):
            self.assertRaisesRegex(ValueError, "Run `selfcheck` first", self.main)
        self.used = 25
        self.assertRaisesRegex(ValueError, "free credit", self.main)
        self.used = 5
        self.assertRaisesRegex(ValueError, "Kaggle has begun", self.main, 301)
        self.assertEqual(([p.name for p in self.runs.iterdir()], self.claims, self.calls), (["part-1"], {}, []))
        self.runs = self.root / "typo"
        self.assertRaisesRegex(ValueError, "has no Kaggle session", self.main)
        self.assertEqual(self.calls, [])

    def test_nothing_starts_beside_a_running_container(self):
        self.write(time.time(), grpo=[(0, "running")])
        self.assertRaisesRegex(ValueError, "grpo may still be running", self.main)
        self.write(time.time() - self.ledger.STALE - 1, grpo=[(0, "running")])
        self.claims[f"s{SEED}-self-boot-1"] = time.time()                      # It has no ledger yet.
        self.assertRaisesRegex(ValueError, "self may still be running", self.main)
        self.claims[f"s{SEED}-self-boot-1"] -= 301     # It died without one.
        self.main()
        self.assertEqual(len(self.calls), 1)

    def test_only_a_seed_without_any_training_is_released(self):
        release = lambda: self.cloud.release.info.raw_f(str(self.runs), SEED)
        self.main()
        start = self.claims[f"s{SEED}-start"]
        self.write(time.time(), grpo=[(0, "running")])
        self.assertRaisesRegex(ValueError, "grpo may still be running", release)
        self.write(grpo=[(100, "failed")])
        for name in ("rollouts/batch-001.json", "train/state-001.pt"):
            path = self.folder(f"seed-{SEED}/self/{self.cloud.RUN_ID}/self/store/s{SEED}-self/{name.split('/')[0]}") / name.split("/")[1]
            path.write_text("x")
            self.assertRaisesRegex(ValueError, "has saved work on Modal", release)
            path.unlink()
        self.assertEqual(self.claims[f"s{SEED}-start"], start)                 # A refused release changes nothing.
        release()
        self.assertFalse(full.elsewhere(self.runs, SEED).exists())
        with self.container(), self.assertRaisesRegex(ValueError, "a release has taken the place"):
            self.cloud_run(*self.calls[0][1][0])       # It has waited for a T4 until now.
        other.claim_seed(self.runs, SEED, "Colab")

    # ---- In the container ----

    def files(self, script):
        """An archive whose job is this script. It gets the options as OPTIONS."""
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as archive:
            archive.writestr("sql_hidden_other.py", "import json, os, sys\nfrom pathlib import Path\nOPTIONS = json.loads(Path(sys.argv[2]).read_text()) if sys.argv[1] == 'session' else {}\n" + script)
        return memory.getvalue()

    def container(self, **more):
        """What a container of Modal has."""
        return patch.multiple(self.cloud, RUNS=str(self.volume), INPUTS="files", PYTHON=sys.executable, modal=SimpleNamespace(current_function_call_id=lambda: "call"), **more)

    def cloud_run(self, *job):
        with patch.dict(os.environ), patch("time.sleep", lambda s, real=time.sleep: real(min(s, 0.05))):
            return self.job(*job)

    def test_from_the_start_to_the_scoring(self):
        """main, the containers, an arm that stops, the look at it, a second start, and the copy. The job is a stand-in that saves what the real one saves."""
        leave(self.root / "made", "grpo", machine="Modal")
        leave(self.root / "made", "self", updates=3, done=False, machine="Modal")
        source = self.root / "made"
        script = f"import shutil\nshutil.copytree({str(source)!r}, OPTIONS['store'], dirs_exist_ok=True, ignore=shutil.ignore_patterns(*[f's{SEED}-' + a for a in ('grpo', 'self') if a not in OPTIONS['arms']]))\n" \
                 f"assert 'PYTHONPATH' not in os.environ\nsys.path.insert(0, {str(Path(other.__file__).parent)!r})\nimport sql_hidden_pilot as p\n" \
                 "(Path(OPTIONS['store']) / p.FILES).write_text(json.dumps(p.contents(Path(OPTIONS['store']))))\n" \
                 f"sys.exit(0 if (Path(OPTIONS['store']) / f's{SEED}-{{OPTIONS[\"arms\"][0]}}/train/adapter/progress.json').exists() else 75)\n"
        files, fetch = self.files(script), lambda **more: self.cloud.fetch.info.raw_f(str(self.runs), SEED, **more)
        self.assertRaisesRegex(ValueError, "not claimed for Modal", fetch)
        self.enterContext(patch.object(other, "bundle", lambda: files))
        freeze(self.folder("checks") / f"{self.cloud.key_of(files)}.json", dict(passed=True))
        self.main()
        with self.container():
            self.assertEqual([self.cloud_run(*job) for job in self.calls[0][1]], ["done", "stopped"])
        fetch()
        self.assertEqual([other.arm_store(self.runs, SEED, a).exists() for a in full.ARMS], [True, False])
        fetch(unfinished=True)
        store = other.arm_store(self.runs, SEED, "self")
        self.assertEqual(full.saved(store / f"s{SEED}-self"), (32, 3, False))
        (store / "old").write_text("x")
        leave(source, "self", machine="Modal")
        self.claims[f"s{SEED}-self-boot-1"] = 0
        self.main()
        with self.container():
            self.assertEqual([self.cloud_run(*job) for job in self.calls[1][1]], ["done"])
            self.assertEqual(self.cloud_run(*self.calls[1][1][0]), "Already finished")
        fetch()
        self.assertFalse((store / "old").exists())     # The copy of a stopped arm is replaced as a whole.
        self.assertEqual(list(scoring.stores_of(self.runs)), [SEED])
        self.cloud.status.info.raw_f(SEED)
        self.assertIn('"containers": 3', self.printed.getvalue())

    def test_a_container_that_dies_before_its_ledger_is_charged(self):
        self.main()
        job = self.calls[0][1][0]
        broken = SimpleNamespace(reload=lambda: 1 / 0)
        with self.container(volume=broken), self.assertRaises(ZeroDivisionError):
            self.cloud_run(*job)
        self.assertEqual((self.cloud.boots_of(SEED), self.cloud.saved_ledgers(SEED)["grpo"]), (dict(grpo=1, self=0), {}))
        self.assertAlmostEqual(self.cloud.spent("grpo", self.found(), self.cloud.boots_of(SEED)), 420 * self.ledger.job_rate("grpo", upper=True))
        with self.container(LIMITS=dict(self.cloud.LIMITS, boot_seconds=0.2), volume=SimpleNamespace(reload=lambda: time.sleep(1), commit=None)), patch.object(self.cloud.os, "_exit") as ended, \
                self.assertRaises(TypeError):
            self.job(*job[:-3], None, None, job[-1])
        ended.assert_called_with(1)                    # It hung before its ledger.

    def test_an_arm_goes_on_and_a_finished_one_is_not_paid_again(self):
        script = "STORE = Path(OPTIONS['store'])\nSTORE.mkdir(parents=True, exist_ok=True)\nn = len(list(STORE.glob('?')))\n(STORE / str(n)).write_text('x')\n" \
                 "(STORE / 'options.txt').write_text(json.dumps(OPTIONS))\nprint('job', n)\nsys.exit((75, 7, 0)[n])\n"
        go = lambda arm="grpo", seconds=1e5, **more: self.cloud.run_arm(self.root, self.files(script), SEED, arm, "hash", "files", usd=6.75, seconds=seconds, owner="me", **more)
        with patch("time.sleep", lambda s, real=time.sleep: real(min(s, 0.05))):
            self.assertEqual(go(began=time.time() - 200), "stopped")
            with self.assertRaisesRegex(RuntimeError, "job 1"):
                go()
            self.assertEqual([go(), go()], ["done", "Already finished"])
            entries = read(self.root / f"seed-{SEED}/grpo/hidden-1/grpo/ledger.json")["attempts"]
            self.assertEqual([e["state"] for e in entries], ["stopped", "failed", "done"])
            self.assertGreaterEqual(entries[0]["beat"] - entries[0]["start"], 200)                          # The time before the ledger is paid.
            options = lambda arm="grpo": read(self.root / f"seed-{SEED}/{arm}/hidden-1/{arm}/store/options.txt")
            self.assertEqual({k: options()[k] for k in ("seed", "arms", "machine", "approval", "inputs")}, dict(seed=SEED, arms=["grpo"], machine="Modal", approval="hash", inputs="files"))
            self.assertAlmostEqual(options()["until"] - time.time(), self.ledger.allowed({}, "grpo", 3.375) - 2 * self.ledger.overhead() - 200, delta=60)
            taken = set()
            claim = lambda key: key not in taken and not taken.add(key)
            self.assertEqual(go("self", seconds=2000, claim=claim), "stopped")
            self.assertAlmostEqual(options("self")["until"] - time.time(), 2000, delta=60)                  # The time of this start, which is shorter than the money.
            shutil.rmtree(self.root / f"seed-{SEED}/self")                     # Another call that does not see the first one yet.
            with self.assertRaisesRegex(ValueError, "just claimed attempt-1"):
                go("self", claim=claim)

    def test_the_check_without_a_gpu(self):
        good = "assert sys.argv[1:] == ['selfcheck', 'files'] and 'PYTHONPATH' not in os.environ\nprint(json.dumps(dict(passed=True)))\n"
        look = lambda script, key: self.cloud.checked(self.files(script), key, self.volume, "files", sys.executable, lambda: None)
        with patch.dict(os.environ, PYTHONPATH="x"):
            self.assertEqual(look(good, "a"), dict(passed=True))
        self.assertEqual(self.cloud.saved("checks/a.json"), dict(passed=True))
        self.assertRaisesRegex(ValueError, "SQLite 3.40.1", look, "sys.exit('SQLite 3.40.1')", "b")
        self.assertIsNone(self.cloud.saved("checks/b.json"))
        with patch.object(self.cloud, "look") as look:
            start = self.cloud.app.registered_entrypoints["selfcheck"].info.raw_f
            self.assertRaisesRegex(ValueError, "accept this cost", start, 0.05)
            look.remote.assert_not_called()
            look.remote.return_value = {}
            start(0.1)
            look.remote.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("modal"), "The Modal client is not installed")
class ModalSetupTests(Folders):
    def test_the_bill_counts_what_uses_the_credit(self):
        """The shape is that of the client, and the numbers are made up: 1.50 of storage are free, and 12 are paid from the credit."""
        import sql_hidden_modal as cloud
        from modal.types import WorkspaceBillingSummary
        adjustments = {"Plan Cost": Decimal(0), "Free Storage": Decimal("-1.50"), "Credits": Decimal("-12.00"), "Reservation Adjustment": Decimal(0), "Network Egress Allowance": Decimal("-0.25")}
        answer = lambda billed, adjustments: WorkspaceBillingSummary(start=datetime(2026, 12, 1), end=datetime(2027, 1, 1), metered_cost=Decimal("13.75"), metered_cost_breakdown={},
                                                                     adjustments=adjustments, billed_cost=Decimal(billed))
        with patch.object(cloud.modal, "Workspace", create=True) as workspace:
            summary = workspace.from_context.return_value.billing.summary
            summary.return_value = answer("0", adjustments)
            self.assertEqual(cloud.bill_now(), dict(month="2026-12", usd=12.0))
            summary.assert_called_once_with(cycle="this month")
            summary.return_value = answer("3", dict(adjustments, Credits=Decimal(-30)))                    # The credit is used up, and 3 are paid with money.
            self.assertEqual(cloud.bill_now()["usd"], 33)
            summary.return_value = answer("0", {k: v for k, v in adjustments.items() if k != "Credits"})
            self.assertRaisesRegex(ValueError, "does not say how much credit", cloud.bill_now)
            workspace.from_context.side_effect = RuntimeError("no login")
            self.assertRaisesRegex(ValueError, "bill could not be read", cloud.bill_now)

    def test_the_client_has_what_the_launcher_uses(self):
        """The other tests use stand-ins with these names."""
        import inspect
        import modal
        import sql_hidden_modal as cloud
        self.assertIn("timeout", inspect.signature(cloud.run.with_options).parameters)
        self.assertIn("skip_if_exists", inspect.signature(modal.Dict.put).parameters)
        inspect.signature(cloud.run.spawn_map).bind([1], [2])
        self.assertEqual((cloud.run._spec_.gpus, cloud.look._spec_.gpus), ("T4", None))

    def test_the_image_has_everything_that_the_containers_import(self):
        import e10_data
        blocked = "import sys; sys.modules.update(dict.fromkeys(('numpy', 'torch', 'transformers', 'peft'))); "              # The Python of the image has only the Modal client.
        for name in (*e10_data.SOURCES, "e10_modal", "sql_agent_modal", "sql_hidden_modal"):
            shutil.copy(e10_data.HERE / f"{name}.py", self.root)
        for name in ("e10_plan.json", "e10_ids.json", "e10_requirements.txt", "sql_hidden_modal.json"):
            shutil.copy(e10_data.HERE / name, self.root)
        subprocess.run([sys.executable, "-c", blocked + "import sql_hidden_modal"], cwd=self.root, check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if "site-packages" in p)))


if __name__ == "__main__":
    unittest.main()

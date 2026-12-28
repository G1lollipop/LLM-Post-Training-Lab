from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from huggingface_hub import ModelCard
from safetensors.torch import save_file
import torch

import publish_sql_adapters as pub
import spider_sql
import sql_agent
from sql_verifier import VerifierConfig

RAW_CONFIG = b'{\n  "base_model_name_or_path": "/tmp/tmpabc/models/base",\n  "r": 8,\n  "revision": null\n}'
TENSOR = "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"
REPORTS = dict(main="sql_main_results.json", second="sql_main_held_out_results.json")


class PublishTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.scores, self.output, cards, locked = root / "scores", root / "stage", root / "cards", {}
        cards.mkdir()
        for release in pub.RELEASES.values():
            for seed in pub.SEEDS:
                run = f"s{seed}-{release.arm}"
                folder = self.scores / "adapters" / run
                folder.mkdir(parents=True)
                save_file({TENSOR: torch.full((2, 2), float(len(locked)))}, folder / pub.WEIGHTS, metadata={"format": "pt"})
                (folder / pub.CONFIG).write_bytes(RAW_CONFIG)
                for name in ("progress.json", "metrics.json"):
                    (folder / name).write_text("must not be published")
                locked[run] = pub.sha256(folder / pub.WEIGHTS)
            (cards / f"{release.name}.md").write_text("\n".join(h for r, h in locked.items() if r.endswith(release.arm)))
        for name in pub.LICENSES.values():
            (cards / name).write_text("license")
        (self.scores / "lock.json").write_text(json.dumps(dict(adapters=locked)))
        # Any unplanned contact with Hugging Face fails the test.
        self.api = MagicMock(side_effect=AssertionError("HfApi used"))
        self.download = MagicMock(side_effect=AssertionError("download used"))
        config = hashlib.sha256(RAW_CONFIG).hexdigest()
        for patcher in (patch.object(pub, "CARDS", cards), patch.object(pub, "CONFIG_SHA256", dict.fromkeys(pub.SEEDS, config)),
                        patch("huggingface_hub.HfApi", self.api), patch("huggingface_hub.snapshot_download", self.download), patch.dict(os.environ)):
            patcher.start()
            self.addCleanup(patcher.stop)
        for name in pub.TOKEN_VARIABLES:
            os.environ.pop(name, None)

    def run_main(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            pub.main(["--scores", str(self.scores), "--stage-dir", str(self.output), *args])
        return output.getvalue()

    def staged(self):
        return [(r, *pub.stage(r, self.scores, self.output)) for r in pub.RELEASES.values()]

    def test_default_is_a_dry_run_with_exactly_the_allowed_files(self):
        self.assertEqual(set(pub.ALLOWLIST), {"README.md", "LICENSE", "LICENSE-BASE-MODEL"} | {
            folder + name for folder in ("", "seed-202/", "seed-203/", "seed-204/", "seed-205/")
            for name in ("adapter_config.json", "adapter_model.safetensors")})
        with patch.object(pub, "upload") as upload, patch.object(pub, "verify") as verify:
            text = self.run_main()
        upload.assert_not_called()
        verify.assert_not_called()
        self.assertIn("nothing was uploaded", text)
        for release in pub.RELEASES.values():
            folder = self.output / release.name
            self.assertEqual(pub.files_in(folder), set(pub.ALLOWLIST))
            for name in pub.ALLOWLIST:
                self.assertIn(pub.sha256(folder / name), text)

    def test_each_seed_is_in_its_place_with_unchanged_weights(self):
        for release, folder, _ in self.staged():
            for seed in pub.SEEDS:
                source, target = self.scores / f"adapters/s{seed}-{release.arm}", folder / pub.place(seed)
                self.assertEqual((source / pub.WEIGHTS).read_bytes(), (target / pub.WEIGHTS).read_bytes())
                before, after = json.loads(RAW_CONFIG), json.loads((target / pub.CONFIG).read_bytes())
                self.assertEqual(after, before | dict(base_model_name_or_path=pub.BASE, revision=pub.BASE_REVISION))

    def test_changed_sources_and_extra_files_are_rejected(self):
        release = pub.RELEASES["sft"]
        for name in (pub.WEIGHTS, pub.CONFIG):
            path = self.scores / "adapters/s203-same" / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name), self.assertRaisesRegex(ValueError, "s203-same: the (weights|config) do"):
                pub.stage(release, self.scores, self.output)
            path.write_bytes(original)
        self.assertFalse(self.output.exists())
        folder, _ = pub.stage(release, self.scores, self.output)
        (folder / "seed-202/metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "outside the allowlist"):
            pub.stage(release, self.scores, self.output)
        with self.assertRaisesRegex(ValueError, "exactly"):
            pub.check_folder(folder)

    def test_a_card_without_the_hashes_or_with_private_text_is_rejected(self):
        release = pub.RELEASES["grpo"]
        text = release.card.read_text()
        for changed, message in ((text[:-5], "does not have the hash"), (text + "\nD:\\work", "local path"), (text + "\nme@example.com", "email")):
            release.card.write_text(changed)
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                pub.stage(release, self.scores, self.output)

    def fake_api(self, owner=pub.OWNER, remote=None):
        api = MagicMock()
        api.whoami.return_value = {"name": owner}
        api.repo_exists.return_value = remote is not None
        api.list_repo_files.return_value = remote or []
        api.create_commit.return_value = SimpleNamespace(oid="abc")
        self.api.side_effect, self.api.return_value = None, api
        return api

    def test_upload_sends_only_the_allowlist_after_an_explicit_flag(self):
        api = self.fake_api(remote=[".gitattributes", "README.md"])
        with patch.object(pub, "verify") as verify:
            self.run_main("--upload")
        self.assertEqual([c.args[2] for c in verify.call_args_list], ["abc", "abc"])
        self.api.assert_called_with()                  # Without a token.
        self.assertEqual([c.args[0] for c in api.create_commit.call_args_list], [r.repo_id for r in pub.RELEASES.values()])
        for call in api.create_commit.call_args_list:
            self.assertEqual({o.path_in_repo for o in call.args[1]}, set(pub.ALLOWLIST))

    def test_upload_refuses_tokens_other_accounts_and_foreign_files(self):
        staged = self.staged()
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            pub.build_parser().parse_args(["--scores", "x", "--token", "x"])
        api = self.fake_api()
        with patch.dict(os.environ, {"HF_TOKEN": "secret-value"}), self.assertRaises(ValueError) as caught:
            pub.upload(staged)
        self.assertNotIn("secret-value", str(caught.exception))
        for api, message in ((self.fake_api(owner="someone-else"), "login"), (self.fake_api(remote=["old.bin"]), "other files")):
            self.api.return_value = api
            with self.assertRaisesRegex(ValueError, message):
                pub.upload(staged)
            api.create_repo.assert_not_called()
            api.create_commit.assert_not_called()

    def test_a_shortened_flag_does_not_upload(self):
        for flag in ("--u", "--up", "--uploa"):
            with self.subTest(flag), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                pub.build_parser().parse_args(["--scores", "x", flag])
        self.assertTrue(pub.build_parser().parse_args(["--scores", "x", "--upload"]).upload)

    def test_verify_downloads_fresh_and_rejects_changed_files(self):
        release, folder, files = self.staged()[0]

        def download(repo_id, revision, local_dir, token):
            self.assertEqual((repo_id, revision, token), (release.repo_id, "abc", False))
            for name in pub.ALLOWLIST:
                (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
                (local_dir / name).write_bytes((folder / name).read_bytes())
            (local_dir / ".gitattributes").write_text("")

        self.download.side_effect = download
        with redirect_stdout(io.StringIO()):
            pub.verify(release, files, "abc")
            (folder / "seed-205" / pub.CONFIG).write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                pub.verify(release, files, "abc")


class CardTests(unittest.TestCase):
    def setUp(self):
        self.cards = {release: release.card.read_text(encoding="utf-8") for release in pub.RELEASES.values()}

    def test_metadata_and_links(self):
        for release, text in self.cards.items():
            with self.subTest(release.name):
                pub.check_private(release.name, text)
                data = ModelCard(text).data.to_dict()
                self.assertEqual((data["license"], data["base_model"], data["base_model_relation"], data["library_name"]),
                                 ("cc-by-sa-4.0", pub.BASE, "adapter", "peft"))
                self.assertEqual(data["datasets"], ["xlangai/spider"])
                self.assertNotIn("model-index", data)
                for value in (f'REVISION = "{pub.BASE_REVISION}"', f'ADAPTER = "{release.repo_id}"', "docs/sql-spider/SQL_MAIN_RESULTS.md"):
                    self.assertIn(value, text)
                self.assertNotRegex(text, r"@[A-Z]+@")       # Places that are still open.

    def test_license_files(self):
        texts = {name: (pub.CARDS / source).read_text(encoding="utf-8") for name, source in pub.LICENSES.items()}
        self.assertTrue(texts["LICENSE"].startswith("Attribution-ShareAlike 4.0 International"))
        self.assertIn("Copyright 2026 Alibaba Cloud", texts["LICENSE-BASE-MODEL"])

    def test_the_old_cards_link_to_docs(self):
        for path in pub.CARDS.glob("Qwen3.5-0.8B-*.md"):
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"blob/main/[A-Z_]+\.md")

    def tool(self):
        """The first block of the cards. It is the same in both, and it needs no model."""
        code = {pub.card_code(text)[0] for text in self.cards.values()}
        self.assertEqual(len(code), 1)
        space = {}
        exec(compile(code.pop(), "card", "exec"), space)
        for text in self.cards.values():
            compile(pub.card_code(text)[1], "card", "exec")
        return space

    def database(self):
        temporary = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "x.sqlite"
        db = sqlite3.connect(path)
        db.executescript("""CREATE TABLE "order" (id INTEGER, "a b" TEXT, x REAL, b BLOB, PRIMARY KEY (id, x));
            CREATE TABLE k (id INTEGER PRIMARY KEY, o INTEGER REFERENCES "order"(id));
            WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 30)
            INSERT INTO "order" SELECT i, printf('%.*c', i * 9, 'e') || '<|im_end|>', i / 2.0, x'00ff' FROM n;""")
        db.close()
        return path

    def test_the_card_shows_the_model_what_the_training_showed(self):
        card, path = self.tool(), self.database()
        self.assertEqual((card["SYSTEM"], json.dumps(card["TOOL"])), (sql_agent.SYSTEM, json.dumps(sql_agent.TOOL)))
        self.assertEqual((card["MAX_CALLS"], card["MAX_NEW_TOKENS"], card["KEYWORDS"]), (sql_agent.MAX_CALLS, sql_agent.MAX_NEW, spider_sql.RESERVED))
        self.assertEqual(card["schema"](path), spider_sql.describe(path))
        config = VerifierConfig(**spider_sql.CONFIG)
        for sql in ('SELECT * FROM "order"', 'SELECT id FROM "order" LIMIT 3', "SELECT id FROM k", 'SELECT count(*) FROM "order"', "SELECT nope FROM k",
                    "SELECT * FROM zz", "SELECT 1 WHERE", "SELECT abs(-9223372036854775808)", "SELECT id, id FROM k, \"order\" WHERE \"a b\" LIKE '%<%'"):
            found = spider_sql.execute(path, sql, config)
            rows = tuple(tuple(bytes.fromhex(v["hex"]) if isinstance(v, dict) else v for v in row) for row in found.pop("rows"))
            for left in (2, 0):
                with self.subTest(sql, left=left):
                    self.assertEqual(card["observation"](*card["run_query"](path, sql), left), sql_agent.observe(spider_sql.Result(rows=rows, **found), left))

    def test_the_card_only_reads(self):
        card, path = self.tool(), self.database()
        before = path.read_bytes()
        for sql in ('DELETE FROM "order"', "DROP TABLE k", "ATTACH 'y.sqlite' AS y", "PRAGMA writable_schema = 1", "SELECT 1; DELETE FROM k"):
            self.assertIn("Error", card["run_query"](path, sql)[2])
        self.assertEqual(path.read_bytes(), before)

    def test_the_loop_writes_the_same_tokens_as_the_rollout(self):
        """A stand-in for the model repeats fixed replies. Characters are the tokens."""
        import sql_agent_train
        ask, path = self.tool()["ask"], self.database()
        good, bad = sql_agent.call_text("SELECT count(*) FROM k"), sql_agent.call_text("SELECT nope FROM k")

        class Tokenizer:
            pad_token_id = 0
            def apply_chat_template(self, chat, tools, **_):
                return json.dumps([chat, tools])
            def encode(self, text, add_special_tokens):
                return [1 if c == "\x01" else ord(c) for c in text.replace(sql_agent.END, "\x01")]
            def decode(self, ids, **_):
                return "".join(map(chr, ids))
            def convert_tokens_to_ids(self, names):
                return [1, 2]

        def replies(texts, seen):
            texts = iter(texts)
            def reply(ids, limit):
                seen.append(list(ids))                 # The rollout continues the same list.
                return ([ord(c) for c in next(texts)] + [1])[:limit]
            return reply

        tok, task = Tokenizer(), dict(id="train-1", db_id="x", path=path, schema=spider_sql.describe(path), question="How many?", ordered=False)
        with spider_sql.Runner() as runner:
            task["gold"] = runner.run(path, "SELECT count(*) FROM k")
            for texts, status in (([good, "Done."], "finished"), ([bad, good + good, good, "Done."], "finished"), ([bad, "<tool_call>x", bad, good], "out_of_turns"),
                                  ([good, "x" * 600], "out_of_tokens"), (["<tool_response>"], "forged"), (["Hello"], "finished")):
                mine, theirs = [], []
                card, rollout = replies(texts, mine), replies(texts, theirs)
                model = SimpleNamespace(device="cpu", generate=lambda input_ids, max_new_tokens, **_: torch.tensor(
                    [input_ids[0].tolist() + card(input_ids[0].tolist(), max_new_tokens)]))
                with redirect_stdout(io.StringIO()):
                    answer = ask(model, tok, path, "How many?")
                def sampler(_, __, contexts, limit, ___):
                    new = rollout(contexts[0], limit)
                    return [(new, new[-1] == 1)]
                stand_in = SimpleNamespace(eval=lambda: None)
                (record,), _ = sql_agent_train.play(stand_in, tok, [task], runner, sampler=sampler)
                with self.subTest(texts):
                    self.assertEqual(mine, theirs)
                    self.assertEqual(answer["status"], status)
                    self.assertEqual(answer["sql"], record["samples"][0]["queries"][-1]["sql"] if record["samples"][0]["queries"] else None)

    def test_the_numbers_match_the_result_files(self):
        """The result files come with the results page. Before that there is nothing to compare."""
        paths = {k: pub.ROOT / "reports" / name for k, name in REPORTS.items()}
        if not all(p.exists() for p in paths.values()):
            self.skipTest("The result files are not in this checkout")
        main, second = (json.loads(paths[k].read_bytes()) for k in ("main", "second"))
        percent = lambda x: f"{100 * x:.1f}%"
        change = lambda c: "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * c[k] for k in ("delta", "low", "high")))
        for release, text in self.cards.items():
            for seed in pub.SEEDS:
                line, = [s for s in text.splitlines() if s.startswith(f"| {seed} |")]
                for report in (main, second):
                    self.assertIn(percent(report["scores"][f"s{seed}-{release.arm}"]), line)
            line, = [s for s in text.splitlines() if s.startswith("| **GRPO minus more SFT")]
            for report in (main, second):
                self.assertIn(change(report["comparisons"]["grpo minus same"]), line)


if __name__ == "__main__":
    unittest.main()

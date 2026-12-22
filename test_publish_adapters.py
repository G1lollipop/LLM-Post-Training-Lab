from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from huggingface_hub import ModelCard
from safetensors.torch import save_file
import torch

from evaluate_gsm8k import PROMPTS
import publish_adapters as pub

RAW_CONFIG = b'{\n  "base_model_name_or_path": ".models/Qwen3.5-0.8B",\n  "r": 8,\n  "revision": null\n}'
TENSOR = "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"


def read(name):
    return json.loads((pub.ROOT / name).read_bytes())


class PublishTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.source, self.output = Path(temporary.name) / "source", Path(temporary.name) / "stage"
        releases, hashes = {}, {}
        for i, (key, release) in enumerate(pub.RELEASES.items()):
            folder = self.source / release.adapter
            folder.mkdir(parents=True)
            save_file({TENSOR: torch.full((2, 2), float(i))}, folder / pub.WEIGHTS, metadata={"format": "pt"})
            (folder / pub.CONFIG).write_bytes(RAW_CONFIG)
            for name in ("progress.json", "optimizer.pt", "README.md"):
                (folder / name).write_text("must not be published")
            releases[key] = replace(release, config_sha256=hashlib.sha256(RAW_CONFIG).hexdigest())
            hashes[release.name] = pub.sha256(folder / pub.WEIGHTS)
        for target, value in (("RELEASES", releases), ("recorded_weights", lambda r: hashes[r.name])):
            patcher = patch.object(pub, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        # Any unplanned contact with Hugging Face fails the test.
        self.api = MagicMock(side_effect=AssertionError("HfApi used"))
        self.download = MagicMock(side_effect=AssertionError("download used"))
        for name, mock in (("HfApi", self.api), ("snapshot_download", self.download)):
            patcher = patch(f"huggingface_hub.{name}", mock)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in pub.TOKEN_VARIABLES:
            os.environ.pop(name, None)

    def run_main(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            pub.main(["--source", str(self.source), "--stage-dir", str(self.output), *args])
        return output.getvalue()

    def staged(self):
        return [(r, *pub.stage(r, self.source, self.output)) for r in pub.RELEASES.values()]

    def test_default_is_a_dry_run_that_lists_every_file(self):
        with patch.object(pub, "upload") as upload, patch.object(pub, "verify") as verify:
            text = self.run_main()
        upload.assert_not_called()
        verify.assert_not_called()
        self.assertIn("nothing was uploaded", text)
        for release in pub.RELEASES.values():
            self.assertIn(release.repo_id, text)
            folder = self.output / release.name
            self.assertEqual({p.name for p in folder.iterdir()}, set(pub.ALLOWLIST))
            for path in folder.iterdir():
                self.assertIn(pub.sha256(path), text)

    def test_allowlist_rejects_extra_and_missing_files(self):
        self.assertEqual(set(pub.ALLOWLIST),
                         {"README.md", "LICENSE", "adapter_config.json", "adapter_model.safetensors"})
        release, folder, _ = self.staged()[0]
        (folder / "optimizer.pt").write_text("state")
        with self.assertRaisesRegex(ValueError, "allowlist"):
            pub.stage(release, self.source, self.output)
        with self.assertRaisesRegex(ValueError, "exactly"):
            pub.check_folder(folder)
        (folder / "optimizer.pt").unlink()
        (folder / pub.LICENSE).unlink()
        with self.assertRaisesRegex(ValueError, "exactly"):
            pub.check_folder(folder)

    def test_hash_check_rejects_changed_weights_and_config(self):
        release = pub.RELEASES["sft"]
        for name in (pub.WEIGHTS, pub.CONFIG):
            path = self.source / release.adapter / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name), self.assertRaisesRegex(ValueError, "recorded hash"):
                pub.stage(release, self.source, self.output)
            path.write_bytes(original)
        self.assertFalse(self.output.exists())

    def test_staging_changes_only_the_two_config_fields(self):
        release, folder, _ = self.staged()[0]
        self.assertEqual((folder / pub.WEIGHTS).read_bytes(),
                         (self.source / release.adapter / pub.WEIGHTS).read_bytes())
        before, after = json.loads(RAW_CONFIG), json.loads((folder / pub.CONFIG).read_bytes())
        self.assertEqual({k for k in before if before[k] != after[k]}, {"base_model_name_or_path", "revision"})
        self.assertEqual((after["base_model_name_or_path"], after["revision"]), (pub.BASE, pub.BASE_REVISION))
        self.assertEqual(before.keys(), after.keys())
        for name in (pub.CARD, pub.LICENSE, pub.CONFIG):
            self.assertNotIn(b"\r", (folder / name).read_bytes())

    def test_private_content_and_unexpected_tensors_are_rejected(self):
        for text in ("D:\\work\\model", "C:/Users/me", "/home/me/x", ".models/Qwen", "me@example.com",
                     "hf_" + "a" * 30):
            with self.subTest(text), self.assertRaises(ValueError):
                pub.check_private("card", text)
        pub.check_private("card", "https://huggingface.co/Qwen/Qwen3.5-0.8B")
        path = self.source / "bad.safetensors"
        save_file({"lm_head.weight": torch.ones(1)}, path, metadata={"format": "pt"})
        with self.assertRaisesRegex(ValueError, "LoRA"):
            pub.check_weights(path)
        save_file({TENSOR: torch.ones(1)}, path, metadata={"format": "pt", "note": "x"})
        with self.assertRaisesRegex(ValueError, "metadata"):
            pub.check_weights(path)

    def fake_api(self, owner=pub.OWNER, remote=None):
        api = MagicMock()
        api.whoami.return_value = {"name": owner}
        api.repo_exists.return_value = remote is not None
        api.list_repo_files.return_value = remote or []
        api.create_commit.return_value = SimpleNamespace(oid="abc")
        self.api.side_effect = None
        self.api.return_value = api
        return api

    def test_upload_sends_only_the_allowlist_after_an_explicit_flag(self):
        api = self.fake_api(remote=[".gitattributes", "README.md"])
        with patch.object(pub, "load_check", return_value=1) as load, patch.object(pub, "verify") as verify:
            self.run_main("--upload")
        self.assertEqual(load.call_count, 2)
        self.assertEqual([c.args[3] for c in verify.call_args_list], ["abc", "abc"])
        self.api.assert_called_with()
        self.assertEqual([c.args[0] for c in api.create_commit.call_args_list],
                         [r.repo_id for r in pub.RELEASES.values()])
        for call in api.create_commit.call_args_list:
            self.assertEqual({o.path_in_repo for o in call.args[1]}, set(pub.ALLOWLIST))

    def test_upload_refuses_tokens_other_accounts_and_foreign_files(self):
        staged = self.staged()
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            pub.build_parser().parse_args(["--token", "x"])
        api = self.fake_api()
        with patch.dict(os.environ, {"HF_TOKEN": "secret-value"}):
            with self.assertRaises(ValueError) as caught:
                pub.upload(staged)
        self.assertNotIn("secret-value", str(caught.exception))
        api = self.fake_api(owner="someone-else")
        with self.assertRaisesRegex(ValueError, "login"):
            pub.upload(staged)
        api = self.fake_api(remote=["old.bin"])
        with self.assertRaisesRegex(ValueError, "other files"):
            pub.upload(staged)
        api.create_repo.assert_not_called()
        api.create_commit.assert_not_called()

    def test_verify_downloads_fresh_and_rejects_changed_files(self):
        release, folder, files = self.staged()[0]

        def download(repo_id, revision, local_dir, token):
            self.assertEqual((repo_id, revision, token), (release.repo_id, "abc", False))
            self.assertFalse(local_dir.exists())
            local_dir.mkdir()
            for path in folder.iterdir():
                (local_dir / path.name).write_bytes(path.read_bytes())
            (local_dir / ".gitattributes").write_text("")

        self.download.side_effect = download
        with patch.object(pub, "load_check", return_value=1) as load, redirect_stdout(io.StringIO()):
            pub.verify(release, files, "base", "abc")
            load.assert_called_once()
            (folder / pub.CARD).write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                pub.verify(release, files, "base", "abc")


class ReleaseTests(unittest.TestCase):
    def test_hashes_agree_across_result_files(self):
        night = read("night_results.json")
        sft, grpo = pub.RELEASES["sft"], pub.RELEASES["grpo"]
        weights = pub.recorded_weights(sft)
        self.assertEqual(weights, read("sft_results.json")["checkpoints"][3]["adapter_sha256"])
        self.assertEqual(weights, read("validation_results.json")["scores"]["3000"]["adapter_sha256"])
        self.assertEqual(weights, night["settings"]["sft_sha256"])
        self.assertEqual(sft.config_sha256, night["sft"]["3000"][1])
        self.assertEqual(pub.recorded_weights(grpo), night["checkpoints"]["control-64"])

    def test_card_metadata(self):
        for release in pub.RELEASES.values():
            with self.subTest(release.name):
                text = release.card.read_text(encoding="utf-8")
                pub.check_private(release.name, text)
                data = ModelCard(text).data.to_dict()
                self.assertEqual(data["license"], "apache-2.0")
                self.assertEqual(data["base_model"], pub.BASE)
                self.assertEqual(data["base_model_relation"], "adapter")
                self.assertEqual(data["library_name"], "peft")
                self.assertEqual(data["pipeline_tag"], "text-generation")
                self.assertEqual(data["datasets"], ["openai/gsm8k"])
                self.assertEqual(data["language"], ["en"])
                self.assertTrue({"lora", "gsm8k"} <= set(data["tags"]))
                # Structured results would present development scores as GSM8K scores.
                self.assertNotIn("model-index", data)
                self.assertIn(f'REVISION = "{pub.BASE_REVISION}"', text)
                self.assertIn(f'ADAPTER = "{release.repo_id}"', text)
                self.assertIn(pub.recorded_weights(release), text)
                self.assertEqual(text.count(PROMPTS["v3"]), 2)
                self.assertIn("official test split has not been used", text)
                compile(text.split("```python\n")[1].split("```")[0], release.name, "exec")

    def test_card_numbers_match_the_result_files(self):
        validation, night = read("validation_results.json")["scores"], read("night_results.json")["development"]
        sweep = read("sft_results.json")
        rows = {"Original": (validation["0"]["metrics"], sweep["baseline"]),
                "SFT-3000": (validation["3000"]["metrics"], sweep["checkpoints"][3]["metrics"]),
                "GRPO": (night["192"]["metrics"]["control-64"], night["64"]["metrics"]["control-64"])}
        cards = {k: r.card.read_text(encoding="utf-8") for k, r in pub.RELEASES.items()}
        for key, names in (("sft", ("Original", "SFT-3000")), ("grpo", rows)):
            for name in names:
                primary, secondary = rows[name]
                cells = [f"{m['strict_correct']} ({m['strict_correct'] / m['count']:.1%})"
                         for m in (primary, secondary)]
                cells += [str(primary["strict_parsed"]), str(primary["capped"]), f"{primary['generated_tokens']:,}"]
                line = next(s for s in cards[key].splitlines() if s.startswith("|") and name in s)
                self.assertEqual([c.strip(" *") for c in line.split("|")[2:-1]], cells)
        pair = night["192"]["paired"]["sft_to_control-64"]
        tokens = rows["GRPO"][0]["generated_tokens"] / rows["SFT-3000"][0]["generated_tokens"] - 1
        caveat = cards["grpo"].split("## ")[0]
        self.assertIn("one training run and is not statistically significant", caveat)
        self.assertIn(f"{pair['after_only']} gains, {pair['before_only']} losses", caveat)
        self.assertIn(f"p = {pair['exact_mcnemar_p']:.3f}".replace("0.", "."), caveat)
        self.assertIn(f"{tokens:.1%} more tokens", caveat)

    def test_replication_tables_match_the_recorded_run(self):
        recorded = read("e10_results.json")
        fresh = recorded["results"]["fresh"]
        self.assertEqual((recorded["verdict"], list(fresh["runs"])),
                         ("replicated", [f"seed-{s}" for s in range(43, 48)]))
        rows = {"SFT-3000": (fresh["sft"], ["reference", ""])}
        for (name, run), delta in zip(fresh["runs"].items(), fresh["seed_deltas"]):
            rows[f"GRPO, seed {name[-2:]}"] = run, [f"{100 * delta:+.2f}", f"{run['gains']} / {run['losses']}"]
        interval = f"{100 * fresh['low']:+.2f} to {100 * fresh['high']:+.2f}"
        for path in (pub.RELEASES["grpo"].card, pub.ROOT / "README.md", pub.ROOT / "EXPERIMENTS.md"):
            text = path.read_text(encoding="utf-8")
            self.assertIn(interval, text)
            table = text.split("| Model | Correct (of 2,048)")[1].splitlines()
            for name, (run, change) in rows.items():
                with self.subTest(path.name, row=name):
                    line = next(s for s in table if s.startswith(f"| {name} |"))
                    cells = [f"{run['correct']:,} ({run['accuracy']:.1%})", *change, f"{run['valid']:,}",
                             str(run["capped"]), f"{run['mean_tokens']:.1f}", f"{run['correct_per_1000_tokens']:.2f}"]
                    self.assertEqual([c.strip() for c in line.split("|")[2:-1]], cells)


if __name__ == "__main__":
    unittest.main()

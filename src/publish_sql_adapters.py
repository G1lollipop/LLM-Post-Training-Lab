"""Prepare, check and publish the LoRA adapters of the main SQL experiment on Hugging Face.

    python src/publish_sql_adapters.py --scores FOLDER                        Dry run: prepares two folders and lists their files
    python src/publish_sql_adapters.py --scores FOLDER --try-card DATABASE "QUESTION"
                                                                              Also runs the code of each card, on the GPU if there is one
    python src/publish_sql_adapters.py --scores FOLDER --upload               Publishes, then downloads everything again and compares

The default uses no network. Only --upload writes to Hugging Face, with the login saved by `hf auth login`. This script never accepts,
prints or stores a token. The folder of the scores is only read.
"""
import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gsm8k"))                # publish_adapters has the checks that both scripts use.
from publish_adapters import CARD, CONFIG, HUB_FILES, LICENSE, OWNER, TOKEN_VARIABLES, WEIGHTS, check, check_private, check_weights, sha256

CARDS = ROOT / "model_cards"
BASE = "Qwen/Qwen3.5-2B-Base"
BASE_REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
BASE_LICENSE = "LICENSE-BASE-MODEL"
# Name in the repository -> file in model_cards. The adapters have the license of Spider, the base model has Apache 2.0.
LICENSES = {LICENSE: "LICENSE-CC-BY-SA-4.0", BASE_LICENSE: "LICENSE"}
SEEDS = (201, 202, 203, 204, 205)                      # The first planned seed is in the root, whatever its score is.
# Hash of the config as saved by training, the same for both arms of a seed. lock.json has only the hashes of the weights.
CONFIG_SHA256 = {
    201: "9c199ec67aaa87e675b54ea1adfbd45d38e1c86d7a2fe77a64e684c4f817a427",
    202: "f26c8e4d1cd8f6e56f048dfc09521ac7eb052f227a71cd97827703a0661d3b0a",
    203: "9c199ec67aaa87e675b54ea1adfbd45d38e1c86d7a2fe77a64e684c4f817a427",
    204: "f26c8e4d1cd8f6e56f048dfc09521ac7eb052f227a71cd97827703a0661d3b0a",
    205: "310999f5b1948d873f6830c27974c1c0ed39e780141e57ee9604da60f485e3f0",
}


@dataclass(frozen=True)
class Release:
    name: str
    arm: str                                           # As in sql_main_plan.json.

    @property
    def repo_id(self):
        return f"{OWNER}/{self.name}"

    @property
    def card(self):
        return CARDS / f"{self.name}.md"


RELEASES = {"grpo": Release("Qwen3.5-2B-Base-Spider-SQL-GRPO-LoRA", "grpo"),
            "sft": Release("Qwen3.5-2B-Base-Spider-SQL-SFT-LoRA", "same")}


def place(seed):
    """Folder of a seed in the repository, as the start of a path."""
    return "" if seed == SEEDS[0] else f"seed-{seed}/"


ALLOWLIST = (CARD, *LICENSES, *(place(seed) + name for seed in SEEDS for name in (CONFIG, WEIGHTS)))


def public_config(raw):
    """Name the public base model and its commit instead of a local folder. Nothing else changes."""
    text = raw.decode("utf-8")
    for pattern, new in ((r'"base_model_name_or_path": "[^"]*"', f'"base_model_name_or_path": "{BASE}"'),
                         (r'"revision": null', f'"revision": "{BASE_REVISION}"')):
        text, count = re.subn(pattern, new, text)
        check(count == 1, f"Expected exactly one {pattern} in {CONFIG}")
    return text


def files_in(folder):
    return {p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if not p.is_dir()}


def check_folder(folder):
    found = files_in(folder)
    check(found == set(ALLOWLIST), f"{folder} must contain exactly the allowlist. Different: {sorted(found ^ set(ALLOWLIST))}")


def stage(release, scores, output):
    """Write the allowlisted files to output/<name>. Return the folder and the size and hash of each file."""
    scores, folder = Path(scores), Path(output) / release.name
    locked = json.loads((scores / "lock.json").read_bytes())["adapters"]
    # Git may check text files out with CRLF. read_text() gives LF, so the hashes do not depend on the machine.
    texts = {CARD: release.card.read_text(encoding="utf-8")}
    texts.update({name: (CARDS / source).read_text(encoding="utf-8") for name, source in LICENSES.items()})
    weights = {}
    for seed in SEEDS:
        run = f"s{seed}-{release.arm}"
        source = scores / "adapters" / run
        check(sha256(source / WEIGHTS) == locked[run], f"{run}: the weights do not match lock.json")
        check(sha256(source / CONFIG) == CONFIG_SHA256[seed], f"{run}: the config does not match the recorded hash")
        check(locked[run] in texts[CARD], f"{run}: the card does not have the hash of the weights")
        texts[place(seed) + CONFIG] = public_config((source / CONFIG).read_bytes())
        weights[place(seed) + WEIGHTS] = source / WEIGHTS, locked[run]
    for name, text in texts.items():
        check_private(name, text)
    if folder.exists():
        check(files_in(folder) <= set(ALLOWLIST), f"{folder} contains files outside the allowlist: {sorted(files_in(folder) - set(ALLOWLIST))}")
    for name in ALLOWLIST:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if name in texts:
            (folder / name).write_bytes(texts[name].encode("utf-8"))
        else:
            shutil.copyfile(weights[name][0], folder / name)
    check_folder(folder)
    files = {name: dict(size=(folder / name).stat().st_size, sha256=sha256(folder / name)) for name in ALLOWLIST}
    for name, (_, expected) in weights.items():
        check(files[name]["sha256"] == expected, f"{name} changed while it was copied")
        check_weights(folder / name)
    return folder, files


def card_code(text):
    """The two Python blocks of a card: the tool with its loop, and the part that loads the model and asks."""
    blocks = re.findall(r"^```python\n(.*?)^```$", text, re.S | re.M)
    check(len(blocks) == 2, "A card must have two Python blocks")
    return blocks


def try_card(folder, base, database, question, seed):
    """Run the code of the prepared card for one seed. Only the places of the files, the database and the question are replaced."""
    import torch
    tool, use = card_code((Path(folder) / CARD).read_text(encoding="utf-8"))
    values = dict(BASE=str(base), ADAPTER=str(folder), SUBFOLDER=place(seed).rstrip("/") or None, DATABASE=str(database), QUESTION=question)
    for name, value in values.items():
        use, count = re.subn(rf"^{name} = .*$", lambda _: f"{name} = {value!r}", use, flags=re.M)
        check(count == 1, f"The card must set {name} once")
    space = {"__name__": "card"}
    exec(compile(tool + "\n" + use, f"card of {Path(folder).name}", "exec"), space)
    answer = space["answer"]
    space.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answer


def upload(staged):
    """Publish the prepared files. Return the commit of each repository."""
    found = [name for name in TOKEN_VARIABLES if os.environ.get(name)]
    check(not found, f"Unset {', '.join(found)}. Uploads use only the login saved by `hf auth login`")
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    check(api.whoami()["name"] == OWNER, f"The saved Hugging Face login is not {OWNER}")
    # Check every repository before changing any of them.
    for release, folder, files in staged:
        check_folder(folder)
        check(all(sha256(folder / name) == files[name]["sha256"] for name in ALLOWLIST), "Prepared files changed")
        if api.repo_exists(release.repo_id):
            extra = set(api.list_repo_files(release.repo_id)) - set(ALLOWLIST) - HUB_FILES
            check(not extra, f"{release.repo_id} already contains other files: {sorted(extra)}")
    commits = {}
    for release, folder, _ in staged:
        api.create_repo(release.repo_id, repo_type="model", private=False, exist_ok=True)
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name)) for name in ALLOWLIST]
        commits[release.repo_id] = api.create_commit(release.repo_id, operations, commit_message="Publish LoRA adapters and model card").oid
        print(f"Uploaded {release.repo_id} at commit {commits[release.repo_id]}", flush=True)
    return commits


def verify(release, files, revision=None):
    """Download the public repository without a login and compare every hash."""
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory(prefix="hf-verify-", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary) / release.name
        snapshot_download(release.repo_id, revision=revision, local_dir=folder, token=False)
        found = {name for name in files_in(folder) if not name.startswith(".cache/")} - HUB_FILES
        check(found == set(ALLOWLIST), f"{release.repo_id} contains {sorted(found)}")
        for name in ALLOWLIST:
            check(sha256(folder / name) == files[name]["sha256"], f"{release.repo_id}/{name}: hash mismatch")
    print(f"Verified {release.repo_id}: {len(ALLOWLIST)} hashes match", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True, help="Folder with lock.json, adapters/ and models/base")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "results/hf-release")
    parser.add_argument("--only", choices=RELEASES, help="Handle one repository instead of both")
    parser.add_argument("--try-card", nargs=2, metavar=("DATABASE", "QUESTION"),
                        help="Load the root and one subfolder of each prepared folder with the code of its card, and answer the question")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--upload", action="store_true", help="Publish to Hugging Face, then download and compare")
    action.add_argument("--verify", action="store_true", help="Only download and compare what is already published")
    return parser


def main(argv=None):
    args, staged = build_parser().parse_args(argv), []
    for release in [RELEASES[args.only]] if args.only else RELEASES.values():
        folder, files = stage(release, args.scores, args.stage_dir)
        staged.append((release, folder, files))
        print(f"\n{release.repo_id}")
        for name, info in files.items():
            print(f"  {name:<42} {info['size']:>12,} bytes  sha256 {info['sha256']}")
        print(f"  {'total':<42} {sum(f['size'] for f in files.values()):>12,} bytes", flush=True)
    if args.try_card:
        for release, folder, _ in staged:
            for seed in SEEDS[:2]:
                print(f"\n{release.name}, {place(seed) or 'root'}", flush=True)
                check(try_card(folder, args.scores / "models/base", *args.try_card, seed)["status"] == "finished", "The episode did not finish")
    if args.upload:
        commits = upload(staged)
        for release, _, files in staged:
            verify(release, files, commits[release.repo_id])
    elif args.verify:
        for release, _, files in staged:
            verify(release, files)
    else:
        print("\nDry run: nothing was uploaded. Pass --upload to publish these files.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        sys.exit(f"Stopped: {error}")

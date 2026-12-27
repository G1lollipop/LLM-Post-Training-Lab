"""Stage, check and publish the two selected LoRA adapters on Hugging Face.

The default is a dry run: it stages the allowlisted files, checks them and lists what would be
uploaded, without network access. Only --upload writes to Hugging Face. It uses the login saved by
`hf auth login`. This script never accepts, prints or stores a token.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OWNER = "G1lollipop"
BASE = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LOCAL_BASE = ".models/Qwen3.5-0.8B"
WEIGHTS, CONFIG, CARD, LICENSE = "adapter_model.safetensors", "adapter_config.json", "README.md", "LICENSE"
ALLOWLIST = (CARD, LICENSE, CONFIG, WEIGHTS)
# Hugging Face adds this file when it creates a repository.
HUB_FILES = {".gitattributes"}
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_ID_TOKEN")
# The recorded configs point at a local folder. These are the only edits made to a published file.
CONFIG_EDITS = (
    (f'"base_model_name_or_path": "{LOCAL_BASE}"', f'"base_model_name_or_path": "{BASE}"'),
    ('"revision": null', f'"revision": "{BASE_REVISION}"'),
)
PRIVATE = {
    "local path": re.compile(r"\b[A-Za-z]:[\\/]|\\\\|/(?:home|Users|mnt|root|tmp)/|(?<!\w)\.(?:models|data|venv)\b"),
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
    "token": re.compile(r"\b(?:hf|ghp|gho|github_pat|sk)[_-][A-Za-z0-9_-]{16,}|\bAKIA[A-Z0-9]{16}\b|PRIVATE KEY"),
}


@dataclass(frozen=True)
class Release:
    name: str
    adapter: str
    record: tuple
    # Hash of the config as saved by training, before CONFIG_EDITS. The SFT hash is also in
    # night_results.json. The GRPO hash was first recorded here.
    config_sha256: str

    @property
    def repo_id(self):
        return f"{OWNER}/{self.name}"

    @property
    def card(self):
        return ROOT / "model_cards" / f"{self.name}.md"


RELEASES = {
    "sft": Release("Qwen3.5-0.8B-GSM8K-SFT-LoRA", "results/sft/3000",
                   ("night_results.json", "sft", "3000", 0),
                   "2b3a69cad0e0821a0d125433d37aa88a42ab7e044bc5056e16d640235db6df06"),
    "grpo": Release("Qwen3.5-0.8B-GSM8K-GRPO-LoRA", "results/overnight/20261218T0610Z/control/step-64",
                    ("night_results.json", "checkpoints", "control-64"),
                    "7f47c693e98b52ac361670dfe52895ac271b0091671e3938114b711cb0565f31"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recorded_weights(release):
    """Look up the adapter hash in the committed result files."""
    name, *keys = release.record
    value = json.loads((ROOT / "reports" / name).read_bytes())
    for key in keys:
        value = value[key]
    return value


def public_config(text):
    for old, new in CONFIG_EDITS:
        check(text.count(old) == 1, f"Expected exactly one {old} in {CONFIG}")
        text = text.replace(old, new)
    return text


def check_private(name, text):
    for kind, pattern in PRIVATE.items():
        check(not pattern.search(text), f"{name} contains a {kind}")


def check_weights(path):
    """Allow only LoRA tensors and the default metadata in the published weights."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        names, metadata = list(f.keys()), f.metadata()
    check(metadata == {"format": "pt"}, "Unexpected metadata in the adapter weights")
    check(names and all(re.fullmatch(r"base_model\.model\.[\w.]+\.lora_[AB]\.weight", n) for n in names),
          "Expected only LoRA tensors")


def check_folder(folder):
    names = {p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if not p.is_dir()}
    check(names == set(ALLOWLIST), f"{folder} must contain exactly {ALLOWLIST}, found {sorted(names)}")


def stage(release, source, output):
    """Write the allowlisted files to output/<name> and return their sizes and hashes."""
    adapter = Path(source) / release.adapter
    expected = recorded_weights(release)
    weights = (adapter / WEIGHTS).read_bytes()
    config = (adapter / CONFIG).read_bytes()
    check(hashlib.sha256(weights).hexdigest() == expected, f"{release.name}: weights do not match the recorded hash")
    check(hashlib.sha256(config).hexdigest() == release.config_sha256,
          f"{release.name}: config does not match the recorded hash")
    # Git may check text files out with CRLF. Publish LF so the hashes do not depend on the machine.
    texts = {CARD: release.card.read_text(encoding="utf-8"),
             LICENSE: (ROOT / "model_cards" / LICENSE).read_text(encoding="utf-8"),
             CONFIG: public_config(config.decode("utf-8"))}
    for name, text in texts.items():
        check_private(name, text)
    folder = Path(output) / release.name
    folder.mkdir(parents=True, exist_ok=True)
    extra = {p.name for p in folder.iterdir()} - set(ALLOWLIST)
    check(not extra, f"{folder} contains files outside the allowlist: {sorted(extra)}")
    for name, text in texts.items():
        (folder / name).write_bytes(text.encode("utf-8"))
    (folder / WEIGHTS).write_bytes(weights)
    check_folder(folder)
    check_weights(folder / WEIGHTS)
    files = {name: dict(size=(folder / name).stat().st_size, sha256=sha256(folder / name)) for name in ALLOWLIST}
    check(files[WEIGHTS]["sha256"] == expected, "Staged weights changed")
    return folder, files


def load_check(folder, base):
    """Load the adapter on the pinned base model on the CPU and confirm that it takes effect."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    pinned = json.loads((ROOT / "reports/sft_results.json").read_bytes())["base_weights"]
    for name, digest in pinned.items():
        check(sha256(Path(base) / name) == digest, "Base model does not match the pinned weights")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True,
                                                 use_kernels=False, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(folder), local_files_only=True).eval()
    check({p.device.type for p in model.parameters()} == {"cpu"}, "Expected a CPU load")
    saved = load_file(Path(folder) / WEIGHTS)
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    check(saved.keys() == loaded.keys()
          and all(torch.equal(saved[k], loaded[k].to(saved[k].dtype)) for k in saved),
          "Loaded adapter tensors differ from the file")
    ids = torch.arange(100, 116)[None]
    with torch.inference_mode():
        adapted = model(input_ids=ids).logits
        with model.disable_adapter():
            original = model(input_ids=ids).logits
    check(adapted.isfinite().all().item() and not torch.equal(adapted, original), "Adapter has no effect")
    return len(saved)


def upload(staged):
    """Publish the staged files. Return the commit of each repository."""
    found = [name for name in TOKEN_VARIABLES if os.environ.get(name)]
    check(not found, f"Unset {', '.join(found)}. Uploads use only the login saved by `hf auth login`")
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    check(api.whoami()["name"] == OWNER, f"The saved Hugging Face login is not {OWNER}")
    # Check every repository before changing any of them.
    for release, folder, files in staged:
        check_folder(folder)
        check(all(sha256(folder / name) == files[name]["sha256"] for name in ALLOWLIST), "Staged files changed")
        if api.repo_exists(release.repo_id):
            extra = set(api.list_repo_files(release.repo_id)) - set(ALLOWLIST) - HUB_FILES
            check(not extra, f"{release.repo_id} already contains other files: {sorted(extra)}")
    commits = {}
    for release, folder, _ in staged:
        api.create_repo(release.repo_id, repo_type="model", private=False, exist_ok=True)
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(folder / name)) for name in ALLOWLIST]
        info = api.create_commit(release.repo_id, operations, commit_message="Publish LoRA adapter and model card")
        commits[release.repo_id] = info.oid
        print(f"Uploaded {release.repo_id} at commit {info.oid}", flush=True)
    return commits


def verify(release, files, base, revision=None):
    """Download the public repository without a login, then compare hashes and load it."""
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory(prefix="hf-verify-", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary) / release.name
        snapshot_download(release.repo_id, revision=revision, local_dir=folder, token=False)
        found = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        found = {name for name in found if not name.startswith(".cache/")} - HUB_FILES
        check(found == set(ALLOWLIST), f"{release.repo_id} contains {sorted(found)}")
        for name in ALLOWLIST:
            check(sha256(folder / name) == files[name]["sha256"], f"{release.repo_id}/{name}: hash mismatch")
        count = load_check(folder, base)
    print(f"Verified {release.repo_id}: 4 hashes match, {count} tensors loaded on the CPU", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT, help="Checkout that holds results/ and .models/")
    parser.add_argument("--stage-dir", type=Path, default=ROOT / "results/hf-release")
    parser.add_argument("--only", choices=RELEASES, help="Handle one adapter instead of both")
    parser.add_argument("--load", action="store_true", help="Also load the staged adapters on the CPU")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--upload", action="store_true",
                        help="Publish to Hugging Face. Includes the load check before and the download check after")
    action.add_argument("--verify", action="store_true", help="Only download and check repositories already published")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    base = args.source / LOCAL_BASE
    staged = []
    for release in [RELEASES[args.only]] if args.only else RELEASES.values():
        folder, files = stage(release, args.source, args.stage_dir)
        staged.append((release, folder, files))
        print(f"\n{release.repo_id}")
        for name, info in files.items():
            print(f"  {name:<26} {info['size']:>12,} bytes  sha256 {info['sha256']}")
        print(f"  {'total':<26} {sum(f['size'] for f in files.values()):>12,} bytes", flush=True)
    if args.load or args.upload:
        for release, folder, _ in staged:
            print(f"\n{release.name}: {load_check(folder, base)} tensors loaded on the CPU", flush=True)
    if args.upload:
        commits = upload(staged)
        for release, _, files in staged:
            verify(release, files, base, commits[release.repo_id])
    elif args.verify:
        for release, _, files in staged:
            verify(release, files, base)
    else:
        print("\nDry run: nothing was uploaded. Pass --upload to publish these files.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        sys.exit(f"Stopped: {error}")

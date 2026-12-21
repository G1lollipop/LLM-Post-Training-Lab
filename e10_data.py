"""E10 inputs: the E8 training order, a fresh evaluation set, and checksum verification."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from evaluate_gsm8k import _atomic_json, _question_hash, load_training_examples, select_dev_holdout
from train_gsm8k import training_pool

HERE = Path(__file__).resolve().parent
PLAN = HERE / "e10_plan.json"
IDS = HERE / "e10_ids.json"
SOURCES = ("e10_data", "e10_train", "e10_eval", "e10_job", "e10_stats", "night_worker", "train_grpo",
           "train_gsm8k", "preference_data", "evaluate_gsm8k", "gsm8k_metrics", "fetch_gsm8k")

SELECTION_SEED = 42
SFT_ROWS = 3000          # Seen by SFT-3000.
CANDIDATE_ROWS = 3128    # Plus the 128 questions used to sample and train in E2-E6.
TRAIN_ROWS = 1024        # E8 question selection.
FRESH_ROWS = 2048
SIMILARITY = 0.5         # Word-trigram Jaccard at or above this counts as a near-duplicate.


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order_hash(ids):
    """Same digest as order_sha256 in night_results.json."""
    return hashlib.sha256("".join(ids).encode()).hexdigest()


def source_hashes():
    # Normalize line endings, so a Windows checkout and a Linux container agree.
    return {name: hashlib.sha256((HERE / f"{name}.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in SOURCES}


def plan_hash():
    return hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze(path, value):
    """Write a record once. A later attempt must reproduce it exactly."""
    value = json.loads(json.dumps(value))
    if path.exists():
        check(read(path) == value, f"{path.name} differs from the earlier attempt. Use a new output directory")
    else:
        _atomic_json(path, value)


def environment():
    """Hardware and software that must match across every job in the comparison."""
    from importlib.metadata import version
    import platform
    import torch
    cuda = torch.cuda.is_available()
    return dict(gpu=torch.cuda.get_device_name() if cuda else "cpu",
                gpu_memory=torch.cuda.get_device_properties(0).total_memory if cuda else 0,
                cuda=torch.version.cuda, python=platform.python_version(), system=platform.system(),
                versions={p: version(p) for p in ("torch", "transformers", "peft", "accelerate",
                                                  "tokenizers", "safetensors", "numpy")},
                sources=source_hashes())


def trigrams(question):
    words = re.findall(r"[a-z]+", question.lower())
    return frozenset(zip(words, words[1:], words[2:]))


def near_duplicates(candidates, used, threshold=SIMILARITY):
    """Candidate questions that closely reword a used question. Numbers are ignored."""
    used = [trigrams(q) for q in used]
    index = {}
    for i, grams in enumerate(used):
        for gram in grams:
            index.setdefault(gram, []).append(i)
    found = set()
    for question in candidates:
        grams, shared = trigrams(question), {}
        for gram in grams:
            for i in index.get(gram, ()):
                shared[i] = shared.get(i, 0) + 1
        if any(n / (len(grams) + len(used[i]) - n) >= threshold for i, n in shared.items()):
            found.add(question)
    return found


def split(examples, *, candidates=CANDIDATE_ROWS, train=TRAIN_ROWS, fresh=FRESH_ROWS):
    """Return the E8 training selection, the development questions and the fresh set, in order."""
    dev = select_dev_holdout(examples)
    pool = training_pool(examples)
    selection = random.Random(SELECTION_SEED).sample(pool[candidates:], train)
    seen = pool[:candidates]
    taken = {r["question"] for r in seen + selection}
    unused = [r for r in pool if r["question"] not in taken]
    close = near_duplicates([r["question"] for r in unused],
                            [r["question"] for r in seen + selection + dev])
    ordered = sorted((r for r in unused if r["question"] not in close),
                     key=lambda r: _question_hash("e10:42:" + r["question"]))
    check(len(ordered) >= fresh, "Not enough unused questions")
    return dict(seen=seen, train=selection, dev=dev, fresh=ordered[:fresh],
                reserve=ordered[fresh:], near_duplicates=len(close))


def identifiers(parts):
    return {k: [_question_hash(r["question"]) for r in parts[k]] for k in ("seen", "train", "dev", "fresh")}


def load(dataset):
    """Rebuild every set from the pinned train file and match it against the committed IDs."""
    examples, digest = load_training_examples(Path(dataset))
    parts = split(examples)
    ids, expected = identifiers(parts), read(PLAN)["data"]
    check(ids == read(IDS), "Question IDs differ from e10_ids.json")
    check(digest == expected["dataset_sha256"], "Dataset mismatch")
    check({k: order_hash(v) for k, v in ids.items()} == expected["order_sha256"], "Question order mismatch")
    return parts


def verify_model(model, adapter):
    """Check the base model files and SFT-3000 against the hashes in the plan."""
    expected = read(PLAN)["model"]
    for name, sha in expected["files"].items():
        check(checksum(Path(model) / name) == sha, f"Base model mismatch: {name}")
    for name, sha in expected["sft_files"].items():
        check(checksum(Path(adapter) / name) == sha, f"SFT-3000 mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".data/gsm8k/train.jsonl"))
    parser.add_argument("--write-ids", type=Path, help="Write the ordered IDs to a new file")
    args = parser.parse_args()
    if args.write_ids:
        parts = split(load_training_examples(args.dataset)[0])
        with args.write_ids.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(identifiers(parts), stream, indent=0)
            stream.write("\n")
    else:
        parts = load(args.dataset)
    print({k: len(v) if isinstance(v, list) else v for k, v in parts.items()})
    print({k: order_hash(v) for k, v in identifiers(parts).items()})


if __name__ == "__main__":
    main()

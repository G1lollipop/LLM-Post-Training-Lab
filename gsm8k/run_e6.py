"""E6: compare three prompt selection policies under a matched online GRPO budget."""
import argparse
import json
from pathlib import Path
from random import Random
import subprocess
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL, _atomic_json, _prepare_output, _question_hash
from gsm8k_metrics import parse_gold
from preference_data import GROUP, ROOT as DPO, SEED, source
from replay_sampling import BUDGET, ordered_questions
from train_dpo import read_pairs
from train_grpo import outcome, train

ROOT = Path("results/e6")
ARMS = ("random", "history", "explore")
N = BUDGET // GROUP


def selection(history, seed=SEED):
    if len(history) < N or any(not 0 <= k <= GROUP for k in history):
        raise ValueError("Invalid prompt history")
    rng = Random(seed)
    order = rng.sample(range(len(history)), len(history))
    reserve = N // 4
    chosen = dict(random=order[:N],
                  history=ordered_questions(order, history)[:N],
                  explore=order[:reserve] + ordered_questions(order[reserve:], history)[:N-reserve])
    # Avoid a difficulty curriculum or a separate exploration-only first step.
    training_order = rng.sample(range(len(history)), len(history))
    return {arm: [i for i in training_order if i in indices] for arm, indices in chosen.items()}


def plan():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    folder = DPO / "samples"
    _, _, stats = read_pairs(folder, tok)
    rows, sha, digest = source()
    records = [json.loads(line) for f in sorted(folder.glob("batch-*.jsonl"))
               for line in f.read_bytes().splitlines()]
    history = [sum(outcome(c["text"], c["eos"], parse_gold(r["answer"])) == "correct"
                   for c in rec["candidates"]) for r, rec in zip(rows, records, strict=True)]
    return dict(seed=SEED, sft_sha256=sha, dataset_sha256=digest,
                e2_manifest=stats["sample_summary_sha256"], history=history,
                ordered_pool=[_question_hash(r["question"]) for r in rows],
                arms=selection(history))


def run(root):
    _prepare_output(root)
    manifest = plan()
    _atomic_json(root / "plan.json", manifest)
    for arm in ARMS:
        print("Training", arm, flush=True)
        subprocess.run([sys.executable, __file__, "--root", str(root), "--train-arm", arm], check=True)
    for offset, size in [(64, 192), (0, 64)]:
        for arm in ARMS:
            folder = root / arm
            print("Evaluating", arm, size, flush=True)
            subprocess.run([sys.executable, str(SRC / "evaluate_gsm8k.py"), "--adapter", str(folder / "adapter"),
                            "--batch-size", "32", "--prompt-version", "v3", "--max-new-tokens", "384",
                            "--offset", str(offset), "--limit", str(size),
                            "--output", str(folder / f"eval{size}")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--train-arm", choices=ARMS)
    args = parser.parse_args()
    if args.train_arm:
        manifest = json.loads((args.root / "plan.json").read_bytes())
        if manifest != plan():
            raise ValueError("Selection plan changed")
        train(args.root / args.train_arm, indices=manifest["arms"][args.train_arm])
    else:
        run(args.root)

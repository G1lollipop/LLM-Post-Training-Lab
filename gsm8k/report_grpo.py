"""Re-score saved online rollouts and compare GRPO, DPO and SFT on identical prompts."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL, _question_hash, load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from gsm8k_metrics import parse_gold
from preference_data import BATCH, CAP, COUNT, GROUP, ROOT as DPO, checksum, source
from report_sft import compare, read_run
from report_validation import exact_mcnemar
from train_dpo import read_pairs
from train_grpo import ROOT, outcome


def load(path):
    return json.loads(path.read_bytes())


def audit_rollouts(root, progress, tok, pair_ids=None, *, indices=None):
    rows, sft_sha, digest = source()
    if indices is not None:
        rows = [rows[i] for i in indices]
    count = len(rows)
    settings = progress["settings"]
    steps = progress["steps"]
    if (settings != load(root / "settings.json") or settings["sft_sha256"] != sft_sha
            or settings["dataset_sha256"] != digest or settings["group_size"] != GROUP
            or settings["prompts_per_step"] != BATCH or settings["max_new_tokens"] != CAP
            or progress["examples"] != count or len(steps) * BATCH != count
            or steps != load(root / "metrics.json")["steps"]):
        raise ValueError("Training provenance mismatch")
    distribution, outcomes = Counter(), Counter()
    active = set()
    for index, step in enumerate(steps):
        start = index * BATCH
        path = root / f"rollout-{start:03d}.jsonl"
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        if (checksum(path) != step["rollout_sha256"] or len(records) != BATCH
                or step["step"] != index+1):
            raise ValueError("Missing or changed rollout")
        tokens = successes = zero = 0
        for row, record in zip(rows[start:start+BATCH], records):
            key = _question_hash(row["question"])
            if record["question_sha256"] != key or len(record["samples"]) != GROUP:
                raise ValueError("Unexpected question or group size")
            earned = 0
            for item in record["samples"]:
                ids = item["ids"]
                ended = ids[-1] == tok.eos_token_id
                text = tok.decode(ids, skip_special_tokens=True).strip()
                status = outcome(text, ended, parse_gold(row["answer"]))
                if (len(ids) > CAP or (not ended and len(ids) != CAP) or tok.eos_token_id in ids[:-1]
                        or text != item["text"] or status != item["status"]
                        or item["reward"] != int(status == "correct")):
                    raise ValueError("Rollout or reward mismatch")
                tokens += len(ids)
                earned += item["reward"]
                outcomes[status] += 1
            successes += earned
            distribution[earned] += 1
            if 0 < earned < GROUP:
                active.add(key)
            else:
                zero += 1
        if (step["tokens"] != tokens or step["zero_groups"] != zero
                or step["reward"] != successes / (GROUP * BATCH)
                or not all(math.isfinite(step[k]) for k in ("grad_norm", "kl", "entropy"))
                or step["kl"] < -1e-5 or step["entropy"] < 0
                or (zero < BATCH and step["grad_norm"] <= 0)):
            raise ValueError("Inconsistent step metrics")
    total = sum(s["tokens"] for s in steps)
    overlap = {} if pair_ids is None else dict(dpo_pairs=len(pair_ids),
                                               shared_active_questions=len(active.intersection(pair_ids)))
    return dict(outcomes=dict(outcomes), groups_by_correct_count={str(i):distribution[i] for i in range(GROUP+1)},
                mean_reward=outcomes["correct"] / (count * GROUP), zero_variance_rate=1-len(active)/count,
                mixed_groups=len(active), **overlap,
                generated_tokens=total, mean_length=total/(count*GROUP),
                rollout_seconds=sum(s["rollout_s"] for s in steps),
                update_seconds=sum(s["update_s"] for s in steps),
                mean_entropy=sum(s["entropy"]*s["tokens"] for s in steps)/total,
                mean_kl=sum(s["kl"]*s["tokens"] for s in steps)/total)


def paired(a, b):
    counts = compare(a[0], b[0], a[1], b[1])
    counts["exact_mcnemar_p"] = exact_mcnemar(counts["before_only"], counts["after_only"])
    return counts


def report(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    _, pair_ids, sampling = read_pairs(DPO / "samples", tok)
    progress = load(root / "adapter/progress.json")
    dpo = load(DPO / "adapter/progress.json")
    if dpo["sampling"] != sampling:
        raise ValueError("DPO sampling metadata mismatch")
    for folder, record in ((DPO, dpo), (root, progress)):
        if record["adapter_sha256"] != checksum(folder / "adapter/adapter_model.safetensors"):
            raise ValueError("Adapter checksum mismatch")
    training = audit_rollouts(root, progress, tok, pair_ids)
    dev = select_dev_holdout(load_training_examples(DESTINATION)[0])
    scores = {}
    for offset, size, baseline in [(0, 64, "results/sft/eval-3000"), (64, 192, "results/validation/3000")]:
        s, d, g = [read_run(folder, dev, offset=offset, limit=size)
                   for folder in (Path(baseline), DPO / f"eval{size}", root / f"eval{size}")]
        sha = progress["settings"]["sft_sha256"]
        if s[0]["model"]["adapter"]["sha256"] != sha:
            raise ValueError("Unexpected SFT baseline")
        for run, record in ((d, dpo), (g, progress)):
            adapter = run[0]["model"]["adapter"]
            if adapter["reference_sha256"] != sha or adapter["sha256"] != record["adapter_sha256"]:
                raise ValueError("Wrong evaluation adapter")
        scores[str(size)] = dict(offset=offset, sft=s[2], dpo=d[2], grpo=g[2],
                                 sft_to_grpo=paired(s, g), dpo_to_grpo=paired(d, g))
    return dict(run=progress, training=training, development=scores, base_weights=s[0]["model"]["weights_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(report(args.root), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(content, file=stream)
    else:
        print(content)

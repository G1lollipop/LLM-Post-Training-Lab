"""Audit E6 selections, fresh online training signals and paired development scores."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL, load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from preference_data import checksum
from report_grpo import audit_rollouts, load, paired
from report_sft import read_run
from run_e6 import ARMS, N, ROOT, plan
from train_grpo import BATCH, GROUP


def training_report(root, manifest, tok):
    if manifest != load(root / "plan.json"):
        raise ValueError("E2 ranking or E6 training selection changed")
    arms = {}
    settings = None
    for arm in ARMS:
        directory = root / arm
        record = load(directory / "adapter/progress.json")
        if settings is None:
            settings = record["settings"]
        steps = record["steps"]
        if (record["settings"] != settings or record["method"] != "grpo"
                or len(steps) != N // BATCH or any(step["grad_norm"] <= 0 for step in steps)
                or abs(steps[0]["kl"]) > 1e-5
                or checksum(directory / "adapter/adapter_model.safetensors") != record["adapter_sha256"]):
            raise ValueError(f"Invalid or unmatched training run: {arm}")
        indices = manifest["arms"][arm]
        stats = audit_rollouts(directory, record, tok, indices=indices)
        prior = [manifest["history"][i] for i in indices]
        mixed_tokens = prior_zero_mixed = 0
        for start in range(0, N, BATCH):
            lines = (directory / f"rollout-{start:03d}.jsonl").read_bytes().splitlines()
            for i, line in enumerate(lines, start):
                samples = json.loads(line)["samples"]
                if len({s["reward"] for s in samples}) == 2:
                    mixed_tokens += sum(len(s["ids"]) for s in samples)
                    prior_zero_mixed += int(prior[i] == 0)
        arms[arm] = dict(adapter_sha256=record["adapter_sha256"], updates=len(steps),
                         prior_correct_histogram=[prior.count(i) for i in range(GROUP+1)],
                         prior_zero_mixed=prior_zero_mixed, mixed_tokens=mixed_tokens,
                         mixed_per_10k_tokens=10000*stats["mixed_groups"]/stats["generated_tokens"],
                         peak_allocated=record["peak_allocated"], elapsed_s=record["elapsed_s"], **stats)
    overlap = {f"{a}_{b}": len(set(manifest["arms"][a]).intersection(manifest["arms"][b]))
               for a, b in combinations(ARMS, 2)}
    return dict(plan_sha256=checksum(root / "plan.json"), e2_manifest=manifest["e2_manifest"],
                settings=settings, overlap=overlap, arms=arms)


def report(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    training = training_report(root, plan(), tok)
    dev = select_dev_holdout(load_training_examples(DESTINATION)[0])
    scores = {}
    sha = training["settings"]["sft_sha256"]
    for offset, size, baseline in [(64, 192, "results/validation/3000"), (0, 64, "results/sft/eval-3000")]:
        runs = {"sft": read_run(Path(baseline), dev, offset=offset, limit=size)}
        ref = runs["sft"][0]
        if ref["model"]["adapter"]["sha256"] != sha or ref["settings"]["prompt_version"] != "v3":
            raise ValueError("Unexpected baseline")
        for arm in ARMS:
            run = read_run(root / arm / f"eval{size}", dev, offset=offset, limit=size)
            adapter = run[0]["model"]["adapter"]
            if adapter["sha256"] != training["arms"][arm]["adapter_sha256"] or adapter["reference_sha256"] != sha:
                raise ValueError(f"Wrong evaluation checkpoint: {arm}")
            runs[arm] = run
        scores[str(size)] = dict(offset=offset, metrics={k: v[2] for k, v in runs.items()},
                                 paired={f"{a}_to_{b}": paired(runs[a], runs[b])
                                         for a, b in combinations(runs, 2)})
    return dict(training=training, development=scores, base_weights=ref["model"]["weights_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(report(args.root), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(data, file=f)
    else:
        print(data)

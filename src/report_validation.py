"""Verify the three frozen E1 runs on development questions 65 through 256."""
import argparse
import json
from math import comb
from pathlib import Path

from evaluate_gsm8k import load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from report_sft import compare, read_run, report


def exact_mcnemar(gains, losses):
    """Two-sided conditional binomial test on discordant pairs."""
    n = gains + losses
    tail = sum(comb(n, i) for i in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def validation_report(root, training, baseline):
    # Verify the original sweep and its training hashes before using its checkpoints.
    prior = report(training, baseline)
    dev = select_dev_holdout(load_training_examples(DESTINATION)[0])
    expected = dict(prior["evaluation"], offset=64, limit=192)
    adapters = {c["examples"]: c["adapter_sha256"] for c in prior["checkpoints"]}
    runs = {}
    scores = {}
    for size in (0, 3000, 7217):
        summary, rows, metrics = read_run(root / str(size), dev, offset=64, limit=192)
        model = summary["model"]
        if summary["settings"] != expected or model["weights_sha256"] != prior["base_weights"]:
            raise ValueError(f"Changed E0.3 settings or model for {size}")
        adapter = model.get("adapter")
        if size == 0:
            if adapter is not None:
                raise ValueError("Baseline must not use an adapter")
        elif not adapter or adapter["training_examples"] != size or adapter["sha256"] != adapters[size]:
            raise ValueError(f"Checkpoint differs from the original sweep for {size}")
        runs[size] = summary, rows
        scores[str(size)] = dict(metrics=metrics, adapter_sha256=adapters.get(size))

    def paired(left, right):
        ref, before = runs[left]
        current, after = runs[right]
        changes = compare(ref, current, before, after)
        gained, lost = changes["after_only"], changes["before_only"]
        return dict(before=left, after=right, both=changes["both"], neither=changes["neither"],
                    before_only=lost, after_only=gained, delta_pp=100 * (gained - lost) / len(before),
                    exact_mcnemar_p=exact_mcnemar(gained, lost),
                    gains_from_invalid_format=changes["gains_from_invalid_baseline_format"],
                    losses_to_invalid_format=changes["losses_to_invalid_adapter_format"])

    return dict(evaluation=expected, dataset_sha256=prior["training"]["dataset_sha256"],
                base_weights=prior["base_weights"], scores=scores,
                primary=paired(3000, 7217), exploratory=[paired(0, 3000), paired(0, 7217)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/validation"))
    parser.add_argument("--training", type=Path, default=Path("results/sft"))
    parser.add_argument("--baseline", type=Path, default=Path("results/gsm8k-v3"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(validation_report(args.root, args.training, args.baseline), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(data, file=stream)
    else:
        print(data)

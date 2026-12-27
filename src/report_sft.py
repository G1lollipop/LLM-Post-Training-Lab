"""Verify the local E1 sweep and export aggregate evidence without examples."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_gsm8k import paired_counts, score
from evaluate_gsm8k import _question_hash, dev_window, load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from train_gsm8k import SIZES, training_pool


def read_run(directory, holdout, *, offset=0, limit=64):
    summary = json.loads((directory / "summary.json").read_bytes())
    rows = [json.loads(line) for name in summary["prediction_batch_files"]
            for line in (directory / name).read_bytes().splitlines()]
    window = dev_window(holdout, offset, limit)
    metrics = score(rows, window)
    if (summary["status"] != "completed" or len(rows) != limit
            or summary["settings"].get("offset", 0) != offset
            or summary["settings"]["limit"] != limit
            or summary["evaluated_question_hashes"] != [r["question_sha256"] for r in window]
            or [r["index"] for r in rows] != list(range(offset + 1, offset + limit + 1))
            or [r["id"] for r in rows] != [r["id"] for r in window]
            or metrics["strict_correct"] != summary["metrics"]["strict_correct_count"]
            or metrics["strict_parsed"] != summary["metrics"]["strict_parse_count"]
            or metrics["capped"] != summary["metrics"]["capped_count"]):
        raise ValueError(f"Incomplete or inconsistent run in {directory}")
    metrics["generated_tokens"] = sum(row["actual_new_tokens"] for row in rows)
    return summary, rows, metrics


def compare(reference, current, before, after):
    for key in ("dataset", "settings", "evaluated_question_hashes"):
        if reference[key] != current[key]:
            raise ValueError(f"Evaluation mismatch in {key}")
    for key in ("weights_sha256", "config_sha256", "dtype", "attention_implementation"):
        if reference["model"][key] != current["model"][key]:
            raise ValueError(f"Model mismatch in {key}")
    if [r["prompt"] for r in before] != [r["prompt"] for r in after]:
        raise ValueError("Rendered prompts differ")
    counts = paired_counts(before, after)
    # Decompose score changes without dropping malformed answers from the main score.
    counts["gains_from_invalid_baseline_format"] = sum(
        a["strict_prediction"] is None and b["strict_correct"] for a, b in zip(before, after))
    counts["losses_to_invalid_adapter_format"] = sum(
        a["strict_correct"] and b["strict_prediction"] is None for a, b in zip(before, after))
    return counts


def report(root, baseline):
    examples, digest = load_training_examples(DESTINATION)
    dev = select_dev_holdout(examples)
    config = json.loads((root / "training.json").read_bytes())
    expected = [_question_hash(r["question"]) for r in training_pool(examples)]
    if config.pop("ordered_question_hashes") != expected or config["dataset_sha256"] != digest:
        raise ValueError("Training order or dataset mismatch")
    ref, before, baseline_metrics = read_run(baseline, dev)
    if ref["model"].get("adapter") or ref["settings"]["prompt_version"] != "v3" or ref["settings"]["enable_thinking"]:
        raise ValueError("Expected the original E0.3 baseline")
    results = []
    for size in SIZES:
        folder = root / str(size)
        progress = json.loads((folder / "progress.json").read_bytes())
        current, after, metrics = read_run(root / f"eval-{size}", dev)
        adapter = current["model"]["adapter"]
        with (folder / "adapter_model.safetensors").open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if (adapter["training_examples"] != size or progress["examples"] != size
                or adapter["sha256"] != checksum or progress["adapter_sha256"] != checksum):
            raise ValueError(f"Wrong adapter for {size}")
        results.append(dict(examples=size, updates=progress["step"], adapter_sha256=checksum,
                            train_target_tokens=progress["target_tokens"],
                            cumulative_train_seconds=progress["elapsed_s"],
                            cumulative_peak_bytes=progress["peak_allocated"],
                            metrics=metrics, paired_vs_baseline=compare(ref, current, before, after)))
    return dict(training=config, evaluation=ref["settings"], base_weights=ref["model"]["weights_sha256"],
                baseline=baseline_metrics, checkpoints=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/sft"))
    parser.add_argument("--baseline", type=Path, default=Path("results/gsm8k-v3"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(report(args.root, args.baseline), indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(data)
    else:
        print(data)

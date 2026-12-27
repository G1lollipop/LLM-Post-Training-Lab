"""Re-score saved GSM8K continuations without running the model."""

import argparse
import json
from pathlib import Path

from evaluate_gsm8k import dev_window, load_training_examples, select_dev_holdout
from fetch_gsm8k import DESTINATION
from gsm8k_metrics import parse_gold, parse_prediction


def score(rows, holdout):
    if not rows or len(rows) > len(holdout):
        raise ValueError("Invalid number of predictions")
    strict = parsed = period_correct = period_parsed = capped = 0
    for row, example in zip(rows, holdout):
        if row["question_sha256"] != example["question_sha256"] or row["question"] != example["question"]:
            raise ValueError("Unexpected holdout order or question")
        gold = parse_gold(example["answer"])
        text = row["completion"].strip()
        if row.get("unfinished_thinking") and (text or row.get("fallback_prediction") is not None):
            raise ValueError("Unfinished thinking was scored as an answer")
        answer = parse_prediction(text)
        relaxed = parse_prediction(text.removesuffix("."))
        if (answer == gold) != row["strict_correct"]:
            raise ValueError(f"Strict score mismatch for {row['id']}")
        strict += answer == gold
        parsed += answer is not None
        period_correct += relaxed == gold
        period_parsed += relaxed is not None
        capped += row["capped"]
    return dict(count=len(rows), strict_correct=strict, strict_parsed=parsed,
                optional_period_correct=period_correct, optional_period_parsed=period_parsed,
                capped=capped, nonempty_answers=sum(bool(row["completion"].strip()) for row in rows),
                unfinished_thinking=sum(bool(row.get("unfinished_thinking")) for row in rows))


def paired_counts(before, after):
    if [r["question_sha256"] for r in before] != [r["question_sha256"] for r in after]:
        raise ValueError("Paired comparisons require the same ordered questions")
    counts = dict(both=0, before_only=0, after_only=0, neither=0)
    for a, b in zip(before, after):
        if a["strict_correct"]:
            counts["both" if b["strict_correct"] else "before_only"] += 1
        else:
            counts["after_only" if b["strict_correct"] else "neither"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--paired", action="store_true", help="Compare adjacent runs on identical questions")
    parser.add_argument("--limit", type=int, help="Re-score the same leading questions from each run")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    examples, _ = load_training_examples(DESTINATION)
    holdout = select_dev_holdout(examples)
    previous = None
    for directory in args.directories:
        summary = json.loads((directory / "summary.json").read_bytes())
        rows = [json.loads(line) for name in summary["prediction_batch_files"]
                for line in (directory / name).read_bytes().splitlines()]
        if len(rows) != summary["settings"]["limit"]:
            raise ValueError("Incomplete predictions")
        if args.limit is not None:
            if args.limit > len(rows):
                parser.error(f"{directory} has fewer than {args.limit} predictions")
            rows = rows[:args.limit]
        window = dev_window(holdout, summary["settings"].get("offset", 0), len(rows))
        print(directory, json.dumps(score(rows, window)))
        if args.paired and previous is not None:
            print("Paired strict scores", json.dumps(paired_counts(previous, rows)))
        previous = rows


if __name__ == "__main__":
    main()

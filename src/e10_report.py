"""Verify a finished E10 run directory and apply the decision rule from E10_PLAN.md."""
import argparse
import json
from pathlib import Path
import statistics

from e10_data import IDS, PLAN, check, checksum, order_hash, plan_hash, read, source_hashes
from e10_job import job_names
from e10_stats import analyze
from evaluate_gsm8k import _atomic_json
from preference_data import BATCH, GROUP
from report_validation import exact_mcnemar


def load_set(folder, ids, adapter_sha):
    """Read one evaluated set after checking its hashes, order and adapter."""
    settings, summary = read(folder / "settings.json"), read(folder / "summary.json")
    check(summary["settings_sha256"] == checksum(folder / "settings.json")
          and settings["plan_sha256"] == plan_hash() and settings["order_sha256"] == order_hash(ids)
          and settings["adapter_sha256"] == adapter_sha, f"Wrong settings in {folder}")
    rows, seconds, peak = [], 0.0, 0
    for name, sha in sorted(summary["files"].items()):
        check(checksum(folder / name) == sha, f"Changed predictions in {folder}")
        batch = read(folder / name)
        rows += batch["rows"]
        seconds += batch["seconds"]
        peak = max(peak, batch["peak"])
    check([r["question_sha256"] for r in rows] == ids, f"Wrong questions in {folder}")
    check(all(r["valid"] or not r["correct"] for r in rows), "Invalid answer scored as correct")
    return rows, dict(seconds=seconds, peak_bytes=peak)


def describe(rows):
    correct, tokens = sum(r["correct"] for r in rows), sum(r["tokens"] for r in rows)
    return dict(questions=len(rows), correct=correct, accuracy=correct / len(rows),
                valid=sum(r["valid"] for r in rows), capped=sum(r["capped"] for r in rows), tokens=tokens,
                mean_tokens=tokens / len(rows), correct_per_1000_tokens=1000 * correct / tokens)


def compare(reference, rows):
    gains = sum(b["correct"] and not a["correct"] for a, b in zip(reference, rows, strict=True))
    losses = sum(a["correct"] and not b["correct"] for a, b in zip(reference, rows, strict=True))
    return dict(gains=gains, losses=losses, exact_mcnemar_p=exact_mcnemar(gains, losses))


def training(folder, seed, ids):
    """Check one training record and return its cost and sampling statistics."""
    plan = read(PLAN)["training"]
    end = plan["scored_step"]
    progress = read(folder / f"step-{end}" / "progress.json")
    settings, steps = progress["settings"], progress["steps"]
    check(settings == read(folder / "settings.json") and settings["seed"] == seed
          and settings["selection_seed"] == plan["selection_seed"] and settings["order_sha256"] == order_hash(ids)
          and settings["plan_sha256"] == plan_hash() and [s["step"] for s in steps] == list(range(1, end + 1)),
          f"Wrong training record for seed {seed}")
    seen = []
    for step in steps:
        path = folder / f"rollout-{step['step']:03}.jsonl"
        check(checksum(path) == step["sha256"], f"Changed rollout for seed {seed}")
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        check(all(len(r["samples"]) == GROUP for r in records), "Wrong group size")
        seen += [r["question_sha256"] for r in records]
    check(seen == ids[:end * BATCH], f"Seed {seed} did not follow the E8 question order")
    sha = checksum(folder / f"step-{end}" / "adapter_model.safetensors")
    check(sha == progress["adapter_sha256"], "Adapter mismatch")
    return sha, dict(adapter_sha256=sha, updates=sum(s["applied"] for s in steps),
                     tokens=sum(s["tokens"] for s in steps), mixed_groups=sum(s["mixed"] for s in steps),
                     mean_reward=statistics.fmean(s["reward"] for s in steps), final_kl=steps[-1]["kl"],
                     seconds=sum(s["seconds"] for s in steps), peak_bytes=max(s["peak"] for s in steps))


def report(root):
    plan, all_ids = read(PLAN), read(IDS)
    ids = dict(fresh=all_ids["fresh"], dev192=all_ids["dev"][64:], dev64=all_ids["dev"][:64])
    jobs, environments, revisions = {}, [], set()
    missing = [n for n in job_names("full") if not (root / n / "ledger.json").exists()
               or read(root / n / "ledger.json")["attempts"][-1]["state"] != "done"]
    check(not missing, f"No verdict until every planned job is finished. Missing: {', '.join(missing)}")
    for name in job_names("full"):
        folder = root / name
        record = read(folder / "job.json")
        check(record["plan_sha256"] == plan_hash() and record["sources"] == source_hashes(), "Plan or code drift")
        revisions.add(record["revision"])
        ledger = read(folder / "ledger.json")["attempts"]
        jobs[name] = dict(attempts=len(ledger), seconds=sum(a["beat"] - a["start"] for a in ledger))
        sha = plan["model"]["sft_files"]["adapter_model.safetensors"]
        if name != "sft":
            environments.append(read(folder / "train/environment.json"))
            sha, jobs[name]["training"] = training(folder / "train", int(name.split("-")[1]), all_ids["train"])
        environments.append(read(folder / "eval/environment.json"))
        jobs[name]["sets"] = {s: load_set(folder / "eval" / s, order, sha) for s, order in ids.items()}
    check(all(e == environments[0] for e in environments), "Jobs ran on different hardware or software")
    runs = [n for n in jobs if n != "sft"]
    results = {}
    for name in ids:
        reference = jobs["sft"]["sets"][name][0]
        flags = [[r["correct"] for r in jobs[n]["sets"][name][0]] for n in runs]
        results[name] = dict(
            sft=describe(reference),
            runs={n: dict(describe(jobs[n]["sets"][name][0]), **compare(reference, jobs[n]["sets"][name][0]))
                  for n in runs},
            **analyze([r["correct"] for r in reference], flags))
    primary = plan["evaluation"]["primary"]
    for name in results:
        if name != primary:
            results[name].pop("verdict")  # Only the primary set decides.
    for entry in jobs.values():
        entry["sets"] = {k: v[1] for k, v in entry["sets"].items()}
    return dict(plan_sha256=plan_hash(), revisions=sorted(map(str, revisions)), environment=environments[0],
                primary=primary, verdict=results[primary]["verdict"], results=results, jobs=jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Aggregate JSON without questions or completions")
    args = parser.parse_args()
    data = report(args.run)
    if args.output:
        check(not args.output.exists(), "Output exists")
        _atomic_json(args.output, data)
    for name, r in data["results"].items():
        print(f"{name}: SFT-3000 {r['sft']['correct']}/{r['sft']['questions']}, mean change "
              f"{100 * r['delta']:+.2f} pp, 95% interval {100 * r['low']:+.2f} to {100 * r['high']:+.2f}")
        for seed, row in r["runs"].items():
            print(f"  {seed}: {row['correct']} correct, +{row['gains']}/-{row['losses']}, {row['valid']} valid, "
                  f"{row['capped']} capped, {row['mean_tokens']:.1f} tokens per answer")
    print("Verdict on the primary set:", data["verdict"])


if __name__ == "__main__":
    main()

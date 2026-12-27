"""E5: paired, CPU-only sampling replays on the verified E4 pool."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import sys
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL
from gsm8k_metrics import parse_gold
from preference_data import GROUP, ROOT as DPO, SEED, checksum, source
from report_groups import uniform_probability, verified_pool
from sample_groups import ROOT, SIZES
from train_dpo import read_pairs
from train_grpo import outcome

BUDGET = 256
TARGET = 32
REPLAYS = 2000
POLICIES = {
    "fixed2": (2,), "fixed4": (4,), "fixed8": (8,),
    "adaptive": SIZES, "dynamic4": (4,), "history4": (4,), "history4_explore": (4,),
}


def inputs():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    pool, _, settings, _ = verified_pool(ROOT, tok)
    folder = DPO / "samples"
    _, _, prior = read_pairs(folder, tok)
    rows, _, _ = source()
    records = [json.loads(line) for f in sorted(folder.glob("batch-*.jsonl"))
               for line in f.read_bytes().splitlines()]
    # read_pairs checked question order, token IDs, EOS and the E2 manifest.
    history = [sum(outcome(c["text"], c["eos"], parse_gold(row["answer"])) == "correct"
                   for c in record["candidates"]) for row, record in zip(rows, records, strict=True)]
    provenance = dict(e4_manifest=checksum(ROOT / "summary.json"),
                      e2_manifest=prior["sample_summary_sha256"], sft_sha256=settings["sft_sha256"],
                      historical_completions=len(history)*GROUP,
                      historical_tokens=sum(len(c["ids"]) for r in records for c in r["candidates"]),
                      historical_top_p=prior["settings"]["top_p"], replay_top_p=settings["top_p"])
    return pool, history, provenance


def ordered_questions(order, history):
    # Stable sort preserves the common random order within difficulty ties.
    return sorted(order, key=lambda i: abs(2 * history[i] - GROUP))


def consume(samples, stages, remaining):
    """Reveal only the next increment. Stop at the first mixed group or the cap."""
    n = successes = tokens = 0
    for size in stages:
        if size > remaining:
            break
        for reward, length in samples[n:size]:
            successes += reward
            tokens += length
        n = size
        if 0 < successes < n:
            return n, tokens, True
    return n, tokens, False


def replay(policy, pool, order, history, budget=BUDGET, target=TARGET):
    stages = POLICIES[policy]
    if policy == "history4":
        order = ordered_questions(order, history)
    elif policy == "history4_explore":
        # Reserve a uniform quarter before ranking the remaining unseen questions.
        reserve = (budget // 4) // 4
        order = order[:reserve] + ordered_questions(order[reserve:], history)
    used = tokens = mixed = mixed_tokens = questions = mixed_responses = 0
    prior_zero = retained_zero = 0
    for i in order:
        if used + stages[0] > budget:
            break
        n, cost, active = consume(pool[i], stages, budget-used)
        questions += 1
        prior_zero += history[i] == 0
        used += n
        tokens += cost
        if active:
            mixed += 1
            mixed_tokens += cost
            mixed_responses += n
            retained_zero += history[i] == 0
        if policy == "dynamic4" and mixed == target:
            break
    return dict(questions=questions, completions=used, tokens=tokens,
                mixed=mixed, mixed_tokens=mixed_tokens, mixed_completions=mixed_responses,
                hit_target=int(mixed >= target), prior_zero=prior_zero, retained_zero=retained_zero)


def interval(values):
    ordered = sorted(values)
    return [ordered[int(q * len(ordered))] for q in (0.025, 0.975)]


def summarize(runs, fixed):
    means = {key: fmean(row[key] for row in runs) for key in runs[0]}
    deltas = [x["mixed"] - y["mixed"] for x, y in zip(runs, fixed, strict=True)]
    return dict(means=means, mixed_range_95=interval([r["mixed"] for r in runs]),
                paired_mixed_delta_vs_fixed4=fmean(deltas), paired_delta_range_95=interval(deltas),
                mixed_per_10k_tokens=10000 * means["mixed"] / means["tokens"],
                mixed_token_share=means["mixed_tokens"] / means["tokens"],
                prior_zero_share=means["prior_zero"] / means["questions"],
                retained_prior_zero_share=means["retained_zero"] / means["mixed"] if means["mixed"] else None)


def simulate(pool, history, trials=REPLAYS):
    rng = Random(SEED)
    runs = {name: [] for name in POLICIES}
    refill = []
    for _ in range(trials):
        order = rng.sample(range(len(pool)), len(pool))
        shuffled = [rng.sample(row, len(row)) for row in pool]
        for name in POLICIES:
            runs[name].append(replay(name, shuffled, order, history))
        # Separate cost diagnostic: keep replacing uniform groups beyond the common cap.
        refill.append(replay("dynamic4", shuffled, order, history, budget=len(pool)*4))
    success = [r for r in refill if r["hit_target"]]
    return dict(trials=trials, seed=SEED, completion_cap=BUDGET, target=TARGET,
                policies={name: summarize(series, runs["fixed4"]) for name, series in runs.items()},
                refill_to_target=dict(max_completions=len(pool)*4, successes=len(success),
                                      mean_completions_if_reached=fmean(r["completions"] for r in success) if success else None,
                                      mean_tokens_if_reached=fmean(r["tokens"] for r in success) if success else None))


def report():
    pool, history, provenance = inputs()
    data = simulate(pool, history)
    # Analytic check for the policies that draw one fixed-size group per question.
    data["expected_mixed"] = {}
    for g in (2, 4, 8):
        probabilities = [1 - uniform_probability(len(row), sum(r for r, _ in row), g) for row in pool]
        data["expected_mixed"][f"fixed{g}"] = fmean(probabilities) * (BUDGET // g)
    data["history_correct_counts"] = {str(k): v for k, v in sorted(Counter(history).items())}
    data["prior_zero_with_later_success"] = sum(
        prior == 0 and any(reward for reward, _ in row) for prior, row in zip(history, pool, strict=True))
    data["inputs"] = provenance
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    content = json.dumps(report(), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(content, file=stream)
    else:
        print(content)

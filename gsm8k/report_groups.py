"""Audit the E4 pool and compare group sizes without changing sample budgets."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
from random import Random
import sys
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from evaluate_gsm8k import DEFAULT_MODEL, _question_hash
from gsm8k_metrics import parse_gold
from preference_data import CAP, COUNT, SEED, checksum, source
from sample_groups import PROMPTS, ROOT, SIZES, WIDTH
from train_grpo import TEMP, outcome


def uniform_probability(n, k, g):
    """Exact probability of a uniform group drawn without replacement from n samples."""
    if not (0 <= k <= n and 2 <= g <= n):
        raise ValueError("Invalid pool or group size")
    return (comb(k, g) + comb(n-k, g)) / comb(n, g)


def summarize(rows, g):
    """Each row holds (binary reward, token count) pairs for one question."""
    n = len(rows[0])
    if n % g or any(len(row) != n for row in rows):
        raise ValueError("Every question must split evenly into groups")
    groups = len(rows) * n // g
    mixed = active_questions = active_tokens = tokens = all_wrong = all_correct = 0
    rates = []
    for row in rows:
        k = sum(reward for reward, _ in row)
        rates.append(uniform_probability(n, k, g))
        any_mixed = False
        for i in range(0, n, g):
            block = row[i:i+g]
            successes = sum(r for r, _ in block)
            length = sum(t for _, t in block)
            tokens += length
            if successes == 0:
                all_wrong += 1
            elif successes == g:
                all_correct += 1
            else:
                mixed += 1
                active_tokens += length
                any_mixed = True
        active_questions += any_mixed
    zero = fmean(rates)
    return dict(groups=groups, all_zero=all_wrong, all_one=all_correct, mixed=mixed,
                zero_variance_rate=1-mixed/groups, distinct_mixed_questions=active_questions,
                mixed_completions=mixed*g, mixed_tokens=active_tokens, mixed_token_fraction=active_tokens/tokens,
                expected_zero_rate=zero, expected_mixed_groups=groups*(1-zero),
                expected_mixed_unique_at_256=(256//g)*(1-zero))


def paired_intervals(correct_counts, draws=5000):
    """Paired bootstrap of within-question expected zero-rate differences vs G=4."""
    rng = Random(SEED)
    changes = {}
    for g in SIZES:
        if g == 4:
            continue
        diffs = [uniform_probability(WIDTH, k, g)-uniform_probability(WIDTH, k, 4)
                 for k in correct_counts]
        changes[str(g)] = diffs
    samples = {g: [] for g in changes}
    for _ in range(draws):
        indices = rng.choices(range(len(correct_counts)), k=len(correct_counts))
        for g, diffs in changes.items():
            samples[g].append(fmean(diffs[i] for i in indices))
    result = {}
    for g, values in samples.items():
        values.sort()
        result[g] = dict(delta_pp=100*fmean(changes[g]),
                         interval_95_pp=[100*values[int(q*draws)] for q in (0.025, 0.975)])
    return result


def historical(path):
    # Only four samples per E3 question. Do not impute unobserved G=8 or G=16.
    previous = json.loads(path.read_bytes())
    hist = previous["training"]["groups_by_correct_count"]
    if previous["run"]["settings"]["group_size"] != 4 or sum(hist.values()) != COUNT:
        raise ValueError("Expected the E3 G=4 run")
    return dict(report_sha256=checksum(path), groups_by_correct_count=hist,
                expected_zero_rate={str(g): sum(count*uniform_probability(4, int(k), g)
                                    for k, count in hist.items()) / COUNT for g in (2, 4)})


def verify_batch(batch, records, tok):
    if len(batch) != len(records):
        raise ValueError("Missing or extra question")
    for row, record in zip(batch, records):
        if (_question_hash(row["question"]) != record["question_sha256"]
                or len(record["samples"]) != WIDTH):
            raise ValueError("Question order or group size mismatch")
        gold = parse_gold(row["answer"])
        verified = []
        for sample in record["samples"]:
            ids = sample["ids"]
            ended = bool(ids) and ids[-1] == tok.eos_token_id
            if not ids or len(ids) > CAP or (not ended and len(ids) != CAP) or tok.eos_token_id in ids[:-1]:
                raise ValueError("Malformed token sequence")
            text = tok.decode(ids, skip_special_tokens=True).strip()
            status = outcome(text, ended, gold)
            if (text != sample["text"] or status != sample["status"]
                    or int(status == "correct") != sample["reward"]):
                raise ValueError("Reward audit failed")
            verified.append((sample["reward"], len(ids)))
        yield verified


def verified_pool(root, tok):
    rows, sha, digest = source()
    settings = json.loads((root / "settings.json").read_bytes())
    summary = json.loads((root / "summary.json").read_bytes())
    expected = dict(sft_sha256=sha, dataset_sha256=digest, questions=COUNT, samples=WIDTH,
                    prompt_version="v3", thinking=False, prompts_per_batch=PROMPTS,
                    seed=SEED, temperature=TEMP, top_p=1.0, top_k=0, max_new_tokens=CAP)
    if settings != expected or checksum(root / "settings.json") != summary["settings_sha256"]:
        raise ValueError("Sampling configuration mismatch")
    pool, statuses = [], Counter()
    for offset in range(0, COUNT, PROMPTS):
        file = root / f"batch-{offset:03d}.jsonl"
        if checksum(file) != summary["files"][file.name]:
            raise ValueError("Changed rollout batch")
        records = [json.loads(line) for line in file.read_bytes().splitlines()]
        pool.extend(verify_batch(rows[offset:offset+PROMPTS], records, tok))
        statuses.update(c["status"] for record in records for c in record["samples"])
    return pool, statuses, settings, summary


def report(root, previous):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    pool, statuses, settings, summary = verified_pool(root, tok)
    counts = [sum(r for r, _ in row) for row in pool]
    p = sum(counts) / (COUNT * WIDTH)
    return dict(e3=historical(previous), settings=settings,
                sampling={k:v for k,v in summary.items() if k != "files"},
                manifest_sha256=checksum(root / "summary.json"), outcomes=dict(statuses),
                questions_by_correct_count={str(k):counts.count(k) for k in range(WIDTH+1)},
                generated_tokens=sum(t for row in pool for _,t in row), mean_reward=p,
                groups={str(g):summarize(pool,g) for g in SIZES},
                common_p_theory={str(g):p**g+(1-p)**g for g in SIZES},
                paired_zero_rate_vs_g4=paired_intervals(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--previous", type=Path, default=Path("reports/grpo_results.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.dumps(report(args.root, args.previous), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(data, file=stream)
    else:
        print(data)

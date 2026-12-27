"""Score a finished official-test run, apply the rules in OFFICIAL_TEST_PLAN.md, and simulate their power."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path

import numpy as np

from e10_data import IDS, check, checksum, near_duplicates, order_hash, read
from e10_report import compare, describe
from e10_stats import interval, simulate, t_quantile, verdict
from evaluate_gsm8k import _atomic_json, _question_hash, load_training_examples
from gsm8k_metrics import parse_fallback, parse_gold, parse_prediction
from official_test import PLAN, STAGES, TRAIN, plan_hash, questions, sources, unfinished

FIELDS = ("strict", "lenient", "valid", "capped", "tokens")


def gold_value(answer):
    """The strict gold parser, then one fixed fallback. None counts as wrong for every model."""
    try:
        return parse_gold(answer)
    except ValueError:
        text = answer.rsplit("####", 1)[-1].replace(",", "").replace("$", "").strip()
        try:
            value = Decimal(text)
        except InvalidOperation:
            return None
        return value if value.is_finite() else None


def score(text, gold):
    strict, lenient = parse_prediction(text), parse_fallback(text)
    return dict(valid=strict is not None, strict=strict is not None and strict == gold,
                lenient=lenient is not None and lenient == gold)


def load_answers(folder, name, ids):
    """Read one model's answers after checking its hashes, settings and question order."""
    plan = read(PLAN)
    settings, summary = read(folder / "settings.json"), read(folder / "summary.json")
    expected = dict(plan["generation"], model=name, questions=len(ids), order_sha256=order_hash(ids),
                    adapter_sha256=plan["models"][name].get("files", {}).get("adapter_model.safetensors"),
                    plan_sha256=plan_hash())
    check(settings == expected and summary["settings_sha256"] == checksum(folder / "settings.json"),
          f"Wrong settings for {name}")
    rows, seconds, peak = [], 0.0, 0
    for file, sha in sorted(summary["files"].items()):
        check(checksum(folder / file) == sha, f"Changed answers for {name}")
        batch = read(folder / file)
        rows += batch["rows"]
        seconds, peak = seconds + batch["seconds"], max(peak, batch["peak"])
    check([r["question_sha256"] for r in rows] == ids, f"Wrong questions for {name}")
    return rows, dict(generation_seconds=seconds, peak_bytes=peak)


def overlap(test, train, trained_ids, threshold):
    """Flag test questions that closely reword a train question. Descriptive only: no row is removed."""
    trained = [q for q in train if _question_hash(q) in trained_ids]
    plain = {" ".join(q.lower().split()) for q in train}
    near, near_trained = near_duplicates(test, train, threshold), near_duplicates(test, trained, threshold)
    return dict(exact=[" ".join(q.lower().split()) in plain for q in test],
                near_train=[q in near for q in test], near_trained=[q in near_trained for q in test])


def paired(reference, runs, alpha):
    """The E10 interval. With one run there is no between-run term, so it covers questions only."""
    change = np.asarray(runs, dtype=float) - np.asarray(reference, dtype=float)
    questions = change.shape[1]
    if len(change) > 1:
        r = interval(change.mean(1), float(change.mean(0).var(ddof=1)), questions, alpha)
        return dict(delta=r["delta"], low=r["low"], high=r["high"], se=r["se"], run_deltas=change.mean(1).tolist())
    delta, se = float(change.mean()), math.sqrt(float(change[0].var(ddof=1)) / questions)
    margin = t_quantile(1 - alpha, questions - 1) * se
    return dict(delta=delta, low=delta - margin, high=delta + margin, se=se, run_deltas=[delta])


def summarize(flags):
    """Every reported number, computed from per-question flags alone."""
    plan = read(PLAN)
    models, rules = plan["models"], plan["comparisons"]
    check(list(flags["models"]) == list(models), "A report needs every planned model")
    roles = {role: [n for n in models if models[n]["role"] == role] for role in ("original", "sft", "grpo")}
    data = flags["models"]

    def rows(name, metric):
        d = data[name]
        return [dict(correct=c, valid=v, capped=k, tokens=t)
                for c, v, k, t in zip(d[metric], d["valid"], d["capped"], d["tokens"], strict=True)]

    def contrast(reference, runs, metric, alpha, keep=slice(None)):
        return paired(np.asarray(data[roles[reference][0]][metric])[keep],
                      [np.asarray(data[n][metric])[keep] for n in roles[runs]], alpha)

    sft = roles["sft"][0]
    table = {}
    for name in models:
        strict = rows(name, "strict")
        table[name] = dict(describe(strict), role=models[name]["role"], lenient_correct=sum(data[name]["lenient"]),
                           against_sft=None if name == sft else compare(rows(sft, "strict"), strict))
    first = rules["primary"]
    primary = contrast(first["reference"], first["runs"], "strict", first["alpha_one_sided"])
    secondary, lenient = {}, {}
    for reference, runs in rules["secondary"]["pairs"]:
        r = contrast(reference, runs, "strict", rules["secondary"]["alpha_one_sided"])
        r["reading"] = "higher" if r["low"] > 0 else "lower" if r["high"] < 0 else "no clear difference"
        secondary[f"{runs} minus {reference}"] = r
    for reference, runs in [[first["reference"], first["runs"]], *rules["secondary"]["pairs"]]:
        lenient[f"{runs} minus {reference}"] = contrast(reference, runs, "lenient", 0.025)
    near = np.asarray(flags["overlap"]["near_train"], dtype=bool)
    others = {} if (~near).sum() < 2 else dict(
        primary_change_without_near_duplicates=contrast(first["reference"], first["runs"], "strict", 0.025, ~near)["delta"])
    return dict(
        questions=len(near), unreadable_gold=flags["unreadable_gold"], verdict=verdict(primary["low"], primary["high"]),
        primary=primary, secondary=secondary, lenient_descriptive=lenient, models=table,
        overlap_descriptive=dict({k: sum(v) for k, v in flags["overlap"].items()}, **others,
                                 near_train_correct={n: int(np.asarray(data[n]["strict"])[near].sum()) for n in models}))


def write(root, stage):
    """Score all models together. Writes no question, answer or completion text."""
    root = Path(root)
    check(not (left := unfinished(root)), f"No report until every model is finished. Missing: {', '.join(left)}")
    plan, code = read(PLAN), sources()
    jobs, environments, cost = {}, [], {}
    for name in plan["models"]:
        jobs[name] = read(root / name / "job.json")
        check(jobs[name]["plan_sha256"] == plan_hash() and jobs[name]["sources"] == code
              and jobs[name]["stage"] == stage, "Plan, code or stage drift")
        environments.append(read(root / name / "environment.json"))
    check(all(e == environments[0] for e in environments), "Models ran on different hardware or software")
    test = questions(stage)
    ids, gold = [_question_hash(r["question"]) for r in test], [gold_value(r["answer"]) for r in test]
    models = {}
    for name in plan["models"]:
        answers, usage = load_answers(root / name, name, ids)
        ledger = read(root / name / "ledger.json")["attempts"]
        cost[name] = dict(usage, attempts=len(ledger), job_seconds=sum(a["beat"] - a["start"] for a in ledger))
        scored = [dict(score(a["completion"], g), capped=a["capped"], tokens=a["tokens"])
                  for a, g in zip(answers, gold, strict=True)]
        models[name] = {field: [s[field] for s in scored] for field in FIELDS}
    train = [r["question"] for r in load_training_examples(TRAIN)[0]]
    trained = read(IDS)
    flags = dict(question_sha256=ids, unreadable_gold=sum(g is None for g in gold), models=models,
                 overlap=overlap([r["question"] for r in test], train, set(trained["seen"] + trained["train"]),
                                 plan["overlap"]["similarity"]))
    _atomic_json(root / "flags.json", flags)
    _atomic_json(root / "report.json", dict(
        stage=stage, plan_sha256=plan_hash(), flags_sha256=checksum(root / "flags.json"),
        revisions=sorted({str(j["revision"]) for j in jobs.values()}), environment=environments[0], jobs=cost,
        **summarize(flags)))


def same(a, b):
    """Exact match, except that numbers with decimals may differ by rounding between Linux and Windows."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return type(a) is type(b) and a == b


def show(folder):
    """Recompute the report from the per-question flags, then print it."""
    data, flags = read(folder / "report.json"), read(folder / "flags.json")
    check(data["plan_sha256"] == plan_hash() and data["flags_sha256"] == checksum(folder / "flags.json"),
          "The report does not belong to this plan")
    fresh = json.loads(json.dumps(summarize(flags)))
    check(same({k: data[k] for k in fresh}, fresh), "The report differs from its flags")
    pp = lambda r: f"{100 * r['delta']:+.2f} points ({100 * r['low']:+.2f} to {100 * r['high']:+.2f})"
    print(f"{data['stage']}: {data['questions']} questions. Verdict: {data['verdict']}. "
          f"GRPO minus SFT-3000 {pp(data['primary'])}")
    for name, r in data["secondary"].items():
        print(f"{name}: {pp(r)}, 97.5% interval, {r['reading']}")
    for name, r in data["lenient_descriptive"].items():
        print(f"lenient, {name}: {pp(r)}, descriptive")
    for name, r in data["models"].items():
        print(f"{name}: {r['correct']} strict, {r['lenient_correct']} lenient, {r['valid']} valid, "
              f"{r['capped']} capped, {r['mean_tokens']:.1f} tokens per answer")
    print("Overlap with the train file:", data["overlap_descriptive"])


def scenarios():
    """Power of the primary rule with the variation measured in E10: 18% changed, 15% disagreement."""
    common = dict(seeds=5, questions=1319, flip=0.18, disagreement=0.15)
    return ([dict(common, seed_sd=sd, trials=8000) for sd in (0.0, 0.005, 0.01)]
            + [dict(common, effect=e, seed_sd=sd) for e in (0.02, 0.03, 0.04, 0.0609) for sd in (0.0, 0.005, 0.01)])


def _run(case):
    return simulate(**case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    part = commands.add_parser("write", help="Score a finished run. Runs inside the approved run")
    part.add_argument("run", type=Path)
    part.add_argument("--stage", choices=STAGES, required=True)
    commands.add_parser("show", help="Check and print a downloaded report").add_argument("folder", type=Path)
    commands.add_parser("simulate").add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "write":
        write(args.run, args.stage)
    elif args.command == "show":
        show(args.folder)
    else:
        with ProcessPoolExecutor(6) as pool:
            rows = list(pool.map(_run, scenarios()))
        for row in rows:
            print(json.dumps(row))
        if args.output:
            with args.output.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()

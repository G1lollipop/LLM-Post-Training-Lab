"""E11, offline part: why are answers longer after GRPO? Reads saved E10 predictions on the CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # An empty value does not hide the GPU on Windows.

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # The shared code.

from e10_data import HERE, IDS, PLAN, check, read
from e10_report import describe, load_set
from e10_stats import interval
from e11_detectors import body, calculations, loop_end, measure, sentences
from evaluate_gsm8k import _atomic_json, _question_hash, load_training_examples
from report_validation import exact_mcnemar

RUNS = [f"seed-{seed}" for seed in range(43, 48)]
MODELS = ["sft", *RUNS]
REPORTS = HERE.parent / "reports"
LABELS = REPORTS / "e11_labels.json"
STRATA = dict(loop=20, repeat=20, long=20, other=40)
LONG = 200
END_TOKENS = 3  # Finished answers were counted with three tokens that the saved text does not show.
VARIABLE = re.compile(r"\b[Ll]et [a-zA-Z]\b|\b[xy] =")  # Algebra, where the calculation detector is least reliable.
SAMPLES = 64  # Training answers per update.
QUANTILES = (5, 10, 25, 50, 75, 90, 95, 99)


def load_rows(root):
    """The primary-set answers of all six models, checked against the published E10 results."""
    ids, published = read(IDS)["fresh"], read(REPORTS / "e10_results.json")
    rows = {}
    for name in MODELS:
        sha = (read(PLAN)["model"]["sft_files"]["adapter_model.safetensors"] if name == "sft"
               else published["jobs"][name]["training"]["adapter_sha256"])
        rows[name] = load_set(Path(root) / name / "eval/fresh", ids, sha)[0]
        fresh = published["results"]["fresh"]
        expected = fresh["sft"] if name == "sft" else fresh["runs"][name]
        check(all(expected[k] == v for k, v in describe(rows[name]).items()), f"{name} differs from e10_results.json")
    return rows


def stratum(row, features):
    return ("loop" if features["loop"] else "repeat" if features["repeated"] else
            "long" if row["tokens"] >= LONG else "other")


def draw_sample(rows, features):
    """A fixed random sample per stratum, shuffled so that a reader cannot see the stratum."""
    pools = {name: [] for name in STRATA}
    for model in MODELS:
        for i, row in enumerate(rows[model]):
            pools[stratum(row, features[model][i])].append((model, i))
    rng = random.Random(11)
    picked = [(name, *item) for name, size in STRATA.items() for item in rng.sample(pools[name], size)]
    rng.shuffle(picked)
    return picked, {name: len(pool) for name, pool in pools.items()}


def sentences_of_reference(answer):
    """Reference solution steps: its nonempty lines before the final '####' line."""
    return [line for line in body(answer).splitlines() if line.strip()]


def token_features(text, starts):
    """Token counts per part of an answer. starts holds the first character of every token."""
    spans, starts = sentences(text), np.asarray(starts)
    edges = [0] + [a for a, _ in spans[1:]] + [len(body(text))]
    seen, seen_text, repeated = set(), set(), 0
    for (a, b), low, high in zip(spans, edges, edges[1:]):
        found = calculations(text[a:b])
        if text[a:b] in seen_text or (found and all(c in seen for c in found)):
            repeated += int(((starts >= low) & (starts < high)).sum())
        seen.update(found)
        seen_text.add(text[a:b])
    stop = loop_end(text)
    return dict(body_tokens=int((starts < edges[-1]).sum()), repeated_tokens=repeated,
                stop_tokens=len(starts) if stop is None else int((starts < stop).sum()))


def extract(rows, tokenizer):
    """All features of one model's answers. Runs in its own process."""
    from tokenizers import Tokenizer
    encoded = Tokenizer.from_file(str(tokenizer)).encode_batch([r["completion"] for r in rows], add_special_tokens=False)
    out = []
    for row, tokens in zip(rows, encoded, strict=True):
        x = dict(measure(row["completion"]), **token_features(row["completion"], [a for a, _ in tokens.offsets]))
        if not x["loop"]:
            x["stop_tokens"] = row["tokens"]
        x.update(tokens=row["tokens"], capped=row["capped"], correct=row["correct"],
                 runaway=row["capped"] or x["loop"], missing_final=not row["valid"],
                 missing_final_uncapped=not row["valid"] and not row["capped"], any_repeated=x["repeated"] > 0,
                 variables=bool(VARIABLE.search(row["completion"])),
                 count_mismatch=abs(len(tokens.ids) + END_TOKENS * (not row["capped"]) - row["tokens"]) > 1)
        out.append(x)
    return out


# Statistics. Rows are training runs and columns are questions.
def ratio(numerator, denominator):
    """Sum over sum, with a 95% interval for new runs and new questions.

    Linearizes the ratio, then uses the E10 interval, which adds both variance terms.
    With a 0/1 denominator this is the mean of the numerator within a subgroup.
    """
    numerator, denominator = (np.broadcast_to(np.asarray(x, dtype=float), np.shape(numerator))
                              for x in (numerator, denominator))
    value = numerator.sum() / denominator.sum()
    u = (numerator - value * denominator) / denominator.mean()
    r = interval(u.mean(1), float(u.mean(0).var(ddof=1)), u.shape[1])
    return dict(value=float(value), low=float(value + r["low"]), high=float(value + r["high"]))


def bootstrap(statistic, runs, questions, draws=1000, seed=11):
    """Percentile intervals that resample questions and training runs."""
    rng = np.random.default_rng(seed)
    samples = [statistic(rng.integers(runs, size=runs), rng.integers(questions, size=questions))
               for _ in range(draws)]
    return np.percentile(samples, [2.5, 97.5], axis=0)


def quantiles(sft, grpo):
    """Quantiles of each length distribution, of their gap, and of the paired change."""
    def gap(runs, questions):
        a, b = sft[questions], grpo[np.ix_(runs, questions)]
        return np.concatenate((np.percentile(b, QUANTILES) - np.percentile(a, QUANTILES),
                               np.percentile(b - a, QUANTILES)))
    low, high = bootstrap(gap, *grpo.shape)
    point, n = gap(np.arange(len(grpo)), np.arange(len(sft))), len(QUANTILES)
    band = lambda i: dict(value=float(point[i]), low=float(low[i]), high=float(high[i]))
    return {str(q): dict(sft=float(np.percentile(sft, q)), grpo=float(np.percentile(grpo, q)),
                         gap=band(i), paired_change=band(n + i)) for i, q in enumerate(QUANTILES)}


def shuffled_labels(flags, draws=20000, seed=11):
    """Chance that runs with one shared per-question cap rate differ in their counts this much."""
    rng = np.random.default_rng(seed)
    mixed = flags[:, (flags.sum(0) > 0) & (flags.sum(0) < len(flags))].T.astype(float)
    observed, hits = flags.sum(1).var(), 0
    for _ in range(draws // 1000):
        order = rng.random((1000, *mixed.shape)).argsort(-1)
        counts = np.take_along_axis(np.broadcast_to(mixed, order.shape), order, -1).sum(1)
        hits += int((counts.var(1) >= observed - 1e-9).sum())
    return (hits + 1) / (draws + 1)


def analyze_lengths(f, reference_steps, reference_calculations):
    """f maps a feature to an array of shape (6, questions). SFT-3000 is row 0."""
    sft, grpo = {k: v[0] for k, v in f.items()}, {k: v[1:] for k, v in f.items()}
    change = {k: grpo[k].astype(float) - sft[k] for k in f}
    delta, one = change["tokens"], np.ones_like(change["tokens"])
    wild = f["capped"] | f["loop"]
    before, after = np.broadcast_to(wild[0], delta.shape), wild[1:]
    calm = ~before & ~after
    out = dict(relative_length=ratio(grpo["tokens"], np.broadcast_to(sft["tokens"], delta.shape)),
               quantiles=quantiles(sft["tokens"], grpo["tokens"]))

    def group(mask):
        return dict(pairs=int(mask.sum()), share_of_pairs=float(mask.mean()),
                    contribution=ratio(delta * mask, one),
                    **{f"{k}_change": ratio(change[k] * mask, mask) for k in ("tokens", "steps", "distinct")},
                    median_change=float(np.median(delta[mask])),
                    sft_tokens=float(np.broadcast_to(sft["tokens"], delta.shape)[mask].mean()))

    # 1. Tail or shift. The four contributions add up to the mean change.
    out["change"] = dict(all=group(one > 0), neither_runaway=group(calm), started_running_away=group(~before & after),
                         stopped_running_away=group(before & ~after), both_runaway=group(before & after))
    out["change"]["net_runaway_contribution"] = ratio(delta * ~calm, one)
    out["direction"] = {name: {k: float(v[m].mean()) for k, v in
                               dict(longer=delta > 0, equal=delta == 0, shorter=delta < 0).items()}
                        for name, m in dict(all=one > 0, neither_runaway=calm).items()}

    # 2. What the extra text is, where neither answer ran away. more_steps + longer_steps + final_line
    # is exact for each pair: d(steps * length) = d(steps) * mean(length) + d(length) * mean(steps).
    length = f["body_tokens"] / np.maximum(f["steps"], 1)
    more = change["steps"] * (length[1:] + length[0]) / 2
    longer = (length[1:] - length[0]) * (grpo["steps"] + sft["steps"]) / 2
    out["content"] = dict(
        parts={k: ratio(v * calm, calm) for k, v in dict(
            total=delta, more_steps=more, longer_steps=longer, final_line=delta - more - longer,
            of_which_repeated_steps=change["repeated_tokens"]).items()},
        per_answer={k: dict(sft=float(np.broadcast_to(sft[k], delta.shape)[calm].mean()), grpo=float(grpo[k][calm].mean()),
                            change=ratio(change[k] * calm, calm))
                    for k in ("steps", "calculation_steps", "calculations", "distinct", "repeated", "words")},
        per_step={k: dict(sft=ratio(np.where(calm, sft[k], 0), np.where(calm, sft["steps"], 0)),
                          grpo=ratio(grpo[k] * calm, grpo["steps"] * calm))
                  for k in ("body_tokens", "words", "calculations")},
        steps_changed={k: float(m[calm].mean()) for k, m in dict(
            more=change["steps"] > 0, same=change["steps"] == 0, fewer=change["steps"] < 0).items()})
    plain = calm & ~f["variables"][0] & ~f["variables"][1:]
    out["content"]["without_algebra"] = dict(pairs=int(plain.sum()), **{
        k: ratio(change[k] * plain, plain) for k in ("tokens", "steps", "distinct")})
    out["rates"] = {k: dict(sft=int(f[k][0].sum()), runs=[int(v) for v in f[k][1:].sum(1)],
                            change=ratio(change[k], one))
                    for k in ("loop", "capped", "runaway", "missing_final", "missing_final_uncapped", "any_repeated")}

    # 3. Association with the score.
    gain, was = change["correct"], np.broadcast_to(sft["correct"], delta.shape)
    now = grpo["correct"]
    outcomes = {"wrong to correct": ~was & now, "correct to wrong": was & ~now,
                "both correct": was & now, "both wrong": ~was & ~now}
    out["outcomes"] = {scope: {k: group(m & keep) for k, m in outcomes.items()}
                       for scope, keep in dict(all=one > 0, neither_runaway=calm).items()}
    edge = change["distinct"]
    out["by_distinct_change"] = {k: dict(pairs=int((m & calm).sum()), sft_accuracy=float(was[m & calm].mean()),
                                         grpo_accuracy=float(now[m & calm].mean()), gain=ratio(gain * (m & calm), m & calm),
                                         gain_contribution=ratio(gain * (m & calm), one))
                                 for k, m in dict(fewer=edge < 0, same=edge == 0, more=edge > 0).items()}
    out["gain_contribution_runaway_pairs"] = ratio(gain * ~calm, one)
    bins = {"1-2": (0, 2), "3": (3, 3), "4": (4, 4), "5": (5, 5), "6+": (6, 99)}
    out["difficulty"] = {}
    for name, (low, high) in bins.items():
        m = np.broadcast_to((reference_steps >= low) & (reference_steps <= high), delta.shape)
        out["difficulty"][name] = dict(
            questions=int(m[0].sum()), sft_tokens=float(sft["tokens"][m[0]].mean()), tokens_change=ratio(delta * m, m),
            relative_length=ratio(grpo["tokens"] * m, sft["tokens"] * m), calm_tokens_change=ratio(delta * (m & calm), m & calm),
            sft_accuracy=float(sft["correct"][m[0]].mean()), gain=ratio(gain * m, m))
    short = f["distinct"] < reference_calculations
    out["fewer_calculations_than_reference"] = dict(
        sft=float(np.broadcast_to(short[0], delta.shape)[calm].mean()), grpo=float(short[1:][calm].mean()),
        change=ratio((short[1:].astype(float) - short[0]) * calm, calm))
    # The same question answered by several GRPO runs: correct minus wrong, so difficulty cancels.
    def within(values, usable):
        good, bad = usable & now, usable & ~now
        both = good.any(0) & bad.any(0)
        d = [values[good[:, q], q].mean() - values[bad[:, q], q].mean() for q in np.flatnonzero(both)]
        margin = 1.96 * np.std(d, ddof=1) / np.sqrt(len(d))
        return dict(questions=len(d), value=float(np.mean(d)), low=float(np.mean(d) - margin),
                    high=float(np.mean(d) + margin))
    out["same_question_correct_minus_wrong"] = {k: within(grpo[k].astype(float), ~wild[1:])
                                                for k in ("tokens", "steps", "distinct")}

    # 4. Seeds.
    caps, new = grpo["capped"], grpo["capped"] & ~sft["capped"]
    out["seeds"] = dict(
        runs={name: dict(capped=int(caps[i].sum()), newly_capped=int(new[i].sum()),
                         no_longer_capped=int((sft["capped"] & ~caps[i]).sum()),
                         exact_mcnemar_p=exact_mcnemar(int(new[i].sum()), int((sft["capped"] & ~caps[i]).sum())),
                         capped_with_loop_flag=int((caps[i] & grpo["loop"][i]).sum()),
                         newly_capped_sft_correct=int((new[i] & sft["correct"]).sum()),
                         newly_capped_mean_reference_steps=float(reference_steps[new[i]].mean()),
                         neither_runaway_change=float(delta[i][calm[i]].mean()),
                         neither_runaway_step_change=float(change["steps"][i][calm[i]].mean()),
                         mean_change=float(delta[i].mean()), runaway_contribution=float((delta[i] * ~calm[i]).mean()))
              for i, name in enumerate(RUNS)},
        equal_cap_rates_p=dict(all_runs=shuffled_labels(caps), without_46=shuffled_labels(caps[[0, 1, 2, 4]]),
                               only_43_to_45=shuffled_labels(caps[:3])),
        questions_capped_by_number_of_runs=np.bincount(caps.sum(0), minlength=len(RUNS) + 1).tolist(),
        capped_in_46_or_47_only=int((caps[3:].any(0) & ~caps[:3].any(0) & ~sft["capped"]).sum()),
        capped_in_43_to_45_only=int((caps[:3].any(0) & ~caps[3:].any(0) & ~sft["capped"]).sum()))

    # 5. What a rule that stops at the first detected loop would change, without training.
    saved = f["tokens"] - f["stop_tokens"]
    out["stop_at_loop"] = {name: dict(stopped=int(f["loop"][i].sum()), correct_answers_lost=int((f["loop"][i] & f["correct"][i]).sum()),
                                      tokens_saved=int(saved[i].sum()), share_saved=float(saved[i].sum() / f["tokens"][i].sum()))
                           for i, name in enumerate(MODELS)}
    out["runaway_share_of_tokens"] = {name: float(f["tokens"][i][wild[i]].sum() / f["tokens"][i].sum())
                                      for i, name in enumerate(MODELS)}
    return out


def detector_errors(labels, rows, features, sizes):
    """Compare the detectors with hand labels that were written before seeing the detector output."""
    where = {r["question_sha256"]: i for i, r in enumerate(rows["sft"])}
    pairs = [(s, features[s["model"]][where[s["question_sha256"]]],
              rows[s["model"]][where[s["question_sha256"]]]) for s in labels]
    counted = [(s, f) for s, f, _ in pairs if s["steps"] is not None]
    loops = {name: dict(answers=sizes[name], checked=sum(s["stratum"] == name for s in labels),
                        flagged=name == "loop", hand_loops=sum(s["stratum"] == name and s["loop"] for s in labels))
             for name in STRATA}
    missed = sum(v["answers"] * v["hand_loops"] / v["checked"] for v in loops.values() if not v["flagged"])
    flagged_right = loops["loop"]["answers"] * loops["loop"]["hand_loops"] / loops["loop"]["checked"]
    repeat = [(s["repeated"] != "no", f["repeated"] > 0) for s, f in counted]
    return dict(
        loop=dict(strata=loops, estimated_missed=missed, estimated_recall=flagged_right / (flagged_right + missed),
                  missed_but_capped=sum(s["loop"] and not f["loop"] and r["capped"] for s, f, r in pairs),
                  missed_in_sample=sum(s["loop"] and not f["loop"] for s, f, _ in pairs)),
        final_line=dict(checked=len(pairs), disagreements=sum(s["final_line"] != r["valid"] for s, _, r in pairs)),
        steps=dict(checked=len(counted), disagreements=sum(s["steps"] != f["steps"] for s, f in counted)),
        calculations=dict(checked=len(counted), disagreements=sum(s["calculations"] != f["calculations"] for s, f in counted),
                          hand_total=sum(s["calculations"] for s, _ in counted),
                          detector_total=sum(f["calculations"] for _, f in counted)),
        repeated=dict(checked=len(counted), flagged=sum(b for _, b in repeat), false_flags=sum(b and not a for a, b in repeat),
                      missed=sum(a and not b for a, b in repeat),
                      flagged_same_quantity=sum(s["repeated"] == "same quantity" and f["repeated"] > 0 for s, f in counted)))


def rollouts(root):
    """Training samples per run, by quarter of the 64 updates. Counts only."""
    out = {}
    for name in RUNS:
        steps = read(Path(root) / name / "train/metrics.json")["steps"]
        out[name] = [dict(updates=f"{a + 1}-{a + 16}", capped=sum(s["capped"] for s in steps[a:a + 16]),
                          mean_tokens=sum(s["tokens"] for s in steps[a:a + 16]) / (16 * SAMPLES)) for a in range(0, 64, 16)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="The finished E10 run directory, results/e10-1")
    parser.add_argument("--dataset", type=Path, default=Path(".data/gsm8k/train.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path(".models/Qwen3.5-0.8B/tokenizer.json"))
    parser.add_argument("--output", type=Path, help="Aggregate JSON without questions or answers")
    args = parser.parse_args()
    rows = load_rows(args.run)
    with ProcessPoolExecutor(min(len(MODELS), os.cpu_count() or 1)) as pool:
        features = dict(zip(MODELS, pool.map(extract, rows.values(), [args.tokenizer] * len(MODELS))))
    examples, digest = load_training_examples(args.dataset)
    check(digest == read(PLAN)["data"]["dataset_sha256"], "Dataset mismatch")
    answers = {_question_hash(r["question"]): r["answer"] for r in examples}
    gold = [answers[r["question_sha256"]] for r in rows["sft"]]
    f = {k: np.array([[x[k] for x in features[m]] for m in MODELS]) for k in features["sft"][0]}
    _, sizes = draw_sample(rows, features)
    result = dict(
        note="Exploratory. These questions were already used once in E10. Intervals are not adjusted for multiple looks.",
        token_count_mismatches=int(f.pop("count_mismatch").sum()),
        detectors=detector_errors(read(LABELS), rows, features, sizes),
        **analyze_lengths(f, np.array([len(sentences_of_reference(g)) for g in gold]),
                          np.array([g.count("<<") for g in gold])),
        training_samples=rollouts(args.run),
        capped_on_old_questions={name: dict(sft=v["sft"]["capped"], runs=[v["runs"][run]["capped"] for run in RUNS])
                                 for name, v in read(REPORTS / "e10_results.json")["results"].items() if name != "fresh"})
    if args.output:
        _atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

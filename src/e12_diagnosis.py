"""Post hoc, exploratory diagnosis of the E12 seed and template differences. CPU only, reads saved records.

It never trains, samples or runs a model, and it opens the run folder read-only. E12_DIAGNOSIS.md explains the results.
"""
import argparse
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import random
import re
from statistics import NormalDist

import numpy as np

from e10_data import check, read
from e10_stats import t_quantile
from e12_env import CalculatorError, evaluate
from e12_stats import analyze
from e12_tasks import TEMPLATES, shape

REPORTS = Path(__file__).resolve().parents[1] / "reports"
ARMS = ("traces", "more", "online")
BANDS = ("hard", "easy")
PAIRS = dict(online_vs_traces=("online", "traces"), online_vs_more=("online", "more"), more_vs_traces=("more", "traces"))
SAVED_AS = dict(online_vs_traces="online", online_vs_more="online_vs_more", more_vs_traces="more_traces")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
COMMON = {1.0, 2.0, 3.0, 4.0, 10.0, 100.0}  # Constants that are not miscopied story numbers.
FAILURES = ("wrong structure", "wrong operand", "wrong number", "invalid call", "repeated or forged call", "no call",
            "wrong final line", "cap")


# --- Uncertainty ---------------------------------------------------------------------------------------------------

def components(change):
    """Two-way random-effects split of change[seed][template][task], with the same tasks in every seed.

    Mean squares are on the scale of one template mean. `noise` is what 24 tasks alone would add to a cell.
    A moment estimate can be negative. It is kept as it is, so that the parts still add up.
    """
    x = np.asarray(change, dtype=float)
    seeds, templates, tasks = x.shape
    cell, grand = x.mean(2), x.mean()
    by_seed, by_template = cell.mean(1), cell.mean(0)
    ms_seed = templates * by_seed.var(ddof=1)
    ms_template = seeds * by_template.var(ddof=1)
    rest = cell - by_seed[:, None] - by_template[None] + grand
    ms_rest = (rest ** 2).sum() / ((seeds - 1) * (templates - 1))
    within = x - cell[..., None] - x.mean(0)[None] + by_template[None, :, None]
    noise = (within ** 2).sum() / ((seeds - 1) * templates * (tasks - 1)) / tasks
    return dict(template=(ms_template - ms_rest) / seeds, seed=(ms_seed - ms_rest) / templates,
                interaction=ms_rest - noise, noise=noise, f_interaction=ms_rest / noise if noise else None,
                f_seed=ms_seed / ms_rest if ms_rest else None)


def half_width(parts, seeds, templates, tasks=24, plan_tasks=24):
    """Expected half-width of the interval that e12_stats.analyze would give, from variance components.

    That formula counts the seed-by-template part once in each term, so it is slightly wide.
    """
    cell = (parts["interaction"] + parts["noise"] * plan_tasks / tasks) / (seeds * templates)
    q, s = parts["template"] / templates + cell, parts["seed"] / seeds + cell
    df = (q + s) ** 2 / (q * q / (templates - 1) + s * s / (seeds - 1))
    return t_quantile(0.975, round(df, 1)) * math.sqrt(q + s)


def chance_to_separate(parts, seeds, templates, gap):
    """Approximate chance that the interval lies above zero when the true gap is `gap`.

    Normal estimate around the gap, with every interval fixed at its expected width. Not calibrated power.
    """
    se = math.sqrt(parts["template"] / templates + parts["seed"] / seeds
                   + (parts["interaction"] + parts["noise"]) / (seeds * templates))
    return NormalDist().cdf((gap - half_width(parts, seeds, templates)) / se)


def shuffled_interaction(change, trials=999, rng_seed=12):
    """Permutation p value for the interaction alone. Approximate: it assumes exchangeable residuals.

    Each seed's overall mean is subtracted first, then the results of each task are shuffled between seeds. Seed
    main effects are gone before the shuffle, and template and task means never move.
    """
    x, rng = np.asarray(change, dtype=float), np.random.default_rng(rng_seed)
    x = x - x.mean((1, 2), keepdims=True)
    seen = components(x)["f_interaction"]
    hits = sum(components(rng.permuted(x, axis=0))["f_interaction"] >= seen for _ in range(trials))
    return (hits + 1) / (trials + 1)


def uncertainty(change):
    """Interval of the E12 rule, its two parts, and the split without the double count."""
    cell = np.asarray(change).mean(2)
    seeds, templates = cell.shape
    result, parts = analyze(cell), components(change)
    q, s = cell.mean(0).var(ddof=1) / templates, cell.mean(1).var(ddof=1) / seeds
    mean_variance = dict(template=parts["template"] / templates, seed=parts["seed"] / seeds,
                         interaction=parts["interaction"] / (seeds * templates),
                         task_noise=parts["noise"] / (seeds * templates))
    def fixed(values):
        return t_quantile(0.975, len(values) - 1) * math.sqrt(values.var(ddof=1) / len(values))
    return dict(result, rule=dict(template_se=math.sqrt(q), seed_se=math.sqrt(s), template_share=q / (q + s)),
                components=parts, share_of_mean_variance={k: v / sum(mean_variance.values())
                                                          for k, v in mean_variance.items()},
                p_interaction=shuffled_interaction(change),
                half_width_these_seeds=fixed(cell.mean(0)), half_width_these_templates=fixed(cell.mean(1)),
                leave_one_seed_out=[float(np.delete(cell, i, 0).mean()) for i in range(seeds)],
                leave_one_template_out=[float(f(np.delete(cell, i, 1).mean() for i in range(templates)))
                                        for f in (min, max)])


# --- Failures ------------------------------------------------------------------------------------------------------

def story_values(task):
    """Map each variable of the template to the number that this task uses."""
    formula = TEMPLATES[task["template"]][1]
    parts = [r"(\d+)" if c.isalpha() else re.escape(c) for c in formula]
    match = re.fullmatch("".join(parts), task["expression"].replace(" ", ""))
    check(match, "Expression does not fit its template")
    return dict(zip(re.findall("[a-z]", formula), map(int, match.groups())))


def symbolic(expression, values):
    """Write an expression with the template's variable names, so the same mistake looks the same in every task."""
    names = {float(v): k for k, v in reversed(values.items())}
    return NUMBER.sub(lambda m: names.get(float(m[0].replace(",", "")), m[0]), expression).replace(" ", "")


def repaired(expression, answer, wanted, choices):
    """Would changing one number, for which wanted(number) holds, to one of `choices` give the right answer?"""
    for m in NUMBER.finditer(expression):
        if wanted(float(m[0].replace(",", ""))):
            for new in choices:
                try:
                    if evaluate(f"{expression[:m.start()]}{new}{expression[m.end():]}")[0] == answer:
                        return True
                except CalculatorError:
                    pass
    return False


def classify(sample, task):
    """One label per episode: `correct` or one of FAILURES.

    wrong number     the operators fit, but one number is neither in the story nor a usual constant
    wrong operand    the operators fit, but one story number stands where another belongs
    wrong structure  what remains: a valid expression with the wrong value that no single replacement tried here corrects.
                     Only story values and derived percentage shares are tried, so another number could still work:
                     "/ 1000" would need 1. A residual class, not a proven cause
    no call          answered without the calculator and got it wrong, or never gave a valid final line
    """
    if sample["reward"]:
        return "correct"
    if sample["status"] == "capped":
        return "cap"
    if sample["status"] in ("forged", "repeated_call"):
        return "repeated or forged call"
    if not sample["called"]:
        return "no call"
    if sample["observation"]["type"] == "error":
        return "invalid call"
    expression, answer = sample["expression"], task["answer"]
    if evaluate(expression)[0] == answer:
        return "wrong final line"
    values = story_values(task)
    story = [str(v) for v in values.values()]
    share = [f"{x:g}" for x in (values["p"] / 100, 1 - values["p"] / 100, 1 + values["p"] / 100)] if "p" in values else []
    known = COMMON | {float(v) for v in story + share}
    if repaired(expression, answer, lambda v: v not in known, story + share):
        return "wrong number"
    if repaired(expression, answer, lambda v: v in {float(s) for s in story}, story):
        return "wrong operand"
    return "wrong structure"


# --- Structures ----------------------------------------------------------------------------------------------------

def same_value(one, two):
    """Do two formulas agree for some renaming of their variables? Compared on three random draws."""
    a, b = (sorted(set(re.findall("[a-z]", f))) for f in (one, two))
    if len(a) != len(b):
        return False
    rng = random.Random(0)
    draws = [[rng.randint(100, 10 ** 6) for _ in a] for _ in range(3)]

    def value(formula, names, numbers):
        table = dict(zip(names, numbers))
        return evaluate(re.sub("[a-z]", lambda m: str(table[m[0]]), formula))[0]
    return any(all(value(one, a, d) == value(two, order, d) for d in draws) for order in permutations(b))


def kind(number):
    """Fixed by the correct formula alone, not by any score."""
    formula = TEMPLATES[number][1]
    return "percentage" if "p" in formula else "brackets" if "(" in formula else "no brackets"


# --- Run -----------------------------------------------------------------------------------------------------------

def load(run, saved):
    """Replayed evaluation rows, checked against the hashes in e12_results.json."""
    from e12_report import load_eval
    return {(seed, arm): load_eval(run / "eval" / f"seed-{seed}-{arm}",
                                   saved["training"][f"seed-{seed}-{arm}"]["adapter_sha256"], True)[0]
            for seed in (51, 52, 53) for arm in ARMS}


def cube(rows, seeds, arm, band, templates):
    """Success as [seed][template][task]. Every arm and seed answered the same tasks in the same order."""
    return np.array([[[r["samples"][0]["reward"] for r in rows[s, arm] if r["template"] == t and r["band"] == band]
                      for t in templates] for s in seeds])


def training_costs(run, saved):
    out = {}
    for name, record in saved["training"].items():
        seed, arm = name.rsplit("-", 1)
        steps = read(run / seed / arm / "metrics.json")["steps"]
        seconds, tokens = sum(s["seconds"] for s in steps), sum(s["tokens"] for s in steps)
        check(abs(seconds - record["seconds"]) < 1e-6 and tokens == record["tokens"], f"Costs of {name} differ")
        out[name] = dict(updates=len(steps), minutes=seconds / 60, tokens=tokens,
                         **(dict(sampling_minutes=sum(s["rollout_s"] for s in steps) / 60, final_kl=steps[-1]["kl"],
                                 mixed_groups=sum(s["mixed"] for s in steps),
                                 updates_without_signal=sum(not s["applied"] for s in steps)) if arm == "online" else
                            dict(loss_last_8=sum(s["loss"] for s in steps[-8:]) / 8)))
    return out


def training_data(seeds, train):
    """What differed between seeds in the examples themselves."""
    from e12_data import tasks_for
    out = {}
    for seed in seeds:
        first, later = tasks_for("traces", seed)[:128], tasks_for("online", seed)
        def brackets(tasks):
            return sum("(" in t["expression"] for t in tasks if t["band"] == "hard")
        counts, late = Counter(t["template"] for t in first), Counter(t["template"] for t in later)
        out[str(seed)] = dict(trace_hard=sum(t["band"] == "hard" for t in first), trace_brackets=brackets(first),
                              trace_per_template=[min(counts[t] for t in train), max(counts.values())],
                              later_hard=sum(t["band"] == "hard" for t in later), later_brackets=brackets(later),
                              later_per_template=[min(late.values()), max(late.values())],
                              last_128_brackets=brackets(later[-128:]))
    return out


def carry_over(start, end):
    """Across cells: does a seed that starts better than the others on a template also end better?"""
    a, b = (x.mean(2) - x.mean((0, 2)) for x in (start, end))
    return dict(slope=float((a * b).sum() / (a * a).sum()), correlation=float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum())))


def diagnose(run):
    from e12_data import tasks_for
    from e12_tasks import overlap
    saved, seeds, split = read(REPORTS / "e12_results.json"), (51, 52, 53), overlap()
    templates, novel = split["templates"]["eval"], split["eval_templates_with_new_structure"]
    train = split["templates"]["train"]
    tasks, rows = {t["id"]: t for t in tasks_for("final")}, load(run, saved)
    success = {(arm, band): cube(rows, seeds, arm, band, templates) for arm in ARMS for band in BANDS}
    contrasts = {}
    for name, (new, old) in PAIRS.items():
        contrasts[name] = {}
        for band in BANDS:
            change = success[new, band] - success[old, band]
            result, expected = uncertainty(change), saved["contrasts"][SAVED_AS[name]][band]
            check(all(np.allclose(result[k], expected[k], atol=1e-9) for k in expected), f"{name} {band} does not match")
            contrasts[name][band] = result

    labels = {(arm, s): [(tasks[r["id"]], classify(r["samples"][0], tasks[r["id"]])) for r in rows[s, arm]]
              for arm in ARMS for s in seeds}
    failures = {band: {arm: {str(s): {k: n for k in FAILURES if (n := sum(
        label == k and t["band"] == band for t, label in labels[arm, s]))} for s in seeds} for arm in ARMS}
        for band in BANDS}

    changes = {}
    for old in ("traces", "more"):  # Paired by task: what failed before a gain, and what fails after a loss.
        for s in seeds:
            pairs = [(a, b) for (t, a), (_, b) in zip(labels[old, s], labels["online", s]) if t["band"] == "hard"]
            gained = Counter(a for a, b in pairs if a != "correct" and b == "correct")
            lost = Counter(b for a, b in pairs if a == "correct" and b != "correct")
            changes.setdefault(f"online_vs_{old}", {})[str(s)] = dict(
                net=gained.total() - lost.total(), gained=gained.total(), lost=lost.total(),
                old_failure_of_gained=dict(gained.most_common()), new_failure_of_lost=dict(lost.most_common()))

    groups = dict(new_structure=novel, seen_structure=[t for t in templates if t not in novel],
                  **{k: [t for t in templates if kind(t) == k] for k in ("brackets", "no brackets", "percentage")})
    by_group = {}
    for group, members in groups.items():
        at = [templates.index(t) for t in members]
        by_group[group] = dict(templates=len(members), **{band: dict(
            {arm: float(success[arm, band][:, at].mean()) for arm in ARMS},
            **{name: {k: v for k, v in analyze((success[new, band] - success[old, band])[:, at].mean(2)).items()}
               for name, (new, old) in PAIRS.items()}) for band in BANDS})

    table = [dict(template=t, formula=TEMPLATES[t][1], new=t in novel, kind=kind(t),
                  **{band: {arm: success[arm, band][:, i].sum(1).tolist() for arm in ARMS} for band in BANDS})
             for i, t in enumerate(templates)]
    spread = {}
    for arm in ARMS:
        x = success[arm, "hard"]
        totals, cells = x.sum((1, 2)), x.sum(2)
        ranges = cells.max(0) - cells.min(0)
        top = np.argsort(-ranges, kind="stable")[:5]
        spread[arm] = dict(totals=totals.tolist(), rates=(totals / x[0].size).tolist(),
                           seed_sd=float((totals / x[0].size).std(ddof=1)),
                           templates_with_range_of_half=int((ranges >= x.shape[2] / 2).sum()),
                           cell_sd=float(np.sqrt((cells / x.shape[2]).var(axis=0, ddof=1).mean())),
                           widest=[templates[i] for i in top],
                           rates_without_widest=np.delete(x, top, 1).mean((1, 2)).tolist(),
                           cells_all_or_nothing=float(np.isin(cells, (0, x.shape[2])).mean()))
    carry = {arm: carry_over(success["traces", "hard"], success[arm, "hard"]) for arm in ("more", "online")}

    projections = {}
    for name in ("online_vs_traces", "online_vs_more"):
        parts = contrasts[name]["hard"]["components"]
        # A 95% chi-square interval with two degrees of freedom has a closed form.
        ms_seed = parts["seed"] * len(templates) + parts["interaction"] + parts["noise"]
        bounds = [2 / (-2 * math.log(tail)) * ms_seed for tail in (0.025, 0.975)]
        cases = dict(estimate=max(parts["seed"], 0.0),
                     **{k: max((m - parts["interaction"] - parts["noise"]) / len(templates), 0.0)
                        for k, m in zip(("low", "high"), bounds)})
        projections[name] = {case: dict(seed_sd=math.sqrt(v), half_width={
            f"{s}x{t}": half_width(dict(parts, seed=v), s, t) for s in (3, 5, 10, 20) for t in (22, 44, 88)},
            chance_to_separate_3_points={f"{s}x{t}": chance_to_separate(dict(parts, seed=v), s, t, 0.03)
                                         for s in (3, 5, 10, 20) for t in (22, 44, 88)})
            for case, v in cases.items()}
    return dict(status="post hoc and exploratory", plan_sha256=saved["plan_sha256"], matches_e12_results=True,
                contrasts=contrasts, failures=failures, paired_changes_hard=changes, groups=by_group, templates=table, spread=spread,
                carry_over_from_traces=carry, training_cost=training_costs(run, saved),
                training_data=training_data(seeds, train),
                new_but_equal_to_a_training_formula=[t for t in novel if any(
                    same_value(TEMPLATES[t][1], TEMPLATES[u][1]) for u in train)],
                seen_shapes=sorted({shape(t) for t in templates if t not in novel}), projections=projections)


def patterns(run, template, band="hard"):
    """Most common expressions of one template per arm and seed, with one real expression for each."""
    from e12_data import tasks_for
    tasks, rows = {t["id"]: t for t in tasks_for("final")}, load(run, read(REPORTS / "e12_results.json"))
    print(TEMPLATES[template][1], "|", TEMPLATES[template][2])
    for (seed, arm), records in sorted(rows.items(), key=lambda kv: (ARMS.index(kv[0][1]), kv[0][0])):
        found, example = Counter(), {}
        for r in records:
            if r["template"] == template and r["band"] == band:
                sample, task = r["samples"][0], tasks[r["id"]]
                text = symbolic(sample["expression"], story_values(task)) if sample["expression"] else "-"
                key = classify(sample, task), text
                found[key] += 1
                example.setdefault(key, (sample["expression"] or sample["turns"][-1][0], task["expression"], sample["turns"][-1][0]))
        for (label, text), n in found.most_common(4):
            print(f"  {arm:6} {seed} {n:3} {label:16} {text}   e.g. {example[label, text]}")


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return round(float(value), 6) if isinstance(value, (float, np.floating)) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Aggregate JSON without tasks or completions")
    parser.add_argument("--template", type=int, help="Only print the expressions written for one template")
    parser.add_argument("--band", choices=BANDS, default="hard")
    args = parser.parse_args()
    if args.template is not None:
        return patterns(args.run, args.template, args.band)
    data = rounded(diagnose(args.run))
    text = json.dumps(data, indent=1)
    # Keep short lists on one line, so the file stays readable.
    text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m[1]) + "]", text) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)


if __name__ == "__main__":
    main()

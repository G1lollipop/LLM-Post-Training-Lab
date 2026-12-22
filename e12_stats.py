"""E12 decision rule and a CPU simulation of its error rates.

Tasks from one template are not independent, so the template is the sampling unit, not the task.
Training seeds are the second one. The interval formula is the one from E10.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from e10_stats import interval, t_quantile

SMALLEST_USEFUL = 0.03


def verdict(low, high):
    return ("improves" if low > 0 else "hurts" if high < 0 else
            "useful gain ruled out" if high < SMALLEST_USEFUL else "inconclusive")


def analyze(change):
    """change[seed][template] is the mean change in success. One row means a comparison without new training."""
    change = np.atleast_2d(np.asarray(change, dtype=float))
    seeds, templates = change.shape
    spread = float(change.mean(0).var(ddof=1))
    if seeds > 1:
        result = interval(change.mean(1).tolist(), spread, templates)
        delta, low, high = result["delta"], result["low"], result["high"]
    else:
        delta = float(change.mean())
        margin = t_quantile(0.975, templates - 1) * math.sqrt(spread / templates)
        low, high = delta - margin, delta + margin
    return dict(delta=delta, low=low, high=high, seed_deltas=change.mean(1).tolist())


def simulate(*, effect, seeds=3, templates=22, tasks=24, seed_sd=0.02, template_sd=0.06, flip=0.2, shared=0.4,
             trials=4000, rng_seed=20261221):
    """Share of trials with each verdict. flip: share of tasks whose outcome a run changes. shared: the part of
    that task noise common to all seeds. template_sd: spread of the true gain between templates."""
    rng = np.random.default_rng(rng_seed)
    noise, counts = math.sqrt(flip / tasks), {}
    for _ in range(trials):
        change = (effect + seed_sd * rng.standard_normal((seeds, 1)) + template_sd * rng.standard_normal(templates)
                  + noise * math.sqrt(shared) * rng.standard_normal(templates)
                  + noise * math.sqrt(1 - shared) * rng.standard_normal((seeds, templates)))
        result = analyze(change)
        name = verdict(result["low"], result["high"])
        counts[name] = counts.get(name, 0) + 1
    return dict(effect=effect, seeds=seeds, templates=templates, tasks=tasks, seed_sd=seed_sd,
                template_sd=template_sd, trials=trials, **{k: v / trials for k, v in sorted(counts.items())})


def scenarios():
    cases = [dict(effect=e, seed_sd=s, template_sd=t) for e in (0.0, 0.03, 0.06, 0.09, 0.12)
             for s, t in ((0.01, 0.04), (0.02, 0.06), (0.04, 0.1))]
    return cases + [dict(effect=0.06, seeds=5), dict(effect=0.06, tasks=48)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate the E12 decision rule")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [simulate(**case) for case in scenarios()]
    for row in rows:
        print(json.dumps(row))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")

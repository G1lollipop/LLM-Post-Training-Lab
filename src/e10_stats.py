"""E10 decision rule, and a CPU simulation of its false-positive rate and power.

The quantity of interest is the mean change in strict accuracy against SFT-3000, over new
training seeds and over new questions. Both are samples, so both contribute uncertainty.
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

ALPHA = 0.025  # One-sided. Equivalent to a two-sided 95% interval that excludes zero.
SMALLEST_USEFUL = 0.02  # Two percentage points.


@lru_cache(maxsize=None)
def _t_cdf(t, df):
    """Student t CDF by Simpson integration. Avoids adding SciPy to the pinned environment."""
    # Substituting t = sqrt(df) * tan(u) gives a smooth integrand on a bounded interval.
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    end, n = math.atan(abs(t) / math.sqrt(df)), 400
    h = end / n
    area = sum((1 if i in (0, n) else 4 if i % 2 else 2) * math.cos(i * h) ** (df - 1)
               for i in range(n + 1)) * h / 3 * c
    return 0.5 + math.copysign(area, t)


@lru_cache(maxsize=None)
def t_quantile(p, df):
    if df > 1e6:
        return NormalDist().inv_cdf(p)
    low, high = 0.0, 1000.0
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if _t_cdf(mid, df) < p else (low, mid)
    return high


def interval(seed_means, question_variance, questions, alpha=ALPHA):
    """Mean change with a two-sided 1 - 2*alpha interval.

    question_variance is the sample variance over questions of the change averaged over seeds.
    Adding the two variance terms counts the independent question-by-seed noise twice, which
    makes the interval slightly wide. Satterthwaite's formula gives the degrees of freedom.
    """
    seeds = len(seed_means)
    delta = float(np.mean(seed_means))
    q = question_variance / questions
    s = float(np.var(seed_means, ddof=1)) / seeds
    se = math.sqrt(q + s)
    df = (q + s) ** 2 / (q * q / (questions - 1) + s * s / (seeds - 1)) if se else math.inf
    margin = t_quantile(1 - alpha, round(df, 1)) * se if se else 0.0
    return dict(delta=delta, low=delta - margin, high=delta + margin, se=se, df=df,
                question_se=math.sqrt(q), seed_se=math.sqrt(s))


def verdict(low, high):
    if low > 0:
        return "replicated"
    if high < 0:
        return "worse"
    if high < SMALLEST_USEFUL:
        return "useful gain ruled out"
    return "inconclusive"


def analyze(reference, runs):
    """reference: correct flags per question. runs: one row of flags per training seed."""
    reference = np.asarray(reference, dtype=float)
    change = np.asarray(runs, dtype=float) - reference
    if change.ndim != 2 or change.shape[0] < 2 or change.shape[1] != len(reference):
        raise ValueError("Expected at least two runs on the reference questions")
    result = interval(change.mean(1), float(change.mean(0).var(ddof=1)), change.shape[1])
    return dict(result, seed_deltas=change.mean(1).tolist(),
                verdict=verdict(result["low"], result["high"]))


# Simulation. Each question has an SFT outcome, and each new run flips it or keeps it.
# Flips by different runs on one question are correlated through a Gaussian copula.
def _joint(threshold, rho, grid=np.linspace(-8, 8, 1601)):
    density = np.exp(-grid ** 2 / 2) / math.sqrt(2 * math.pi)
    return float((density * _phi((math.sqrt(rho) * grid - threshold) / math.sqrt(1 - rho)) ** 2).sum()
                 * (grid[1] - grid[0]))


def _phi(x):
    # Zelen and Severo 26.2.17. Absolute error below 1e-7.
    k = 1 / (1 + 0.2316419 * np.abs(x))
    poly = k * (0.319381530 + k * (-0.356563782 + k * (1.781477937 + k * (-1.821255978 + k * 1.330274429))))
    upper = np.exp(-x * x / 2) / math.sqrt(2 * math.pi) * poly
    return np.where(x >= 0, 1 - upper, upper)


def flip_correlation(flip, disagreement):
    """Latent correlation such that two runs disagree on the given share of questions."""
    target = flip - disagreement / 2
    if not flip * flip <= target < flip:
        raise ValueError("Impossible disagreement for this flip rate")
    threshold, low, high = -NormalDist().inv_cdf(flip), 0.0, 0.9999
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if _joint(threshold, mid) < target else (low, mid)
    return low


def simulate(*, seeds, questions, effect=0.0, seed_sd=0.0, flip=0.14, disagreement=0.12,
             base=0.45, trials=2000, rng_seed=20261221):
    """Share of trials that satisfy the E10 rule, and the earlier two-of-three rule."""
    rng = np.random.default_rng(rng_seed)
    rho = flip_correlation(flip, disagreement)
    inverse = np.vectorize(NormalDist().inv_cdf)
    passed = old = ruled_out = 0
    for _ in range(trials):
        correct = rng.random(questions, dtype=np.float32) < base
        shared = math.sqrt(rho) * rng.standard_normal(questions, dtype=np.float32)
        true = effect + seed_sd * rng.standard_normal(seeds)
        gain = np.clip((flip + true) / 2, 1e-4, None) / (1 - base)
        loss = np.clip((flip - true) / 2, 1e-4, None) / base
        up, down = inverse(gain), inverse(loss)
        total, means = np.zeros(questions, dtype=np.float32), []
        for i in range(seeds):
            z = shared + math.sqrt(1 - rho) * rng.standard_normal(questions, dtype=np.float32)
            change = np.where(correct, -(z < down[i]).astype(np.float32), (z < up[i]).astype(np.float32))
            total += change
            means.append(float(change.mean()))
        r = interval(means, float((total / seeds).var(ddof=1, dtype=np.float64)), questions)
        passed += r["low"] > 0
        ruled_out += verdict(r["low"], r["high"]) == "useful gain ruled out"
        old += sum(m > 0 for m in means) >= 2 and sum(means) > 0
    return dict(seeds=seeds, questions=questions, effect=effect, seed_sd=seed_sd, flip=flip,
                disagreement=disagreement, trials=trials, pass_rate=passed / trials,
                ruled_out_rate=ruled_out / trials,
                **({"old_rule_pass_rate": old / trials} if seeds == 3 else {}))


def scenarios():
    """The tables in E10_PLAN.md."""
    cases = [dict(seeds=3, questions=192, disagreement=d, trials=8000) for d in (0.12, 0.2)]
    cases += [dict(seeds=5, questions=2048, seed_sd=sd, trials=8000) for sd in (0.0, 0.01, 0.02)]
    cases += [dict(seeds=5, questions=2048, seed_sd=0.01, flip=0.2, disagreement=0.14, trials=8000)]
    cases += [dict(seeds=5, questions=2048, effect=e, seed_sd=sd) for e in (0.01, 0.02, 0.03, 0.0365)
              for sd in (0.01, 0.02)]
    cases += [dict(seeds=s, questions=n, effect=0.02, seed_sd=0.01) for s, n in ((3, 2048), (8, 2048), (5, 1024))]
    return cases


def _run(case):
    return simulate(**case)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description="Simulate the E10 decision rule")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_run, scenarios()))
    for row in rows:
        print(json.dumps(row))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(rows, stream, indent=1)
            stream.write("\n")

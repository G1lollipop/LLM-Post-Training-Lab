"""E13 decision rule, its CPU simulation and the cost of each design. See E13_PLAN.md.

`python e13_stats.py --output e13_simulation.json` repeats every number in the plan. Nothing here runs a model.
The change is GRPO minus positive. Structures and training seeds are the two samples, as in E12.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from e10_stats import interval, t_quantile

PLAN = json.loads((Path(__file__).resolve().parent / "e13_plan.json").read_text(encoding="utf-8"))
RULE, COST = PLAN["decision"], PLAN["cost"]
USEFUL = RULE["smallest_useful"]
STRUCTURES, TASKS = PLAN["final"]["structures"], PLAN["final"]["tasks_per_structure"]
EFFECTS = (0.0, 0.03, 0.05, 0.08, 0.12)

# Variance of the change per structure, seed, structure-by-seed cell, and task noise per cell with 12 tasks.
# E12 values are the hard-task components of e12_diagnosis.json. Its task noise is for 24 tasks, so it is doubled.
E12 = {"online_vs_traces": (0.030123, 0.001706, 0.04825, 2 * 0.003574),
       "online_vs_more": (0.04787, 0.007331, 0.065434, 2 * 0.003255)}
SPREAD = {"narrow": tuple(v / 4 for v in E12["online_vs_traces"][:3]) + E12["online_vs_traces"][3:],  # Assumed: half the SDs.
          "middle": E12["online_vs_traces"], "wide": E12["online_vs_more"]}
# Greedy success of the 12 new development structures after the 2B warm-up in the probe.
START = (0, 0, 2 / 6, 4 / 6, 5 / 6, 5 / 6, 1, 1, 1, 1, 1, 1)


# ---- Decision rule ----

def verdict(low, high, low90, high90):
    """The 95% interval decides better or worse. The 90% interval (two one-sided 5% tests) decides practically equal."""
    if low > 0:
        return "better"
    if high < 0:
        return "worse"
    return "practically equal" if low90 > -USEFUL and high90 < USEFUL else "inconclusive"


def analyze(change):
    """change[seed][structure]: mean change over the tasks of one structure. Every structure has equal weight."""
    change = np.asarray(change, dtype=float)
    if change.ndim != 2 or min(change.shape) < 2 or not np.isfinite(change).all():
        raise ValueError("Expected a complete table with at least two seeds and two structures")
    parts = change.mean(1).tolist(), float(change.mean(0).var(ddof=1)), change.shape[1]
    wide, narrow = interval(*parts), interval(*parts, alpha=0.05)
    result = dict(wide, low90=narrow["low"], high90=narrow["high"])
    return dict(result, verdict=verdict(*(result[k] for k in ("low", "high", "low90", "high90"))),
                below_useful=result["low"] > 0 and result["high"] < USEFUL)


@lru_cache(maxsize=None)
def quantiles(p):
    grid = np.concatenate([np.arange(1, 10, 0.1), np.arange(10, 400, 2.0)])
    return grid, np.array([t_quantile(p, round(float(df), 1)) for df in grid])


def bounds(change, project=None):
    """The rule for many trials at once. change: trials x seeds x structures. Returns mean, 95% and 90% half-widths.
    project: the number of structures to expect a width for, if not that of the data."""
    seeds, structures = change.shape[1:]
    q = change.mean(1).var(axis=1, ddof=1) / (project or structures)
    s = change.mean(2).var(axis=1, ddof=1) / seeds
    df = (q + s) ** 2 / (q * q / (structures - 1) + s * s / (seeds - 1))
    se = np.sqrt(q + s)
    return change.mean((1, 2)), np.interp(df, *quantiles(0.975)) * se, np.interp(df, *quantiles(0.95)) * se


def shares(delta, half95, half90):
    better, worse = delta - half95 > 0, delta + half95 < 0
    equal = ~better & ~worse & (np.abs(delta) + half90 < USEFUL)
    return dict(better=better, worse=worse, equal=equal, inconclusive=~(better | worse | equal))


# ---- Simulation ----

def draw(rng, trials, seeds, structures, tasks, spread, effect):
    """Additive model with the E12 variance parts. No ceiling."""
    structure, seed, cell, noise = spread
    change = np.full((trials, seeds, structures), effect)
    change += math.sqrt(structure) * rng.standard_normal((trials, 1, structures))
    change += math.sqrt(seed) * rng.standard_normal((trials, seeds, 1))
    return change + math.sqrt(cell + noise * TASKS / tasks) * rng.standard_normal(change.shape)


def rates(rng, trials, seeds, structures, spread, shift):
    """True success of both arms when the start is high. Each arm takes half of every change, and stays within 0 and 1."""
    start = rng.choice(START, (trials, 1, structures))
    half = draw(rng, trials, seeds, structures, TASKS, (*spread[:3], 0.0), shift) / 2
    return np.clip(start + half, 0, 1), np.clip(start - half, 0, 1)


def draw_ceiling(rng, trials, seeds, structures, tasks, spread, effect):
    """As draw, but success cannot leave 0 to 1. The shift is chosen so that the true mean change equals effect."""
    low, high = 0.0, 1.5
    for _ in range(25 if effect else 0):
        shift = (low + high) / 2
        a, b = rates(np.random.default_rng(7), 1000, 2, structures, spread, shift)
        low, high = (shift, high) if (a - b).mean() < effect else (low, shift)
    a, b = rates(rng, trials, seeds, structures, spread, low)
    return (rng.binomial(tasks, a) - rng.binomial(tasks, b)) / tasks


MODELS = {"additive": draw, "ceiling": draw_ceiling}


def simulate(*, effect, seeds=5, structures=STRUCTURES, tasks=TASKS, spread="middle", model="additive", trials=20000,
             rng_seed=20261222):
    rng = np.random.default_rng(rng_seed)
    change = MODELS[model](rng, trials, seeds, structures, tasks, SPREAD[spread], effect)
    delta, half95, half90 = bounds(change)
    return dict(effect=effect, seeds=seeds, structures=structures, spread=spread, model=model, trials=trials,
                half_width=float(half95.mean()), covered=float((np.abs(delta - effect) <= half95).mean()),
                **{k: float(v.mean()) for k, v in shares(delta, half95, half90).items()})


RULES = ("fixed", "development", "width", "always", "peek", "leading")


def simulate_extra(*, effect=0.0, first=5, last=10, spread="middle", model="additive", trials=20000, rng_seed=20261223):
    """Extra seeds under six rules, on the same trials.

    `development` is the proposed rule: the half-width comes from new development structures of the same runs, so the
    final scores stay unread. `width` uses the half-width of the final scores. `peek` adds seeds after an inconclusive
    result, `leading` only if GRPO is also ahead. The last two are not allowed and show what they would do.
    """
    rng, extra = np.random.default_rng(rng_seed), PLAN["extra_seeds"]
    dev = extra["development_structures"]
    every = MODELS[model](rng, trials, last, STRUCTURES + dev, TASKS, SPREAD[spread], effect)
    change, seen = every[..., :STRUCTURES], every[:, :first, STRUCTURES:]
    fewer = SPREAD[spread][3] * (TASKS / extra["development_tasks_per_structure"] - 1)
    projected = bounds(seen + math.sqrt(fewer) * rng.standard_normal(seen.shape), project=STRUCTURES)[1]
    one, two = bounds(change[:, :first]), bounds(change)
    early = shares(*one)
    limit = extra["wait_for_january_if_half_width_above"]
    choices = {"fixed": np.zeros(trials, bool), "width": one[1] > limit, "development": projected > limit, "always": np.ones(trials, bool),
               "peek": early["inconclusive"], "leading": early["inconclusive"] & (one[0] > 0)}
    rows = []
    for rule in RULES:
        final = [np.where(choices[rule], b, a) for a, b in zip(one, two)]
        rows.append(dict(rule=rule, effect=effect, first=first, last=last, spread=spread, model=model, trials=trials,
                         extended=float(choices[rule].mean()), half_width=float(final[1].mean()),
                         **{k: float(v.mean()) for k, v in shares(*final).items()}))
    return rows


def pick(scores, tie=PLAN["tuning"]["tie"]):
    """Index of the chosen rate, for scores in the order low, default, high. Within the tie band of the best, the
    default wins, then the lower rate."""
    near = [s >= max(scores) - tie - 1e-12 for s in scores]
    return next(i for i in (1, 0, *range(2, len(scores))) if near[i])


def simulate_tuning(*, gap, best=2, spread="middle", trials=20000, rng_seed=20261224):
    """How often one tuning seed finds the best of three rates when both others are `gap` lower.

    The SD of a run is that of the change between two arms, divided by the square root of 2. Then the bias that a wrong
    rate gives the main comparison, when both arms have the same true curve and tune independently.
    """
    _, seed, cell, _ = SPREAD[spread]
    noise = math.sqrt((seed + cell / 58) / 2 + PLAN["tuning"]["sampling_se"] ** 2)
    true = np.full(3, -gap)
    true[best] = 0
    scores = true + noise * np.random.default_rng(rng_seed).standard_normal((trials, 2, 3))
    chosen = np.array([[pick(arm) for arm in t] for t in scores.tolist()])
    bias = true[chosen[:, 0]] - true[chosen[:, 1]]
    differ = float((bias != 0).mean())
    false = {n: sum(p * (r["better"] + r["worse"]) for p, r in zip((1 - differ, differ), (
        simulate(effect=e, seeds=n, spread=spread, model="ceiling", trials=4000) for e in (0.0, gap)))) for n in (5, 10)}
    return dict(gap=gap, best=("low", "default", "high")[best], spread=spread, run_sd=noise, trials=trials,
                found=float((chosen == best).mean()), mean_loss=float(-true[chosen].mean()), arms_differ=differ,
                false_verdict_5=false[5], false_verdict_10=false[10])


# ---- Cost ----

def price(upper=False):
    cpu, memory = (COST["cpu"][upper], COST["memory_gib"][upper])
    p = COST["usd_per_second"]
    return p["a10"] + cpu * p["cpu_core"] + memory * p["memory_gib"]


def seconds(job, *, updates=64, seeds=5):
    """Expected seconds of one job, from the probe. tune: both arms at one rate. seed: warm-up and both arms."""
    m = {**COST["measured_seconds"], **COST["assumed_seconds"]}
    warm = PLAN["warmup"]["updates"] * m["warmup_update"] + m["process"]
    arm = updates * (m["online_update"] + m["save_state"]) + m["process"]
    return {"tune_warmup": warm,
            "tune": m["container"] + 2 * (arm + m["dev_sampled"] + m["dev_greedy"] + m["process"]),
            "seed": m["container"] + warm + 2 * (arm + m["dev_greedy"] + m["process"]),
            "final": m["container"] + 3 * seeds * (COST["final_batches"] * m["batch"] + m["process"])}[job]


def design_cost(*, name, seeds, rates=3, tuning_updates=64):
    parts = dict(tuning=rates * seconds("tune", updates=tuning_updates) + seconds("tune_warmup") if rates else 0,
                 main=seeds * seconds("seed"), final=seconds("final", seeds=seeds))
    return dict(name=name, seeds=seeds, rates=rates, tuning_updates=tuning_updates, hours=sum(parts.values()) / 3600,
                usd=sum(parts.values()) * price(), **{f"{k}_usd": v * price() for k, v in parts.items()})


def ceiling(job):
    """USD if a job uses its whole time cap and every start-up, at the upper price."""
    limit = COST["limits"]
    return (limit["seconds"][job] + limit["attempts"] * (limit["startup_seconds"] + limit["slack_seconds"])) * price(True)


def may_start(job, spent):
    """The spending guard. A job starts only if its own ceiling and that of the final scoring still fit the budget."""
    return spent + ceiling(job) + (0 if job == "final" else ceiling("final")) <= COST["budget_usd"]


def spending(*, edge, slower=1.0):
    """Follow the rules through December. `slower` multiplies every expected time.

    After the first tuning job the plan stops for a decision if the projected total is above the limit. The extra rate
    needs a projection below the same limit, so it cannot take the money of the main pairs.
    """
    used = lambda job, **k: slower * price() * seconds(job, **k)
    planned, limit = len(PLAN["seeds"]["december"]), COST["stop_if_projected_usd_above"]
    spent = used("tune_warmup") + used("tune")
    projected = spent + 2 * used("tune") + planned * used("seed") + used("final", seeds=planned)
    if projected > limit:
        return dict(edge=edge, slower=slower, stopped=True, extended=False, seeds=0, usd=spent)
    extended, done = edge and projected + used("tune") <= limit, 0
    for _ in range(2 + extended):
        if may_start("tune", spent):
            spent += used("tune")
    while done < planned and may_start("seed", spent):
        spent, done = spent + used("seed"), done + 1
    return dict(edge=edge, slower=slower, stopped=False, extended=extended, seeds=done, usd=spent + used("final", seeds=done))


# ---- Everything in the plan ----

def _run(case):
    name, options = case
    return globals()[name](**options)


def everything(workers=2):
    """About half a minute with two processes."""
    main = [("simulate", dict(effect=e, seeds=n, spread=s, model=m)) for m in MODELS for s in SPREAD for n in (5, 10) for e in EFFECTS]
    more = [("simulate", dict(effect=e, seeds=n, spread=s, model="ceiling", trials=8000))
            for s in SPREAD for n in (6, 7, 9, 20) for e in EFFECTS]
    extra = [("simulate_extra", dict(spread=s, model=m, effect=e)) for m in MODELS for s in SPREAD for e in (0.0, 0.05)]
    tuning = [("simulate_tuning", dict(gap=g, spread=s, best=b)) for s in SPREAD for b in (1, 2) for g in (0.02, 0.05, 0.1)]
    with ProcessPoolExecutor(workers) as pool:
        main, more, extra, tuning = (list(pool.map(_run, cases, chunksize=4)) for cases in (main, more, extra, tuning))
    extra = [row for rows in extra for row in rows]
    cost = [design_cost(**c) for c in (
        dict(name="agreed", seeds=5), dict(name="agreed, extra rate at the edge", seeds=5, rates=4), dict(name="one more pair", seeds=6),
        dict(name="two rates per arm", seeds=7, rates=2), dict(name="half-length tuning", seeds=7, tuning_updates=32),
        dict(name="no tuning", seeds=9, rates=0), dict(name="December and January", seeds=10))]
    guard = [spending(edge=x, slower=s) for x in (False, True) for s in (1.0, 1.15, 1.3)]
    return dict(spread={k: list(v) for k, v in SPREAD.items()}, main=main, more_seeds=more, extra_seeds=extra, tuning=tuning, cost=cost,
                guard=guard, ceilings={j: ceiling(j) for j in COST["limits"]["seconds"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate the E13 decision rule")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = everything()
    text = "{\n" + ",\n".join(
        f' {json.dumps(k)}: ' + ("[\n  " + ",\n  ".join(json.dumps(r) for r in v) + "\n ]" if isinstance(v, list) else json.dumps(v))
        for k, v in result.items()) + "\n}\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)

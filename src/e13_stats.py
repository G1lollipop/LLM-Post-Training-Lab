"""E13 decision rule, its CPU simulation and the session hours on Kaggle. See E13_PLAN.md.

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

from e10_stats import t_quantile

PLAN = json.loads((Path(__file__).resolve().parent / "e13_plan.json").read_text(encoding="utf-8"))
RULE, TIME = PLAN["decision"], PLAN["time"]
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
# One path for real results and for the simulation: bounds, then shares. Every mean and limit is rounded to 12 decimals
# before it is compared, so the order of a sum cannot change a verdict. Real changes are multiples of 1/12 or 1/4, far
# coarser than that.

DECIMALS = 12


def exact(x):
    return np.round(x, DECIMALS)


@lru_cache(maxsize=None)
def quantiles(p):
    grid = np.concatenate([np.arange(1, 10, 0.1), np.arange(10, 400, 2.0)])
    return grid, np.array([t_quantile(p, round(float(df), 1)) for df in grid])


def bounds(change):
    """change: trials x seeds x structures. Returns the mean and the 95% and 90% half-widths of every trial.

    The interval of E10, with t quantiles interpolated from a table. If all seed means are equal and all structure means
    are equal, both variance parts are 0 and so is the width.
    """
    change = np.asarray(change, dtype=float)
    if change.ndim != 3 or min(change.shape[1:]) < 2 or not np.isfinite(change).all():
        raise ValueError("Expected complete tables with at least two seeds and two structures")
    seeds, structures = change.shape[1:]
    by_structure, by_seed = exact(change.mean(1)), exact(change.mean(2))
    flat = (np.ptp(by_structure, axis=1) == 0) & (np.ptp(by_seed, axis=1) == 0)
    q = np.where(flat, 1.0, by_structure.var(axis=1, ddof=1) / structures)  # Any positive number if flat.
    s = np.where(flat, 1.0, by_seed.var(axis=1, ddof=1) / seeds)
    df = (q + s) ** 2 / (q * q / (structures - 1) + s * s / (seeds - 1))
    se = np.where(flat, 0.0, np.sqrt(q + s))
    return exact(change.mean((1, 2))), np.interp(df, *quantiles(0.975)) * se, np.interp(df, *quantiles(0.95)) * se


def shares(delta, half95, half90):
    """Verdict flags. The 95% interval decides better or worse, the 90% interval (two one-sided 5% tests) decides equal."""
    better, worse = exact(delta - half95) > 0, exact(delta + half95) < 0
    equal = ~better & ~worse & (exact(np.abs(delta) + half90) < USEFUL)
    return dict(better=better, worse=worse, equal=equal, inconclusive=~(better | worse | equal))


NAMES = dict(better="better", worse="worse", equal="practically equal", inconclusive="inconclusive")


def analyze(change):
    """The verdict for one table. change[seed][structure]: mean change over the tasks of one structure."""
    table = np.asarray(change, dtype=float)
    delta, half95, half90 = bounds(table[None])
    flag, = [k for k, v in shares(delta, half95, half90).items() if v[0]]
    delta, half95, half90 = float(delta[0]), float(half95[0]), float(half90[0])
    low, high = float(exact(delta - half95)), float(exact(delta + half95))
    return dict(delta=delta, low=low, high=high, low90=float(exact(delta - half90)), high90=float(exact(delta + half90)),
                verdict=NAMES[flag], below_useful=flag == "better" and high < USEFUL, no_spread=half95 == 0,
                seed_changes=exact(table.mean(1)).tolist())


def change_row(arm, other):
    """One row for analyze: arm minus other for one seed. Both are lists of `id`, `structure` and `correct` (0 or 1) on the
    same tasks. Mean over the tasks of a structure. The structures are sorted by name. Use it for every comparison, also
    for an arm minus the warm-up of the same seed."""
    key = lambda rows: {r["id"]: r["structure"] for r in rows}
    if key(arm) != key(other) or not len(arm) == len(other) == len(key(arm)):
        raise ValueError("Expected the same tasks once in both")
    before, by = {r["id"]: r["correct"] for r in other}, {}
    for r in arm:
        by.setdefault(r["structure"], []).append(r["correct"] - before[r["id"]])
    return [float(np.mean(by[k])) for k in sorted(by)]


def scoring_seeds(completed):
    """Seeds of the final scoring: the longest unbroken run of completed pairs from the first main seed.

    Pairs after a gap are left out, so speed cannot select them. An empty list means that nothing may be scored. Fewer than
    all ten seeds also need the owner's decision. The runner saves the list before it opens the final tasks.
    """
    completed, main = list(completed), PLAN["seeds"]["main"]
    if len(set(completed)) != len(completed) or not set(completed) <= set(main):
        raise ValueError("Expected different main seeds")
    run = main[:next((i for i, seed in enumerate(main) if seed not in completed), len(main))]
    return run if len(run) >= PLAN["final_scoring"]["minimum_pairs"] else []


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


# ---- Choice of the learning rate ----

def eligible(scores, start):
    """False for a run that diverged: not finite, or at least 10 points below its warm-up checkpoint."""
    change = np.where(np.isfinite(scores), scores, -np.inf) - start
    return np.where(np.isfinite(change), exact(change), -np.inf) > -PLAN["tuning"]["diverged_below_start"]


def pick(scores, usable, draw):
    """Index of the best usable rate along the last axis, or -1 if none is left. Only an exact tie is decided by `draw`,
    a uniform number from 0 to 1."""
    scores = np.where(usable, exact(np.where(usable, scores, 0.0)), -np.inf)
    tied = usable & (scores == scores.max(-1, keepdims=True))
    count = tied.sum(-1)
    nth = np.floor(np.asarray(draw) * count) + 1
    return np.where(count > 0, (np.cumsum(tied, -1) == np.expand_dims(nth, -1)).argmax(-1), -1)


def pick_both(scores, start, draw):
    """Shared rate for scores of shape ... x arms x rates. A rate that makes one arm diverge is out for both."""
    usable = eligible(scores, start).all(-2)
    return pick(np.where(usable[..., None, :], scores, 0.0).mean(-2), usable, draw)


def tuning_score(records):
    """Score of one run from its development records, each with `structure` and 8 `samples` of 0 or 1, where 1 means
    correct on all 8 databases. Mean over samples, then over the tasks of a structure, then over structures."""
    want, by = PLAN["tuning"], {}
    for r in records:
        if len(r["samples"]) != want["samples"] or not set(r["samples"]) <= {0, 1}:
            raise ValueError("Expected 8 samples of 0 or 1 for every task")
        by.setdefault(r["structure"], []).append(float(np.mean(r["samples"])))
    if (len(records), len(by)) != (want["tasks"], want["structures"]):
        raise ValueError("Incomplete development set")
    return float(np.mean([np.mean(v) for v in by.values()]))


class NoEligibleRate(ValueError):
    """The tuning rule requires the experiment to stop."""


def pick_shared(scores, start):
    """The real selection. scores: arms x rates, NaN for a run that stopped on a non-finite value. start: score of the
    warm-up checkpoint."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (2, len(PLAN["tuning"]["rates"])) or not math.isfinite(start):
        raise ValueError("Expected both arms at every rate and the warm-up score")
    index = int(pick_both(scores, start, np.random.default_rng(PLAN["tuning"]["tie_seed"]).random()))
    if index < 0:
        raise NoEligibleRate("No eligible learning rate. Stop for review.")
    return index


# True success of each arm at the three rates, relative to the best score of `positive`. All invented. The warm-up
# checkpoint is assumed to be 5 points below that best score.
WARMUP = -0.05
CURVES = {
    "identical, clear best": ((-0.05, 0, -0.05), (-0.05, 0, -0.05)),
    "identical, flat": ((0, 0, 0), (0, 0, 0)),
    "crossing, GRPO best at the low rate": ((0.05, 0.02, -0.05), (-0.05, -0.02, 0)),
    "crossing, GRPO best at the high rate": ((-0.05, 0.02, 0.05), (0, -0.02, -0.05)),
    "equal best, far apart": ((0, -0.03, -0.10), (-0.10, -0.03, 0)),
    "equal best, next to each other": ((0, -0.05, -0.10), (-0.05, 0, -0.05)),
    "GRPO diverges at the high rate": ((-0.05, 0, -0.30), (-0.05, -0.02, 0)),
    "every rate does harm": ((-0.15, -0.20, -0.30), (-0.15, -0.20, -0.30)),
}


@lru_cache(maxsize=None)
def outcomes(size, seeds, spread):
    return simulate(effect=size, seeds=seeds, spread=spread, model="ceiling", trials=8000)


def chances(gap, seeds, spread):
    """Chance of each verdict for a true gap between the two trained configurations. A negative gap swaps the arms."""
    row = outcomes(round(abs(gap), 6), seeds, spread)
    swap = {"better": "worse", "worse": "better"} if gap < 0 else {}
    return {k: row[swap.get(k, k)] for k in ("better", "worse", "equal", "inconclusive")}


def choose(curves, method, spread, trials, rng_seed=20261224):
    """Chosen rate index of each arm, trials x 2, or -1 for both if the plan stops. The same functions as in the real
    selection. Development noise per run is the SD of the change between two arms in E12 divided by the square root of 2,
    plus the sampling error of the metric. The warm-up score has only the sampling error."""
    _, seed, cell, _ = SPREAD[spread]
    rng, error = np.random.default_rng(rng_seed), PLAN["tuning"]["sampling_se"]
    scores = np.asarray(curves) + math.sqrt((seed + cell / 58) / 2 + error ** 2) * rng.standard_normal((trials, 2, 3))
    start, draw = WARMUP + error * rng.standard_normal((trials, 1, 1)), rng.random((trials, 2))
    if method == "shared":
        return np.repeat(pick_both(scores, start, draw[:, 0])[:, None], 2, axis=1)
    chosen = pick(scores, eligible(scores, start), draw)
    return np.where((chosen < 0).any(1, keepdims=True), -1, chosen)


def simulate_choice(*, curve, method, spread="middle", seeds=10, trials=20000):
    """One tuning seed, then the main comparison at the chosen rates.

    stopped: no rate was left, so there is no main comparison. The verdict shares and stopped add up to 1. The other
    values are means over the trials that go on, or None if there are none.
    gap: true difference between the chosen configurations. best_gap: between the arms at their own best rates.
    false_for_chosen: a better or worse verdict that is wrong about the chosen configurations.
    against_best: a better or worse verdict that is wrong about the arms at their own best rates.
    """
    curves = np.asarray(CURVES[curve], dtype=float)
    chosen = choose(curves, method, spread, trials)
    best_gap = round(float(curves[0].max() - curves[1].max()), 6)
    result = dict.fromkeys(("better", "worse", "equal", "inconclusive", "false_for_chosen", "against_best"), 0.0)
    go = chosen[(chosen >= 0).all(1)]
    gaps, loss = np.zeros(len(go)), 0.0
    for g, p in np.unique(go, axis=0):
        rows = (go == (g, p)).all(1)
        gap, share = round(float(curves[0, g] - curves[1, p]), 6), float(rows.sum() / trials)
        gaps[rows] = gap
        loss += float(rows.mean()) * float(curves.max(1).sum() - curves[0, g] - curves[1, p]) / 2
        chance = chances(gap, seeds, spread)
        for name, value in chance.items():
            result[name] += share * value
        for name, truth in (("false_for_chosen", gap), ("against_best", best_gap)):
            result[name] += share * (chance["better"] * (truth <= 0) + chance["worse"] * (truth >= 0))
    best = (curves[[0, 1], go] == curves.max(1)).all(1)
    means = dict(both_best=best, rates_differ=go[:, 0] != go[:, 1], mean_gap=gaps, gap_nonzero=gaps != 0,
                 distance=np.abs(gaps - best_gap))
    return dict(curve=curve, method=method, spread=spread, seeds=seeds, trials=trials, best_gap=best_gap,
                stopped=1 - len(go) / trials, rate_shares=[float((go[:, 0] == i).mean()) if len(go) else None for i in range(3)],
                **{k: float(v.mean()) if len(go) else None for k, v in means.items()}, mean_loss=loss if len(go) else None, **result)


# ---- Session hours on two T4s ----
# A session hour uses both T4s and counts once against the quota. `method` is "old" or "fast", see update_choice in the plan.

LEVELS = ("low", "middle", "high")


def parts(method, level="middle"):
    """Session hours of each part, calculated from the times of the speed test. A level uses one speed for every update.

    start: warm-up of seed 60 and its development score. tuning: three rates, one arm per T4. pairs: ten pairs, two at a
    time. final: answers of 30 models, 15 per T4. one_pair: hours of one pair, for information.
    """
    t = {k: v[LEVELS.index(level)] for k, v in TIME["seconds"].items()}
    fixed, online = TIME["assumed_seconds"], PLAN["online"]
    train = [t["train_old"]] * 2 if method == "old" else [t["train_fast_grpo"], t["train_fast_positive"]]
    extra = len(PLAN["update_choice"]["fast"]["diagnosed"]) * t["diagnosed_extra"] if method == "fast" else 0
    arms = [online["updates"] * (t["sample_and_score"] + x + fixed["save_state"]) + extra + fixed["process"] for x in train]
    warm = PLAN["warmup"]["updates"] * (t["warmup_update"] + fixed["save_state"]) + fixed["process"]
    score = TIME["dev_batches"] * t["answer_batch"] + fixed["process"]
    pair, pairs = warm + sum(arms), len(PLAN["seeds"]["main"])
    hours = dict(start=warm + score, tuning=len(PLAN["tuning"]["rates"]) * (max(arms) + score), pairs=math.ceil(pairs / 2) * pair,
                 final=math.ceil(3 * pairs / 2) * (TIME["final_batches"] * t["answer_batch"] + fixed["process"]), one_pair=pair)
    return {k: v / 3600 for k, v in hours.items()}


def total(method, level="middle"):
    """All of E13, with the setup of each session."""
    p = parts(method, level)
    work = p["start"] + p["tuning"] + p["pairs"] + p["final"]
    return work + math.ceil(work / TIME["planned_stop_hours"]) * TIME["assumed_hours"]["session_setup"]


def planned_stop(method, used, week_left, *, final=False):
    """Hours after which the next session must stop by itself, or 0 if it may not start.

    used: session hours of E13 so far. week_left: quota left this week. The hard limit of a session is wind_down later, so
    that much is always kept free. Training sessions also keep the reserve of the final answers.
    """
    if not all(math.isfinite(x) and x >= 0 for x in (used, week_left)):
        raise ValueError("Hours must be known, finite and not negative")
    room = min(TIME["limit_hours"][method] - used - (0 if final else TIME["final_reserve_hours"]), week_left) - TIME["wind_down_hours"]
    least = TIME["final_reserve_hours"] - TIME["wind_down_hours"] if final else TIME["shortest_session_hours"]
    stop = min(TIME["planned_stop_hours"], room)
    return round(stop, 6) if stop >= least - 1e-9 else 0.0


def projected(method, used, finished):
    """Speed gate: session hours of E13 if all training runs as fast as the finished part, with the reserve of the final
    answers and one wind-down. finished: the middle estimate in hours for the work that is done. Above the limit, the plan
    stops for a decision."""
    if not (finished > 0 and math.isfinite(used) and used > 0):
        raise ValueError("Needs finished work")
    training = total(method) - parts(method)["final"]
    return used / finished * training + TIME["final_reserve_hours"] + TIME["wind_down_hours"]


def sessions(method, slower=1.0, weeks=(28.7, 30.0, 30.0)):
    """Follow the guard and the speed gate. `slower` multiplies the middle estimate. weeks: quota of each week in turn."""
    p, setup = parts(method), TIME["assumed_hours"]["session_setup"]
    train, final, first = (slower * x for x in (p["start"] + p["tuning"] + p["pairs"], p["final"], p["start"] + p["tuning"] / 3))
    used, count, week, left = 0.0, 0, 0, list(weeks)
    result = lambda state: dict(method=method, slower=slower, state=state, sessions=count, hours=used, weeks=week + 1)
    if projected(method, first, first / slower) > TIME["limit_hours"][method]:
        used, count = first + setup, 1
        return result("stopped, too slow")
    while train + final > 1e-9:
        last = train <= 1e-9
        stop = planned_stop(method, used, left[week], final=last)
        if not stop:
            if not planned_stop(method, used, 30.0, final=last):
                return result("stopped by the limit")
            if week + 1 == len(left):
                return result("waiting for quota")
            week += 1
            continue
        work = min(stop - setup, final if last else train)
        train, final = (train, final - work) if last else (train - work, final)
        used, count = used + work + setup, count + 1
        left[week] -= work + setup
    return result("complete")


# ---- Everything in the plan ----

def _run(case):
    name, options = case
    return globals()[name](**options)


def everything(workers=2):
    """About a minute with two processes."""
    main = [("simulate", dict(effect=e, seeds=n, spread=s, model=m)) for m in MODELS for s in SPREAD for n in (5, 10) for e in EFFECTS]
    more = [("simulate", dict(effect=e, seeds=20, spread=s, model="ceiling", trials=8000)) for s in SPREAD for e in EFFECTS]
    choice = [("simulate_choice", dict(curve=c, method=m, spread=s)) for s in SPREAD for c in CURVES for m in ("shared", "per arm")]
    with ProcessPoolExecutor(workers) as pool:  # One spread of `choice` per chunk, so that outcomes() is not repeated.
        main, more, choice = (list(pool.map(_run, cases, chunksize=n))
                              for cases, n in ((main, 4), (more, 4), (choice, 2 * len(CURVES))))
    hours = [dict(method=m, level=v, total=total(m, v), **parts(m, v)) for m in ("old", "fast") for v in LEVELS]
    guard = [sessions(m, s) for m in ("old", "fast") for s in (1.0, 1.15, 1.25, 1.4, 1.7)]
    return dict(spread={k: list(v) for k, v in SPREAD.items()}, curves=CURVES, main=main, more_seeds=more, choice=choice, hours=hours,
                guard=guard)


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

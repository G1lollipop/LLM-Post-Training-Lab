"""E14 decision rule, its simulation, the expected hours, and the final report. See E14_PLAN.md.

`python e14_stats.py --simulate e14_simulation.json` repeats the numbers in the plan, in about a minute.
`python e14_stats.py --report results/e14-variety/night-1` gives the verdict, once enough replicates are complete.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

import e14_design as design
from e10_data import check, checksum, read
from e10_stats import t_quantile
from evaluate_gsm8k import _atomic_json

# Assumed spreads (SD) of the change between two arms, as shares of tasks solved: between structures, between training
# runs, and between runs within one structure. Nobody has measured them for this comparison.
SPREADS = dict(narrow=(0.10, 0.03, 0.15), middle=(0.20, 0.05, 0.25), wide=(0.30, 0.08, 0.35))
# Greedy success of the 0.8B model on the 58 structures after 16 warm-up updates, from the probe. 46 of them were trained on.
START = (0,) * 22 + (1 / 6,) * 2 + (0.5,) * 9 + (5 / 6,) + (1,) * 24


# ---- Decision rule ----

def exact(x):
    """Rounded before every comparison, so that the order of a sum cannot change a verdict. As in E13."""
    return np.round(x, 12)


@lru_cache(maxsize=None)
def quantiles(p):
    """Student t quantiles for interpolation. As in E13, but without reading its plan."""
    grid = np.concatenate([np.arange(1, 10, 0.1), np.arange(10, 400, 2.0)])
    return grid, np.array([t_quantile(p, round(float(df), 1)) for df in grid])


def estimate(change, fold):
    """change: trials x replicates x structures. fold: the fold of each structure. Mean, and 95% and 90% half-widths.

    Two variance parts are added. Between structures: the change of each structure, averaged over replicates. Between
    runs: the mean change of each fold, compared between replicates of the same fold. Noise of single cells is in both, so
    the interval is slightly wide.
    """
    change, fold = np.asarray(change, dtype=float), np.asarray(fold)
    trials, replicates, structures = change.shape
    check(replicates >= 2 and structures == len(fold) and np.isfinite(change).all(), "Incomplete table")
    groups = np.unique(fold)
    q = exact(change.mean(1)).var(axis=1, ddof=1) / structures
    s = sum((np.mean(fold == f)) ** 2 * exact(change[:, :, fold == f].mean(2)).var(axis=1, ddof=1) / replicates for f in groups)
    total, dq, ds = q + s, structures - 1, len(groups) * (replicates - 1)
    flat = total == 0
    df = np.where(flat, dq, total ** 2 / np.where(flat, 1, q * q / dq + s * s / ds))
    se = np.sqrt(total)
    return exact(change.mean((1, 2))), np.interp(df, *quantiles(0.975)) * se, np.interp(df, *quantiles(0.95)) * se


def shares(delta, half95, half90):
    useful = read(design.PLAN)["decision"]["smallest_useful"]
    more, fewer = exact(delta - half95) > 0, exact(delta + half95) < 0
    equal = ~more & ~fewer & (exact(np.abs(delta) + half90) < useful)
    return {"structures help more": more, "examples help more": fewer, "practically equal": equal,
            "inconclusive": ~(more | fewer | equal)}


def analyze(change, fold):
    delta, half95, half90 = estimate(np.asarray(change)[None], fold)
    verdict, = [k for k, v in shares(delta, half95, half90).items() if v[0]]
    return dict(delta=float(delta[0]), low=float(exact(delta - half95)[0]), high=float(exact(delta + half95)[0]),
                low90=float(exact(delta - half90)[0]), high90=float(exact(delta + half90)[0]), verdict=verdict)


# ---- Simulation ----

def rates(rng, trials, replicates, fold, spread, shift):
    """True success of both arms. Each takes half of the change around a start from the probe, within 0 and 1."""
    structure, run, cell = spread
    start = rng.choice(START, (trials, 1, len(fold)))
    change = shift + structure * rng.standard_normal((trials, 1, len(fold)))
    change = change + run * rng.standard_normal((trials, replicates, 4))[:, :, fold]
    half = (change + cell * rng.standard_normal((trials, replicates, len(fold)))) / 2
    return np.clip(start + half, 0, 1), np.clip(start - half, 0, 1)


def simulate(effect, spread, replicates=4, trials=2000, tasks=8, seed=20261224):
    """Chance of each verdict when the true mean change is `effect`."""
    fold, low, high = np.arange(58) % 4, 0.0, 1.5
    for _ in range(25 if effect else 0):   # The limits at 0 and 1 shrink a shift, so find the one that gives `effect`.
        shift = (low + high) / 2
        a, b = rates(np.random.default_rng(7), 1000, 2, fold, SPREADS[spread], shift)
        low, high = (shift, high) if (a - b).mean() < effect else (low, shift)
    rng = np.random.default_rng(seed)
    a, b = rates(rng, trials, replicates, fold, SPREADS[spread], low)
    delta, half95, half90 = estimate((rng.binomial(tasks, a) - rng.binomial(tasks, b)) / tasks, fold)
    return dict(effect=effect, spread=spread, replicates=replicates, half_width=float(half95.mean()),
                covered=float((np.abs(delta - effect) <= half95).mean()),
                **{k: float(v.mean()) for k, v in shares(delta, half95, half90).items()})


def hours(level, replicates=None):
    """Hours of the GPU runs. `expected` uses slower E12 work on the same card, `slow` is a guess."""
    plan = read(design.PLAN)
    t, answers = plan["time_seconds"][level], plan["evaluation"]
    batches = [math.ceil(len(f) * answers["tasks_per_structure"] / answers["batch"]) for f in design.folds()]
    one = lambda n: t["start"] + plan["training"]["updates"] * (t["update"] + t["save"]) + n * t["answer_batch"]
    return (replicates or plan["design"]["replicates"]) * 3 * sum(map(one, batches)) / 3600


def everything():
    rows = [simulate(e, s, r) for r in (2, 4, 8) for s in SPREADS for e in (0, 0.05, 0.10)]
    return dict(spreads=SPREADS, hours={k: hours(k) for k in ("expected", "slow")}, power=rows)


# ---- Report ----

def complete_replicates(root):
    """Replicates 0, 1, ... in which all 12 runs are finished, up to the first gap. Speed cannot select them."""
    count = 0
    for r in range(read(design.PLAN)["design"]["replicates"]):
        if not all((root / design.run_name(run) / "done.json").exists() for run in design.runs() if run["replicate"] == r):
            break
        count += 1
    return count


def table(root, replicates, data):
    """Mean score for arm x replicate x structure. Every answer file, task and score is checked."""
    names = design.allowed()
    updates = read(design.PLAN)["training"]["updates"]
    result = {arm: np.full((replicates, len(names)), np.nan) for arm in design.ARMS}
    for run in design.runs():
        if run["replicate"] >= replicates:
            continue
        folder = root / design.run_name(run)
        done = read(folder / "done.json")
        check(done["run"] == run and done["job_sha256"] == checksum(root / "job.json"), f"{folder.name} belongs to another job")
        check(done["updates"] == updates, f"Unfinished training in {folder.name}")
        scores, found = {}, []
        for file, sha in done["answers"].items():
            check(checksum(folder / file) == sha, f"Changed answers in {folder.name}")
            for record in read(folder / file)["records"]:
                check(record["score"] in (0, 1), f"Bad score in {folder.name}")
                found.append((record["id"], record["structure"]))
                scores.setdefault(record["structure"], []).append(record["score"])
        check(found == [(t["id"], t["structure"]) for t in design.evaluation_tasks(run, data)], f"Wrong tasks in {folder.name}")
        for name, values in scores.items():
            result[run["arm"]][run["replicate"], names.index(name)] = np.mean(values)
    return result


def report(root):
    root, plan = Path(root), read(design.PLAN)
    job = read(root / "job.json")
    from e14_run import identity
    check(job == json.loads(json.dumps(identity())), "Code or plan changed since the runs started")
    count = complete_replicates(root)
    check(count >= plan["decision"]["minimum_replicates"], f"Only {count} complete replicates. Nothing may be scored yet")
    check((root / "status.json").exists(), "No status.json, so the state of the run is unknown")
    status = read(root / "status.json")
    check(count == plan["design"]["replicates"] or status["state"] == "time limit",
          "Unfinished. A reduced analysis is only allowed when the time limit has been reached")
    data = design.load(root.parent / plan["tasks_file"])
    scores, fold = table(root, count, data), [next(i for i, f in enumerate(design.folds()) if n in f) for n in design.allowed()]
    compare = lambda a, b: analyze(scores[a] - scores[b], fold)
    primary = compare("structures", "examples")
    secondary = {f"{a} minus {b}": {k: v for k, v in compare(a, b).items() if k != "verdict"} for a, b in plan["decision"]["secondary"]}
    return dict(replicates=count, planned=plan["design"]["replicates"], primary=primary, secondary=secondary,
                means={k: float(v.mean()) for k, v in scores.items()},
                at_floor_in_all_arms=int((sum(v.sum(0) for v in scores.values()) == 0).sum()),
                structures={n: {k: float(v[:, i].mean()) for k, v in scores.items()} for i, n in enumerate(design.allowed())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--simulate", type=Path)
    group.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.simulate:
        _atomic_json(args.simulate, everything())
    else:
        found = report(args.report)
        target = args.report / "report.json"
        check(not target.exists() or read(target) == found, "The report differs from the saved one")
        _atomic_json(target, found)
        print(json.dumps({k: v for k, v in found.items() if k != "structures"}, indent=1))

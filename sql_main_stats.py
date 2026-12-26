"""Decision rule of the main SQL experiment, its simulation, and the planned hours. Needs no torch. See SQL_MAIN_PLAN.md.

    python sql_main_stats.py simulate sql_main_simulation.json      Repeats the table of the plan, about a minute
    python sql_main_stats.py hours                                  Hours for one seed, from the numbers in sql_main_plan.json

A table is a list of runs, one for each seed, and a run is a list of 0 and 1 over the same questions. Databases and seeds are the
two samples: questions of one database are not independent, and other databases or seeds would give other numbers.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e10_data import HERE, check, read
from e13_stats import exact, quantiles
from evaluate_gsm8k import _atomic_json

PLAN = HERE / "sql_main_plan.json"
SEEDS = (3, 4, 5, 8, 10)
EFFECTS = (0.0, 0.03, 0.05, 0.08, 0.12)
# Assumed SDs of the change: between databases, between seeds, and for one seed in one database. Nobody has measured them on Spider.
SPREADS = dict(
    narrow=(0.03, 0.005, 0.03),      # Seeds as in E10 (0.0046 measured). The other two are assumed, E10 had no groups.
    middle=(0.087, 0.021, 0.110),    # Half of GRPO minus traces in E12, because a database mixes many kinds of questions.
    wide=(0.219, 0.086, 0.256))      # GRPO minus more traces in E12, unchanged. One template there is one kind of question.
FLIP, SHARED = 0.16, 0.3             # Share of questions on which two arms differ (0.14 in E10), and its part common to all seeds.
QUESTIONS, DATABASES = 1034, 20      # Of Spider dev, from SPIDER_CHECK.md.


def bounds(change, sizes):
    """change: trials x seeds x databases, mean change of each. sizes: questions of each database.

    The mean over all questions, and the 95% and 90% half-widths. As in E10 and E12, two variance parts are added, so the noise of
    single questions counts twice and the interval is slightly wide.
    """
    change, sizes = np.asarray(change, dtype=float), np.asarray(sizes, dtype=float)
    trials, seeds, groups = change.shape
    check(seeds >= 2 and groups >= 2 and len(sizes) == groups and np.isfinite(change).all(), "Need complete tables, two seeds and two databases")
    weight = sizes / sizes.sum()
    mean = (change.mean(1) * weight).sum(1)
    influence = exact((change.mean(1) - mean[:, None]) * weight * groups)
    q = influence.var(axis=1, ddof=1) / groups
    s = exact((change * weight).sum(2)).var(axis=1, ddof=1) / seeds
    total = q + s
    flat = total == 0
    df = np.where(flat, 1, total ** 2 / np.where(flat, 1, q * q / (groups - 1) + s * s / (seeds - 1)))
    se = np.sqrt(total)
    return exact(mean), np.interp(df, *quantiles(0.975)) * se, np.interp(df, *quantiles(0.95)) * se


def verdicts(delta, half95, half90, useful):
    better, worse = exact(delta - half95) > 0, exact(delta + half95) < 0
    equal = ~better & ~worse & (exact(np.abs(delta) + half90) < useful)
    return {"better": better, "worse": worse, "practically equal": equal, "inconclusive": ~(better | worse | equal)}


def analyze(arm, other, databases, useful):
    """arm, other: one row of 0 and 1 for each seed, paired by seed. databases: the database of each question."""
    arm, other, databases = np.asarray(arm, dtype=float), np.asarray(other, dtype=float), np.asarray(databases)
    check(arm.shape == other.shape and arm.ndim == 2 and arm.shape[1] == len(databases), "Unpaired tables")
    names, sizes = np.unique(databases, return_counts=True)
    change = arm - other
    table = np.stack([change[:, databases == n].mean(1) for n in names], 1)
    delta, half95, half90 = (float(x[0]) for x in bounds(table[None], sizes))
    verdict, = [k for k, v in verdicts(*(np.array([x]) for x in (delta, half95, half90)), useful).items() if v[0]]
    return dict(delta=delta, low=float(exact(delta - half95)), high=float(exact(delta + half95)), low90=float(exact(delta - half90)),
                high90=float(exact(delta + half90)), verdict=verdict, no_spread=half95 == 0, seed_changes=exact(change.mean(1)).tolist(),
                databases_up=int((table.mean(0) > 0).sum()), databases_down=int((table.mean(0) < 0).sum()))


# ---- Simulation ----

def dev_like_sizes():
    """20 database sizes that sum to about 1,034. The spread is that of the held-out part, so that dev stays closed."""
    held = sorted(map(len, read(HERE / "spider_split.json")["parts"]["held_out"]["databases"].values()))
    chosen = np.array(held)[np.linspace(0, len(held) - 1, DATABASES).round().astype(int)]
    return np.maximum(1, (chosen * QUESTIONS / chosen.sum()).round()).astype(int)


def simulate(effect, spread, seeds, trials=4000, seed=20261225, useful=0.03):
    rng, sizes = np.random.default_rng(seed), dev_like_sizes()
    between, run, cell = SPREADS[spread]
    noise = np.sqrt(FLIP / sizes)
    change = (effect + between * rng.standard_normal((trials, 1, DATABASES)) + run * rng.standard_normal((trials, seeds, 1))
              + cell * rng.standard_normal((trials, seeds, DATABASES))
              + noise * (SHARED ** 0.5 * rng.standard_normal((trials, 1, DATABASES)) + (1 - SHARED) ** 0.5 * rng.standard_normal((trials, seeds, DATABASES))))
    delta, half95, half90 = bounds(change, sizes)
    return dict(effect=effect, spread=spread, seeds=seeds, half_width=float(half95.mean()), covered=float((np.abs(delta - effect) <= half95).mean()),
                **{k: float(v.mean()) for k, v in verdicts(delta, half95, half90, useful).items()})


def detectable(spread, seeds, power=0.8):
    """The smallest true gain that is found with this chance, in steps of half a point."""
    return next((e / 200 for e in range(1, 121) if simulate(e / 200, spread, seeds, trials=2000)["better"] >= power), None)


def everything():
    return dict(spreads=SPREADS, flip=FLIP, shared=SHARED, power=[simulate(e, s, n) for n in SEEDS for s in SPREADS for e in EFFECTS],
                detectable=[dict(spread=s, seeds=n, gain=detectable(s, n)) for n in SEEDS for s in SPREADS])


# ---- Hours ----

def grpo_seconds(time):
    """One GRPO update. Questions with only right or only wrong samples are played, but not trained on."""
    return time["sampling"] + time["grpo_update_all_groups"] * time["mixed"]


def control_updates(plan):
    """Supervised updates that take as long on the T4 as all GRPO updates."""
    time = plan["time_seconds"]
    return round(plan["grpo"]["updates"] * grpo_seconds(time) / (time["trace_update"] * time["longer_rl_traces"]))


def hours(plan):
    time = plan["time_seconds"]
    found = dict(sft=plan["sft"]["updates"] * time["trace_update"], grpo=plan["grpo"]["updates"] * grpo_seconds(time),
                 more=plan["more"]["updates"] * time["trace_update"] * time["longer_rl_traces"],
                 sessions=time["sessions_per_seed"] * time["start_and_replay_of_a_session"])
    found = {k: v / 3600 for k, v in found.items()}
    return dict(found, seed=sum(found.values()), minimum=sum(found.values()) * plan["minimum_seeds"], all=sum(found.values()) * len(plan["seeds"]))


def numbers(plan, report):
    """The plan with the numbers of the finished check. Refuses a check that did not pass."""
    check(report["plan_sha256"] == plan["check_plan_sha256"], "The report is not from the approved check")
    check(report["verdict"] == "go", f"The check says {report['verdict']}, so this plan does not hold")
    check(not report["review"]["needed"], "Too many copied results. Decide on a further reward rule first")
    times = report["times"]
    plan = json.loads(json.dumps(plan))
    plan["time_seconds"].update(source="Measured by the check", trace_update=times["trace_update_seconds"], sampling=times["sampling_seconds_per_update"],
                                grpo_update_all_groups=times["update_seconds"], mixed=report["rules"]["mixed_questions"]["value"])
    plan["more"]["updates"] = control_updates(plan)
    plan["open"] = {k: v for k, v in plan["open"].items() if k.startswith("bird.")}
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("simulate", "hours"))
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "simulate":
        _atomic_json(args.output, everything())
    else:
        print(json.dumps(dict(hours(read(PLAN)), control_updates=control_updates(read(PLAN))), indent=1))

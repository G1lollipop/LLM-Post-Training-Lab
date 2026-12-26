"""Decision rule of the main SQL experiment, its simulation, and the planned hours. Needs no torch. See SQL_MAIN_PLAN.md.

    python sql_main_stats.py simulate sql_main_simulation.json      Repeats the table of the plan, about a minute
    python sql_main_stats.py hours                                  Hours for one seed, from the numbers in sql_main_plan.json

A table is a list of runs, one for each seed, and a run is a list of 0 and 1 over the same questions. Databases and seeds are the
two samples: questions of one database are not independent, and other databases or seeds would give other numbers.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

from e10_data import HERE, check, checksum, read
from e13_stats import exact, quantiles
from evaluate_gsm8k import _atomic_json

PLAN = HERE / "sql_main_plan.json"
SEEDS = (3, 5, 8, 10)
EFFECTS = (0.0, 0.03, 0.05, 0.08, 0.12)
# Assumed SDs of the change: between databases, between seeds, and for one seed in one database. Nobody has measured them on Spider.
SPREADS = dict(
    narrow=(0.03, 0.005, 0.03),      # Seeds as on the fresh questions of E10 (0.0046, but 0.0125 on its official test). The others are assumed.
    middle=(0.087, 0.021, 0.110),    # Half of GRPO minus traces in E12, because a database mixes many kinds of questions.
    wide=(0.219, 0.086, 0.256))      # GRPO minus more traces in E12, unchanged. One template there is one kind of question.
FLIP = 0.16                          # Share of questions on which two arms differ (0.14 in E10).
START = (3, 2.5)                     # Beta distribution of the accuracy of a database, mean 55%. Assumed.
QUESTIONS, DATABASES = 1034, 20      # Of Spider dev, from SPIDER_CHECK.md.


def bounds(change, sizes):
    """change: trials x seeds x databases, mean change of each. sizes: questions of each database.

    The mean over all questions, and the 95% and 90% half-widths. Databases and seeds are crossed samples. The variance over databases
    and the one over seeds both contain the interaction, with the noise of single questions, so one estimate of it is subtracted.
    """
    change, sizes = np.asarray(change, dtype=float), np.asarray(sizes, dtype=float)
    trials, seeds, groups = change.shape
    check(seeds >= 2 and groups >= 2 and len(sizes) == groups and np.isfinite(change).all(), "Need complete tables, two seeds and two databases")
    weight = sizes / sizes.sum()
    by_database, by_seed = change.mean(1), (change * weight).sum(2)
    mean = by_seed.mean(1)
    q = exact((by_database - mean[:, None]) * weight * groups).var(axis=1, ddof=1) / groups
    s = exact(by_seed).var(axis=1, ddof=1) / seeds
    rest = exact((change - by_database[:, None] - by_seed[:, :, None] + mean[:, None, None]) * weight * groups)
    r = (rest ** 2).sum((1, 2)) / ((seeds - 1) * (groups - 1) * groups * seeds)
    total = np.maximum(q + s - r, np.maximum(q, s))    # Never below one of its parts.
    flat = total == 0
    parts = q * q / (groups - 1) + s * s / (seeds - 1) + r * r / ((groups - 1) * (seeds - 1))
    df = np.maximum(1, np.where(flat, 1, total ** 2 / np.where(flat, 1, parts)))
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

def held_out_sizes():
    """The 528 questions in 29 databases that the first check has not used, also not in other words."""
    return np.array(read(PLAN)["held_out"]["sizes"])


def dev_like_sizes():
    """20 database sizes that sum to about 1,034. The spread is that of the held-out part, so that dev stays closed."""
    held = sorted(map(len, read(HERE / "spider_split.json")["parts"]["held_out"]["databases"].values()))
    chosen = np.array(held)[np.linspace(0, len(held) - 1, DATABASES).round().astype(int)]
    return np.maximum(1, (chosen * QUESTIONS / chosen.sum()).round()).astype(int)


SETS = dict(spider_dev=dev_like_sizes, held_out=held_out_sizes)


def rates(rng, trials, seeds, groups, spread, shift):
    """True accuracy of both arms for each seed and database, between 0 and 1. Each arm takes half of the change."""
    between, run, cell = SPREADS[spread]
    start = rng.beta(*START, (trials, 1, groups))
    half = (shift + between * rng.standard_normal((trials, 1, groups)) + run * rng.standard_normal((trials, seeds, 1))
            + cell * rng.standard_normal((trials, seeds, groups))) / 2
    return np.clip(start + half, 0, 1), np.clip(start - half, 0, 1)


@lru_cache(maxsize=None)
def shift_for(effect, spread):
    """The limits at 0 and 1 shrink a change. This is the shift after which the mean change is `effect`."""
    low, high = 0.0, 1.0
    for _ in range(20 if effect else 0):
        shift = (low + high) / 2
        a, b = rates(np.random.default_rng(7), 4000, 1, 20, spread, shift)
        low, high = (shift, high) if (a - b).mean() < effect else (low, shift)
    return low


def simulate(effect, spread, seeds, where="spider_dev", trials=4000, seed=20261225, useful=0.03):
    rng, sizes = np.random.default_rng(seed), SETS[where]()
    a, b = rates(rng, trials, seeds, len(sizes), spread, shift_for(effect, spread))
    change = a - b
    # On `flip` of the questions only one arm is right. The change says how often it is the first one.
    flip = np.maximum(np.abs(change), np.minimum(FLIP, np.minimum(a + b, 2 - a - b)))
    up = rng.binomial(sizes, np.clip((flip + change) / 2, 0, 1))
    left = np.maximum(1 - (flip + change) / 2, 1e-9)
    down = rng.binomial(sizes - up, np.clip((flip - change) / 2 / left, 0, 1))
    delta, half95, half90 = bounds((up - down) / sizes, sizes)
    return dict(where=where, effect=effect, spread=spread, seeds=seeds, half_width=float(half95.mean()),
                covered=float((np.abs(delta - effect) <= half95).mean()),
                **{k: float(v.mean()) for k, v in verdicts(delta, half95, half90, useful).items()})


def detectable(spread, seeds, where, power=0.8):
    """The smallest true gain that is found with this chance, in steps of half a point, or None above 30 points."""
    low, high = 0, 60
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if simulate(middle / 200, spread, seeds, where, trials=2000)["better"] >= power else (middle, high)
    return high / 200 if high < 60 else None


def everything():
    cases = [(w, n, s) for w in SETS for n in SEEDS for s in SPREADS]
    return dict(spreads=SPREADS, flip=FLIP, start=START, power=[simulate(e, s, n, w) for w, n, s in cases for e in EFFECTS],
                detectable=[dict(where=w, spread=s, seeds=n, gain=detectable(s, n, w)) for w, n, s in cases])


# ---- Hours, and the rule for the number of updates ----

def grpo_seconds(time):
    """One GRPO update. Questions with only right or only wrong samples are played, but not trained on."""
    return time["sampling"] + time["grpo_update_all_groups"] * time["mixed"]


def hours(plan):
    """T4 hours. `seed` has the three main arms. `more` is the optional fourth arm, for one seed."""
    time = plan["time_seconds"]
    trace = time["trace_update"] * time["longer_rl_traces"]
    found = dict(sft=plan["sft"]["updates"] * time["trace_update"], grpo=plan["grpo"]["updates"] * grpo_seconds(time),
                 same=plan["same"]["updates"] * trace + (plan["grpo"]["updates"] * plan["grpo"]["batch"] / plan["corrections"]["sequences"] * time["sampling"]
                                                         if plan["corrections"]["on"] else 0), sessions=time["sessions_per_seed"] * time["start_and_replay_of_a_session"])
    found = {k: v / 3600 for k, v in found.items()}
    seed, more, once = sum(found.values()), plan["more"]["updates"] * trace / 3600, time["float32_scoring"] / 3600
    return dict(found, seed=seed, more=more, float32=once,
                all=len(plan["seeds"]) * seed + len(plan["more"]["seeds"]) * more + once)


def sized(plan):
    """Fill in updates and seeds from the measured times. This rule was written before anyone saw them:

    1. The most GRPO updates, in steps of `updates_step` between `updates_min` and `updates_max`, for which all seeds fit in `hours`.
    2. If not even the fewest fit, the fewest are used, with as many seeds as fit in `hours_at_minimum`, but at least `minimum_seeds`.
    3. `same` sees exactly the questions of `grpo`, once. `more` gets the T4 time of `grpo`.
    4. If hours are left, `more` runs on the first seeds that fit, but only if these are at least `minimum_seeds`.
    """
    rule, time = plan["size_rule"], plan["time_seconds"]

    def with_updates(updates, seeds):
        new = json.loads(json.dumps(plan))
        questions = updates * new["grpo"]["batch"]
        check(questions % new["same"]["batch"] == 0, "The questions of GRPO do not fill the updates of `same`")
        new["grpo"]["updates"], new["same"]["updates"], new["seeds"] = updates, questions // new["same"]["batch"], rule["seeds"][:seeds]
        new["more"].update(updates=max(1, round(updates * grpo_seconds(time) / (time["trace_update"] * time["longer_rl_traces"]))), seeds=[])
        return new
    count = len(rule["seeds"])
    fitting = [n for n in range(rule["updates_min"], rule["updates_max"] + 1, rule["updates_step"]) if hours(with_updates(n, count))["all"] <= rule["hours"]]
    if not fitting:
        some = [n for n in range(plan["minimum_seeds"], count + 1) if hours(with_updates(rule["updates_min"], n))["all"] <= rule["hours_at_minimum"]]
        check(some, "Not even the smallest design fits. The owner must decide")
        return with_updates(rule["updates_min"], max(some))
    new = with_updates(max(fitting), count)
    found = hours(new)
    extra = min(count, int((rule["hours"] - found["all"]) / found["more"]))
    new["more"]["seeds"] = new["seeds"][:extra] if extra >= plan["minimum_seeds"] else []
    return new


def mixed_share(batches, group):
    """Share of questions with right and wrong answers in a group of this size, from larger groups of the check.
    For each question it averages over all ways to choose the smaller group."""
    found = []
    for record in (r for b in batches for r in b["records"]):
        rewards = [s["reward"] for s in record["samples"]]
        right, size = sum(rewards), len(rewards)
        check(size >= group, "The groups of the check are too small")
        found.append(1 - (math.comb(right, group) + math.comb(size - right, group)) / math.comb(size, group))
    check(found, "No sampled episodes in the check")
    return sum(found) / len(found)


def numbers(plan, folder):
    """The plan with the numbers of the finished check, whose folder has report.json and the sampled episodes."""
    report = read(Path(folder) / "report.json")
    check(report["plan_sha256"] == plan["check_plan_sha256"], "The report is not from the approved check")
    check(report["verdict"] == "go", f"The check says {report['verdict']}, so this plan does not hold")
    check(not report["review"]["needed"], "Too many copied results. Decide on a further reward rule first")
    check("time_seconds" in plan["open"], "The numbers are already in the plan")
    times, plan = report["times"], json.loads(json.dumps(plan))
    mixed = mixed_share([read(p) for p in sorted((Path(folder) / "trained-sampled").glob("batch-*.json"))], plan["grpo"]["group"])
    check(mixed >= plan["minimum_mixed"], f"Only {mixed:.0%} of the groups of {plan['grpo']['group']} are mixed. Too little signal for GRPO")
    plan["time_seconds"].update(source="Measured by the check. float32_scoring from its greedy step", trace_update=times["trace_update_seconds"],
                                sampling=times["sampling_seconds_per_update"], grpo_update_all_groups=times["update_seconds"], mixed=mixed)
    greedy = report["scores"]["trained-greedy"]
    # Twice as long for batches of 8 instead of 16.
    plan["time_seconds"]["float32_scoring"] = 2 * plan["float32"]["questions"] * 2 * greedy["seconds"] / greedy["questions"]
    if plan["corrections"]["on"]:                      # The attempts of the check become a file of the experiment.
        plan["corrections"]["sha256"] = checksum(Path(folder) / "corrections.json")
    plan["open"] = {k: v for k, v in plan["open"].items() if k.startswith("bird.")}
    return sized(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("simulate", "hours"))
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "simulate":
        _atomic_json(args.output, everything())
    else:
        print(json.dumps(hours(read(PLAN)), indent=1))

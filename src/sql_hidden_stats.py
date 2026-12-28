"""What the hidden-schema experiment and its pilot can find. Needs no torch. The interval is the one of sql_main_stats.

    python sql_hidden_stats.py OUTPUT        Repeats the numbers of HIDDEN_SCHEMA_PLAN.md, under a minute

Arms: `grpo` and `self` with one run for each seed, and the untrained `base` with one run in all. So its noise is the same for every seed.
"""
from pathlib import Path
import sys

import numpy as np

from e10_data import HERE, read
from evaluate_gsm8k import _atomic_json
from sql_main_stats import bounds, dev_like_sizes, verdicts

# Different queries of the Spider test split in each of its 40 databases, without 42 whose correct result is empty, NULL or 0. Only counts.
TEST = (15, 15, 16, 16, 17, 18, 19, 19, 20, 20, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 23, 23, 23, 24, 35, 35, 36, 38, 38, 39, 39, 40, 41, 41, 42, 42, 43, 45, 52, 58)
# SDs of a difference of two arms: between databases, between seeds, and for one seed in one database.
# `narrow` is `grpo` minus `same` of the main experiment on Spider dev. `wide` is the base case of the plan, twice as much. Other pairs of that
# experiment had 0.06 to 0.14 between databases (`grpo` minus the untrained model: 0.12) and up to 0.024 between seeds.
SPREADS = dict(narrow=(0.057, 0.017, 0.035), wide=(0.114, 0.034, 0.070))
NOISE = dict(trained=0.105, base=0.285)       # Variance of one question, so that arms differ on 21% and 39% of the questions, as measured.
SEEDS = (2, 3, 4, 5)
BAR = 0.05             # `grpo` must beat the untrained model by more than this. One database flattered that gain by 2.7 and 5.6 points before.
USEFUL = 0.03          # As in the main experiment.
MARGIN = 0.02          # The guard: `grpo` minus `self` on Spider dev with the official suites must be above this.
TRIALS = 4000


def draw(rng, trials, seeds, sizes, spread, gain, more, run):
    """Differences to the untrained model, trials x seeds x databases, of `grpo` and `self`. `gain` is that of `self`, `more` what `grpo` adds.

    One half of the variance is shared by both arms. So each difference, to the model and between the arms, has the same spread.
    `run`: the part of each seed, the same in every test, because it is the same trained model."""
    between, _, cell = (s / 2 ** .5 for s in SPREADS[spread])
    normal, sizes = rng.standard_normal, np.asarray(sizes)
    shared = gain + between * normal((trials, 1, len(sizes))) + run[0][:, :, None] + cell * normal((trials, seeds, len(sizes)))
    shared = shared - normal((trials, 1, len(sizes))) * (NOISE["base"] / sizes) ** .5
    arm = lambda own, extra: shared + extra + own[:, :, None] + between * normal((trials, 1, len(sizes))) + cell * normal((trials, seeds, len(sizes))) + (
        normal((trials, seeds, len(sizes))) * (NOISE["trained"] / sizes) ** .5)
    return arm(run[1], more), arm(run[2], 0)


def simulate(seeds, spread, gain, more, more_dev=None, trials=TRIALS, seed=20261228, margins=(0.0, 0.01, 0.02, 0.03)):
    """`gain`: true gain of `self` on the test. `more`: what `grpo` adds there, on one database. `more_dev`: the same with the official suites."""
    rng, dev = np.random.default_rng(seed), np.maximum(1, dev_like_sizes() // 2)                            # One wording of each dev query, about half.
    run = [SPREADS[spread][1] / 2 ** .5 * rng.standard_normal((trials, seeds)) for _ in range(3)]
    grpo, own = draw(rng, trials, seeds, TEST, spread, gain, more, run)
    first, half, _ = bounds(grpo, TEST)
    second = bounds(grpo - own, TEST)
    found = verdicts(*second, USEFUL)
    a, b = draw(rng, trials, seeds, dev, spread, gain, more if more_dev is None else more_dev, run)
    guard = ((a - b) * dev / dev.sum()).sum(2).mean(1)
    learned = first - half > BAR
    better = {m: found["better"] & (guard > m) for m in margins}
    share = lambda x: float(np.mean(x))
    return dict(seeds=seeds, spread=spread, gain=gain, more=more, more_dev=more if more_dev is None else more_dev,
                learned=share(learned), above_zero=share(first - half > 0), half_width_first=share(half), half_width_second=share(second[1]),
                better_without_guard=share(found["better"]), better={str(m): share(v) for m, v in better.items()},
                both=share(learned & better[MARGIN]), equal=share(found["practically equal"]), worse=share(found["worse"]), inconclusive=share(found["inconclusive"]))


def smallest(seeds, spread, what, power=0.8):
    """The smallest true difference, in half points, that is found with this chance."""
    low, high = 0, 60
    while high - low > 1:
        middle = (low + high) // 2
        case = simulate(seeds, spread, *((middle / 200, 0) if what == "learned" else (0.1, middle / 200)), trials=2000)
        low, high = (low, middle) if (case["learned"] if what == "learned" else case["better"][str(MARGIN)]) >= power else (middle, high)
    return high / 200


# ---- Hours ----

# Seconds on a T4. The time of a sampling batch fits the logs of the main experiment (R2 0.99): 0.9 for each generate(), 0.85 for 1,000 padded input
# tokens, 0.10 for each step of the longest reply. It is applied to the measured greedy episodes of the untrained model, cut by the rule for repeated
# calls. An update takes 3.46 for 1,000 tokens of the mixed groups. 35% mixed groups are assumed. `rollout`: 8 questions, if 32 are played at once.
# RANGE: seconds of an update by this fit and by the one of the review. The sampling has about 7 times more steps than in those logs, so it is a guess
# beyond the measured region. 480 is the review's most likely value with 3 examples.
RANGE = {"examples-0": (340, 380, 420), "examples-3": (400, 435, 480, 600)}
SECONDS = {"examples-0": dict(sampling=293, training=43, save=5, rollout=230), "examples-3": dict(sampling=365, training=65, save=5, rollout=329)}
RUN_OVERHEAD = 0.2     # Hours for the start, the packages and the replay of each run.
PILOT_HOURS = 4.8      # Of a T4, at most: 2.4 hours on two cards.


def hours(prompt, updates, seeds=3):
    """T4 hours. `self` samples the same questions, and then learns until its time is that of `grpo`."""
    time = SECONDS[prompt]
    update = time["sampling"] + time["training"] + time["save"]
    grpo, sampled = updates * update / 3600, updates * time["rollout"] / 3600
    return dict(update_seconds=update, grpo=grpo, self_sampling=sampled, self_training=grpo - sampled, seed=2 * (grpo + RUN_OVERHEAD), pilot=PILOT_HOURS,
                all=seeds * 2 * (grpo + RUN_OVERHEAD) + PILOT_HOURS)


# ---- Pilot ----

PLAN = read(HERE / "sql_hidden_pilot.json")
SETUP = 700            # Seconds until the first episode: packages, downloads, memory test. As in the earlier sessions on Kaggle.


def full_run(prompt, update, seeds=3):
    """The number of updates that the pilot would choose at this time of an update, and the T4 hours. None if the prompt fails the time gate."""
    updates = next((s["updates"] for s in PLAN["full_run"]["sizes"] if update <= s["seconds"]), None)
    grpo = updates * update / 3600 if updates else None
    return dict(prompt=prompt, update_seconds=update, updates=updates, grpo=grpo, all=seeds * 2 * (grpo + RUN_OVERHEAD) + PILOT_HOURS if updates else None)


def pilot_time(prompt, update):
    """One card of the pilot, by the same rules as lane(): rollouts while there is time, then the updates. A batch of rollouts is an update without the
    training."""
    limits, batch = PLAN["limits"], update - SECONDS[prompt]["training"]
    last, most = limits["hours"] * 3600 - 300 - limits["stop_margin_seconds"], PLAN["rollouts"]["questions"] * PLAN["rollouts"]["group"] // PLAN["rollouts"]["sequences"]
    now, batches, updates = SETUP, 0, 0
    while batches < most and now + 1.3 * batch * (batches > 0) < last - PLAN["grpo"]["updates"] * limits["update_reserve_seconds"]:
        now, batches = now + batch, batches + 1
    while updates < PLAN["grpo"]["updates"] and now < last:
        now, updates = now + update, updates + 1
    return dict(prompt=prompt, update_seconds=update, rollout_questions=8 * batches, updates=updates, questions=8 * (batches + updates), hours=now / 3600)
GATES = {k: v for k, v in PLAN["gates"].items() if k not in ("reserved_gib", "update_seconds")}             # Those two are measured almost without error.
GROUP, ALIKE = 4, 0.4  # Samples of one question, and the assumed correlation of their results.
CASES = dict(          # Assumed true shares. The first four should go on, the others should stop. Measured are greedy episodes, one for each question. The pilot counts
                       # sampled ones, which probably repeat less. `mixed` cannot be measured with one episode, so it is a guess in every case.
    as_measured_0_examples=dict(table_missing=0.33, different_tables=0.40, mixed=0.38, guesses=0.12, repeated=0.36),
    as_measured_3_examples=dict(table_missing=0.23, different_tables=0.30, mixed=0.40, guesses=0.05, repeated=0.44),
    repeats_less_when_sampled=dict(table_missing=0.23, different_tables=0.30, mixed=0.40, guesses=0.05, repeated=0.36),
    just_good_enough=dict(table_missing=0.25, different_tables=0.25, mixed=0.35, guesses=0.14, repeated=0.36),
    no_signal=dict(table_missing=0.33, different_tables=0.40, mixed=0.22, guesses=0.05, repeated=0.33),
    search_solved=dict(table_missing=0.14, different_tables=0.14, mixed=0.38, guesses=0.05, repeated=0.20),
    lookups_skipped=dict(table_missing=0.33, different_tables=0.40, mixed=0.38, guesses=0.30, repeated=0.33),
    gets_stuck=dict(table_missing=0.33, different_tables=0.40, mixed=0.38, guesses=0.12, repeated=0.58))


def share_of(rng, trials, questions, share, group, alike):
    """Measured share among `questions` x `group` episodes, which are alike within a question (beta-binomial)."""
    if group == 1:
        return rng.binomial(questions, share, trials) / questions
    scale = 1 / alike - 1
    return rng.binomial(group, rng.beta(share * scale, (1 - share) * scale, (trials, questions))).mean(1) / group


def pilot(questions, updates, right=0.25, trials=4000, seed=1):
    """The chance that a prompt passes each gate, and all of them. Every question brings one group. The repetition is that of the GRPO updates."""
    rng, found = np.random.default_rng(seed), {}
    for name, true in CASES.items():
        passed = {}
        for gate, (side, limit) in GATES.items():
            n, group = dict(table_missing=(questions, GROUP), different_tables=(questions, 1), mixed=(questions, 1),
                            guesses=(round(questions * right * 2), 2), repeated=(updates, GROUP))[gate]      # Right episodes: about two in a question that has any.
            value = share_of(rng, trials, n, true[gate], group, ALIKE)
            passed[gate] = value >= limit - 1e-9 if side == "min" else value <= limit + 1e-9
        found[name] = dict({k: float(v.mean()) for k, v in passed.items()}, all=float(np.logical_and.reduce(list(passed.values())).mean()))
    return found


def chosen(questions, base=0.35, trials=20_000, seed=1):
    """The chance that 3 examples is chosen when both prompts pass, for a true lead in mixed questions. Both prompts get the same questions, but
    their results are taken as independent, which makes the choice look a little noisier than it is."""
    rng, limit = np.random.default_rng(seed), PLAN["choice"]["more_mixed"]
    return {str(lead): float(np.mean((rng.binomial(questions, base + lead, trials) - rng.binomial(questions, base, trials)) / questions >= limit - 1e-9))
            for lead in (0.0, 0.05, 0.10, 0.15, 0.20)}


def everything():
    guard = [simulate(3, s, 0.10, more, dev) for s in SPREADS for more, dev in ((0.05, 0.0), (0.08, 0.0), (0.05, 0.05), (0.08, 0.05), (0.10, 0.07), (0.12, 0.12))]
    return dict(questions=sum(TEST), databases=len(TEST), spreads=SPREADS, noise=NOISE, bar=BAR, useful=USEFUL, margin=MARGIN,
                found_in_80_percent=[dict(seeds=n, spread=s, learned=smallest(n, s, "learned"), better=smallest(n, s, "better")) for s in SPREADS for n in SEEDS],
                outcomes=[simulate(n, s, gain, more) for s in SPREADS for n in (2, 3, 4) for gain, more in ((0.0, 0.0), (0.10, 0.0), (0.10, 0.05), (0.15, 0.05), (0.15, 0.10))],
                guard=guard, gates=GATES, pilot_cases=CASES, pilot={n: pilot(n, 64) for n in (112, 128, 144, 160)}, pilot_least=pilot(PLAN["least"]["questions"], PLAN["least"]["updates"] * PLAN["grpo"]["batch"]),
                three_examples_chosen=chosen(128), pilot_time=[pilot_time(p, u) for p, times in RANGE.items() for u in times],
                full_run=[full_run(p, u) for p, times in RANGE.items() for u in times],
                hours={p: [hours(p, u, n) for u, n in cases] for p, cases in {"examples-0": ((40, 3), (40, 4), (64, 3)), "examples-3": ((32, 3), (32, 4))}.items()})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    result = everything()
    _atomic_json(Path(sys.argv[1]), result)
    for name in ("found_in_80_percent", "outcomes", "guard"):
        for row in result[name]:
            print({k: round(v, 3) if isinstance(v, float) else {m: round(x, 2) for m, x in v.items()} if isinstance(v, dict) else v for k, v in row.items()})
    for name, row in result["pilot"][160].items():
        print(name, {k: round(v, 2) for k, v in row.items()}, "all with fewer questions:", {n: round(r[name]["all"], 2) for n, r in result["pilot"].items()},
              round(result["pilot_least"][name]["all"], 2))
    print(*result["pilot_time"], *result["full_run"], sep="\n")
    print(result["three_examples_chosen"])
    for prompt, rows in result["hours"].items():
        for row in rows:
            print(prompt, {k: round(v, 1) for k, v in row.items()})

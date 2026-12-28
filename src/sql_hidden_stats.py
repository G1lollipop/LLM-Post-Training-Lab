"""What the hidden-schema experiment can find, and its hours. Needs no torch. The interval and the simulation are those of sql_main_stats.

    python sql_hidden_stats.py OUTPUT        Repeats the numbers of HIDDEN_SCHEMA_PLAN.md, about a minute
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from evaluate_gsm8k import _atomic_json
import sql_main_stats as stats

# Different queries of the Spider test split in each of its 40 databases, without 42 whose correct result is empty, NULL or 0. Only counts.
TEST = (15, 15, 16, 16, 17, 18, 19, 19, 20, 20, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 23, 23, 23, 24, 35, 35, 36, 38, 38, 39, 39, 40, 41, 41, 42, 42, 43, 45, 52, 58)
# SDs of `grpo` minus `same` between databases, between seeds, and for one seed in one database, estimated from the main experiment.
# Its one-database scores on Spider dev gave 0.057, 0.017 and 0.035, and those on the held-out questions 0.095, 0.000 and 0.060.
SPREADS = dict(dev=(0.057, 0.017, 0.035), held_out=(0.095, 0.0, 0.060), double=(0.114, 0.034, 0.070))
FLIP = 0.21            # Share of questions on which the two arms differ: 0.19 on dev, 0.21 on the held-out questions.
SEEDS = (3, 4, 5, 6)
EFFECTS = (0.0, 0.03, 0.05, 0.08)


def simulated():
    with patch.dict(stats.SPREADS, SPREADS), patch.dict(stats.SETS, spider_test=lambda: np.array(TEST)), patch.object(stats, "FLIP", FLIP):
        stats.shift_for.cache_clear()
        found = dict(
            questions=sum(TEST), databases=len(TEST), spreads=SPREADS, flip=FLIP,
            found_in_80_percent=[dict(spread=s, seeds=n, gain=stats.detectable(s, n, "spider_test")) for s in SPREADS for n in SEEDS],
            outcomes=[stats.simulate(e, s, n, "spider_test", trials=2000) for s in SPREADS for n in (4, 5) for e in EFFECTS])
    stats.shift_for.cache_clear()
    return found


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    result = simulated()
    _atomic_json(Path(sys.argv[1]), result)
    for row in result["found_in_80_percent"]:
        print(row)
    for row in result["outcomes"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "where"})

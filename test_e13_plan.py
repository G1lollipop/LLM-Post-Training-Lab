"""CPU tests for the E13 plan: decision rule, simulation, tuning choice and cost. They run no model and read no final task."""
import json
import unittest

import numpy as np

import e13_stats as e
from e10_data import HERE, read

SAVED = read(HERE / "e13_simulation.json")


def saved(table, **key):
    row, = [r for r in SAVED[table] if all(r[k] == v for k, v in key.items())]
    return row


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        for bounds, expected in (((0.01, 0.2, 0.02, 0.19), "better"), ((-0.2, -0.01, -0.19, -0.02), "worse"),
                                 ((-0.05, 0.04, -0.04, 0.03), "practically equal"), ((-0.06, 0.05, -0.05, 0.04), "inconclusive"),
                                 ((-0.02, 0.1, -0.01, 0.09), "inconclusive"), ((0.0, 0.04, 0.01, 0.03), "practically equal")):
            self.assertEqual(e.verdict(*bounds), expected, bounds)

    def test_analyze(self):
        rng = np.random.default_rng(1)
        small = rng.normal(0.02, 0.005, (5, 35))
        self.assertEqual((e.analyze(small)["verdict"], e.analyze(small)["below_useful"]), ("better", True))
        self.assertEqual(e.analyze(-small - 0.1)["verdict"], "worse")
        broken = small.copy()
        broken[0, 0] = np.nan
        for bad in (broken, small[:1], small[0]):
            with self.assertRaises(ValueError):
                e.analyze(bad)

    def test_many_trials_match_the_single_rule(self):
        change = np.random.default_rng(2).normal(0.03, 0.2, (20, 5, 35))
        delta, half95, half90 = e.bounds(change)
        for i, table in enumerate(change):
            one = e.analyze(table)
            np.testing.assert_allclose([one["delta"], one["high"] - one["delta"], one["high90"] - one["delta"]],
                                       [delta[i], half95[i], half90[i]], rtol=2e-3)


class SimulationTests(unittest.TestCase):
    def test_spreads_come_from_e12(self):
        contrasts = read(HERE / "e12_diagnosis.json")["contrasts"]
        for name, values in e.E12.items():
            parts = contrasts[name]["hard"]["components"]
            np.testing.assert_allclose(values, [parts["template"], parts["seed"], parts["interaction"], 2 * parts["noise"]])

    def test_saved_rows_can_be_repeated(self):
        for options in (dict(effect=0.0, spread="wide", seeds=5, model="additive"), dict(effect=0.05, spread="middle", seeds=5, model="ceiling")):
            row, again = saved("main", **options), e.simulate(**options)
            for key in ("half_width", "better", "worse", "equal", "inconclusive"):  # Another NumPy may draw other numbers.
                self.assertAlmostEqual(again[key], row[key], delta=0.02)

    def test_ceiling_model_reaches_the_requested_effect(self):
        for effect in (0.0, 0.05, 0.12):
            change = e.draw_ceiling(np.random.default_rng(3), 3000, 5, 35, 12, e.SPREAD["middle"], effect)
            self.assertAlmostEqual(change.mean(), effect, delta=0.004)
            self.assertLessEqual(np.abs(change).max(), 1)

    def test_error_rates(self):
        for row in SAVED["main"]:
            if row["effect"] == 0:
                self.assertLess(row["better"], 0.025, row)
                self.assertLess(row["worse"], 0.025, row)
        for row in SAVED["extra_seeds"]:
            if row["effect"] == 0 and row["rule"] == "development":
                self.assertLess(row["better"] + row["worse"], 0.05, row)

    def test_a_difference_at_the_limit_is_rarely_called_equal(self):
        self.assertLess(max(r["equal"] for r in SAVED["main"] if r["effect"] == e.USEFUL), 0.05)


class TuningTests(unittest.TestCase):
    def test_pick(self):
        for scores, index in (((0.70, 0.71, 0.72), 1), ((0.70, 0.71, 0.74), 2), ((0.75, 0.71, 0.76), 0), ((0.80, 0.71, 0.72), 0),
                              ((0.70, 0.71, 0.75, 0.76), 2), ((0.70, 0.71, 0.75, 0.80), 3), ((0.70, 0.70, 0.72), 1)):
            self.assertEqual(e.pick(scores), index, scores)


class PlanTests(unittest.TestCase):
    def test_settings_match_the_probe(self):
        probe = read(HERE / "sql_probe.json")
        self.assertEqual(e.PLAN["warmup"], probe["warmup"])
        for key in ("batch", "group", "micro", "cap", "temperature"):
            self.assertEqual(e.PLAN["online"][key], probe["online"][key])
        self.assertEqual(e.PLAN["model"]["revision"], probe["models"]["2b"]["revision"])
        self.assertEqual(e.COST["usd_per_second"]["a10"], probe["prices_usd_per_second"]["gpu"]["A10"])

    def test_final_set_counts(self):
        sets = json.loads((HERE / "sql_tasks.json").read_text(encoding="utf-8"))
        self.assertEqual(sets["sets"]["final_new"]["structures"], e.STRUCTURES)
        self.assertEqual(sets["sets"]["final_new"]["tasks"], e.STRUCTURES * e.TASKS)
        classes = list(sets["novelty"].values())
        self.assertEqual({c: classes.count(c) for c in set(classes)}, e.PLAN["final"]["classes"])

    def test_seeds_are_different(self):
        seeds = e.PLAN["seeds"]
        every = [seeds["tuning"], *seeds["december"], *seeds["january"], 0, 9001, *range(42, 54)]
        self.assertEqual(len(every), len(set(every)))

    def test_cost(self):
        self.assertEqual(SAVED["cost"][0], e.design_cost(name="agreed", seeds=5))
        self.assertEqual(SAVED["guard"][0], e.spending(edge=False))
        for edge in (False, True):
            for slower in (0.8, 1.0, 1.1, 1.15, 1.3, 2.0):
                run = e.spending(edge=edge, slower=slower)
                self.assertLess(run["usd"], e.COST["budget_usd"])
                self.assertEqual((run["stopped"], run["seeds"]), (slower > 1.15, 0 if slower > 1.15 else 5))
        for job in ("tune", "seed", "final"):
            self.assertGreater(e.COST["limits"]["seconds"][job], 1.1 * e.seconds(job))
            self.assertFalse(e.may_start(job, e.COST["budget_usd"] - e.ceiling(job) + 0.01))


if __name__ == "__main__":
    unittest.main()

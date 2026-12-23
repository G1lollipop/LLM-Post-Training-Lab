"""CPU tests for the E13 plan: decision rule, simulation, tuning choice and cost. They run no model and read no final task."""
import json
import unittest

import numpy as np

import e13_stats as e
from e10_data import HERE, read
from e10_stats import interval
import sql_probe

SAVED = read(HERE / "e13_simulation.json")


def saved(table, **key):
    row, = [r for r in SAVED[table] if all(r[k] == v for k, v in key.items())]
    return row


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        for delta, half95, half90, expected in ((0.1, 0.09, 0.08, "better"), (-0.1, 0.09, 0.08, "worse"), (0.0, 0.05, 0.04, "equal"),
                                                (0.01, 0.05, 0.04, "inconclusive"), (0.04, 0.06, 0.05, "inconclusive"),
                                                (0.02, 0.02, 0.01, "equal"), (0.1 + 0.2, 0.3, 0.2, "inconclusive")):
            flags = e.shares(*map(np.array, (delta, half95, half90)))
            self.assertEqual([k for k, v in flags.items() if v], [expected], (delta, half95, half90))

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

    def test_interval_is_the_one_from_e10(self):
        for table in np.random.default_rng(2).normal(0.03, 0.2, (20, 10, 35)):
            one, parts = e.analyze(table), (table.mean(1).tolist(), float(table.mean(0).var(ddof=1)), 35)
            for names, alpha in ((("low", "high"), 0.025), (("low90", "high90"), 0.05)):
                old = interval(*parts, alpha=alpha)
                np.testing.assert_allclose([one[k] for k in names], [old["low"], old["high"]], atol=2e-4)

    def test_balanced_table_with_rounding_noise(self):
        """Every seed mean and structure mean is exactly 0, but the sums are not exactly 0 in floating point."""
        table = np.zeros((10, 35))
        table[:3, :3] = np.array([[1, 2, -3], [-4, 0, 4], [3, -2, -1]]) / 12
        rng = np.random.default_rng(4)
        tables = [t for sign in (1, -1) for t in [sign * table] + [
            sign * table[rng.permutation(10)][:, rng.permutation(35)] for _ in range(200)]]
        self.assertTrue(e.shares(*e.bounds(np.stack(tables)))["equal"].all())
        for t in tables:
            one = e.analyze(t)
            self.assertEqual((one["verdict"], one["delta"], one["low"], one["high"], one["no_spread"]), ("practically equal", 0, 0, 0, True))

    def test_order_and_sign(self):
        rng = np.random.default_rng(5)
        swap = {"better": "worse", "worse": "better"}
        for shift in (0, 1, 3):
            table = np.clip(rng.integers(-3, 4, (10, 35)) + shift, -12, 12) / 12
            one = e.analyze(table)
            for _ in range(20):
                mixed = table[rng.permutation(10)][:, rng.permutation(35)]
                self.assertEqual(e.analyze(mixed)["verdict"], one["verdict"])
                self.assertEqual(e.analyze(-mixed)["verdict"], swap.get(one["verdict"], one["verdict"]))

    def test_change_row(self):
        rows = lambda right: [dict(id=i, structure="ab"[i > 0], correct=int(i in right)) for i in range(4)]
        np.testing.assert_allclose(e.change_row(rows({0, 1}), rows({1, 2})), [1, -1 / 3])   # Not 0, the mean over tasks.
        for bad in (rows({0})[1:], rows({0}) + rows({0})[:1], [dict(r, structure="a") for r in rows({0})]):
            with self.assertRaises(ValueError):
                e.change_row(rows({0}), bad)

    def test_no_spread(self):
        for value, name in ((0.0, "practically equal"), (0.1, "better"), (-0.1, "worse"), (0.02, "better")):
            table = np.full((10, 35), value)
            one, many = e.analyze(table), e.bounds(np.stack([table, table]))
            self.assertTrue(one["no_spread"])
            self.assertEqual(one["verdict"], name)
            for key in ("low", "high", "low90", "high90"):
                self.assertAlmostEqual(one[key], value)
            for part, expected in zip(many, (value, 0, 0)):
                np.testing.assert_allclose(part, expected, atol=1e-15)
            shares = e.shares(*many)
            self.assertTrue(shares["equal" if name == "practically equal" else name].all())
        # Spread in only one of the two directions is not a degenerate case.
        for table in (np.tile(np.arange(35) / 100, (10, 1)), np.tile(np.arange(10)[:, None] / 100, (1, 35))):
            self.assertFalse(e.analyze(table)["no_spread"])
            self.assertTrue(np.isfinite(e.bounds(table[None])).all())

    def test_missing_values_stop(self):
        table = np.zeros((2, 5, 35))
        table[1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            e.bounds(table)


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

    def test_a_difference_at_the_limit_is_rarely_called_equal(self):
        self.assertLess(max(r["equal"] for r in SAVED["main"] if r["effect"] == e.USEFUL), 0.05)


class RateTests(unittest.TestCase):
    def test_pick(self):
        every = np.ones(3, bool)
        for scores, draw, index in (((0.70, 0.71, 0.72), 0, 2), ((0.72, 0.71, 0.70), 0.9, 0), ((0.7, 0.7, 0.6), 0.49, 0),
                                    ((0.7, 0.7, 0.6), 0.51, 1), ((0.6, 0.7, 0.7), 0.99, 2), ((0.1 + 0.2, 0.3, 0.0), 0.9, 1)):
            self.assertEqual(e.pick(np.array(scores), every, draw), index, (scores, draw))
        self.assertEqual(e.pick(np.array([0.7, 0.8, 0.9]), np.array([True, True, False]), 0.9), 1)
        self.assertEqual(e.pick(np.array([0.7, 0.8, 0.9]), ~every, 0.9), -1)
        chosen = e.pick(np.full((9000, 3), 0.7), np.ones((9000, 3), bool), np.random.default_rng(6).random(9000))
        self.assertTrue((abs(np.bincount(chosen) - 3000) < 200).all())

    def test_shared_rate(self):
        self.assertEqual(e.pick_shared([[0.70, 0.75, 0.90], [0.70, 0.75, 0.62]], start=0.7), 2)
        self.assertEqual(e.pick_shared([[0.70, 0.75, 0.90], [0.70, 0.75, 0.60]], start=0.7), 1)      # One arm diverged.
        self.assertEqual(e.pick_shared([[0.70, 0.75, 0.90], [0.70, 0.75, np.nan]], start=0.7), 1)
        table = np.array([[0.70, 0.78, 0.74], [0.71, 0.72, 0.80]])
        self.assertEqual(e.pick_shared(table, 0.7), e.pick_shared(table[::-1], 0.7))                 # Arm names do not matter.
        tie = [[0.7] * 3] * 2
        self.assertEqual({e.pick_shared(tie, 0.7) for _ in range(5)}, {e.pick_shared(tie, 0.7)})     # The seed is fixed.
        for bad, start in (([[np.nan] * 3, [0.7] * 3], 0.7), ([[0.5] * 3] * 2, 0.7), ([[0.7] * 3], 0.7), (tie, np.nan)):
            with self.assertRaises(ValueError):
                e.pick_shared(bad, start)

    def test_simulated_selection_is_the_real_one(self):
        rng = np.random.default_rng(7)
        scores = rng.normal(0.65, 0.08, (300, 2, 3))
        many = e.pick_both(scores, np.full((300, 1, 1), 0.7), 0.5)
        self.assertIn(-1, many)
        for table, index in zip(scores, many):
            if index < 0:
                with self.assertRaises(ValueError):
                    e.pick_shared(table, 0.7)
            else:
                self.assertEqual(e.pick_shared(table, 0.7), index)

    def test_mirrored_curves_give_mirrored_gaps(self):
        low, high = (saved("choice", curve=f"crossing, GRPO best at the {k} rate", method="shared", spread="middle") for k in ("low", "high"))
        self.assertAlmostEqual(low["mean_gap"], high["mean_gap"], delta=0.003)

    def test_tuning_score_weights_structures_equally(self):
        sizes = [107] + [1] * 57
        records = [dict(structure=i, samples=[int(i == 0)] * 8) for i, n in enumerate(sizes) for _ in range(n)]
        self.assertAlmostEqual(e.tuning_score(records), 1 / 58)            # Pooled over tasks it would be 107 / 164.
        with self.assertRaises(ValueError):
            e.tuning_score(records[1:])
        with self.assertRaises(ValueError):
            e.tuning_score([dict(records[0], samples=[1] * 7)] + records[1:])

    def test_different_rates_are_counted_by_index(self):
        """With flat curves the arms often get different rates, and still have no true gap."""
        row = e.simulate_choice(curve="identical, flat", method="per arm", trials=2000)
        self.assertGreater(row["rates_differ"], 0.4)
        self.assertEqual((row["gap_nonzero"], row["mean_gap"], row["distance"]), (0, 0, 0))
        self.assertEqual(row["false_for_chosen"], row["against_best"])

    def test_saved_choices(self):
        for row in SAVED["choice"]:
            self.assertAlmostEqual(sum(row[k] for k in ("stopped", "better", "worse", "equal", "inconclusive")), 1)
            self.assertLess(row["false_for_chosen"], 0.05, row)
            if row["method"] == "shared" and row["stopped"] < 1:
                self.assertEqual(row["rates_differ"], 0)
                if row["curve"].startswith("identical"):
                    self.assertEqual(row["gap_nonzero"], 0)

    def test_a_negative_gap_swaps_the_arms(self):
        up, down = e.chances(0.05, 10, "narrow"), e.chances(-0.05, 10, "narrow")
        self.assertEqual((up["better"], up["worse"], up["equal"]), (down["worse"], down["better"], down["equal"]))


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
        for phase in ("december", "january"):
            self.assertAlmostEqual(next(r for r in SAVED["cost"] if r["name"] == phase)["usd"], e.expected(phase))
            for slower in (0.8, 1.0, 1.1, 1.15, 1.25, 1.3, 2.0):
                run = e.spending(phase, slower)
                self.assertLessEqual(run["charged_usd"], e.COST["hard_limit_usd"][phase])
                self.assertEqual(run["state"] == "stopped, too slow", slower > 1.25)
        self.assertEqual([e.spending("december", s)["pairs"] for s in (1.0, 1.1, 1.15, 1.25)], [5, 5, 4, 4])
        self.assertEqual([e.spending("january", s, postponed=1)["state"] for s in (1.0, 1.15, 1.25)], ["complete"] * 3)
        self.assertEqual(SAVED["guard"][0], e.spending("december"))
        self.assertEqual(SAVED["ceilings"], {j: e.ceiling(j) for j in e.COST["limits"]["seconds"]})

    def test_ceiling_is_the_probe_formula(self):
        probe = read(HERE / "sql_probe.json")
        limit, own = probe["limits"], e.COST["limits"]
        overhead = own["attempts"] * (2 * limit["startup_seconds"] + limit["slack_seconds"])
        for job, cap in own["seconds"].items():
            self.assertAlmostEqual(e.ceiling(job), (cap + overhead) * sql_probe.job_rate("fit", upper=True))
            self.assertGreater(cap, 1.35 * e.seconds(job))
        self.assertAlmostEqual(e.ceiling("pair", used=1000, attempts=1), (3500 + 300) * e.price(True))

    def test_guard(self):
        limit = e.COST["hard_limit_usd"]
        self.assertEqual(limit, dict(december=11.5, january=11.5))
        edge = limit["december"] - e.ceiling("pair")                       # No room for a final scoring in December.
        self.assertEqual([e.may_start("december", "pair", edge + d) for d in (-0.01, 0.01)], [True, False])
        edge = limit["january"] - e.ceiling("pair") - e.ceiling("final")
        self.assertEqual([e.may_start("january", "pair", edge + d) for d in (-0.01, 0.01)], [True, False])
        self.assertEqual(e.jobs("december").count("pair") + e.jobs("january").count("pair"), 10)
        self.assertNotIn("final", e.jobs("december"))


if __name__ == "__main__":
    unittest.main()

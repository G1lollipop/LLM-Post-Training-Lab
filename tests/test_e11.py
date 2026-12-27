"""CPU tests for the E11 length analysis. They use synthetic answers and never read results/."""
import json
import unittest

import numpy as np

import e11_analysis as e11
from e10_data import IDS, read
from e11_detectors import body, calculations, loop_end, measure, sentences


class DetectorTests(unittest.TestCase):
    def test_steps_ignore_the_final_line_and_abbreviations(self):
        text = "Mrs. A has 25-3=22 kids. She buys 1.5 kg.\nSo 2*3 = 6.\n#### 6"
        self.assertEqual([text[a:b] for a, b in sentences(text)],
                         ["Mrs. A has 25-3=22 kids.", "She buys 1.5 kg.", "So 2*3 = 6."])
        self.assertEqual(body("a\n#### 5"), "a")

    def test_calculations(self):
        for text, expected in {
            "On day 2 he read 20/100*500 = $1,000.50": [("20 / 100 * 500", "1000.50")],
            "60 minutes * 60 seconds/minute = 3600 = 3600": [("60 * 60", "3600")],
            "2 bulbs x 2 bulbs/bulb = 4 bulbs": [("2 * 2", "4")],
            "20% of 500 = 100, then 5 - 8 = -3": [("20 * 500", "100"), ("5 - 8", "3")],
            "x = 5": [], "an 8-hour day = 480 minutes": [], "he has 5": [],
        }.items():
            self.assertEqual(calculations(text), expected, text)

    def test_repeated_calculation_needs_same_operands_and_result(self):
        x = measure("He has 2+3 = 5.\nShe has 2 + 3 = 5.\nThey have 5+5 = 10.\n#### 10")
        self.assertEqual((x["steps"], x["calculations"], x["distinct"], x["repeated"], x["loop"]), (3, 3, 2, 1, False))

    def test_loops(self):
        exact = "She pays 3*4 = 12 dollars for the pens.\n"
        self.assertIsNone(loop_end(exact * 2))
        self.assertEqual(loop_end(exact * 9), 3 * len(exact))
        drifting = "\n".join(f"He adds {i}+2 = {i + 2} cups." for i in range(20))
        self.assertEqual(drifting[:loop_end(drifting)].count("\n"), 5)
        self.assertIsNone(loop_end("\n".join(drifting.splitlines()[:5])))
        self.assertEqual(loop_end("2." + "3" * 100), 2 + 60)

    def test_token_features(self):
        text = "a 1+1=2.\nb 1+1=2.\nc.\n#### 2"
        x = e11.token_features(text, range(len(text)))  # One token per character.
        self.assertEqual(x, dict(body_tokens=len(body(text)), repeated_tokens=len("b 1+1=2.\n"), stop_tokens=len(text)))


class StatisticsTests(unittest.TestCase):
    def test_ratio_matches_e10_interval_for_a_plain_mean(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 300))
        r = e11.ratio(x, np.ones_like(x))
        direct = e11.interval(x.mean(1), float(x.mean(0).var(ddof=1)), 300)
        for a, b in (("value", "delta"), ("low", "low"), ("high", "high")):
            self.assertAlmostEqual(r[a], direct[b])

    def test_subgroup_mean_and_coverage(self):
        rng, hits = np.random.default_rng(1), 0
        for _ in range(200):
            mask = rng.random((5, 200)) < 0.3
            x = 2 + rng.normal(size=200) + 0.3 * rng.normal(size=(5, 1)) + rng.normal(size=(5, 200))
            r = e11.ratio(x * mask, mask)
            self.assertAlmostEqual(r["value"], x[mask].mean())
            hits += r["low"] <= 2 <= r["high"]
        self.assertGreater(hits, 180)

    def test_shuffled_labels(self):
        flags = np.zeros((5, 400), dtype=bool)
        flags[0, :60] = True
        self.assertLess(e11.shuffled_labels(flags, 2000), 0.01)
        self.assertGreater(e11.shuffled_labels(np.roll(np.eye(5, 400, dtype=bool), 3, 1), 2000), 0.9)

    def test_parts_add_up(self):
        rng, shape = np.random.default_rng(2), (6, 120)
        f = {k: rng.integers(1, 9, shape) for k in ("steps", "distinct", "calculations", "calculation_steps",
                                                    "repeated", "words", "repeated_tokens")}
        f["body_tokens"] = f["steps"] * rng.integers(10, 30, shape)
        f["tokens"] = f["body_tokens"] + rng.integers(4, 7, shape)
        f["stop_tokens"] = f["tokens"]
        f.update({k: rng.random(shape) < 0.3 for k in ("loop", "capped", "correct", "missing_final", "variables",
                                                       "missing_final_uncapped", "any_repeated")})
        f["runaway"] = f["loop"] | f["capped"]
        out = e11.analyze_lengths(f, rng.integers(1, 8, 120), rng.integers(1, 8, 120))
        names = ("neither_runaway", "started_running_away", "stopped_running_away", "both_runaway")
        self.assertAlmostEqual(sum(out["change"][k]["contribution"]["value"] for k in names),
                               out["change"]["all"]["tokens_change"]["value"])
        parts = out["content"]["parts"]
        self.assertAlmostEqual(sum(parts[k]["value"] for k in ("more_steps", "longer_steps", "final_line")),
                               parts["total"]["value"])
        json.dumps(out)


class RecordTests(unittest.TestCase):
    results, published = read("reports/e11_results.json"), read("reports/e10_results.json")["results"]["fresh"]

    def test_labels(self):
        labels = read(e11.LABELS)
        self.assertEqual({s: sum(x["stratum"] == s for x in labels) for s in e11.STRATA}, e11.STRATA)
        self.assertTrue({x["question_sha256"] for x in labels} <= set(read(IDS)["fresh"]))

    def test_results_match_e10(self):
        runs = self.published["runs"].values()
        change = np.mean([r["mean_tokens"] for r in runs]) - self.published["sft"]["mean_tokens"]
        self.assertAlmostEqual(self.results["change"]["all"]["tokens_change"]["value"], change)
        self.assertEqual(self.results["rates"]["capped"]["runs"], [r["capped"] for r in runs])
        self.assertAlmostEqual(sum(v["gain_contribution"]["value"] for v in self.results["by_distinct_change"].values())
                               + self.results["gain_contribution_runaway_pairs"]["value"], self.published["delta"])


if __name__ == "__main__":
    unittest.main()

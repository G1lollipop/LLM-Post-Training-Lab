"""CPU tests for the E12 diagnosis. They use synthetic data and committed aggregates, never results/."""
import unittest

import numpy as np

import e12_diagnosis as d
from e10_data import read
from e12_env import Episode, call_text
from e12_tasks import TEMPLATES, overlap


def task(template, expression, answer):
    return dict(template=template, expression=expression, answer=answer)


def episode(answer, *turns):
    e = Episode(answer)
    for text, ended in turns:
        e.step(text, ended)
    return e.record()


def called(answer, expression, final):
    return episode(answer, (call_text(expression), True), (f"#### {final}", True))


class FailureTests(unittest.TestCase):
    hotel = task(35, "664 * 326 * 794 + 664 * 779", 172389672)
    trip = task(19, "(86930 - 56570) / 15", 2024)
    coats = task(8, "30225 - 30225 * 20 / 100", 24180)

    def test_labels(self):
        for sample, item, label in (
            (called(2024, "(86930 - 56570) / 15", 2024), self.trip, "correct"),
            (called(2024, "86930 - 56570 / 15", 83158), self.trip, "wrong structure"),
            (called(2024, "(86930 - 56570) / 51", 595), self.trip, "wrong number"),
            (called(2024, "(86930 - 86930) / 15", 0), self.trip, "wrong operand"),
            (called(2024, "(86930 - 56570) / 15", 2025), self.trip, "wrong final line"),
            (called(2024, "86930 - 56570 = 30360", 30360), self.trip, "invalid call"),
            (episode(2024, ("#### 5", True)), self.trip, "no call"),
            (episode(2024, ("86930 - 56570", False)), self.trip, "cap"),
            (episode(2024, (call_text("1"), True), (call_text("2"), True)), self.trip, "repeated or forged call"),
            (called(172389672, "664 * 326 * 794 + 779", 1), self.hotel, "wrong structure"),
            # The shipped share instead of the kept share is a reading error, not a copying error.
            (called(24180, "30225 * 0.2", 6045), self.coats, "wrong structure"),
            (called(24180, "30225 * 0.85", 1), self.coats, "wrong number"),
        ):
            self.assertEqual(d.classify(sample, item), label, sample["expression"])

    def test_symbols(self):
        values = d.story_values(self.hotel)
        self.assertEqual(values, dict(a=664, b=326, c=794, e=779))
        self.assertEqual(d.symbolic("(664 * 326) + 7,790", values), "(a*b)+7,790")

    def test_structures(self):
        self.assertTrue(d.same_value("a*(b+c)", "x*y+x*z"))
        self.assertTrue(d.same_value("a-b*c", "z-x*y"))
        self.assertFalse(d.same_value("a*b-c", "a-b*c"))
        self.assertFalse(d.same_value("a*b", "a*b*c"))
        self.assertEqual([d.kind(i) for i in (8, 19, 35)], ["percentage", "brackets", "no brackets"])


class UncertaintyTests(unittest.TestCase):
    def test_components_recover_known_spreads(self):
        rng, found = np.random.default_rng(3), []
        for _ in range(300):
            x = (0.1 * rng.standard_normal((4, 1, 1)) + 0.2 * rng.standard_normal((1, 15, 1))
                 + 0.15 * rng.standard_normal((4, 15, 1)) + 0.5 * rng.standard_normal((1, 15, 10))
                 + 0.4 * rng.standard_normal((4, 15, 10)))
            parts = d.components(x)
            found.append([parts[k] for k in ("seed", "template", "interaction", "noise")])
        # Stable task difficulty is shared by the seeds, so it belongs to the template part: 0.5**2 / 10.
        for got, expected in zip(np.mean(found, 0), (0.01, 0.04 + 0.025, 0.0225, 0.016)):
            self.assertAlmostEqual(got, expected, delta=0.15 * expected)

    def test_interaction_test(self):
        rng = np.random.default_rng(4)
        plain = rng.standard_normal((3, 10, 12))
        self.assertGreater(d.shuffled_interaction(plain, 99), 0.05)
        self.assertEqual(d.shuffled_interaction(plain + 2 * rng.standard_normal((3, 10, 1)), 99), 0.01)

    def test_interaction_test_ignores_main_effects(self):
        rng = np.random.default_rng(7)
        x, seed, template = (rng.standard_normal(size) for size in ((3, 10, 12), (3, 1, 1), (1, 10, 1)))
        self.assertEqual(d.shuffled_interaction(x, 99), d.shuffled_interaction(x + 9 * seed + 9 * template, 99))
        # With large main effects and no interaction, about 5% of p values should be at most 0.05.
        small = sum(d.shuffled_interaction(rng.standard_normal((3, 8, 6)) + 3 * rng.standard_normal((3, 1, 1)), 39, i)
                    <= 0.05 for i in range(200))
        self.assertLess(abs(small / 200 - 0.05), 0.05)

    def test_chance_to_separate(self):
        parts = dict(template=0.04, seed=0.004, interaction=0.05, noise=0.004)
        low, high = (d.chance_to_separate(parts, 5, 44, gap) for gap in (0.03, 0.3))
        self.assertLess(low, 0.1)
        self.assertGreater(high, 0.95)
        self.assertAlmostEqual(d.chance_to_separate(parts, 5, 44, d.half_width(parts, 5, 44)), 0.5)

    def test_projection_reproduces_the_observed_interval(self):
        x = np.random.default_rng(5).standard_normal((3, 22, 24)) + np.arange(3)[:, None, None]
        result = d.uncertainty(x)
        self.assertAlmostEqual(d.half_width(result["components"], 3, 22), result["delta"] - result["low"], places=2)
        self.assertAlmostEqual(sum(result["share_of_mean_variance"].values()), 1)

    def test_carry_over(self):
        start = np.random.default_rng(6).random((3, 5, 4))
        self.assertAlmostEqual(d.carry_over(start, start)["slope"], 1)
        self.assertAlmostEqual(d.carry_over(start, 1 - start)["correlation"], -1)


class SavedResultTests(unittest.TestCase):
    """The committed aggregates must agree with each other and with e12_results.json."""
    @classmethod
    def setUpClass(cls):
        cls.data, cls.e12 = read(d.REPORTS / "e12_diagnosis.json"), read(d.REPORTS / "e12_results.json")

    def test_template_table_gives_the_published_contrasts(self):
        table = self.data["templates"]
        self.assertEqual([t["template"] for t in table], overlap()["templates"]["eval"])
        self.assertTrue(all(t["formula"] == TEMPLATES[t["template"]][1] for t in table))
        for name, (new, old) in d.PAIRS.items():
            for band, tasks in (("hard", 24), ("easy", 8)):
                change = [[(t[band][new][s] - t[band][old][s]) / tasks for t in table] for s in range(3)]
                saved = self.e12["contrasts"][d.SAVED_AS[name]][band]
                for key, value in d.analyze(change).items():
                    np.testing.assert_allclose(value, saved[key], atol=1e-9)
                    np.testing.assert_allclose(value, self.data["contrasts"][name][band][key], atol=1e-6)

    def test_failures_and_changes_add_up(self):
        table = self.data["templates"]
        for band, total in (("hard", 528), ("easy", 176)):
            for arm in d.ARMS:
                for i, seed in enumerate(("51", "52", "53")):
                    self.assertEqual(sum(self.data["failures"][band][arm][seed].values()),
                                     total - sum(t[band][arm][i] for t in table))
        self.assertEqual([c["net"] for c in self.data["paired_changes_hard"]["online_vs_more"].values()], [74, -33, 8])


if __name__ == "__main__":
    unittest.main()

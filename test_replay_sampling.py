import unittest

from replay_sampling import POLICIES, consume, ordered_questions, replay, simulate


class ReplayTests(unittest.TestCase):
    def test_expand_increments_without_double_charging_or_looking_ahead(self):
        row = [(0, 2), (0, 3), (1, 5), (0, 7)]
        self.assertEqual(consume(row, (2, 4, 8, 16), 16), (4, 17, True))
        self.assertEqual(consume(row, (2, 4, 8, 16), 3), (2, 5, False))
        self.assertEqual(consume([(1, 3)] * 16, (2, 4, 8, 16), 16), (16, 48, False))

    def test_dynamic_charges_discarded_uniform_groups(self):
        pool = [[(0, 3)] * 4, [(1, 5), (0, 3)] * 2, [(1, 2)] * 4]
        run = replay("dynamic4", pool, [0, 1, 2], [0, 1, 4], budget=12, target=1)
        self.assertEqual((run["completions"], run["tokens"]), (8, 28))
        self.assertEqual((run["mixed"], run["mixed_tokens"]), (1, 16))
        self.assertEqual(run["hit_target"], 1)

    def test_history_ranking_uses_only_previous_counts_and_preserves_ties(self):
        self.assertEqual(ordered_questions([4, 3, 2, 1, 0], [0, 1, 2, 3, 4]), [2, 3, 1, 4, 0])
        pool = [[(0, 1), (1, 1)] * 8 for _ in range(6)]
        args = pool, list(range(6)), [0, 2, 2, 2, 2, 2]
        self.assertEqual(replay("history4", *args, budget=16)["prior_zero"], 0)
        self.assertEqual(replay("history4_explore", *args, budget=16)["prior_zero"], 1)

    def test_paired_replay_and_budget_invariants(self):
        pool = [[(0, 2)] * 16 if i%3 == 0 else [(0, 2), (1, 2)] * 8 for i in range(128)]
        history = [i % 5 for i in range(128)]
        runs = simulate(pool, history, trials=30)
        self.assertEqual(runs, simulate(pool, history, trials=30))
        policies = runs["policies"]
        for name in POLICIES:
            row = policies[name]["means"]
            self.assertLessEqual(row["completions"], 256)
            self.assertEqual(row["tokens"], row["completions"] * 2)
            self.assertLessEqual(row["mixed"], row["questions"])
            self.assertLessEqual(row["questions"], 128)
        self.assertEqual(policies["dynamic4"]["means"]["hit_target"],
                         policies["fixed4"]["means"]["hit_target"])
        self.assertEqual(policies["fixed4"]["paired_delta_range_95"], [0, 0])

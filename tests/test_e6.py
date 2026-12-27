import unittest
from random import Random

from replay_sampling import ordered_questions
from run_e6 import ARMS, N, SEED, selection


class SelectionTests(unittest.TestCase):
    def test_matched_budget_and_common_order(self):
        history = [i % 5 for i in range(128)]
        arms = selection(history)
        self.assertEqual(arms, selection(history))
        self.assertEqual(tuple(arms), ARMS)
        for arm in arms.values():
            self.assertEqual(len(set(arm)), N)
            self.assertEqual(len(arm), N)
        for a in arms.values():
            for b in arms.values():
                self.assertEqual([i for i in a if i in b], [i for i in b if i in a])

    def test_matches_e5_selection_before_training_shuffle(self):
        history = [0] * 64 + [2] * 64
        order = Random(SEED).sample(range(128), 128)
        arms = selection(history)
        self.assertEqual(set(arms["random"]), set(order[:N]))
        self.assertEqual(set(arms["history"]), set(range(64, 128)))
        reserved = order[:16]
        ranked = ordered_questions(order[16:], history)
        self.assertEqual(set(arms["explore"]), set(reserved + ranked[:48]))

    def test_uniform_history_and_invalid_input(self):
        arms = selection([1] * 128)
        self.assertEqual(arms["random"], arms["history"])
        self.assertEqual(arms["random"], arms["explore"])
        for scores in ([1]*63, [1]*127 + [5], [-1]*128):
            with self.assertRaises(ValueError):
                selection(scores)

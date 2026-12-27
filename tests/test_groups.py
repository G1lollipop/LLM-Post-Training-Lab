import itertools
import unittest
from unittest.mock import Mock

from evaluate_gsm8k import _question_hash
from report_groups import paired_intervals, summarize, uniform_probability, verify_batch
from sample_groups import SIZES, WIDTH


class GroupSizeTests(unittest.TestCase):
    def test_exact_rates_match_exhaustive_subsets(self):
        for k in range(9):
            samples = [1] * k + [0] * (8-k)
            for g in (2, 4, 8):
                groups = list(itertools.combinations(samples, g))
                uniform = sum(len(set(group)) == 1 for group in groups)
                self.assertAlmostEqual(uniform_probability(8, k, g), uniform / len(groups))
        with self.assertRaises(ValueError):
            uniform_probability(4, 2, 8)

    def test_groups_never_cross_questions_or_change_budget(self):
        rows = [[(0, 4)] * WIDTH, [(1, 7)] * WIDTH, [(0, 2), (1, 3)] * (WIDTH//2)]
        for g in SIZES:
            result = summarize(rows, g)
            self.assertEqual(result["groups"] * g, 3*WIDTH)
            self.assertEqual(result["mixed_completions"], WIDTH)
            self.assertEqual(result["mixed_tokens"], 40)
            self.assertEqual(result["distinct_mixed_questions"], 1)
            self.assertAlmostEqual(result["zero_variance_rate"], 2/3)
        with self.assertRaises(ValueError):
            summarize(rows, 3)

    def test_expected_and_observed_are_distinct(self):
        result = summarize([[(1, 1), (1, 1), (0, 1), (0, 1)]] * 128, 2)
        self.assertEqual(result["mixed"], 0)
        self.assertAlmostEqual(result["expected_zero_rate"], 1/3)
        self.assertAlmostEqual(result["expected_mixed_unique_at_256"], 128*2/3)

    def test_bootstrap_pairs_by_question(self):
        deltas = paired_intervals([0, 1, 16, 8], draws=100)
        self.assertEqual(deltas, paired_intervals([0, 1, 16, 8], draws=100))
        self.assertGreater(deltas["2"]["delta_pp"], 0)
        self.assertLess(deltas["16"]["delta_pp"], 0)
        self.assertEqual(paired_intervals([0, 16], draws=10)["8"]["interval_95_pp"], [0, 0])

    def test_audit_rejects_wrong_question_reward_and_partial_rollouts(self):
        tok = Mock(eos_token_id=9)
        tok.decode.return_value = "#### 42"
        row = dict(question="test", answer="#### 42")
        sample = dict(ids=[1,9], status="correct", text="#### 42", reward=1)
        record = dict(question_sha256=_question_hash("test"), samples=[sample] * WIDTH)
        self.assertEqual(list(verify_batch([row], [record], tok)), [[(1, 2)] * WIDTH])
        for changed in (dict(record, question_sha256="wrong"),
                        dict(record, samples=[sample] * (WIDTH-1)),
                        dict(record, samples=[dict(sample, reward=0)] * WIDTH),
                        dict(record, samples=[dict(sample, ids=[1])] * WIDTH)):
            with self.assertRaises(ValueError):
                list(verify_batch([row], [changed], tok))

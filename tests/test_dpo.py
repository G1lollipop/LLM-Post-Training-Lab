import math
import unittest
from decimal import Decimal

import torch
from torch.nn import functional as F

from preference_data import choose
from train_dpo import objective, sequence_logps


def candidate(value, length=3, eos=True):
    return dict(text=f"#### {value}", ids=[1] * length, eos=eos)


class PreferenceTests(unittest.TestCase):
    def test_closest_pair_and_stable_tie(self):
        rows = [candidate(7, 5), candidate(8, 12), candidate(7, 11), candidate(0, 10)]
        self.assertEqual(choose(rows, Decimal(7)), ("mixed", [2, 1]))

    def test_missing_or_incomplete_answers_cannot_supply_negatives(self):
        rows = [candidate("invalid"), candidate(3, eos=False)]
        self.assertEqual(choose(rows, 7), ("no_valid", None))
        self.assertEqual(choose(rows + [candidate(7)], 7), ("valid_only_correct", None))
        self.assertEqual(choose([candidate(7)] * 4, 7), ("all_correct", None))
        self.assertEqual(choose([candidate(0)] * 4, 7), ("all_wrong", None))
        self.assertEqual(choose([candidate(7, eos=False), candidate(2)], 7),
                         ("valid_only_wrong", None))

    def test_logps_are_sums_over_shifted_completion_only(self):
        head = torch.nn.Linear(5, 10, bias=False).requires_grad_(False)
        hidden = torch.randn(2, 5, 5, requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 9, -100], [-100, -100, 2, 4, 9]])
        logp = F.log_softmax(head(hidden), -1)
        ref = torch.stack([logp[0, 1, 1] + logp[0, 2, 9],
                           logp[1, 1, 2] + logp[1, 2, 4] + logp[1, 3, 9]])
        actual = sequence_logps(hidden, labels, head, chunk=2)
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), hidden)[0],
                                   torch.autograd.grad(ref.sum(), hidden)[0])

    def test_loss_gradient_direction_and_detached_reference(self):
        ref = torch.tensor([[-6., -2.]], requires_grad=True)
        policy = ref.detach().clone().requires_grad_()
        loss, margin = objective(policy, ref)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertEqual(margin.item(), 0)
        loss.backward()
        self.assertIsNone(ref.grad)
        self.assertLess(policy.grad[0, 0].item(), 0)
        self.assertGreater(policy.grad[0, 1].item(), 0)
        improved, _ = objective(policy + torch.tensor([[1., -1.]]), ref)
        self.assertLess(improved.item(), loss.item())

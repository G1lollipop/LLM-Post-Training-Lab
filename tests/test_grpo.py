import unittest
from decimal import Decimal

import torch

from train_grpo import TEMP, advantages, outcome, surrogate, token_stats


class GRPOTests(unittest.TestCase):
    def test_reward_requires_eos_and_strict_numeric_match(self):
        gold = Decimal(12)
        self.assertEqual(outcome("#### 12.0", True, gold), "correct")
        self.assertEqual(outcome("#### 12", False, gold), "capped")
        self.assertEqual(outcome("#### 13", True, gold), "wrong")
        self.assertEqual(outcome("12", True, gold), "invalid")

    def test_normalization_is_within_question(self):
        rewards = torch.tensor([[0., 0., 0., 0.], [1., 1., 1., 1.], [0., 1., 0., 0.]])
        a = advantages(rewards)
        self.assertTrue((a[:2] == 0).all())
        torch.testing.assert_close(a[2], torch.tensor([-.25, .75, -.25, -.25]) / .5001)

    def test_unit_ratio_still_has_policy_gradient(self):
        logps = torch.tensor([-1., -3., -2., -4.], requires_grad=True)
        loss = surrogate(logps, torch.tensor([1, 3]), torch.tensor([1., -1.]))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(logps.grad, torch.tensor([-.5, 1/6, 1/6, 1/6]))

    def test_token_statistics_and_gradient(self):
        h = torch.randn(2, 4, 5, requires_grad=True)
        ref = torch.randn_like(h)
        head = torch.nn.Identity()
        labels = torch.tensor([[-100, -100, 2, 3], [-100, 1, -100, -100]])
        lp, lengths, entropy, kl = token_stats(h, ref, labels, head, chunk=2)
        self.assertEqual(lengths.tolist(), [2, 1])
        policy = torch.distributions.Categorical(logits=h[[0,0,1],[1,2,0]] / TEMP)
        frozen = torch.distributions.Categorical(logits=ref[[0,0,1],[1,2,0]] / TEMP)
        expected = policy.log_prob(torch.tensor([2, 3, 1]))
        torch.testing.assert_close(lp, expected)
        self.assertAlmostEqual(entropy, policy.entropy().sum().item(), places=5)
        self.assertAlmostEqual(kl, torch.distributions.kl_divergence(policy, frozen).sum().item(), places=5)
        torch.testing.assert_close(torch.autograd.grad(lp.sum(), h)[0],
                                   torch.autograd.grad(expected.sum(), h)[0])

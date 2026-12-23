"""The fast online update against the old one, on the CPU with a random two-layer Qwen3.5 model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import sql_update
from e12_train import grpo_update
from sql_train import update_settings, weights
from test_e12 import tiny_model

# Questions x samples: mixed, all correct, all wrong, one correct.
REWARDS = torch.tensor([[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.float)
LENGTHS = [(1, 20, 5, 75), (12, 12, 3, 40), (8, 1, 2, 9), (30, 64, 65, 2)]  # Around the block size of 64, and a lone end token.


def samples():
    """Prompts longer and shorter than one block of the linear attention, with answers of different lengths."""
    rng, result = torch.Generator().manual_seed(1), []

    def tokens(count):
        return torch.randint(3, 90, (count,), generator=rng).tolist()
    for size, lengths in zip((70, 64, 31, 130), LENGTHS):
        prompt = tokens(size)
        result += [(prompt + tokens(n), [0] * size + [1] * n) for n in lengths]
    return result


def relative(a, b):
    a, b = (torch.cat([x.flatten() for x in values]).double() for values in (a, b))
    return ((a - b).norm() / a.norm()).item() if a.norm() else b.norm().item()


class SameUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        tiny_model(Path(folder.name))
        cls.path = Path(folder.name) / ".models/Qwen3.5-0.8B"
        mock = patch.object(torch.Tensor, "cuda", lambda t, *a, **k: t)
        mock.start()
        cls.addClassCleanup(mock.stop)

    def policy(self, dtype):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        torch.manual_seed(0)
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(self.path, dtype=dtype, use_kernels=False),
                               LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear"))
        model.add_adapter("reference", model.peft_config["default"])
        for name, p in model.named_parameters():
            if "lora_B" in name:                   # Different for the two adapters, so that the KL is not zero.
                torch.nn.init.normal_(p, std=0.05)
        model.set_adapter("default")
        model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model, [p for p in model.parameters() if p.requires_grad]

    def run_updates(self, update, adv, dtype=torch.float32, steps=3):
        model, params = self.policy(dtype)
        start = [p.detach().clone() for p in params]
        opt, stats, gradients = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.), [], []
        for _ in range(steps):
            stats.append(update(model, opt, params, adv))
            gradients.append([torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in params])
        return stats, gradients, [p.detach() - s for p, s in zip(params, start)]

    def compare(self, adv, gradient, step, dtype=torch.float32, limit=700):
        old = self.run_updates(lambda m, o, p, w: grpo_update(m, o, p, samples(), w, 0, 16), adv, dtype)
        new = self.run_updates(lambda m, o, p, w: sql_update.online_update(m, o, p, samples(), w, 0, diagnosed=True, max_tokens=limit), adv, dtype)
        self.assertLess(relative(old[1][0], new[1][0]), gradient)
        self.assertLess(relative(old[2], new[2]), step)  # After three optimiser steps.
        for a, b in zip(old[0], new[0], strict=True):
            self.assertEqual((a["applied"], a["tokens"]), (b["applied"], b["tokens"]))
            for key in ("grad_norm", "entropy", "kl"):
                self.assertAlmostEqual(a[key], b[key], delta=max(1e-6, abs(a[key]) * step))
        return new

    def test_both_arms(self):
        for arm in ("grpo", "positive"):
            with self.subTest(arm):
                adv = weights(REWARDS, arm).flatten()
                new = self.compare(adv, 3e-6, 2e-3)
                self.assertEqual(new[0][0]["trained"], sum(n for n, w in zip(sum(LENGTHS, ()), adv) if w))

    def test_each_kind_of_group_alone(self):
        for arm in ("grpo", "positive"):
            for row in range(len(REWARDS)):
                rewards = torch.zeros_like(REWARDS)
                rewards[row] = REWARDS[row]
                with self.subTest(arm=arm, row=row):
                    self.compare(weights(rewards, arm).flatten(), 3e-6, 2e-3)

    def test_bf16(self):
        """In bf16 both updates round. The new gradient must be as close to the float32 gradient as the old one."""
        for arm in ("grpo", "positive"):
            adv = weights(REWARDS, arm).flatten()

            def old(model, opt, params, w):
                return grpo_update(model, opt, params, samples(), w, 0, 16)

            def new(model, opt, params, w):
                return sql_update.online_update(model, opt, params, samples(), w, 0, diagnosed=False, max_tokens=700)
            exact, *rounded = (self.run_updates(f, adv, dtype, 1)[1][0] for f, dtype in (
                (old, torch.float32), (old, torch.bfloat16), (new, torch.bfloat16)))
            with self.subTest(arm):
                self.assertLess(relative(exact, rounded[1]), 1.25 * relative(exact, rounded[0]))

    def test_split_groups(self):
        adv = weights(REWARDS, "grpo").flatten()
        parts = list(sql_update.batches(samples(), range(16), 200))
        self.assertGreater(len(parts), 4)
        self.assertEqual(sorted(i for *_, indices in parts for i in indices), list(range(16)))
        self.assertLessEqual(max(len(p) + len(a) * max(map(len, a)) for p, a, _ in parts), 200)
        self.compare(adv, 3e-6, 2e-3, limit=200)

    def test_one_sample_above_the_limit(self):
        """The longest sample has 195 tokens. It must stop the update, and not run above the limit."""
        self.assertEqual(max(len(ids) for ids, _ in samples()), 195)
        self.assertEqual(len(list(sql_update.batches(samples(), [14], 195))), 1)
        self.assertRaisesRegex(ValueError, "longer than max_tokens", list, sql_update.batches(samples(), [14], 194))

    def test_settings(self):
        online = dict(updates=64, micro=16)
        self.assertEqual(update_settings("grpo", online), dict(method="grpo_update", dtype="bfloat16", micro=16))
        shared = dict(updates=64, update=sql_update.PROPOSED)
        self.assertEqual(update_settings("positive", shared), sql_update.PROPOSED)
        for change in (dict(method="fast"), dict(diagnosed=[2, 16]), dict(diagnosed=[]), dict(max_tokens=0), dict(dtype="float16"), dict(extra=1)):
            self.assertRaises(ValueError, update_settings, "grpo", dict(shared, update=dict(sql_update.PROPOSED, **change)))
        self.assertRaisesRegex(ValueError, "does not use micro", update_settings, "grpo", dict(shared, micro=16))

    def test_no_weight_changes_nothing(self):
        """After a real step, so that Adam has momentum that a wrong extra step would apply."""
        def update(model, opt, params, adv):
            return sql_update.online_update(model, opt, params, samples(), adv, 0, diagnosed=False, max_tokens=700)
        model, params = self.policy(torch.float32)
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.)
        first = update(model, opt, params, weights(REWARDS, "grpo").flatten())
        self.assertEqual((first["kl"], first["entropy"]), (None, None))
        before = [p.detach().clone() for p in params]
        moments = [opt.state[p]["exp_avg"].clone() for p in params]
        for run in (update, lambda m, o, p, w: grpo_update(m, o, p, samples(), w, 0, 16)):
            stats = run(model, opt, params, torch.zeros(16))
            self.assertEqual((stats["applied"], stats["grad_norm"]), (False, 0))
            self.assertTrue(all(torch.equal(p, b) for p, b in zip(params, before)))
            self.assertTrue(all(torch.equal(opt.state[p]["exp_avg"], m) for p, m in zip(params, moments)))

    def test_nonfinite_weight(self):
        model, params = self.policy(torch.float32)
        with self.assertRaisesRegex(ValueError, "Nonfinite loss"):
            sql_update.online_update(model, torch.optim.AdamW(params), params, samples(), torch.full((16,), torch.nan), 0, diagnosed=False, max_tokens=700)
        with torch.no_grad():
            params[0].fill_(torch.nan)
        with self.assertRaisesRegex((ValueError, RuntimeError), "Nonfinite loss|non-finite"):
            sql_update.online_update(model, torch.optim.AdamW(params), params, samples(), torch.ones(16), 0, diagnosed=False, max_tokens=700)


if __name__ == "__main__":
    unittest.main()

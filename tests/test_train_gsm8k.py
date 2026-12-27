import unittest

import torch

import train_gsm8k as sft
from report_sft import compare


class SFTTests(unittest.TestCase):
    def test_comparison_rejects_prompt_and_model_drift(self):
        summary = dict(dataset={}, settings={"limit": 1}, evaluated_question_hashes=["q"],
                       model=dict(weights_sha256={"model": "a"}, config_sha256="b",
                                  dtype="bfloat16", attention_implementation="sdpa"))
        rows = [dict(prompt="original", strict_correct=False, question_sha256="q", strict_prediction=None)]
        changed = [dict(rows[0], strict_correct=True, strict_prediction="1")]
        counts = compare(summary, summary, rows, changed)
        self.assertEqual(counts["after_only"], 1)
        self.assertEqual(counts["gains_from_invalid_baseline_format"], 1)
        with self.assertRaisesRegex(ValueError, "prompts"):
            compare(summary, summary, rows, [dict(changed[0], prompt="changed")])
        with self.assertRaisesRegex(ValueError, "weights_sha256"):
            compare(summary, dict(summary, model=dict(summary["model"], weights_sha256={})), rows, changed)

    def test_holdout_excluded_and_order_independent(self):
        rows = [dict(question=str(i), answer=str(i)) for i in range(600)]
        pool = sft.training_pool(rows)
        self.assertEqual(len(pool), 344)
        self.assertEqual(pool, sft.training_pool(rows[::-1]))
        dev = {r["question"] for r in sft.select_dev_holdout(rows)}
        self.assertFalse(dev.intersection(r["question"] for r in pool))

    def test_calculator_annotations(self):
        self.assertEqual(sft.target_text("Cost: 3*4=<<3*4=12>>12.\n#### 12"),
                         "Cost: 3*4=12.\n#### 12")
        with self.assertRaises(ValueError):
            sft.target_text("missing answer")

    def test_prompt_and_padding_masked_eos_included(self):
        x, mask, y = sft.collate([([5, 6, 2, 9], 2), ([1, 3, 9], 1)], 0)
        self.assertEqual(x.tolist(), [[5, 6, 2, 9], [1, 3, 9, 0]])
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(y.tolist(), [[-100, -100, 2, 9], [-100, 3, 9, -100]])

    def test_chunked_loss_and_gradient_match_full_logits(self):
        head = torch.nn.Linear(4, 10, bias=False).requires_grad_(False)
        hidden = torch.randn(2, 4, 4, requires_grad=True)
        labels = torch.tensor([[-100, -100, 2, 9], [-100, 3, 9, -100]])
        ref = torch.nn.functional.cross_entropy(
            head(hidden[:, :-1]).flatten(0, 1), labels[:, 1:].flatten())
        actual = sum(sft.completion_loss(h, y, head, 4, chunk=1)
                     for h, y in zip(hidden.split(1), labels.split(1)))
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(torch.autograd.grad(actual, hidden)[0],
                                   torch.autograd.grad(ref, hidden)[0])

    def test_bucket_keeps_examples_once(self):
        group = [([i] * i, 1) for i in [4, 6, 2, 3, 5]]
        batches = list(sft.batches(group, 10))
        self.assertEqual(sorted(x for b in batches for x in b), sorted(group))
        self.assertTrue(all(max(len(x[0]) for x in b) * len(b) <= 10 for b in batches))

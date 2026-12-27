import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import evaluate_gsm8k as ev
from audit_gsm8k import paired_counts, score
from report_validation import exact_mcnemar


class EvaluationTests(unittest.TestCase):
    def test_fresh_window_complements_first_64(self):
        dev = list(range(1, 257))
        earlier = ev.dev_window(dev, 0, 64)
        fresh = ev.dev_window(dev, 64, 192)
        self.assertEqual(earlier + fresh, dev)
        self.assertEqual((fresh[0], fresh[-1]), (65, 256))
        for offset, limit in [(-1, 2), (0, 0), (64, 193), (256, 1)]:
            with self.assertRaises(ValueError):
                ev.dev_window(dev, offset, limit)

    def test_exact_paired_test(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(3, 3), 1)
        self.assertEqual(exact_mcnemar(0, 6), 2 / 64)
        self.assertEqual(exact_mcnemar(7, 1), 18 / 256)
        self.assertEqual(exact_mcnemar(1, 7), exact_mcnemar(7, 1))

    def test_paired_outcomes_and_mismatched_order(self):
        def rows(values):
            return [dict(question_sha256=str(i), strict_correct=v) for i, v in enumerate(values)]
        before = rows([True, True, False, False, False])
        after = rows([True, False, True, True, False])
        self.assertEqual(paired_counts(before, after),
                         dict(both=1, before_only=1, after_only=2, neither=1))
        with self.assertRaises(ValueError):
            paired_counts(before, after[::-1])

    def test_same_v3_user_message_in_both_modes(self):
        tokenizer = Mock()
        ev.render_prompt(tokenizer, "How many?", "v3")
        ev.render_prompt(tokenizer, "How many?", "v3", thinking=True)
        off, on = tokenizer.apply_chat_template.call_args_list
        self.assertEqual(off.args, on.args)
        self.assertIn("step by step", on.args[0][0]["content"])
        self.assertFalse(off.kwargs["enable_thinking"])
        self.assertTrue(on.kwargs["enable_thinking"])

    def test_answer_channel_only(self):
        self.assertEqual(ev.answer_tokens([4, 2], None), ([4, 2], False))
        self.assertEqual(ev.answer_tokens([4, 2], 9), ([], True))
        self.assertEqual(ev.answer_tokens([4, 9], 9), ([], False))
        self.assertEqual(ev.answer_tokens([4, 9, 2, 3], 9), ([2, 3], False))
        self.assertEqual(ev.answer_tokens([9, 4, 9, 2], 9), ([2], False))

    def test_audit_allows_one_final_period_only(self):
        examples = [dict(question=str(i), question_sha256=str(i), answer="#### 0.5")
                    for i in range(3)]
        rows = [dict(question=str(i), question_sha256=str(i), completion=text,
                     strict_correct=False, capped=False)
                for i, text in enumerate(("#### 0.5.", "#### 0.5..", "0.5."))]
        result = score(rows, examples)
        self.assertEqual(result["strict_correct"], 0)
        self.assertEqual(result["optional_period_correct"], 1)
        with self.assertRaises(ValueError):
            score(rows[::-1], examples)

    def test_holdout_is_order_independent_and_unique(self):
        rows = [{"question": str(i), "answer": str(i)} for i in range(300)]
        selected = ev.select_dev_holdout(rows + rows[:3])
        self.assertEqual(selected, ev.select_dev_holdout(rows[::-1]))
        self.assertEqual(len({item["question_sha256"] for item in selected}), 256)
        expected = sorted(range(300), key=lambda i: hashlib.sha256(f"42:{i}".encode()).digest())
        self.assertEqual([int(item["question"]) for item in selected], expected[:256])
        with self.assertRaises(ValueError):
            ev.select_dev_holdout(rows + [{"question": "0", "answer": "different"}])

    def test_prompt_has_one_user_message_and_thinking_disabled(self):
        tokenizer = Mock()
        ev.render_prompt(tokenizer, "How many?")
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": ev.PROMPT_TEMPLATE.format(question="How many?")}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    def test_eos_at_limit_and_padding(self):
        trim = ev.trim_generated_tokens
        self.assertEqual(trim([3, 9, 0], [9], 0, 3), ([3, 9], True, False))
        self.assertEqual(trim([3, 9], [9], 9, 2), ([3, 9], True, False))
        self.assertEqual(trim([3, 4], [9], 0, 2), ([3, 4], False, True))

    def test_missing_format_and_capped_rows_stay_in_denominator(self):
        rows = [
            dict(strict_correct=True, strict_prediction="0", fallback_correct=True,
                 fallback_prediction="0", actual_new_tokens=10, capped=False),
            dict(strict_correct=False, strict_prediction=None, fallback_correct=True,
                 fallback_prediction="1", actual_new_tokens=20, capped=True),
        ]
        metrics = ev._aggregate(rows)
        self.assertEqual(metrics["strict_accuracy"], 0.5)
        self.assertEqual(metrics["fallback_only_correct_count"], 1)
        self.assertEqual(metrics["capped_rate"], 0.5)
        self.assertEqual(metrics["generated_tokens_mean"], 15)

    def test_preserve_results_and_reject_wrong_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            old = folder / "summary.json"
            old.write_text("previous", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                ev._prepare_output(folder)
            self.assertEqual(old.read_text(encoding="utf-8"), "previous")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ev.load_training_examples(old)

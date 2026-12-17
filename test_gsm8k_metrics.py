"""Unit tests for GSM8K numeric answer parsing."""

import unittest
from decimal import Decimal

import gsm8k_metrics


class GoldParsingTests(unittest.TestCase):
    def test_parse_gold_reads_last_answer_line(self):
        self.assertEqual(
            gsm8k_metrics.parse_gold("Work it out.\n#### 1,234.50\n"),
            Decimal("1234.50"),
        )

    def test_parse_gold_accepts_sign_and_plain_integer(self):
        self.assertEqual(gsm8k_metrics.parse_gold("Explanation\n#### -42"), Decimal("-42"))

    def test_parse_gold_rejects_missing_or_malformed_final_answer(self):
        invalid = (
            "",
            "There is no answer marker.",
            "#### 42\nadditional text",
            "#### 1,23",
            "#### 1,234,56",
            "#### 12 apples",
            "#### 1.",
            "#### +",
        )
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                gsm8k_metrics.parse_gold(text)


class PredictionParsingTests(unittest.TestCase):
    def test_parse_prediction_requires_marker_on_final_nonblank_line(self):
        self.assertEqual(
            gsm8k_metrics.parse_prediction("Reasoning\n\n#### +1,000.25\n  "),
            Decimal("1000.25"),
        )
        self.assertIsNone(gsm8k_metrics.parse_prediction("The answer is 42"))
        self.assertIsNone(gsm8k_metrics.parse_prediction("#### 42\nfinal note"))

    def test_parse_prediction_rejects_trailing_text_and_bad_formatting(self):
        for text in ("#### 42 because", "#### 1,23", "#### 1.2.3", "#### 42x"):
            with self.subTest(text=text):
                self.assertIsNone(gsm8k_metrics.parse_prediction(text))

    def test_parse_prediction_does_not_raise_on_non_string(self):
        self.assertIsNone(gsm8k_metrics.parse_prediction(None))  # type: ignore[arg-type]


class FallbackParsingTests(unittest.TestCase):
    def test_parse_fallback_returns_last_well_formed_number(self):
        self.assertEqual(
            gsm8k_metrics.parse_fallback("Earlier: 8, then the result is -1,234.50."),
            Decimal("-1234.50"),
        )

    def test_parse_fallback_accepts_sentence_punctuation_and_large_integers(self):
        self.assertEqual(gsm8k_metrics.parse_fallback("The result is 9007199254740993."), Decimal("9007199254740993"))
        self.assertEqual(gsm8k_metrics.parse_fallback("The answer is 42."), Decimal("42"))
        self.assertEqual(gsm8k_metrics.parse_fallback("Total: 1,234, then done."), Decimal("1234"))

    def test_parse_fallback_ignores_embedded_or_partial_numbers(self):
        for text in ("abc123", "1,23", "1,234,56", "1.2.3", ".5", "x-42", "9e10", "1/2", "1 / 2"):
            with self.subTest(text=text):
                self.assertIsNone(gsm8k_metrics.parse_fallback(text))

    def test_parse_fallback_returns_none_for_non_string(self):
        self.assertIsNone(gsm8k_metrics.parse_fallback(None))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

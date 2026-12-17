import unittest

import benchmark


class ParsingTests(unittest.TestCase):
    def test_parse_csv_ints_accepts_commas_and_whitespace(self):
        self.assertEqual(benchmark.parse_csv_ints("128, 256 512"), [128, 256, 512])

    def test_parse_csv_ints_rejects_invalid_values(self):
        for value in ("", "0", "-2", "128,abc", "128,128"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                benchmark.parse_csv_ints(value)

    def test_parse_methods_normalizes_and_rejects_unknown_or_duplicate(self):
        self.assertEqual(benchmark.parse_methods("SFT, dpo grpo"), ["sft", "dpo", "grpo"])
        with self.assertRaises(ValueError):
            benchmark.parse_methods("sft,other")
        with self.assertRaises(ValueError):
            benchmark.parse_methods("grpo,grpo")


class ResultTests(unittest.TestCase):
    def test_classify_failure_distinguishes_oom(self):
        self.assertEqual(benchmark.classify_failure("CUDA out of memory while allocating"), "oom")
        self.assertEqual(benchmark.classify_failure(RuntimeError("other runtime issue")), "failed")

    def test_count_batch_tokens_handles_sft_dpo_and_grpo_masks(self):
        self.assertEqual(benchmark.count_batch_tokens({"attention_mask": [[1, 1, 0], [1, 0, 0]]}), 3)
        self.assertEqual(
            benchmark.count_batch_tokens({
                "chosen_attention_mask": [[1, 1]],
                "rejected_attention_mask": [[1, 0]],
            }),
            3,
        )
        self.assertEqual(
            benchmark.count_batch_tokens({"prompt_mask": [[1, 1]], "completion_mask": [[1, 1, 0]]}),
            4,
        )
        self.assertEqual(
            benchmark.count_batch_tokens({"attention_mask": [[1]], "prompt_mask": [[1]], "completion_mask": [[1]]}),
            1,
        )

    def test_count_batch_tokens_falls_back_to_unmasked_labels(self):
        self.assertEqual(benchmark.count_batch_tokens({"labels": [[1, -100, 2], [-100, 3, -100]]}), 3)
        self.assertIsNone(benchmark.count_batch_tokens({"input_ids": [[1, 2]]}))

    def test_summarize_steps_reports_throughput_and_missing_counts(self):
        summary = benchmark.summarize_steps([
            {"seconds": 2.0, "tokens": 100},
            {"seconds": 3.0, "tokens": 150},
        ])
        self.assertEqual(summary["timed_optimizer_steps"], 2)
        self.assertEqual(summary["processed_training_tokens"], 250)
        self.assertEqual(summary["training_tokens_per_second"], 50)
        self.assertEqual(summary["optimizer_steps_per_second"], 0.4)
        missing = benchmark.summarize_steps([{"seconds": 1.0, "tokens": None}])
        self.assertIsNone(missing["processed_training_tokens"])
        self.assertIsNone(missing["training_tokens_per_second"])

    def test_extract_worker_result_uses_last_marker_line(self):
        stdout = "progress\n@@BENCHMARK_RESULT@@{\"status\":\"completed\"}\n"
        self.assertEqual(benchmark.extract_worker_result(stdout), {"status": "completed"})
        self.assertIsNone(benchmark.extract_worker_result("no result"))
        self.assertIsNone(benchmark.extract_worker_result("@@BENCHMARK_RESULT@@not-json"))


if __name__ == "__main__":
    unittest.main()

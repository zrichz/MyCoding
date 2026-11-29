import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import ollama_parameter_tester_WIP as tester


class TimingTests(unittest.TestCase):
    def test_speeds_and_total_duration(self):
        timing = tester.format_timing({
            "eval_count": 40,
            "eval_duration": 2_000_000_000,
            "prompt_eval_count": 15,
            "prompt_eval_duration": 500_000_000,
            "total_duration": 3_000_000_000,
        })
        self.assertEqual(
            timing,
            "Timing: generation 20.00 tokens/s | "
            "prompt processing 30.00 tokens/s | total 3.00 s",
        )

    def test_missing_and_invalid_metrics_are_unavailable(self):
        timing = tester.format_timing({
            "eval_count": 0,
            "eval_duration": 0,
            "prompt_eval_count": 10,
            "prompt_eval_duration": None,
            "total_duration": -1,
        })
        self.assertEqual(
            timing,
            "Timing: generation unavailable | "
            "prompt processing unavailable | total unavailable",
        )
        self.assertEqual(tester.format_timing({}), timing)
        self.assertIn(
            "generation 0.00 tokens/s",
            tester.format_timing({"eval_count": 0, "eval_duration": 1}),
        )

    def test_main_records_metrics_and_failed_request(self):
        response = Mock()
        response.json.return_value = {
            "response": "  generated text  ",
            "eval_count": 10,
            "eval_duration": 500_000_000,
            "prompt_eval_count": 20,
            "prompt_eval_duration": 1_000_000_000,
            "total_duration": 2_000_000_000,
        }
        unload_response = Mock()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(tester, "SCRIPT_DIR", Path(directory)),
                patch.object(tester, "MODELS", ["test-model"]),
                patch.object(tester, "PRESETS", {"test": {"label": "Test", "params": {}}}),
                patch.object(tester, "PROMPTS", {"1": ("Role", "System", "Prompt")}),
                patch.object(tester, "SEEDS", [1, 2]),
                patch.object(
                    tester.requests, "post",
                    side_effect=[response, requests.Timeout("timeout"), unload_response],
                ),
            ):
                tester.main()
            output = (Path(directory) / "ollama_param_tests_test-model.txt").read_text(
                encoding="utf-8"
            )

        self.assertIn(
            "generated text\nTiming: generation 20.00 tokens/s | "
            "prompt processing 20.00 tokens/s | total 2.00 s\n",
            output,
        )
        self.assertIn(
            f"{tester.FAILED_TEXT}\nTiming: unavailable (request failed)\n", output
        )


if __name__ == "__main__":
    unittest.main()

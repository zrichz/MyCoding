import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

import ollama_photo_prompter as prompter


class PhotoPrompterTests(unittest.TestCase):
    def test_selected_style_is_sent_to_ollama(self):
        for style, system_prompt in (
            ("photo", prompter.SYSTEM_PROMPT),
            ("illustration", prompter.ILLUSTRATION_SYSTEM_PROMPT),
        ):
            with self.subTest(style=style), tempfile.TemporaryDirectory() as directory:
                with (
                    patch.object(prompter, "SCRIPT_DIR", Path(directory)),
                    patch.object(prompter, "IMAGE_STYLE", style),
                    patch.object(prompter, "NUM_SEEDS", 1),
                    patch.object(
                        prompter, "generate_response",
                        return_value={"response": "generated response"},
                    ) as generate,
                    patch.object(prompter, "unload_model"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    prompter.main()
                self.assertEqual(generate.call_args.args[3], system_prompt)

    def test_unknown_style_fails_before_contacting_ollama(self):
        with (
            patch.object(prompter, "IMAGE_STYLE", "unknown"),
            patch.object(prompter, "generate_response") as generate,
            patch.object(prompter, "unload_model") as unload,
            self.assertRaisesRegex(ValueError, "Unknown image style"),
        ):
            prompter.main()
        generate.assert_not_called()
        unload.assert_not_called()

    def test_main_reports_received_responses_without_preview(self):
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(prompter, "SCRIPT_DIR", Path(directory)),
                patch.object(prompter, "NUM_SEEDS", 2),
                patch.object(
                    prompter, "generate_response",
                    return_value={"response": "generated response text"},
                ),
                patch.object(prompter, "unload_model"),
                contextlib.redirect_stdout(stdout),
            ):
                prompter.main()

        self.assertIn("response 1/2 received", stdout.getvalue())
        self.assertIn("response 2/2 received", stdout.getvalue())
        self.assertNotIn("generated", stdout.getvalue())

    def test_main_runs_50_random_seeds_with_only_high_temperature(self):
        response = Mock()
        response.json.return_value = {
            "response": "  generated\r\ntext\n\nwith\tspaces\u2028and breaks  ",
            "eval_count": 10,
            "eval_duration": 500_000_000,
        }
        unload_response = Mock()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(prompter, "SCRIPT_DIR", Path(directory)),
                patch.object(prompter, "SYSTEM_PROMPT", "Custom system prompt"),
                patch.object(prompter, "PROMPT", "Custom user prompt"),
                patch.object(
                    prompter.requests,
                    "post",
                    side_effect=[response] * 50 + [unload_response],
                ) as post,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                prompter.main()
            output = (Path(directory) / "ollama_photo_prompter_Cydonia_verB.txt").read_text(
                encoding="utf-8"
            )

        calls = post.call_args_list
        self.assertEqual(len(calls), 51)
        payloads = [call.kwargs["json"] for call in calls[:50]]
        seeds = [payload["options"]["seed"] for payload in payloads]
        self.assertEqual(len(set(seeds)), 50)
        self.assertTrue(all(1 <= seed < 2**31 for seed in seeds))
        for payload in payloads:
            self.assertEqual(payload["model"], "Cydonia_verB")
            self.assertEqual(payload["options"], {
                **prompter.PRESETS["high_temperature"]["params"],
                "seed": payload["options"]["seed"],
                "num_predict": 500,
            })
            self.assertEqual(payload["prompt"], "Custom user prompt")
            self.assertEqual(payload["system"], "Custom system prompt")
        self.assertEqual(calls[-1].kwargs["json"], {
            "model": "Cydonia_verB", "keep_alive": 0,
        })
        self.assertEqual(
            output, "generated text with spaces and breaks\n" * 50
        )

    def test_failure_or_empty_response_preserves_existing_output(self):
        response = Mock()
        response.json.return_value = {"response": "first response"}
        empty_response = Mock()
        empty_response.json.return_value = {"response": " \r\n\t\u2028 "}
        for failure, exception in (
            (requests.Timeout("timeout"), requests.Timeout),
            (empty_response, ValueError),
        ):
            with self.subTest(exception=exception), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "ollama_photo_prompter_Cydonia_verB.txt"
                path.write_text("previous output\n", encoding="utf-8")
                with (
                    patch.object(prompter, "SCRIPT_DIR", Path(directory)),
                    patch.object(
                        prompter.requests,
                        "post",
                        side_effect=[response, failure, Mock()],
                    ) as post,
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(exception),
                ):
                    prompter.main()
                self.assertEqual(path.read_text(encoding="utf-8"), "previous output\n")
                self.assertEqual(list(Path(directory).iterdir()), [path])
                self.assertEqual(post.call_count, 3)
                self.assertEqual(post.call_args.kwargs["json"], {
                    "model": "Cydonia_verB", "keep_alive": 0,
                })


if __name__ == "__main__":
    unittest.main()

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
                patch.object(
                    prompter, "generate_response",
                    return_value={"response": "generated response text"},
                ),
                patch.object(prompter, "unload_model"),
                contextlib.redirect_stdout(stdout),
            ):
                prompter.main()

        self.assertIn("response 1/5 received", stdout.getvalue())
        self.assertIn("response 5/5 received", stdout.getvalue())
        self.assertNotIn("generated", stdout.getvalue())

    def test_main_runs_fixed_seeds_for_each_preset_into_separate_files(self):
        responses = [
            Mock(**{"json.return_value": {"response": f"  result\n{n}\twith  spaces "}})
            for n in range(15)
        ]
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(prompter, "SCRIPT_DIR", Path(directory)),
                patch.object(prompter, "IMAGE_STYLE", "photo"),
                patch.object(prompter, "SYSTEM_PROMPT", "Custom system prompt"),
                patch.object(prompter, "BASIC_PROMPT", "Custom user prompt"),
                patch.object(
                    prompter.requests, "post", side_effect=responses + [Mock()]
                ) as post,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                prompter.main()
            outputs = {
                path.name: path.read_text(encoding="utf-8")
                for path in Path(directory).iterdir()
            }

        calls = post.call_args_list
        self.assertEqual(len(calls), 16)
        payloads = [call.kwargs["json"] for call in calls[:15]]
        expected = [
            (name, seed) for name in prompter.PRESETS for seed in prompter.SEEDS
        ]
        for payload, (name, seed) in zip(payloads, expected):
            self.assertEqual(payload["options"], {
                **prompter.PRESETS[name]["params"],
                "seed": seed,
                "num_predict": prompter.NUM_PREDICT,
            })
            self.assertEqual(payload["prompt"], "Custom user prompt")
            self.assertEqual(payload["system"], "Custom system prompt")
            self.assertNotIn("context", payload)
        self.assertEqual(calls[-1].kwargs["json"], {
            "model": "Cydonia_verB", "keep_alive": 0,
        })
        self.assertEqual(set(outputs), {
            f"{prompter.OUTPUT_FILE_PREFIX}_Cydonia_verB_{name}.txt"
            for name in prompter.PRESETS
        })
        for index, name in enumerate(prompter.PRESETS):
            lines = outputs[f"{prompter.OUTPUT_FILE_PREFIX}_Cydonia_verB_{name}.txt"].splitlines()
            self.assertEqual(
                lines,
                [f"result {n} with spaces" for n in range(index * 5, index * 5 + 5)],
            )

    def test_temp1point1_retains_renamed_preset_parameters(self):
        self.assertNotIn("high_temperature", prompter.PRESETS)
        self.assertEqual(prompter.PRESETS["temp1point1"]["params"], {
            "temperature": 1.1,
            "min_p": 0.05,
            "top_p": 1.0,
            "top_k": 0,
            "repeat_penalty": 1.2,
            "repeat_last_n": 96,
        })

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
                path = Path(directory) / f"{prompter.OUTPUT_FILE_PREFIX}_Cydonia_verB_temp0point8.txt"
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

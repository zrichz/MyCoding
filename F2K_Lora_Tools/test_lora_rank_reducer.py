import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import lora_rank_reducer_gr as reducer


class RankReducerTests(unittest.TestCase):
    def test_initial_selection_and_refresh_show_layers_and_enable_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            tensors = {
                "example.lora_down.weight": torch.ones(4, 5),
                "example.lora_up.weight": torch.ones(6, 4),
                "example.alpha": torch.tensor(2.0),
            }
            save_file(tensors, os.path.join(directory, "sample.safetensors"))
            with patch.object(reducer, "INPUT_DIR", directory):
                app = reducer.build_app()
                components = app.get_config_file()["components"]
                by_label = {c["props"].get("label"): c["props"] for c in components}
                self.assertEqual(by_label["LoRA from Original_Loras"]["value"], "sample.safetensors")
                self.assertIn("Stored ranks: 4: 1 layers", by_label["Original LoRA"]["value"])
                self.assertIn("Trigger phrase: not specified", by_label["Original LoRA"]["value"])
                self.assertIn("example: 1 layers", by_label["Original LoRA"]["value"])
                self.assertTrue(by_label["Maximum output rank"]["interactive"])
                self.assertEqual(by_label["Maximum output rank"]["maximum"], 4)
                self.assertEqual(by_label["Maximum output rank"]["value"], 2)

                event = asyncio.run(app.process_api(0, ["sample.safetensors"]))
                self.assertIn("example: 1 layers", event["data"][0])
                self.assertTrue(event["data"][1]["interactive"])
                self.assertEqual(event["data"][1]["maximum"], 4)

                dropdown, summary, slider = reducer.refresh_loras(None)
                self.assertEqual(dropdown["value"], "sample.safetensors")
                self.assertIn("example: 1 layers", summary)
                self.assertTrue(slider["interactive"])

                os.unlink(os.path.join(directory, "sample.safetensors"))
                dropdown, summary, slider = reducer.refresh_loras("sample.safetensors")
                self.assertIsNone(dropdown["value"])
                self.assertIn("Select a LoRA", summary)
                self.assertFalse(slider["interactive"])

    def test_selected_lora_displays_trigger_phrase_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            tensors = {
                "example.lora_down.weight": torch.ones(2, 3),
                "example.lora_up.weight": torch.ones(4, 2),
                "example.alpha": torch.tensor(1.0),
            }
            metadata = {
                "modelspec.trigger_phrase": "watercolor landscape",
                "modelspec.title": "Watercolor LoRA",
            }
            save_file(tensors, os.path.join(directory, "sample.safetensors"), metadata=metadata)
            with patch.object(reducer, "INPUT_DIR", directory):
                info, _ = reducer.describe_lora("sample.safetensors")
                self.assertIn("Trigger phrase: watercolor landscape", info)
                self.assertIn("modelspec.title: Watercolor LoRA", info)

    def test_layer_summary_groups_numbered_blocks(self):
        with tempfile.TemporaryDirectory() as directory:
            tensors = {}
            for prefix in (
                "diffusion_model.double_blocks.0.img_attn.proj",
                "diffusion_model.double_blocks.1.img_attn.proj",
                "diffusion_model.double_blocks.0.txt_attn.qkv",
            ):
                tensors[prefix + ".lora_down.weight"] = torch.ones(2, 3)
                tensors[prefix + ".lora_up.weight"] = torch.ones(4, 2)
                tensors[prefix + ".alpha"] = torch.tensor(1.0)
            save_file(tensors, os.path.join(directory, "sample.safetensors"))
            with patch.object(reducer, "INPUT_DIR", directory):
                info, _ = reducer.describe_lora("sample.safetensors")
            self.assertIn("Layer type summary:\n2 types across 3 layers", info)
            self.assertIn("diffusion_model.double_blocks.img_attn.proj: 2 layers", info)
            self.assertIn("diffusion_model.double_blocks.txt_attn.qkv: 1 layers", info)
            self.assertNotIn("Individual layers:", info)

    def test_layer_summary_caps_displayed_types(self):
        with tempfile.TemporaryDirectory() as directory:
            tensors = {}
            for index in range(10):
                prefix = f"model.family_{index}.projection"
                tensors[prefix + ".lora_down.weight"] = torch.ones(1, 2)
                tensors[prefix + ".lora_up.weight"] = torch.ones(3, 1)
                tensors[prefix + ".alpha"] = torch.tensor(1.0)
            save_file(tensors, os.path.join(directory, "many_types.safetensors"))
            with patch.object(reducer, "INPUT_DIR", directory):
                info, _ = reducer.describe_lora("many_types.safetensors")
            section = info.split("Layer type summary:\n", 1)[1]
            summary_lines = section.split("\n\n", 1)[0].splitlines()
            self.assertEqual(summary_lines[0], "10 types across 10 layers")
            self.assertEqual(len(summary_lines), 10)
            self.assertIn("Other 2 types: 2 layers", section)

    def test_application_builds_and_slider_handles_rank_one(self):
        app = reducer.build_app()
        self.assertIsNotNone(app)
        _, empty_slider = reducer.describe_lora(None)
        self.assertFalse(empty_slider["interactive"])
        with tempfile.TemporaryDirectory() as directory:
            tensors = {
                "layer.lora_down.weight": torch.ones(1, 3),
                "layer.lora_up.weight": torch.ones(4, 1),
                "layer.alpha": torch.tensor(1.0),
            }
            save_file(tensors, os.path.join(directory, "rank1.safetensors"))
            with patch.object(reducer, "INPUT_DIR", directory):
                _, slider = reducer.describe_lora("rank1.safetensors")
                self.assertEqual(slider["value"], 1)
                self.assertFalse(slider["interactive"])

    def test_truncated_svd_preserves_scaled_update_optimally(self):
        torch.manual_seed(7)
        down = torch.randn(4, 7)
        up = torch.randn(6, 4)
        reduced_down, reduced_up, total, kept = reducer.reduce_layer(down, up, 4, 2)
        original = (up @ down) / 4
        reduced = (reduced_up @ reduced_down) / 2
        singular = torch.linalg.svdvals(original)
        self.assertTrue(torch.allclose(torch.linalg.norm(original - reduced), torch.linalg.norm(singular[2:]), rtol=1e-5))
        self.assertAlmostEqual(kept / total, float(singular[:2].square().sum() / singular.square().sum()), places=5)

    def test_mixed_ranks_alpha_metadata_and_unique_output(self):
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as directory:
            inputs = os.path.join(directory, "inputs")
            outputs = os.path.join(directory, "outputs")
            os.mkdir(inputs)
            source = {
                "big.lora_down.weight": torch.randn(4, 6),
                "big.lora_up.weight": torch.randn(5, 4),
                "big.alpha": torch.tensor(3.0),
                "small.lora_down.weight": torch.randn(1, 6),
                "small.lora_up.weight": torch.randn(5, 1),
                "small.alpha": torch.tensor(2.0),
            }
            metadata = {"modelspec.title": "Test", "modelspec.hash_sha256": "stale"}
            save_file(source, os.path.join(inputs, "sample.safetensors"), metadata=metadata)
            with patch.object(reducer, "INPUT_DIR", inputs), patch.object(reducer, "OUTPUT_DIR", outputs):
                summary, slider = reducer.describe_lora("sample.safetensors")
                self.assertIn("1: 1 layers, 4: 1 layers", summary)
                self.assertEqual(slider["maximum"], 4)
                message, destination = reducer.compress_lora("sample.safetensors", 2)
                _, second_destination = reducer.compress_lora("sample.safetensors", 2)
                self.assertNotEqual(destination, second_destination)
                self.assertIn("Layers reduced: 1 of 2", message)
                result = load_file(destination)
                self.assertEqual(result["big.lora_down.weight"].shape, (2, 6))
                self.assertEqual(result["big.lora_up.weight"].shape, (5, 2))
                for key in ("small.lora_down.weight", "small.lora_up.weight", "small.alpha", "big.alpha"):
                    self.assertTrue(torch.equal(source[key], result[key]))
                with reducer.safe_open(destination, framework="pt") as saved:
                    self.assertEqual(saved.metadata()["modelspec.title"], "Test")
                    self.assertNotIn("modelspec.hash_sha256", saved.metadata())

    def test_reduces_lora_a_b_with_global_scaling_and_preserves_metadata(self):
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as directory:
            inputs = os.path.join(directory, "inputs")
            outputs = os.path.join(directory, "outputs")
            os.mkdir(inputs)
            source_a = torch.randn(4, 5)
            source_b = torch.randn(6, 4)
            tensors = {
                "layer.lora_A.weight": source_a,
                "layer.lora_B.weight": source_b,
            }
            metadata = {
                "ss_network_dim": "4",
                "ss_network_alpha": "2",
                "version": "1.0",
                "training_info": "training metadata",
            }
            save_file(tensors, os.path.join(inputs, "sample.safetensors"), metadata=metadata)
            with patch.object(reducer, "INPUT_DIR", inputs), patch.object(reducer, "OUTPUT_DIR", outputs):
                summary, _ = reducer.describe_lora("sample.safetensors")
                self.assertIn("Scaling used: global ss_network_alpha / ss_network_dim", summary)
                self.assertIn("version: 1.0", summary)
                message, destination = reducer.compress_lora("sample.safetensors", 2)
                self.assertIn("Layers reduced: 1 of 1", message)

            result = load_file(destination)
            self.assertEqual(set(result), set(tensors))
            self.assertEqual(result["layer.lora_A.weight"].shape, (2, 5))
            self.assertEqual(result["layer.lora_B.weight"].shape, (6, 2))
            original_update = (source_b @ source_a) * (2 / 4)
            reduced_update = (result["layer.lora_B.weight"] @ result["layer.lora_A.weight"]) * (2 / 4)
            singular = torch.linalg.svdvals(original_update)
            self.assertTrue(
                torch.allclose(
                    torch.linalg.norm(original_update - reduced_update),
                    torch.linalg.norm(singular[2:]),
                    rtol=1e-5,
                )
            )
            with reducer.safe_open(destination, framework="pt") as saved:
                result_metadata = saved.metadata()
                for key, value in metadata.items():
                    self.assertEqual(result_metadata[key], value)
            reduced_metadata, reduced_layers = reducer.inspect_lora(destination)
            self.assertEqual(reduced_metadata["ss_network_dim"], "4")
            self.assertEqual(reduced_layers[0].rank, 2)

    def test_preserves_unknown_metadata_and_rejects_missing_alpha_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sample.safetensors")
            outputs = os.path.join(directory, "outputs")
            tensors = {
                "layer.lora_down.weight": torch.ones(2, 3),
                "layer.lora_up.weight": torch.ones(4, 2),
                "layer.alpha": torch.tensor(1.0),
            }
            metadata = {"use_rslora": "true", "version": "1.0"}
            save_file(tensors, path, metadata=metadata)
            inspected_metadata, _ = reducer.inspect_lora(path)
            self.assertEqual(inspected_metadata, metadata)
            with patch.object(reducer, "INPUT_DIR", directory), patch.object(reducer, "OUTPUT_DIR", outputs):
                summary, _ = reducer.describe_lora("sample.safetensors")
                self.assertIn("use_rslora: true", summary)
                _, destination = reducer.compress_lora("sample.safetensors", 1)
            with reducer.safe_open(destination, framework="pt") as saved:
                for key, value in metadata.items():
                    self.assertEqual(saved.metadata()[key], value)

            del tensors["layer.alpha"]
            save_file(tensors, path, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "Missing required"):
                reducer.inspect_lora(path)
            tensors["layer.lora_down.weight"][0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                reducer.reduce_layer(tensors["layer.lora_down.weight"], tensors["layer.lora_up.weight"], 2, 1)
            with open(path, "wb") as file:
                file.write(b"not a safetensors file")
            with patch.object(reducer, "INPUT_DIR", directory):
                summary, _ = reducer.describe_lora("sample.safetensors")
                self.assertIn("Cannot use this file", summary)


if __name__ == "__main__":
    unittest.main()

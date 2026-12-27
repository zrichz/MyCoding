"""Reduce supported LoRA ranks using truncated SVD without modifying originals.

Supports 2D lora_down/lora_up tensors with per-layer alpha and 2D lora_A/lora_B
tensors with global ss_network_alpha and ss_network_dim scaling metadata.
"""

import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass

import gradio as gr
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "Original_Loras")
OUTPUT_DIR = os.path.join(BASE_DIR, "Modified_Loras")
DOWN = ".lora_down.weight"
UP = ".lora_up.weight"
ALPHA = ".alpha"
LORA_A = ".lora_A.weight"
LORA_B = ".lora_B.weight"
STALE_METADATA = {"modelspec.hash_sha256"}
MAX_LAYER_TYPES_DISPLAYED = 8


@dataclass(frozen=True)
class LayerInfo:
    prefix: str
    down_key: str
    up_key: str
    rank: int
    alpha: float
    scale_rank: int
    alpha_key: str | None
    rescale_factors: bool


def list_loras():
    if not os.path.isdir(INPUT_DIR):
        return []
    return sorted(name for name in os.listdir(INPUT_DIR) if name.lower().endswith(".safetensors"))


def input_path(name):
    if not name or os.path.basename(name) != name or name not in list_loras():
        raise ValueError("Select an existing LoRA from Original_Loras.")
    return os.path.join(INPUT_DIR, name)


def inspect_lora(path):
    """Return metadata and validated layer descriptions for supported LoRA layouts."""
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        keys = set(source.keys())
        down_prefixes = sorted(key[:-len(DOWN)] for key in keys if key.endswith(DOWN))
        a_prefixes = sorted(key[:-len(LORA_A)] for key in keys if key.endswith(LORA_A))
        if down_prefixes and a_prefixes:
            raise ValueError("Mixed lora_down/lora_up and lora_A/lora_B tensor layouts are unsupported.")
        if down_prefixes:
            prefixes = down_prefixes
            down_suffix, up_suffix = DOWN, UP
            alpha_suffix = ALPHA
            global_rank = None
            global_alpha = None
        elif a_prefixes:
            prefixes = a_prefixes
            down_suffix, up_suffix = LORA_A, LORA_B
            alpha_suffix = None
            try:
                global_rank_value = float(metadata["ss_network_dim"])
                global_alpha = float(metadata["ss_network_alpha"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "lora_A/lora_B files require numeric ss_network_dim and ss_network_alpha metadata."
                ) from exc
            if (
                not math.isfinite(global_rank_value)
                or global_rank_value < 1
                or global_rank_value != int(global_rank_value)
            ):
                raise ValueError("ss_network_dim must be a positive whole number.")
            if not math.isfinite(global_alpha) or global_alpha <= 0:
                raise ValueError("ss_network_alpha must be finite and positive.")
            global_rank = int(global_rank_value)
        else:
            raise ValueError("No supported LoRA layer pairs were found.")

        expected = {
            prefix + suffix
            for prefix in prefixes
            for suffix in (down_suffix, up_suffix)
        }
        if alpha_suffix is not None:
            expected.update(prefix + alpha_suffix for prefix in prefixes)
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        if missing:
            raise ValueError("Missing required layer tensors: " + ", ".join(missing[:5]))
        if extra:
            raise ValueError("Unsupported tensors: " + ", ".join(extra[:5]))

        layers = []
        for prefix in prefixes:
            down_key = prefix + down_suffix
            up_key = prefix + up_suffix
            down = source.get_slice(down_key)
            up = source.get_slice(up_key)
            down_shape, up_shape = down.get_shape(), up.get_shape()
            if len(down_shape) != 2 or len(up_shape) != 2:
                raise ValueError(f"{prefix}: only 2D linear layers are supported.")
            rank = down_shape[0]
            if rank < 1 or up_shape[1] != rank or rank > min(down_shape[1], up_shape[0]):
                raise ValueError(f"{prefix}: invalid or unsupported rank and tensor shapes.")
            if down.get_dtype() not in ("F16", "BF16", "F32") or up.get_dtype() not in ("F16", "BF16", "F32"):
                raise ValueError(f"{prefix}: only float16, bfloat16 and float32 weights are supported.")
            if alpha_suffix is not None:
                alpha_key = prefix + alpha_suffix
                alpha_tensor = source.get_tensor(alpha_key)
                if alpha_tensor.numel() != 1 or not alpha_tensor.is_floating_point():
                    raise ValueError(f"{prefix}: alpha must be a floating-point scalar.")
                alpha = float(alpha_tensor.item())
                if not math.isfinite(alpha) or alpha <= 0:
                    raise ValueError(f"{prefix}: alpha must be finite and positive.")
                scale_rank = rank
                rescale_factors = True
            else:
                alpha_key = None
                alpha = global_alpha
                scale_rank = global_rank
                rescale_factors = False
            layers.append(
                LayerInfo(
                    prefix, down_key, up_key, rank, alpha, scale_rank, alpha_key, rescale_factors
                )
            )
        if alpha_suffix is None and global_rank < max(layer.rank for layer in layers):
            raise ValueError("ss_network_dim must be at least the stored rank of every layer.")
    return metadata, layers


def summarize_layer_types(layers):
    layer_types = Counter(
        ".".join(part for part in layer.prefix.split(".") if not part.isdigit())
        for layer in layers
    )
    ordered_types = sorted(layer_types.items(), key=lambda item: (-item[1], item[0]))
    lines = [f"{len(layer_types)} types across {len(layers)} layers"]
    lines.extend(
        f"{name}: {count} layers"
        for name, count in ordered_types[:MAX_LAYER_TYPES_DISPLAYED]
    )
    remaining = ordered_types[MAX_LAYER_TYPES_DISPLAYED:]
    if remaining:
        lines.append(
            f"Other {len(remaining)} types: {sum(count for _, count in remaining)} layers"
        )
    return "\n".join(lines)


def describe_lora(name):
    if not name:
        return "Select a LoRA to inspect its ranks.", gr.update(minimum=1, maximum=2, value=1, interactive=False)
    try:
        metadata, layers = inspect_lora(input_path(name))
    except (ValueError, OSError, RuntimeError, SafetensorError) as exc:
        return f"Cannot use this file: {exc}", gr.update(minimum=1, maximum=2, value=1, interactive=False)
    ranks = Counter(layer.rank for layer in layers)
    alphas = Counter(layer.alpha for layer in layers)
    rank_text = ", ".join(f"{rank}: {count} layers" for rank, count in sorted(ranks.items()))
    alpha_text = ", ".join(f"{alpha:g}: {count} layers" for alpha, count in sorted(alphas.items()))
    maximum = max(ranks)
    scaling = (
        "global ss_network_alpha / ss_network_dim"
        if layers[0].alpha_key is None
        else "per-layer alpha / rank"
    )
    metadata_lines = []
    for key, value in sorted(metadata.items()):
        if key in {"modelspec.architecture", "modelspec.trigger_phrase"}:
            continue
        if key == "modelspec.thumbnail":
            value = "[thumbnail data omitted]"
        elif len(value) > 2000:
            value = value[:2000] + f"... [truncated, {len(value)} characters]"
        metadata_lines.append(f"{key}: {value}")
    metadata_text = "\n".join(metadata_lines) or "No additional metadata."
    info = (
        f"Layers: {len(layers)}\n"
        f"Stored ranks: {rank_text}\n"
        f"Alpha values: {alpha_text}\n"
        f"Architecture: {metadata.get('modelspec.architecture', 'not specified')}\n\n"
        f"Trigger phrase: {metadata.get('modelspec.trigger_phrase', '').strip() or 'not specified'}\n"
        f"Other metadata:\n{metadata_text}\n\n"
        "Stored rank is the matrix dimension, not a measured numerical rank. "
        "Layers already at or below the selected maximum are left unchanged. "
        f"Scaling used: {scaling}; confirm your loader uses this convention.\n\n"
        "Layer type summary:\n"
        + summarize_layer_types(layers)
    )
    return info, gr.update(
        minimum=1, maximum=max(2, maximum), value=max(1, maximum // 2), step=1, interactive=maximum > 1
    )


def refresh_loras(selected):
    choices = list_loras()
    selected = selected if selected in choices else (choices[0] if choices else None)
    info, rank = describe_lora(selected)
    return gr.update(choices=choices, value=selected), info, rank


def reduce_layer(down, up, rank, target, rescale_factors=True):
    """Return reduced weights and original/retained squared singular-value sums."""
    a = down.to(torch.float32)
    b = up.to(torch.float32)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Weights contain non-finite values.")
    qb, rb = torch.linalg.qr(b, mode="reduced")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    u, singular, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    if not torch.isfinite(singular).all():
        raise ValueError("Decomposition produced non-finite singular values.")
    total = float(torch.sum(singular.double().square()))
    if target >= rank:
        return down, up, total, total
    kept = float(torch.sum(singular[:target].double().square()))
    root = singular[:target].sqrt()
    scale = math.sqrt(target / rank) if rescale_factors else 1.0
    new_up = ((qb @ (u[:, :target] * root)) * scale).to(up.dtype).contiguous()
    new_down = (((root[:, None] * vh[:target, :]) @ qa.T) * scale).to(down.dtype).contiguous()
    if not torch.isfinite(new_down).all() or not torch.isfinite(new_up).all():
        raise ValueError("Reduced weights contain non-finite values.")
    return new_down, new_up, total, kept


def save_verified(tensors, metadata, destination_dir, stem):
    os.makedirs(destination_dir, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".rank_reducer_", suffix=".safetensors", dir=destination_dir)
    os.close(fd)
    try:
        save_file(tensors, temp_path, metadata=metadata)
        with safe_open(temp_path, framework="pt", device="cpu") as result:
            if set(result.keys()) != set(tensors) or (result.metadata() or {}) != metadata:
                raise ValueError("Saved file failed key or metadata verification.")
            for key, tensor in tensors.items():
                saved = result.get_tensor(key)
                if saved.shape != tensor.shape or saved.dtype != tensor.dtype or not torch.equal(saved, tensor):
                    raise ValueError(f"Saved tensor failed verification: {key}")
        index = 0
        while True:
            suffix = "" if index == 0 else f"_{index}"
            destination = os.path.join(destination_dir, f"{stem}{suffix}.safetensors")
            try:
                os.link(temp_path, destination)
                return destination
            except FileExistsError:
                index += 1
    finally:
        os.unlink(temp_path)


def compress_lora(name, target, progress=gr.Progress()):
    try:
        path = input_path(name)
        metadata, layers = inspect_lora(path)
        if target is None or not math.isfinite(float(target)) or float(target) != int(target):
            raise ValueError("Select a whole-number maximum rank.")
        target = int(target)
        if target < 1 or target > max(layer.rank for layer in layers):
            raise ValueError("The maximum rank must be within the displayed range.")

        output = {}
        total_energy = retained_energy = 0.0
        layer_results = []
        with safe_open(path, framework="pt", device="cpu") as source:
            for index, layer in enumerate(layers):
                progress(index / len(layers), desc=f"Processing layer {index + 1} of {len(layers)}")
                down, up, total, kept = reduce_layer(
                    source.get_tensor(layer.down_key),
                    source.get_tensor(layer.up_key),
                    layer.rank,
                    target,
                    rescale_factors=layer.rescale_factors,
                )
                output[layer.down_key] = down
                output[layer.up_key] = up
                if layer.alpha_key is not None:
                    output[layer.alpha_key] = source.get_tensor(layer.alpha_key)
                weight = (layer.alpha / layer.scale_rank) ** 2
                total_energy += total * weight
                retained_energy += kept * weight
                retained = 100.0 * kept / total if total else 100.0
                layer_results.append(
                    (retained, layer.prefix, layer.rank, min(layer.rank, target))
                )

        metadata = {key: value for key, value in metadata.items() if key not in STALE_METADATA}
        metadata["rank_reducer_source"] = name
        metadata["rank_reducer_max_rank"] = str(target)
        stem = os.path.splitext(name)[0] + f"_maxrank{target}"
        progress(0.98, desc="Saving and verifying")
        destination = save_verified(output, metadata, OUTPUT_DIR, stem)
        overall = 100.0 * retained_energy / total_energy if total_energy else 100.0
        changed = sum(layer.rank > target for layer in layers)
        worst = sorted(layer_results)[:5]
        details = "\n".join(
            f"  {prefix}: rank {old} to {new}, {retained:.2f} percent"
            for retained, prefix, old, new in worst
        )
        message = (
            f"Saved: {destination}\n"
            f"Layers reduced: {changed} of {len(layers)}\n"
            f"Estimated retained squared weight-update magnitude: {overall:.2f} percent\n"
            f"Lowest per-layer estimates:\n{details}\n\n"
            "Estimates use singular values before output dtype rounding and are not visual similarity scores. "
            "The original file is unchanged; stale output hash metadata was removed. "
            "Load and compare the result in your intended workflow."
        )
        return message, destination
    except (ValueError, OSError, RuntimeError, SafetensorError) as exc:
        raise gr.Error(f"Rank reduction failed: {exc}") from exc


def build_app():
    choices = list_loras()
    selected = choices[0] if choices else None
    initial_info, initial_rank = describe_lora(selected)
    with gr.Blocks(title="LoRA Rank Reducer") as demo:
        gr.Markdown("# LoRA Rank Reducer")
        gr.Markdown(
            "Reduce supported LoRA layers with truncated SVD. Supports 2D "
            "lora_down/lora_up weights with per-layer alpha and lora_A/lora_B weights "
            "with ss_network_alpha and ss_network_dim metadata."
        )
        with gr.Row():
            lora = gr.Dropdown(choices, value=selected, label="LoRA from Original_Loras")
            refresh = gr.Button("Refresh list")
        info = gr.Textbox(value=initial_info, label="Original LoRA", lines=10)
        rank = gr.Slider(
            minimum=initial_rank["minimum"],
            maximum=initial_rank["maximum"],
            value=initial_rank["value"],
            step=1,
            interactive=initial_rank["interactive"],
            label="Maximum output rank",
        )
        run = gr.Button("Reduce rank", variant="primary")
        status = gr.Textbox(label="Result", lines=12)
        file_out = gr.File(label="Reduced LoRA")
        lora.change(describe_lora, lora, [info, rank])
        refresh.click(refresh_loras, lora, [lora, info, rank])
        run.click(lambda: ("Processing...", None), None, [status, file_out], queue=False).then(
            compress_lora, [lora, rank], [status, file_out]
        )
    return demo


if __name__ == "__main__":
    build_app().launch(inbrowser=True)

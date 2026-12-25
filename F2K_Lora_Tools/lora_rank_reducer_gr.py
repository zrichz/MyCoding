"""Reduce the ranks of supported LoRAs using truncated SVD.

Supported files use 2D lora_down/lora_up tensors and a positive scalar alpha
for every layer, with the conventional alpha/rank scaling. The original file
is never modified.
"""

import math
import os
import tempfile
from collections import Counter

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

# Unknown metadata can encode a different scaling convention or per-layer ranks.
SAFE_METADATA = {
    "modelspec.sai_model_spec",
    "modelspec.architecture",
    "modelspec.implementation",
    "modelspec.title",
    "modelspec.date",
    "modelspec.description",
    "modelspec.author",
    "modelspec.license",
    "modelspec.usage_hint",
    "modelspec.trigger_phrase",
    "modelspec.thumbnail",
    "ot_branch",
    "ot_revision",
    "rank_reducer_source",
    "rank_reducer_max_rank",
}
STALE_METADATA = {"modelspec.hash_sha256"}


def list_loras():
    if not os.path.isdir(INPUT_DIR):
        return []
    return sorted(name for name in os.listdir(INPUT_DIR) if name.lower().endswith(".safetensors"))


def input_path(name):
    if not name or os.path.basename(name) != name or name not in list_loras():
        raise ValueError("Select an existing LoRA from Original_Loras.")
    return os.path.join(INPUT_DIR, name)


def inspect_lora(path):
    """Return metadata and validated (prefix, rank, alpha) entries."""
    with safe_open(path, framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        unknown_metadata = sorted(set(metadata) - SAFE_METADATA - STALE_METADATA)
        if unknown_metadata:
            raise ValueError("Unsupported metadata keys: " + ", ".join(unknown_metadata))

        keys = set(source.keys())
        prefixes = sorted(key[:-len(DOWN)] for key in keys if key.endswith(DOWN))
        if not prefixes:
            raise ValueError("No supported lora_down/lora_up layer pairs were found.")
        expected = {prefix + suffix for prefix in prefixes for suffix in (DOWN, UP, ALPHA)}
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        if missing:
            raise ValueError("Missing required layer tensors: " + ", ".join(missing[:5]))
        if extra:
            raise ValueError("Unsupported tensors: " + ", ".join(extra[:5]))

        layers = []
        for prefix in prefixes:
            down = source.get_slice(prefix + DOWN)
            up = source.get_slice(prefix + UP)
            down_shape, up_shape = down.get_shape(), up.get_shape()
            if len(down_shape) != 2 or len(up_shape) != 2:
                raise ValueError(f"{prefix}: only 2D linear layers are supported.")
            rank = down_shape[0]
            if rank < 1 or up_shape[1] != rank or rank > min(down_shape[1], up_shape[0]):
                raise ValueError(f"{prefix}: invalid or unsupported rank and tensor shapes.")
            if down.get_dtype() not in ("F16", "BF16", "F32") or up.get_dtype() not in ("F16", "BF16", "F32"):
                raise ValueError(f"{prefix}: only float16, bfloat16 and float32 weights are supported.")
            alpha_tensor = source.get_tensor(prefix + ALPHA)
            if alpha_tensor.numel() != 1 or not alpha_tensor.is_floating_point():
                raise ValueError(f"{prefix}: alpha must be a floating-point scalar.")
            alpha = float(alpha_tensor.item())
            if not math.isfinite(alpha) or alpha <= 0:
                raise ValueError(f"{prefix}: alpha must be finite and positive.")
            layers.append((prefix, rank, alpha))
    return metadata, layers


def describe_lora(name):
    if not name:
        return "Select a LoRA to inspect its ranks.", gr.update(minimum=1, maximum=2, value=1, interactive=False)
    try:
        metadata, layers = inspect_lora(input_path(name))
    except (ValueError, OSError, RuntimeError, SafetensorError) as exc:
        return f"Cannot use this file: {exc}", gr.update(minimum=1, maximum=2, value=1, interactive=False)
    ranks = Counter(rank for _, rank, _ in layers)
    alphas = Counter(alpha for _, _, alpha in layers)
    rank_text = ", ".join(f"{rank}: {count} layers" for rank, count in sorted(ranks.items()))
    alpha_text = ", ".join(f"{alpha:g}: {count} layers" for alpha, count in sorted(alphas.items()))
    maximum = max(ranks)
    info = (
        f"Layers: {len(layers)}\n"
        f"Stored ranks: {rank_text}\n"
        f"Alpha values: {alpha_text}\n"
        f"Architecture: {metadata.get('modelspec.architecture', 'not specified')}\n\n"
        "Stored rank is the matrix dimension, not a measured numerical rank. "
        "Layers already at or below the selected maximum are left unchanged. "
        "This tool assumes alpha/rank scaling; confirm your loader uses this convention.\n\n"
        "Individual layers:\n"
        + "\n".join(f"{prefix}: rank {rank}, alpha {alpha:g}" for prefix, rank, alpha in layers)
    )
    return info, gr.update(
        minimum=1, maximum=max(2, maximum), value=max(1, maximum // 2), step=1, interactive=maximum > 1
    )


def refresh_loras(selected):
    choices = list_loras()
    selected = selected if selected in choices else (choices[0] if choices else None)
    info, rank = describe_lora(selected)
    return gr.update(choices=choices, value=selected), info, rank


def reduce_layer(down, up, rank, target):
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
    scale = math.sqrt(target / rank)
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
        if target < 1 or target > max(rank for _, rank, _ in layers):
            raise ValueError("The maximum rank must be within the displayed range.")

        output = {}
        total_energy = retained_energy = 0.0
        layer_results = []
        with safe_open(path, framework="pt", device="cpu") as source:
            for index, (prefix, rank, alpha) in enumerate(layers):
                progress(index / len(layers), desc=f"Processing layer {index + 1} of {len(layers)}")
                down, up, total, kept = reduce_layer(
                    source.get_tensor(prefix + DOWN), source.get_tensor(prefix + UP), rank, target
                )
                output[prefix + DOWN] = down
                output[prefix + UP] = up
                output[prefix + ALPHA] = source.get_tensor(prefix + ALPHA)
                weight = (alpha / rank) ** 2
                total_energy += total * weight
                retained_energy += kept * weight
                retained = 100.0 * kept / total if total else 100.0
                layer_results.append((retained, prefix, rank, min(rank, target)))

        metadata = {key: value for key, value in metadata.items() if key not in STALE_METADATA}
        metadata["rank_reducer_source"] = name
        metadata["rank_reducer_max_rank"] = str(target)
        stem = os.path.splitext(name)[0] + f"_maxrank{target}"
        progress(0.98, desc="Saving and verifying")
        destination = save_verified(output, metadata, OUTPUT_DIR, stem)
        overall = 100.0 * retained_energy / total_energy if total_energy else 100.0
        changed = sum(rank > target for _, rank, _ in layers)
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
            "Reduce supported LoRA layers with truncated SVD. This tool supports 2D "
            "lora_down/lora_up weights with explicit positive alpha and assumes alpha/rank scaling."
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

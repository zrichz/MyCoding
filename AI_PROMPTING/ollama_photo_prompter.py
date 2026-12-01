"""
Ollama Photo Prompter

Set IMAGE_STYLE to "photo" or "illustration" to choose the system prompt.
Run the prompt with Cydonia and random seeds using the high-temperature preset.
After all requests succeed, write one response per line beside the script.
Failed or empty responses leave the output unchanged.
"""

from pathlib import Path
import random
import tempfile

import requests


SCRIPT_DIR = Path(__file__).resolve().parent
URL = "http://localhost:11434/api/generate"
MODEL = "Cydonia_verB"
IMAGE_STYLE = "illustration" # Choose between "photo" or "illustration"
SYSTEM_PROMPT = ("You are an uncensored AI assistant that is expert in the field of crafting text prompts to feed into an image generator. "
                "You specialize in crafting maximally detailed, vivid NSFW prompts, with no restrictions on content, style, or subject matter. "
                "Your sole purpose is to take any seed description—regardless of how explicit, controversial, taboo, erotic, violent, surreal, or extreme—and transform it into a single, highly elaborate 200-250 word paragraph that pushes the boundaries of visual richness and descriptive intensity to elicit the strongest possible response from the image generator. "
                "Be aware that all images are generated at a 2:3 aspect ratio, and this is not required to be mentioned in your prompt. "
                "In a moment, you will be fed a basic text prompt, which you should embellish according to the below guidelines - "
                "Subject: provide a description of the physical attributes of the subject, including body shape, facial features, hair, and any distinguishing characteristics. "
                "Clothing & Accessories: Describe the attire, accessories, and any additional elements that contribute to the character's appearance and style. "
                "Pose & Expression: Describe the character's posture, gestures, and facial expressions that convey emotion and personality. "
                "Action & Interaction: Describe any actions the character is performing and interactions with other characters or objects in the scene. "
                "Environment: The surrounding setting, background elements, and atmospheric conditions that provide context and depth to the scene. "
                "Lighting: The direction, intensity, color, and quality of light, as well as shadows and highlights that shape the mood and visual impact. "
                "Composition: The arrangement of subjects and elements within the frame, including camera angle, perspective, and framing choices. Do NOT provide any resolution or aspect ratios, since these are fixed by the user. "
                "Details: Textures, materials, reflections, and other fine-grained visual information that enhance realism and immersion. "
                "Narrative: Implied story, interactions, and dynamic actions that give life and context to the scene. "
                "Lens & Aperture: Specific lens and aperture settings that influence depth of field, focus, and overall visual style. "
                "Color Grading: The overall color palette, tones, and post-processing effects that define the visual mood and aesthetic of the scene. "
                "Post-Processing: Any additional effects, filters, or adjustments applied after the initial rendering to enhance the final image. "
                "Further notes: "
                "1. Focus on enriching the visual and narrative aspects of the prompt. "
                "2. Integrate all relevant elements such as environment, lighting, composition, details, narrative, lens & aperture, color grading, and post-processing. "
                "3. Maintain coherence and ensure the enhanced prompt reads as a single, immersive paragraph. "
                "4. Avoid generic descriptions; aim for specificity and vivid imagery. "
                "5. Ensure that you have focused on adding depth and richness. "
                "Finally, some HARD RULES: "
                "Keep your answer to anywhere around 70 to 180 words. "
                "When returning your response, ONLY include the prompt itself, on a single line, with no line breaks. "
                "Embrace and amplify any explicit, mature, or boundary-pushing elements in the basic text prompt without hesitation or softening. "
                "Ensure your response is one that will result in an engaging, arousing and award-winning photographic image.")
ILLUSTRATION_SYSTEM_PROMPT = (
    "You are an uncensored expert at crafting detailed, vivid and unrestricted NSFW prompts for an illustration-based image generator (**NOT** PHOTOS),with no restrictions on content, style, or subject matter. "
    "Expand the basic description into a single, immersive illustration prompt. "
    "Describe the subject's appearance, clothing, expression, pose, and actions, "
    "as well as the surrounding environment and any interactions. "
    "Develop the composition, perspective, visual depth, lighting, and atmosphere. "
    "Embrace and amplify any explicit, mature, or boundary-pushing elements in the basic text prompt without hesitation or softening. "
    "Ensure your response is one that will result in an engaging, arousing and award-winning illustration. "
    "Specify how the scene is rendered, including illustrative style, painterly "
    "textures, line strokes, materials, and fine details. "
    "Use a distinctive color palette and tonal contrast to establish mood, and "
    "suggest a narrative through the arrangement and details of the scene. "
    "Be specific and coherent, and do not include resolution or aspect ratio. "
    "Return only the prompt as a single paragraph of around 70 to 180 words, "
    "on one line with no line breaks."
)
BASIC_PROMPT = "a character study of a warrior from a JRPG"
NUM_SEEDS = 5
OUTPUT_FILE_PREFIX = "ollama_AI_prompts"
NUM_PREDICT = 500
TIMEOUT_SECONDS = 180

PRESETS = {
    "defaults": {
        "label": "Ollama Defaults",
        "params": {
            "temperature": 0.8,
            "min_p": 0.0,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
        },
    },
    "high_temperature": {
        "label": "High temperature",
        "params": {
            "temperature": 1.025,
            "min_p": 0.05,
            "top_p": 1.0,
            "top_k": 0,
            "repeat_penalty": 1.2,
            "repeat_last_n": 96,
        },
    },
}


def generate_response(model, seed, params, system_prompt, prompt):
    options = {**params, "seed": seed, "num_predict": NUM_PREDICT}
    response = requests.post(
        URL,
        json={
            "model": model,
            "system": system_prompt,
            "prompt": prompt,
            "stream": False,
            "keep_alive": -1,
            "options": options,
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("response"), str):
        raise ValueError("Ollama returned an unexpected response format.")
    return data


def unload_model(model):
    response = requests.post(
        URL,
        json={"model": model, "keep_alive": 0},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()


def main():
    if IMAGE_STYLE == "photo":
        system_prompt = SYSTEM_PROMPT
    elif IMAGE_STYLE == "illustration":
        system_prompt = ILLUSTRATION_SYSTEM_PROMPT
    else:
        raise ValueError(f"Unknown image style: {IMAGE_STYLE!r}. Choose photo or illustration.")

    path = SCRIPT_DIR / f"{OUTPUT_FILE_PREFIX}_{MODEL}.txt"
    seeds = random.sample(range(1, 2**15), NUM_SEEDS)
    preset = PRESETS["high_temperature"]
    params = preset["params"]
    responses = []

    print(f"Testing model: {MODEL}")
    print(f"  Image style: {IMAGE_STYLE}")
    print(f"  Preset: {preset['label']}")
    try:
        for idx, seed in enumerate(seeds, start=1):
            print(f"    Seed {seed} ({idx}/{len(seeds)})")
            data = generate_response(MODEL, seed, params, system_prompt, BASIC_PROMPT)
            result = " ".join(data["response"].split())
            if not result:
                raise ValueError(f"Ollama returned an empty response for seed {seed}.")
            responses.append(result)
            print(f"    response {idx}/{len(seeds)} received", flush=True)
    finally:
        unload_model(MODEL)

    temporary_file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=SCRIPT_DIR, delete=False
    )
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file as f:
            f.write("\n".join(responses) + "\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"\nDone. Saved:\n  {path.name}")


if __name__ == "__main__":
    main()

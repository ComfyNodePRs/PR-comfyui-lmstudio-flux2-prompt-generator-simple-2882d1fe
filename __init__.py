import base64
import io
import json
import random
import re

import numpy as np
import requests
import torch
from PIL import Image


DEFAULT_SERVER_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_MODEL = "qwen3.5-35b-a3b-uncensored-hauhaucs-aggressive"

PROMPT_MODE_GUIDES = {
    "neutral": "Create a balanced, general-purpose image prompt with clear visual description.",
    "cinematic": "Emphasize cinematic composition, dramatic but believable lighting, lens language, atmosphere, and mood.",
    "photoreal": "Emphasize realistic photography, natural materials, believable light, camera perspective, skin texture, and lifelike detail.",
    "illustration": "Emphasize an illustrated visual style, clean shapes, expressive detail, color harmony, and art direction.",
    "product": "Emphasize the product or object, material quality, studio lighting, clean composition, and commercial clarity.",
    "character": "Emphasize the character design, appearance, outfit, pose, expression, silhouette, and visual personality.",
    "NSFW": "Use adult-oriented sensual visual language only when it fits the base prompt. Keep the prompt coherent and image-generation focused.",
    "Strong NSFW": "Use stronger adult-oriented visual detail only when the base prompt clearly requests it. Keep the prompt coherent and image-generation focused.",
}


def _strip_markdown_and_meta(text):
    if not text:
        return ""

    text = text.strip()
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.replace("\r\n", "\n")

    # Prefer text after strong final markers.
    markers = [
        "FINAL PROMPT:",
        "Final Prompt:",
        "Final prompt:",
        "FLUX PROMPT:",
        "Flux Prompt:",
        "Prompt:",
    ]
    for marker in markers:
        idx = text.rfind(marker)
        if idx != -1:
            text = text[idx + len(marker):].strip()
            break

    # If reasoning leaked, remove common planning headings and bullet metadata.
    bad_prefixes = (
        "thinking process", "analysis", "reasoning", "analyze the request", "task:",
        "model:", "base prompt:", "target length:", "prompt mode:",
        "mode instruction:", "prompt focus:", "base prompt influence:",
        "style strength:", "must include:", "must avoid:", "format:", "ordering:",
        "deconstruct", "drafting", "sentence by sentence", "expansion needed",
        "i need", "let's", "now", "wait,", "the user wants", "core task",
    )

    cleaned_lines = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^\d+[\.)]\s*", "", line)
        line = re.sub(r"^[\*\-\u2022]\s*", "", line)
        line = line.strip()
        lower = line.lower().strip(" *")

        if any(lower.startswith(p) for p in bad_prefixes):
            continue

        # Remove markdown label wrappers, but keep useful text after a label.
        line = re.sub(r"^\*\*(.*?)\*\*:\s*", r"\1: ", line)
        if ":" in line:
            label, value = line.split(":", 1)
            label_l = label.lower().strip(" *")
            if label_l in {
                "subject", "composition", "environment", "lighting", "colors", "camera angle",
                "style", "mood", "pose", "action", "appearance", "clothing", "details"
            }:
                line = value.strip()

        if line:
            cleaned_lines.append(line)

    text = " ".join(cleaned_lines)
    text = re.sub(r"\s+", " ", text).strip()

    # Remove common wrappers.
    text = re.sub(r"^(Here is|Here's)\s+(the\s+)?(final\s+)?(FLUX\.?2?\s+)?prompt:\s*", "", text, flags=re.I)
    text = text.strip(' "')
    return text


def _is_bad_prompt(text):
    if not text or len(text.strip()) < 20:
        return True
    low = text.lower()
    bad_markers = [
        "thinking process", "analyze the request", "the user wants", "drafting - sentence",
        "target length", "prompt mode", "mode instruction", "base prompt influence",
    ]
    return any(m in low for m in bad_markers)


def _message_fields(data):
    if not isinstance(data, dict):
        return "", "", None
    choices = data.get("choices", [])
    if not choices:
        return "", "", None
    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content", "")
    reasoning = message.get("reasoning_content", "")
    finish_reason = choice.get("finish_reason", None)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", item.get("content", ""))))
        content = "\n".join(parts)
    if not isinstance(content, str):
        content = ""
    if not isinstance(reasoning, str):
        reasoning = ""
    return content.strip(), reasoning.strip(), finish_reason


def _call_lmstudio(server_url, model, user_text, temperature, max_tokens, seed):
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": user_text,
            }
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer lm-studio"}
    response = requests.post(server_url, headers=headers, data=json.dumps(payload), timeout=180)
    if response.status_code != 200:
        return None, f"LM Studio error {response.status_code}: {response.text}"
    return response.json(), None


def _call_lmstudio_with_image(server_url, model, user_text, image_url, temperature, max_tokens, seed):
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "seed": int(seed),
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer lm-studio"}
    response = requests.post(server_url, headers=headers, data=json.dumps(payload), timeout=180)
    if response.status_code != 200:
        return None, f"LM Studio error {response.status_code}: {response.text}"
    return response.json(), None


def _build_generator_prompt(base_prompt, target_word_count, prompt_mode, extra_requirements, avoid):
    mode_guide = PROMPT_MODE_GUIDES.get(prompt_mode, PROMPT_MODE_GUIDES["neutral"])
    parts = [
        "/no_think",
        "Write one final English image-generation prompt for FLUX.2 [klein] 9B.",
        "Use simple, clear, descriptive language.",
        "Write several complete sentences as one flowing paragraph.",
        "Do not write analysis, reasoning, headings, bullet points, numbered lists, markdown, or explanations.",
        "Return only the final prompt text.",
        f"Approximate length: {int(target_word_count)} words.",
        f"Mode: {prompt_mode}. {mode_guide}",
        f"Base prompt: {base_prompt.strip()}",
    ]
    if extra_requirements.strip():
        parts.append(f"Extra requirements to include or respect: {extra_requirements.strip()}")
    if avoid.strip():
        parts.append(f"Avoid these elements or quality issues: {avoid.strip()}")
    parts.append("Order the visual information naturally: subject, pose or action, environment, lighting, colors, camera view, style, and mood.")
    parts.append("Final prompt only:")
    return "\n\n".join(parts)


def _build_image_generator_prompt(base_prompt, target_word_count, prompt_mode, extra_requirements, avoid):
    mode_guide = PROMPT_MODE_GUIDES.get(prompt_mode, PROMPT_MODE_GUIDES["neutral"])
    parts = [
        "/no_think",
        "Look at the image and write one final English image-generation prompt for FLUX.2 [klein] 9B.",
        "Describe only visible image content unless the base prompt clearly adds a compatible style direction.",
        "Use simple, clear, descriptive language.",
        "Write several complete sentences as one flowing paragraph.",
        "Do not write analysis, reasoning, headings, bullet points, numbered lists, markdown, or explanations.",
        "Return only the final prompt text.",
        f"Approximate length: {int(target_word_count)} words.",
        f"Mode: {prompt_mode}. {mode_guide}",
    ]
    if base_prompt.strip():
        parts.append(f"Base prompt or creative direction: {base_prompt.strip()}")
    if extra_requirements.strip():
        parts.append(f"Extra requirements to include or respect: {extra_requirements.strip()}")
    if avoid.strip():
        parts.append(f"Avoid these elements or quality issues: {avoid.strip()}")
    parts.append("Order the visual information naturally: subject, pose or action, environment, lighting, colors, camera view, style, and mood.")
    parts.append("Final prompt only:")
    return "\n\n".join(parts)


def _extract_prompt_or_error(data, max_tokens, server_url, model, repair_seed=None, temperature=0.2):
    content, reasoning, finish_reason = _message_fields(data)
    prompt = _strip_markdown_and_meta(content)

    if not _is_bad_prompt(prompt):
        return prompt

    # Try to clean reasoning without exposing the thinking process.
    cleaned_reasoning = _strip_markdown_and_meta(reasoning)
    if not _is_bad_prompt(cleaned_reasoning):
        return cleaned_reasoning

    # Last resort: ask the model to turn its own draft/reasoning into a clean final prompt.
    raw = reasoning or content
    raw = raw[-6000:]
    if raw.strip() and repair_seed is not None:
        repair_text = (
            "/no_think\n\n"
            "You are a strict text cleaner. Convert the raw draft below into one clean English FLUX.2 image-generation prompt. "
            "Write only the final prompt as several complete sentences in one flowing paragraph. "
            "Remove all analysis, reasoning, headings, bullets, labels, and explanations.\n\n"
            f"RAW DRAFT:\n{raw}\n\nFINAL PROMPT ONLY:"
        )
        repair_data, err = _call_lmstudio(server_url, model, repair_text, temperature, max(768, min(int(max_tokens), 2048)), repair_seed)
        if not err and repair_data:
            repair_content, repair_reasoning, _ = _message_fields(repair_data)
            repaired = _strip_markdown_and_meta(repair_content)
            if not _is_bad_prompt(repaired):
                return repaired
            repaired_reasoning = _strip_markdown_and_meta(repair_reasoning)
            if not _is_bad_prompt(repaired_reasoning):
                return repaired_reasoning

    return (
        "LM Studio returned reasoning instead of a clean final prompt. "
        f"finish_reason: {finish_reason}. Increase max_tokens in ComfyUI and increase LM Studio context length, "
        "or use a non-reasoning model for prompt generation."
    )


def _encode_image_as_jpeg_data_uri(image):
    img_tensor = image[0]
    if isinstance(img_tensor, torch.Tensor):
        img_array = img_tensor.detach().cpu().numpy()
    else:
        img_array = np.array(img_tensor)
    img_array = np.clip(img_array * 255.0, 0, 255).astype(np.uint8)
    pil_image = Image.fromarray(img_array).convert("RGB")
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG")
    img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{img_b64}", pil_image.size, len(buffer.getvalue())


class LMStudioFlux2PromptGenerator:
    DESCRIPTION = "Simple text-to-FLUX.2 prompt generator using LM Studio."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL, "tooltip": "LM Studio local chat completions endpoint."}),
                "model": ("STRING", {"default": DEFAULT_MODEL, "tooltip": "Exact LM Studio model ID from /v1/models."}),
                "base_prompt": ("STRING", {"multiline": True, "default": "A cinematic portrait of a person in a softly lit room.", "tooltip": "Your short idea or draft prompt. The node will rewrite it as a FLUX.2 prompt."}),
                "target_word_count": ("INT", {"default": 170, "min": 20, "max": 300, "step": 5, "tooltip": "Approximate prompt length in words. LLMs do not count exactly."}),
                "prompt_mode": (["neutral", "cinematic", "photoreal", "illustration", "product", "character", "NSFW", "Strong NSFW"], {"default": "photoreal", "tooltip": "Overall prompt style."}),
                "extra_requirements": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional details that should be included or respected."}),
                "avoid": ("STRING", {"multiline": True, "default": "text, watermark, logo, extra fingers, deformed hands, low quality", "tooltip": "Things the generated prompt should avoid mentioning or should discourage."}),
                "seed_mode": (["fixed", "random"], {"default": "fixed", "tooltip": "fixed uses the seed below; random creates a new seed on each run."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "step": 1, "tooltip": "Seed sent to LM Studio."}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.5, "step": 0.05, "tooltip": "Creativity/randomness. 0.2-0.4 is recommended."}),
                "max_tokens": ("INT", {"default": 4096, "min": 512, "max": 262144, "step": 256, "tooltip": "LM Studio output token budget. Increase this if prompts are incomplete or not clean."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "generate"
    CATEGORY = "LM Studio/FLUX.2"

    def generate(self, server_url, model, base_prompt, target_word_count, prompt_mode, extra_requirements, avoid, seed_mode, seed, temperature, max_tokens):
        used_seed = random.randint(0, 2147483647) if seed_mode == "random" else int(seed)
        user_text = _build_generator_prompt(base_prompt, target_word_count, prompt_mode, extra_requirements, avoid)
        print("----- LM Studio FLUX.2 Prompt Generator -----")
        print(f"Model: {model}")
        print(f"Mode: {prompt_mode}")
        print(f"Target words: {target_word_count}")
        print(f"Seed: {used_seed}")
        data, err = _call_lmstudio(server_url, model, user_text, temperature, max_tokens, used_seed)
        if err:
            prompt = err
        else:
            prompt = _extract_prompt_or_error(data, max_tokens, server_url, model, used_seed + 1, temperature)
        print("----- Result -----")
        print(prompt)
        return {"ui": {"text": [prompt]}, "result": (prompt,)}


class LMStudioFlux2PromptGeneratorFromImage:
    DESCRIPTION = "Simple image-to-FLUX.2 prompt generator using LM Studio."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image from ComfyUI. Sent as JPEG data URI to LM Studio."}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL, "tooltip": "LM Studio local chat completions endpoint."}),
                "model": ("STRING", {"default": DEFAULT_MODEL, "tooltip": "Exact LM Studio model ID from /v1/models."}),
                "base_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional creative direction to combine with the visible image."}),
                "target_word_count": ("INT", {"default": 170, "min": 20, "max": 300, "step": 5, "tooltip": "Approximate prompt length in words. LLMs do not count exactly."}),
                "prompt_mode": (["neutral", "cinematic", "photoreal", "illustration", "product", "character", "NSFW", "Strong NSFW"], {"default": "photoreal", "tooltip": "Overall prompt style."}),
                "extra_requirements": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional details that should be included or respected."}),
                "avoid": ("STRING", {"multiline": True, "default": "text, watermark, logo, extra fingers, deformed hands, low quality", "tooltip": "Things the generated prompt should avoid mentioning or should discourage."}),
                "seed_mode": (["fixed", "random"], {"default": "fixed", "tooltip": "fixed uses the seed below; random creates a new seed on each run."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "step": 1, "tooltip": "Seed sent to LM Studio."}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.5, "step": 0.05, "tooltip": "Creativity/randomness. 0.2-0.4 is recommended."}),
                "max_tokens": ("INT", {"default": 4096, "min": 512, "max": 262144, "step": 256, "tooltip": "LM Studio output token budget. Increase this if prompts are incomplete or not clean."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "generate"
    CATEGORY = "LM Studio/FLUX.2"

    def generate(self, image, server_url, model, base_prompt, target_word_count, prompt_mode, extra_requirements, avoid, seed_mode, seed, temperature, max_tokens):
        used_seed = random.randint(0, 2147483647) if seed_mode == "random" else int(seed)
        image_url, image_size, image_bytes = _encode_image_as_jpeg_data_uri(image)
        user_text = _build_image_generator_prompt(base_prompt, target_word_count, prompt_mode, extra_requirements, avoid)
        print("----- LM Studio FLUX.2 Image Prompt Generator -----")
        print(f"Model: {model}")
        print(f"Image size: {image_size}")
        print(f"Image bytes: {image_bytes}")
        print(f"Mode: {prompt_mode}")
        print(f"Target words: {target_word_count}")
        print(f"Seed: {used_seed}")
        data, err = _call_lmstudio_with_image(server_url, model, user_text, image_url, temperature, max_tokens, used_seed)
        if err:
            prompt = err
        else:
            prompt = _extract_prompt_or_error(data, max_tokens, server_url, model, used_seed + 1, temperature)
        print("----- Result -----")
        print(prompt)
        return {"ui": {"text": [prompt]}, "result": (prompt,)}


NODE_CLASS_MAPPINGS = {
    "LMStudioFlux2PromptGenerator": LMStudioFlux2PromptGenerator,
    "LMStudioFlux2PromptGeneratorFromImage": LMStudioFlux2PromptGeneratorFromImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioFlux2PromptGenerator": "LM Studio FLUX.2 Prompt Generator",
    "LMStudioFlux2PromptGeneratorFromImage": "LM Studio FLUX.2 Prompt Generator from Image",
}

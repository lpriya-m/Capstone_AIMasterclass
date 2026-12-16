"""Shared settings for the Reroom model work.

Values here are starting points from the Week 6-7 design doc, not tuned results.
"""
from dataclasses import dataclass, field

# Style presets: the prompt text used for each style (design doc section 2).
# Matches the five style labels in the Pinterest interior dataset.
STYLE_PRESETS = {
    "scandinavian": (
        "a photo of a room in Scandinavian style, light oak floor, "
        "white walls, linen textiles, natural light, interior design photo"
    ),
    "industrial": (
        "a photo of a room in industrial style, exposed brick, black metal fixtures, "
        "leather sofa, concrete accents, interior design photo"
    ),
    "minimalist": (
        "a photo of a room in minimalist style, clean lines, neutral palette, "
        "uncluttered surfaces, interior design photo"
    ),
    "modern": (
        "a photo of a room in modern style, sleek furniture, open space, "
        "neutral tones with accent colour, interior design photo"
    ),
    "boho": (
        "a photo of a room in boho style, layered textiles, rattan and plants, "
        "warm earthy colours, interior design photo"
    ),
}

NEGATIVE_PROMPT = (
    "text, watermark, people, distorted walls, warped windows, doors moved, "
    "extra furniture, duplicated objects, blurry, low quality, artifacts"
)


@dataclass(frozen=True)
class GenParams:
    """Generation settings. Defaults are the baseline from the design doc."""
    image_size: int = 1024
    steps: int = 30
    guidance_scale: float = 6.0
    controlnet_scale: float = 0.8
    lora_scale: float = 1.0  # strength of the LoRA: 0 = off, 1 = full (only used with a LoRA)
    seed: int = 0
    depth_model: str = "Intel/zoedepth-nyu"  # alternative: "Intel/dpt-large"


@dataclass(frozen=True)
class ModelIds:
    base: str = "stabilityai/stable-diffusion-xl-base-1.0"
    controlnet_depth: str = "diffusers/controlnet-depth-sdxl-1.0"
    sam: str = "facebook/sam-vit-base"
    clip: str = "ViT-L-14"
    clip_pretrained: str = "openai"
    lora_path: str | None = None  # set to a trained LoRA directory to use it


@dataclass
class Paths:
    eval_manifest: str = "data/eval/manifest.csv"
    results_dir: str = "results"

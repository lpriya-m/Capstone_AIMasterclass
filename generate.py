"""SDXL + ControlNet (depth) generation for Reroom.

Heavy imports (torch, diffusers) happen inside the functions, so the module
imports cleanly on a machine without a GPU. Actually calling generate() needs
a CUDA GPU with enough VRAM for SDXL (roughly 12 GB or more in fp16).
"""
from __future__ import annotations

from functools import lru_cache

from PIL import Image

from config import NEGATIVE_PROMPT, STYLE_PRESETS, GenParams, ModelIds
from depth_and_segment import depth_as_rgb, estimate_depth


@lru_cache(maxsize=1)
def load_pipeline(ids: ModelIds = ModelIds()):
    import torch
    from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

    controlnet = ControlNetModel.from_pretrained(ids.controlnet_depth, torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        ids.base,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        variant="fp16",
    )
    if ids.lora_path:
        pipe.load_lora_weights(ids.lora_path)
    pipe.vae.enable_tiling()  # tiling lives on the VAE in current diffusers
    return pipe.to("cuda")


def build_prompt(style: str, user_prompt: str = "") -> str:
    """Style preset text, with an optional user instruction appended."""
    if style not in STYLE_PRESETS:
        raise ValueError(f"unknown style {style!r}; choose from {sorted(STYLE_PRESETS)}")
    base = STYLE_PRESETS[style]
    return f"{base}, {user_prompt.strip()}" if user_prompt.strip() else base


def generate(
    image: Image.Image,
    style: str,
    user_prompt: str = "",
    params: GenParams = GenParams(),
    ids: ModelIds = ModelIds(),
    n: int = 1,
    depth: Image.Image | None = None,
) -> tuple[list[Image.Image], Image.Image]:
    """Generate n variations of a room. Returns (variations, depth_map).

    Pass a precomputed `depth` map to skip depth estimation (the eval loop does
    this so the same depth map is used for the metrics and the generation).
    """
    import torch

    size = (params.image_size, params.image_size)
    room = image.convert("RGB").resize(size, Image.LANCZOS)
    if depth is None:
        depth = estimate_depth(room, params.depth_model)
    control = depth_as_rgb(depth.resize(size, Image.BILINEAR))

    pipe = load_pipeline(ids)
    prompt = build_prompt(style, user_prompt)
    extra = {}
    if ids.lora_path:
        extra["cross_attention_kwargs"] = {"scale": params.lora_scale}
    outputs = []
    for i in range(n):
        gen = torch.Generator(device="cuda").manual_seed(params.seed + i)
        result = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            image=control,
            num_inference_steps=params.steps,
            guidance_scale=params.guidance_scale,
            controlnet_conditioning_scale=params.controlnet_scale,
            generator=gen,
            **extra,
        ).images[0]
        outputs.append(result)
    return outputs, depth

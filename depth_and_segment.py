"""Depth estimation and SAM segmentation wrappers.

Both use Hugging Face transformers pipelines, imported lazily so this file
can be read and imported without the heavy packages installed.
"""
from __future__ import annotations

from functools import lru_cache

from PIL import Image


@lru_cache(maxsize=2)
def _depth_pipe(model_id: str):
    from transformers import pipeline

    return pipeline("depth-estimation", model=model_id)


def estimate_depth(image: Image.Image, model_id: str = "Intel/zoedepth-nyu") -> Image.Image:
    """Return the predicted depth as a grayscale PIL image (white = near)."""
    out = _depth_pipe(model_id)(image.convert("RGB"))
    return out["depth"].convert("L")


def depth_as_rgb(depth: Image.Image) -> Image.Image:
    """ControlNet depth expects a 3-channel image."""
    return depth.convert("RGB")


@lru_cache(maxsize=1)
def _mask_pipe(model_id: str):
    from transformers import pipeline

    return pipeline("mask-generation", model=model_id)


def segment_furniture(image: Image.Image, model_id: str = "facebook/sam-vit-base", points_per_side: int = 16):
    """Automatic SAM masks. Returns a list of (mask as PIL 'L' image, score).

    Used for error analysis and, later, per-object edits. Masks are not
    sent to the generator in Week 7.
    """
    out = _mask_pipe(model_id)(image.convert("RGB"), points_per_batch=64)
    return list(zip(out["masks"], out["scores"]))

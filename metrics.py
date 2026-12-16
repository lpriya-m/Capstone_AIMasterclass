"""Evaluation metrics for Reroom outputs (design doc section 1).

- depth_correlation: does the output keep the input's room geometry?
- edge_iou: do the main edges (walls, windows, doors) stay in the same place?
- clip_score: does the output match the requested style? (needs open_clip, lazy import)

The first two need only numpy, PIL and OpenCV, so they run on a CPU.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _load_gray(img: Image.Image | np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    else:
        pil = img
    if size is not None:
        pil = pil.resize(size, Image.BILINEAR)
    return np.asarray(pil.convert("L"), dtype=np.float64)


def depth_correlation(depth_in: np.ndarray, depth_out: Image.Image | np.ndarray) -> float:
    """Pearson correlation between two depth maps.

    Pearson is invariant to scale and offset, so the depth estimator's
    arbitrary units don't matter. The output is resized to the input's shape.
    Returns a value in [-1, 1]; higher means the geometry is kept.
    """
    h, w = depth_in.shape[:2]
    a = depth_in.astype(np.float64).ravel()
    b = _load_gray(depth_out, size=(w, h)).ravel()
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0  # a flat map carries no geometry to compare
    return float(np.corrcoef(a, b)[0, 1])


def edge_map(img: Image.Image | np.ndarray, size: tuple[int, int], low: int = 100, high: int = 200) -> np.ndarray:
    import cv2

    gray = _load_gray(img, size=size).astype(np.uint8)
    return cv2.Canny(gray, low, high) > 0


def edge_iou(img_in: Image.Image, img_out: Image.Image, tolerance_px: int = 3) -> float:
    """Overlap of Canny edges between input and output.

    Edges are dilated by `tolerance_px` before comparing, so small shifts from
    the model are not counted as drift. Returns a value in [0, 1].
    """
    import cv2

    size = img_in.size
    e_in = edge_map(img_in, size)
    e_out = edge_map(img_out, size)
    kernel = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)
    d_in = cv2.dilate(e_in.astype(np.uint8), kernel) > 0
    d_out = cv2.dilate(e_out.astype(np.uint8), kernel) > 0
    union = np.logical_or(d_in, d_out).sum()
    if union == 0:
        return 1.0  # no edges in either image
    inter = np.logical_and(e_in, d_out).sum()
    # Use the symmetric version: how much of each map is covered by the other.
    inter_b = np.logical_and(e_out, d_in).sum()
    return float((inter + inter_b) / (e_in.sum() + e_out.sum() + 1e-9))


class ClipScorer:
    """Cosine similarity between an image and a text prompt, using open_clip.

    Imported lazily so the rest of this module works without torch installed.
    """

    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "openai", device: str = "cuda"):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def score(self, image: Image.Image, text: str) -> float:
        with self.torch.no_grad():
            img = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
            tok = self.tokenizer([text]).to(self.device)
            fi = self.model.encode_image(img)
            ft = self.model.encode_text(tok)
            fi = fi / fi.norm(dim=-1, keepdim=True)
            ft = ft / ft.norm(dim=-1, keepdim=True)
            return float((fi @ ft.T).item())

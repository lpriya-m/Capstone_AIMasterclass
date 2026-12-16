"""Run one room photo through the Reroom pipeline and save before/after results.

Same steps as the eval set, for a single image:
  1. resize the photo to 1024 px
  2. estimate depth (ZoeDepth) -> saved as depth.png
  3. build the prompt from the style preset + optional user text
  4. SDXL + ControlNet(depth) generates n variations, each from a different seed
  5. score each variation against the input (depth, edges, CLIP style match)
  6. save each variation, and a side-by-side before/after image

Usage (GPU machine):
    python run_scene.py --image test_rooms/living_room_1.jpg --style scandinavian --n 3
    python run_scene.py --image test_rooms/living_room_1.jpg --style scandinavian --lora models/lora_scandinavian
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from config import STYLE_PRESETS, GenParams, ModelIds
from depth_and_segment import estimate_depth
from generate import build_prompt, generate
from metrics import ClipScorer, depth_correlation, edge_iou


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="path to a room photo")
    p.add_argument("--style", required=True, choices=sorted(STYLE_PRESETS))
    p.add_argument("--user-prompt", default="", help="extra text, e.g. 'add a warm oak rug'")
    p.add_argument("--n", type=int, default=3, help="number of variations")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=6.0)
    p.add_argument("--controlnet-scale", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lora", default=None, help="path to a trained LoRA directory (optional)")
    p.add_argument("--lora-scale", type=float, default=1.0,
                   help="LoRA strength: 0 = off, 1 = full. Try 0.3-0.5 if the LoRA dominates.")
    p.add_argument("--out", default="results/scene_test", help="output folder")
    args = p.parse_args()

    params = GenParams(steps=args.steps, guidance_scale=args.guidance,
                       controlnet_scale=args.controlnet_scale, lora_scale=args.lora_scale,
                       seed=args.seed)
    ids = ModelIds(lora_path=args.lora)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1-2: resize and estimate depth of the input
    room = Image.open(args.image).convert("RGB").resize(
        (params.image_size, params.image_size), Image.LANCZOS)
    depth = estimate_depth(room, params.depth_model)
    depth.save(out_dir / "depth.png")
    depth_arr = np.asarray(depth.resize(room.size), dtype=np.float64)

    # 3-4: generate
    prompt = build_prompt(args.style, args.user_prompt)
    print("prompt:", prompt)
    outputs, _ = generate(room, args.style, args.user_prompt, params, ids, n=args.n, depth=depth)

    # 5: score each variation
    clip = ClipScorer(ids.clip, ids.clip_pretrained)
    rows = []
    for v, out in enumerate(outputs):
        path = out_dir / f"variation_{v}.png"
        out.save(path)
        rows.append({
            "variation": v,
            "seed": params.seed + v,
            "depth_corr": round(depth_correlation(depth_arr, estimate_depth(out, params.depth_model)), 4),
            "edge_iou": round(edge_iou(room, out), 4),
            "clip_score": round(clip.score(out, STYLE_PRESETS[args.style]), 4),
        })

    # 6: side-by-side: input on the left, variations to the right
    w, h = room.size
    strip = Image.new("RGB", (w * (1 + len(outputs)), h), "white")
    strip.paste(room, (0, 0))
    for i, out in enumerate(outputs, start=1):
        strip.paste(out, (w * i, 0))
    strip.resize((strip.width // 2, strip.height // 2)).save(out_dir / "before_after.png")

    with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(r)
    print(f"saved to {out_dir}/ (before_after.png, variation_*.png, depth.png, scores.csv)")


if __name__ == "__main__":
    main()

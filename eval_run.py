"""Run the eval set and write per-image metrics to CSV.

Expected manifest (data/eval/manifest.csv), one row per room:
    file,room_type,lighting,notes
Images are read from data/eval/ next to the manifest.

Usage (on the GPU machine):
    python eval_run.py --styles scandinavian industrial --n 3 --out results/baseline.csv
    python eval_run.py --lora path/to/lora --out results/lora.csv

Each output row is one generated variation with its scores. Aggregate with
the printed summary or a spreadsheet.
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


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(args: argparse.Namespace) -> None:
    manifest = Path(args.manifest)
    rows = read_manifest(manifest)
    image_dir = manifest.parent
    params = GenParams(steps=args.steps, guidance_scale=args.guidance,
                       controlnet_scale=args.controlnet_scale, seed=args.seed)
    ids = ModelIds(lora_path=args.lora)
    clip = ClipScorer(ids.clip, ids.clip_pretrained)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["file", "room_type", "lighting", "style", "variation", "depth_corr",
              "edge_iou", "clip_score", "prompt"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            room = Image.open(image_dir / row["file"]).convert("RGB")
            room = room.resize((params.image_size, params.image_size), Image.LANCZOS)
            depth = estimate_depth(room, params.depth_model)
            depth_arr = np.asarray(depth.resize(room.size), dtype=np.float64)
            for style in args.styles:
                outputs, _ = generate(room, style, args.user_prompt, params, ids,
                                      n=args.n, depth=depth)
                prompt = build_prompt(style, args.user_prompt)
                for v, out in enumerate(outputs):
                    writer.writerow({
                        "file": row["file"],
                        "room_type": row.get("room_type", ""),
                        "lighting": row.get("lighting", ""),
                        "style": style,
                        "variation": v,
                        "depth_corr": round(depth_correlation(
                            depth_arr, estimate_depth(out, params.depth_model)), 4),
                        "edge_iou": round(edge_iou(room, out), 4),
                        "clip_score": round(clip.score(out, STYLE_PRESETS[style]), 4),
                        "prompt": prompt,
                    })
                    f.flush()
                    print(f"{row['file']} {style} v{v} done")
    print(f"wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default="data/eval/manifest.csv")
    p.add_argument("--styles", nargs="+", default=list(STYLE_PRESETS))
    p.add_argument("--n", type=int, default=3, help="variations per room per style")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=6.0)
    p.add_argument("--controlnet-scale", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--user-prompt", default="")
    p.add_argument("--lora", default=None, help="path to a trained LoRA directory")
    p.add_argument("--out", default="results/baseline.csv")
    run(p.parse_args())


if __name__ == "__main__":
    main()

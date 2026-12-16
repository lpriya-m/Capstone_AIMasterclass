"""Prepare a per-style training set and launch SDXL LoRA training.

Data layout (design doc section 4):
    data/train/<style>/*.jpg          images for one style
    data/train/<style>/captions.csv   file,caption  (optional; a default caption is used otherwise)

This script:
  1. checks the folder and writes metadata.jsonl (the format the trainer reads)
  2. launches diffusers' SDXL LoRA text-to-image trainer with accelerate

The trainer script is not bundled. Download it from the diffusers repo once:
    examples/text_to_image/train_text_to_image_lora_sdxl.py
and pass its path with --trainer-script.

Usage (on the GPU machine):
    python train_lora.py --style scandinavian --trainer-script path/to/train_text_to_image_lora_sdxl.py
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from config import STYLE_PRESETS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# Written by the diffusers SDXL LoRA trainer when training finishes.
FINAL_WEIGHTS = "pytorch_lora_weights.safetensors"


def build_metadata(style_dir: Path) -> Path:
    if not style_dir.is_dir():
        raise SystemExit(f"training folder not found: {style_dir} (put images there first)")
    images = sorted(p for p in style_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"no images found in {style_dir}")

    captions = {}
    caps_file = style_dir / "captions.csv"
    if caps_file.exists():
        with caps_file.open(newline="", encoding="utf-8") as f:
            captions = {r["file"]: r["caption"] for r in csv.DictReader(f)}

    default_caption = STYLE_PRESETS.get(style_dir.name, "a photo of a room, interior design photo")
    meta = style_dir / "metadata.jsonl"
    missing = 0
    with meta.open("w", encoding="utf-8") as f:
        for img in images:
            cap = captions.get(img.name)
            if cap is None:
                cap = default_caption
                missing += 1
            f.write(json.dumps({"file_name": img.name, "text": cap}) + "\n")
    print(f"{len(images)} images, {missing} using the default caption -> {meta}")
    if len(images) < 300:
        print(f"warning: {len(images)} images is below the 300 recommended in the design doc")
    return meta


def latest_checkpoint(out_dir: Path) -> Path | None:
    """Return the checkpoint-<step> folder with the highest step, or None."""
    steps = []
    for d in out_dir.glob("checkpoint-*"):
        suffix = d.name.split("-", 1)[-1]
        if d.is_dir() and suffix.isdigit():
            steps.append((int(suffix), d))
    return max(steps)[1] if steps else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--style", required=True, choices=sorted(STYLE_PRESETS))
    p.add_argument("--data-root", default="data/train")
    p.add_argument("--out-root", default="models")
    p.add_argument("--trainer-script", required=True)
    p.add_argument("--base", default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=1500, help="design doc: 1,000-2,000")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--force", action="store_true", help="retrain even if a trained LoRA already exists")
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="lower VRAM use (use on a T4 with 16 GB)")
    args = p.parse_args()

    style_dir = Path(args.data_root) / args.style
    build_metadata(style_dir)
    if args.prepare_only:
        return

    out_dir = Path(args.out_root) / f"lora_{args.style}"
    final = out_dir / FINAL_WEIGHTS
    if final.exists() and not args.force:
        print(f"already trained: {final} - skipping (use --force to retrain)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "accelerate", "launch", args.trainer_script,
        "--pretrained_model_name_or_path", args.base,
        "--train_data_dir", str(style_dir),
        "--caption_column", "text",
        "--resolution", str(args.resolution),
        "--train_batch_size", str(args.batch),
        "--gradient_accumulation_steps", "4",
        "--mixed_precision", "fp16",
        "--rank", str(args.rank),
        "--max_train_steps", str(args.steps),
        "--learning_rate", str(args.lr),
        "--lr_scheduler", "constant",
        "--checkpointing_steps", "500",
        "--seed", "0",
        "--output_dir", str(out_dir),
    ]
    if args.gradient_checkpointing:
        cmd.append("--gradient_checkpointing")  # saves VRAM, slower per step (needed on a 16 GB T4)
    ckpt = None if args.force else latest_checkpoint(out_dir)
    if ckpt:
        print(f"resuming from {ckpt}")
        cmd += ["--resume_from_checkpoint", str(ckpt)]
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

"""Copy the Pinterest train split into per-style training folders.

Reads train_data.csv from the dataset folder and writes:
    data/train/<style>/<image>.jpg
    data/train/<style>/captions.csv   (file,caption)

Only the train split is used. val and test stay out so their scores are not inflated.
Captions name the room type and style, e.g. "a photo of a bedroom in boho style".

Usage:
    python build_training_set.py
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

DATASET = Path("Pinterest Interior Design Images and Metadata")
SPLIT = DATASET / "train_data.csv"
OUT = Path("data/train")
PATH_PREFIX = "../data/raw/"  # the CSV's paths start with this; the images live under DATASET


def main() -> None:
    rows = list(csv.DictReader(SPLIT.open(newline="", encoding="utf-8")))
    per_style: dict[str, list[tuple[str, str]]] = {}
    missing = 0
    for r in rows:
        rel = r["image_path"].replace(PATH_PREFIX, "")
        src = DATASET / rel
        if not src.exists():
            missing += 1
            continue
        style = r["style"]
        room = r["room_type"].replace("_", " ")
        dst_dir = OUT / style
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / src.name)
        caption = f"a photo of a {room} in {style} style, interior design photo"
        per_style.setdefault(style, []).append((src.name, caption))

    for style, items in per_style.items():
        with (OUT / style / "captions.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "caption"])
            w.writerows(items)
        print(f"{style}: {len(items)} images")
    print(f"total {sum(len(v) for v in per_style.values())} images, {missing} missing")


if __name__ == "__main__":
    main()

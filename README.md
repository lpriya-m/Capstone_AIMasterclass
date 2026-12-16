# Reroom model work

Model code for the Week 6–7 plan in [Reroom_Design_Weeks_6-7.md](../Reroom_Design_Weeks_6-7.md). Front end and backend are not started.

## Files

| File | Purpose |
|---|---|
| `config.py` | Style presets, negative prompt, default generation settings, model IDs |
| `depth_and_segment.py` | Depth estimation (ZoeDepth/MiDaS) and SAM mask wrappers |
| `generate.py` | SDXL + ControlNet (depth) generation, optional LoRA |
| `metrics.py` | Depth correlation, edge IoU, CLIP style score |
| `eval_run.py` | Runs the eval set and writes one CSV row per variation |
| `train_lora.py` | Prepares a per-style training set and launches LoRA training |
| `test_metrics.py` | CPU tests for the metrics |

## Status

- **Runs now (CPU):** metric tests (`python test_metrics.py`, 7 pass), module imports.
- **Written, not run:** generation, depth, SAM, CLIP scoring, LoRA training. These need the cloud GPU.
- **Local machine:** NVIDIA T1200 with 4 GB VRAM and no PyTorch installed. Too small for SDXL, so it is only for code checks.

## Setup on the GPU machine

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate peft open_clip_torch opencv-python pillow numpy
```

## Run order

1. **Eval set:** put images in `data/eval/` and write `data/eval/manifest.csv` (`file,room_type,lighting,notes`).
2. **Baseline:**
   ```powershell
   python eval_run.py --n 3 --out results/baseline.csv
   ```
3. **LoRA, one style at a time:**
   ```powershell
   python train_lora.py --style scandinavian --trainer-script path\to\train_text_to_image_lora_sdxl.py
   python eval_run.py --lora models\lora_scandinavian --styles scandinavian --out results/lora_scandinavian.csv
   ```
4. Compare the two CSVs on mean `depth_corr`, `edge_iou`, and `clip_score`.

## Notes and caveats

- Depth correlation runs the depth model on the **output** image as well as the input, so the metric measures geometry, not luminance.
- Default settings (30 steps, guidance 6.0, ControlNet scale 0.8, 1024 px) are the baseline from the design doc. They are not tuned.
- The LoRA trainer script is not bundled. Get it from the diffusers repo (`examples/text_to_image/`).
- Human preference ratings are not automated here. They need the three-rater study in Week 7.

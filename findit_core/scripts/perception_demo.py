"""Run the perception pipeline on saved images and write overlays.

Usage (.venv-perception active):
    python findit_core/scripts/perception_demo.py data/frames/*.png
    python findit_core/scripts/perception_demo.py img.png --prompts "chair, table, mug"

Prints per-stage timings and peak GPU memory; writes <name>_det.png next to each input
(or into --out).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from findit_core.perception import PerceptionPipeline, draw_detections  # noqa: E402

WAREHOUSE_PROMPTS = "forklift, cardboard box, barrel, pallet, shelf, fire extinguisher, trash bin, crate, bucket, ladder"

parser = argparse.ArgumentParser()
parser.add_argument("images", nargs="+")
parser.add_argument("--prompts", default=WAREHOUSE_PROMPTS)
parser.add_argument("--out", default=None)
parser.add_argument("--no-sam", action="store_true")
parser.add_argument("--no-clip", action="store_true")
args = parser.parse_args()
prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

t = time.perf_counter()
pipe = PerceptionPipeline(use_sam=not args.no_sam, use_clip=not args.no_clip)
print(f"Models loaded in {time.perf_counter() - t:.1f} s on {pipe.device}")

# warm-up (first CUDA call is slow)
rgb0 = np.array(Image.open(args.images[0]).convert("RGB"))
pipe(rgb0, prompts)
torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

totals = []
for path in args.images:
    rgb = np.array(Image.open(path).convert("RGB"))
    dets = pipe(rgb, prompts)
    totals.append(pipe.timings["total"])
    tm = " ".join(f"{k} {v * 1000:.0f} ms" for k, v in pipe.timings.items())
    print(f"\n{os.path.basename(path)} ({rgb.shape[1]}x{rgb.shape[0]}): {len(dets)} objects | {tm}")
    for d in dets:
        print("   ", json.dumps(d.to_dict()))
    out_dir = args.out or os.path.dirname(path) or "."
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_det.png")
    Image.fromarray(draw_detections(rgb, dets)).save(out)
    print("    ->", out)

mean = sum(totals) / len(totals)
print(f"\nMean pipeline time {mean * 1000:.0f} ms  =>  {1 / mean:.1f} Hz")
if torch.cuda.is_available():
    print(f"Peak GPU memory (pipeline): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

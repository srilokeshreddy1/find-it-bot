"""Rebuild the 3D object map offline from keyframes saved by the perception node.

    python findit_core/scripts/map_replay.py data/keyframes --out data/objects_replay [--min-views 2]

Needs, per keyframe, kf_NNNN.json (with camera_pose and K), kf_NNNN_depth.npy and kf_NNNN_masks.npz
(saved with -p save_dir:=...). Writes <out>/objects.json, objects.npz and a top-down picture
<out>/objects_topdown.png, and prints a per-label summary. Lets us tune merge thresholds without Isaac.
"""

from __future__ import annotations

import argparse
import colorsys
import glob
import json
import os
import time
import zlib
from collections import Counter
from types import SimpleNamespace

import numpy as np

from findit_core.eval.metrics import parse_gates
from findit_core.mapping import ObjectMap
from findit_core.perception.prompts import CLIP_TEMPLATE, OFFICE_PROMPTS


def load_keyframes(folder, cameras=None):
    for path in sorted(glob.glob(os.path.join(folder, "kf_[0-9][0-9][0-9][0-9].json"))):
        base = path[:-5]
        meta = json.load(open(path))
        if cameras and meta.get("camera", "front") not in cameras:
            continue
        if meta.get("camera_pose") is None or meta.get("K") is None:
            continue
        if not (os.path.exists(base + "_depth.npy") and os.path.exists(base + "_masks.npz")):
            continue
        m = np.load(base + "_masks.npz")
        clip = m["clip"] if m["clip"].size else [None] * len(m["labels"])
        dets = [SimpleNamespace(label=str(lab), score=float(sc), mask=mask, clip=c)
                for lab, sc, mask, c in zip(m["labels"], m["scores"], m["masks"], clip)]
        yield (os.path.basename(base), dets, np.load(base + "_depth.npy"),
               np.array(meta["K"]), np.array(meta["camera_pose"]))


def color(label):
    h = (zlib.crc32(label.encode()) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)        # BGR for cv2


def topdown(objects, path, px_per_m=20):
    import cv2
    if not objects:
        return
    pts = np.concatenate([o.points for o in objects])
    lo, hi = pts[:, :2].min(0) - 1, pts[:, :2].max(0) + 1
    w, h = ((hi - lo) * px_per_m).astype(int) + 1
    img = np.full((h, w, 3), 255, np.uint8)
    for o in objects:
        p = ((o.points[:, :2] - lo) * px_per_m).astype(int)
        img[h - 1 - p[:, 1].clip(0, h - 1), p[:, 0].clip(0, w - 1)] = color(o.label)
    for o in objects:
        c = ((o.centroid[:2] - lo) * px_per_m).astype(int)
        cv2.putText(img, f"{o.label} {o.id}", (int(c[0]) + 3, h - 1 - int(c[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyframes")
    ap.add_argument("--out", default="data/objects_replay")
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=0.4)
    ap.add_argument("--min-z", type=float, default=0.05)
    ap.add_argument("--max-z", type=float, default=2.5)
    ap.add_argument("--min-points", type=int, default=15, help="min 5 cm voxels per detection")
    ap.add_argument("--stride", type=int, default=2, help="use every n-th mask pixel")
    ap.add_argument("--erode", type=int, default=2, help="mask erosion in pixels")
    ap.add_argument("--max-depth", type=float, default=6.0)
    ap.add_argument("--merge-clip", type=float, default=0.8)
    ap.add_argument("--merge-overlap", type=float, default=0.25)
    ap.add_argument("--cameras", default="", help="only these cameras, e.g. front or mast (default: all)")
    ap.add_argument("--clip-weight", type=float, default=0.0,
                    help="CLIP second opinion on labels (0 = off; the live node uses 0.5)")
    ap.add_argument("--gate", nargs="*", default=[],
                    help="stricter stable rule per label, e.g. cabinet=5:0.6 (views:score) or cabinet=drop")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    m = ObjectMap(min_views=a.min_views, min_score=a.min_score, min_z=a.min_z, max_z=a.max_z,
                  min_points=a.min_points, stride=a.stride, erode_px=a.erode, max_depth=a.max_depth,
                  merge_clip=a.merge_clip, merge_overlap=a.merge_overlap, label_gates=parse_gates(a.gate))
    if a.clip_weight > 0:
        import open_clip
        import torch
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        tok = open_clip.get_tokenizer("ViT-B-32")
        with torch.no_grad():
            f = model.encode_text(tok([CLIP_TEMPLATE.format(x) for x in OFFICE_PROMPTS])).float()
        m.set_text_features(OFFICE_PROMPTS, torch.nn.functional.normalize(f, dim=-1).numpy(), a.clip_weight)
        print(f"CLIP label check on: weight {a.clip_weight}, {len(OFFICE_PROMPTS)} labels")
    times = []
    cams = [c.strip() for c in a.cameras.split(",") if c.strip()]
    for name, dets, depth, K, T in load_keyframes(a.keyframes, cams):
        t = time.perf_counter()
        m.integrate(dets, depth, K, T)
        times.append(time.perf_counter() - t)
    if not times:
        raise SystemExit("no usable keyframes (need camera_pose + K in the json, _depth.npy and _masks.npz)")
    m.refine(full=True)
    m.save(os.path.join(a.out, "objects"))
    stable = m.stable_objects(include_structure=False)
    n_struct = len(m.stable_objects()) - len(stable)
    topdown(stable, os.path.join(a.out, "objects_topdown.png"))
    print(f"{len(times)} keyframes, {m.stats['detections']} detections, mapping {np.mean(times) * 1000:.0f} ms/keyframe")
    print(f"objects: {len(m.objects)} total, {len(stable)} stable "
          f"(seen in >= {a.min_views} keyframes, best score >= {a.min_score}), "
          f"plus {n_struct} structure (doors, lifts, walls)")
    print("stats:", m.stats)
    for label, n in Counter(o.label for o in stable).most_common():
        print(f"  {label:20s} {n}")


if __name__ == "__main__":
    main()

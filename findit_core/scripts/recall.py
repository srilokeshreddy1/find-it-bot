"""Search the robot's photo memory for a thing, offline (no Isaac):

    python findit_core/scripts/recall.py data/keyframes_office7 vase [--scene-graph ...] [--4bit]

Prints where it was seen (3D) and in which photos; with --scene-graph also the room.
"""

from __future__ import annotations

import argparse
import json

from findit_core.perception.pipeline import _Detector
from findit_core.reasoning.memory import load_keyframes, recall
from findit_core.reasoning.vlm import VLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyframes")
    ap.add_argument("target")
    ap.add_argument("--scene-graph")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    kfs = load_keyframes(a.keyframes)
    print(f"{len(kfs)} keyframes")
    vlm = VLM(four_bit=a.four_bit)
    det = _Detector("yoloworld:yolov8x-worldv2.pt", 0.05, 0.25, "cuda")
    rooms = json.load(open(a.scene_graph))["rooms"] if a.scene_graph else []
    hits = recall(a.target, kfs, det, vlm, stride=a.stride)
    import cv2
    import numpy as np
    for h in hits:
        room = next((f"room {r['id']} {r['name']}" for r in rooms
                     if cv2.pointPolygonTest(np.asarray(r["polygon"], np.float32), tuple(h["centroid"][:2]), False) >= 0),
                    "")
        print(f"{a.target} at {h['centroid']} {room}: {h['n_photos']} photos {h['photos']}, score {h['score']}")
    print(f"peak GPU {vlm.gpu_gib():.1f} GiB")


if __name__ == "__main__":
    main()

"""Name and describe every room of a scene graph with a vision-language model (VLM).

    python findit_core/scripts/caption_rooms.py data/scene_graph/scene_graph.json data/keyframes_office6

For each room, up to `--views` keyframe images are picked:
  - rooms the robot entered: images taken from inside the room, spread over viewing directions
    (the mast camera first: it sees more of the room)
  - rooms it never entered (closed glass offices, stairs): images whose camera looked at the room
    centre from outside, nearest first
All images of a room go to the VLM in one question; it answers with a room type and a one-line
description. The scene graph gets name (from the VLM), name_rules (the rule-based guess), caption,
caption_views; contact sheets of the images used go to <scene graph folder>/rooms/.
Default model: Qwen2.5-VL-3B-Instruct (~7 GB of GPU memory in bf16). Run it without Isaac.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time

import cv2
import numpy as np

PROMPT = (
    "These {n} photos were taken by a robot in ONE area of an office building{where}. "
    "What kind of place is this area? Reply with JSON only: "
    '{{"room_type": "<2-3 words, e.g. open office, meeting room, private office, corridor, lobby, '
    'reception, lounge, kitchen, toilet, staircase, elevator lobby, storage room>", '
    '"description": "<one sentence about what is in it>"}}'
)


def load_keyframes(folder):
    kfs = []
    for p in sorted(glob.glob(os.path.join(folder, "kf_[0-9][0-9][0-9][0-9].json"))):
        m = json.load(open(p))
        rgb = p[:-5] + "_rgb.png"
        if m.get("pose") and m.get("camera_pose") and m.get("K") and os.path.exists(rgb):
            kfs.append({"rgb": rgb, "camera": m.get("camera", "front"), "pose": m["pose"],
                        "T": np.array(m["camera_pose"]), "K": np.array(m["K"])})
    return kfs


def inside(poly, xy) -> bool:
    return cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(xy[0]), float(xy[1])), False) >= 0


def sees(kf, target, w=960, h=600, max_dist=9.0) -> float | None:
    """Distance from the camera to `target` (x, y, z) if it is inside this keyframe's image, else None."""
    Tinv = np.linalg.inv(kf["T"])
    p = Tinv[:3, :3] @ target + Tinv[:3, 3]
    if not 1.0 < p[2] < max_dist:
        return None
    u = kf["K"][0, 0] * p[0] / p[2] + kf["K"][0, 2]
    v = kf["K"][1, 1] * p[1] / p[2] + kf["K"][1, 2]
    return float(p[2]) if 0.15 * w < u < 0.85 * w and 0.1 * h < v < 0.9 * h else None


def pick_views(room, kfs, n):
    inside_kfs = [k for k in kfs if inside(room["polygon"], k["pose"][:2])]
    if inside_kfs:
        # spread over headings: one image per 360/n degree sector, mast camera and the room centre first
        c = np.array(room["centroid"])
        chosen = []
        for s in range(n):
            lo = -math.pi + s * 2 * math.pi / n
            sector = [k for k in inside_kfs if lo <= k["pose"][2] < lo + 2 * math.pi / n]
            if sector:
                chosen.append(min(sector, key=lambda k: (k["camera"] != "mast",
                                                         np.hypot(*(np.array(k["pose"][:2]) - c)))))
        return chosen, "inside"
    target = np.array([*room["centroid"], 1.0])
    seen = sorted((d, i) for i, k in enumerate(kfs) if (d := sees(k, target)) is not None)
    chosen, used = [], set()
    for d, i in seen:                                   # nearest views, not all from one spot
        key = (round(kfs[i]["pose"][0]), round(kfs[i]["pose"][1]))
        if key not in used:
            chosen.append(kfs[i])
            used.add(key)
        if len(chosen) == n:
            break
    return chosen, "outside"


def contact_sheet(imgs, path, title):
    tiles = [cv2.resize(cv2.cvtColor(np.asarray(i), cv2.COLOR_RGB2BGR), (480, 300)) for i in imgs]
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    sheet = np.vstack(rows)
    cv2.putText(sheet, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(sheet, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, sheet)


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return {"room_type": str(d.get("room_type", "")).strip().lower(),
                    "description": str(d.get("description", "")).strip()}
        except json.JSONDecodeError:
            pass
    return {"room_type": text.strip().split("\n")[0][:40].lower(), "description": text.strip()}


class VLM:
    def __init__(self, model_id: str):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as Auto
        except ImportError:                                  # older transformers
            from transformers import Qwen2_5_VLForConditionalGeneration as Auto
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(model_id)
        try:                                                 # transformers >= 4.56 calls it dtype
            self.model = Auto.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
        except TypeError:
            self.model = Auto.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def ask(self, images, prompt: str, max_new_tokens: int = 120) -> str:
        msgs = [{"role": "user", "content": [*({"type": "image"} for _ in images), {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = self.proc(text=[text], images=images, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("keyframes")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--views", type=int, default=4, help="images per room")
    ap.add_argument("--out", help="output scene graph (default: overwrite the input)")
    a = ap.parse_args()

    from PIL import Image
    graph = json.load(open(a.scene_graph))
    kfs = load_keyframes(a.keyframes)
    print(f"{len(kfs)} keyframes with pose and image")
    sheets = os.path.join(os.path.dirname(a.scene_graph), "rooms")
    os.makedirs(sheets, exist_ok=True)
    t0 = time.perf_counter()
    vlm = VLM(a.model)
    print(f"{a.model} loaded in {time.perf_counter() - t0:.0f} s, "
          f"{vlm.torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")

    for r in graph["rooms"]:
        views, how = pick_views(r, kfs, a.views)
        r.setdefault("name_rules", r["name"])
        if not views:
            r["caption"], r["caption_views"] = None, []
            print(f"{r['id']:3d} {r['name_rules']:14s} -> no image of this room")
            continue
        imgs = [Image.open(k["rgb"]).convert("RGB").resize((640, 400)) for k in views]
        where = "" if how == "inside" else " (it was seen from outside, through a doorway or glass)"
        t = time.perf_counter()
        ans = parse(vlm.ask(imgs, PROMPT.format(n=len(imgs), where=where)))
        dt = time.perf_counter() - t
        if ans["room_type"]:
            r["name"], r["name_source"] = ans["room_type"], "vlm"
        r["caption"] = ans["description"]
        r["caption_views"] = [os.path.basename(k["rgb"]) for k in views]
        contact_sheet(imgs, os.path.join(sheets, f"room_{r['id']:02d}.jpg"),
                      f"room {r['id']}: {r['name']} ({how})")
        print(f"{r['id']:3d} {r['name_rules']:14s} -> {r['name']:18s} {len(views)} views {how:7s} {dt:4.1f} s  "
              f"{r['caption']}")
    out = a.out or a.scene_graph
    with open(out, "w") as f:
        json.dump(graph, f, indent=1)
    print(f"wrote {out}; images per room in {sheets}/; peak GPU "
          f"{vlm.torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")


if __name__ == "__main__":
    main()

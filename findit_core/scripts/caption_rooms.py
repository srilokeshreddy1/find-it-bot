"""Name and describe every room of a scene graph with a vision-language model (VLM).

    python findit_core/scripts/caption_rooms.py data/scene_graph/scene_graph.json data/keyframes_office6

For each room, up to `--views` keyframe images are picked:
  - rooms the robot entered: images taken from inside the room, one per viewing direction, the one
    showing the most objects (front camera first: the mast camera sees mostly floor)
  - rooms it never entered (closed offices, stairs): images whose camera looked at the room centre
    AND whose depth along that ray ends inside the room (not on a wall in front of it), nearest first
Each image is asked separately (room type from a fixed list + one sentence); the room gets the
majority type. The scene graph gets name (from the VLM), name_rules (the rule-based guess), caption,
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
from collections import Counter

import cv2
import numpy as np

STRUCTURE = {"door", "elevator door", "wall", "window", "glass partition"}

ROOM_TYPES = ["open office", "private office", "meeting room", "corridor", "lobby", "reception", "lounge",
              "kitchen", "toilet", "staircase", "elevator lobby", "storage room"]
PROMPT = (
    "A robot took this photo in an office building{where}. What kind of place does it show? "
    "Look at the furniture and the room's shape, not the floor pattern. Choose one of: "
    + ", ".join(ROOM_TYPES) + ". Reply with JSON only: "
    '{{"room_type": "<one of the list>", "description": "<one sentence about what is in it>"}}'
)


def load_keyframes(folder):
    kfs = []
    for p in sorted(glob.glob(os.path.join(folder, "kf_[0-9][0-9][0-9][0-9].json"))):
        m = json.load(open(p))
        rgb = p[:-5] + "_rgb.png"
        if m.get("pose") and m.get("camera_pose") and m.get("K") and os.path.exists(rgb):
            kfs.append({"rgb": rgb, "depth": p[:-5] + "_depth.npy", "camera": m.get("camera", "front"),
                        "pose": m["pose"], "T": np.array(m["camera_pose"]), "K": np.array(m["K"]),
                        "n_dets": len([d for d in m.get("detections", []) if d.get("label") not in STRUCTURE])})
    return kfs


def inside(poly, xy) -> bool:
    return cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(xy[0]), float(xy[1])), False) >= 0


def ray_hits_room(kf, room, u, v, depth, min_inside_m):
    """Depth along pixel (u, v) ends at least min_inside_m inside the room's outline."""
    d = float(np.nanmedian(depth[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]))
    if not np.isfinite(d) or d <= 0:
        return False
    K = kf["K"]
    ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]) * d
    hit = kf["T"][:3, :3] @ ray + kf["T"][:3, 3]
    poly = np.asarray(room["polygon"], np.float32)
    return cv2.pointPolygonTest(poly, (float(hit[0]), float(hit[1])), True) >= min_inside_m


def looks_into(kf, room, min_inside_m=1.0) -> bool:
    """The image centre looks into the room: what the camera faces is inside it, not a doorway out."""
    if not os.path.exists(kf["depth"]):
        return False
    depth = np.load(kf["depth"], mmap_mode="r")
    h, w = depth.shape
    return ray_hits_room(kf, room, w / 2, h / 2, depth, min_inside_m)


def sees_inside(kf, room, z=1.0, max_dist=9.0, min_inside_m=None):
    """Distance to the room centre if this keyframe's camera looks at it AND the depth along that ray
    ends inside the room: through an open door, not on the wall, door or glass in front of it."""
    target = np.array([*room["centroid"], z])
    Tinv = np.linalg.inv(kf["T"])
    p = Tinv[:3, :3] @ target + Tinv[:3, 3]
    if not 1.0 < p[2] < max_dist or not os.path.exists(kf["depth"]):
        return None
    K = kf["K"]
    u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
    depth = np.load(kf["depth"], mmap_mode="r")
    h, w = depth.shape
    if not (0.15 * w < u < 0.85 * w and 0.1 * h < v < 0.9 * h):
        return None
    if min_inside_m is None:            # 0.5 m, less for narrow rooms (a 0.9 m wide stairwell)
        min_inside_m = min(0.5, 0.5 * room.get("max_clearance_m", 1.0))
    # visible: the depth along the ray ends inside the room, or passes the room centre unblocked
    # (a stairwell going down: the ray reaches the far wall behind it)
    d = float(np.nanmedian(depth[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]))
    passes = np.isfinite(d) and d >= p[2] - 0.3
    return float(p[2]) if passes or ray_hits_room(kf, room, u, v, depth, min_inside_m) else None


def pick_views(room, kfs, n):
    inside_kfs = [k for k in kfs if inside(room["polygon"], k["pose"][:2])]
    if inside_kfs:
        # only images that look into the room (not out of it through a doorway into the next room)
        inside_kfs = [k for k in inside_kfs if looks_into(k, room)] or inside_kfs
        # spread over headings: one image per 360/n degree sector; in each, the one showing the most
        # objects (front camera first: it looks straight ahead, the mast camera sees mostly floor)
        chosen = []
        for s in range(n):
            lo = -math.pi + s * 2 * math.pi / n
            sector = [k for k in inside_kfs if lo <= k["pose"][2] < lo + 2 * math.pi / n]
            if sector:
                chosen.append(max(sector, key=lambda k: (k["n_dets"], k["camera"] == "front")))
        return chosen, "inside"
    seen = []
    for i, k in enumerate(kfs):
        if (d := sees_inside(k, room)) is not None:
            seen.append((d, i))
    seen.sort()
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
            r["name"], r["name_source"] = r["name_rules"], "rules"
            r["caption"], r["caption_views"], r["caption_votes"] = None, [], {}
            print(f"{r['id']:3d} {r['name_rules']:14s} -> no image of this room")
            continue
        imgs = [Image.open(k["rgb"]).convert("RGB").resize((640, 400)) for k in views]
        where = "" if how == "inside" else ", looking into a room from outside (through a doorway or glass)"
        t = time.perf_counter()
        # one question per image, then a vote: the 3B model judges single images better than a set
        answers = [parse(vlm.ask([im], PROMPT.format(where=where))) for im in imgs]
        dt = time.perf_counter() - t
        votes = Counter(a["room_type"] for a in answers if a["room_type"])
        top = votes.most_common(2)
        unanimous = len(top) == 1
        majority = bool(top) and top[0][1] >= 2 and (unanimous or top[0][1] > top[1][1])
        # seen from outside, the photos also show what's in front of the room: only a unanimous answer
        if unanimous or (majority and how == "inside"):
            best = top[0][0]                    # a clear answer: the VLM names the room
            r["name"], r["name_source"] = best, "vlm"
            r["caption"] = next(a["description"] for a in answers if a["room_type"] == best)
        else:                                   # split vote: keep the rule-based name
            r["name"], r["name_source"] = r["name_rules"], "rules"
            r["caption"] = answers[0]["description"] if answers else None
        r["caption_votes"] = dict(votes)
        r["caption_views"] = [os.path.basename(k["rgb"]) for k in views]
        contact_sheet(imgs, os.path.join(sheets, f"room_{r['id']:02d}.jpg"),
                      f"room {r['id']}: {r['name']} ({how})")
        vt = ", ".join(f"{k} {v}" for k, v in votes.most_common())
        print(f"{r['id']:3d} {r['name_rules']:14s} -> {r['name']:16s} {how:7s} [{vt}]  {r['caption']}")
    # names a person corrected (name_room.py) win over the VLM
    from findit_core.scene_graph.graph import apply_name_overrides
    names_file = os.path.join(os.path.dirname(a.scene_graph), "room_names.json")
    if os.path.exists(names_file):
        n = apply_name_overrides(graph, json.load(open(names_file)))
        print(f"{n} room names corrected by hand ({names_file})")
    out = a.out or a.scene_graph
    with open(out, "w") as f:
        json.dump(graph, f, indent=1)
    print(f"wrote {out}; images per room in {sheets}/; peak GPU "
          f"{vlm.torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")


if __name__ == "__main__":
    main()

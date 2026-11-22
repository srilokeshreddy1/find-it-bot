"""Photo memory: look for a thing in the photos the robot took while exploring, before driving anywhere.

During exploration the robot saves a keyframe (RGB, depth, camera pose, K) every 0.5 m / 15 deg / 10 s:
~2,700 photos of the office. A word that wasn't in the detector's vocabulary then ("vase") was never
mapped, but it is in the photos. recall():

  1. the detector (YOLO-World, the new word + a few look-alikes) runs over the stored photos
     (rooms in the given order first; every `stride`-th photo)
  2. each box of the word: a padded crop goes to the VLM, asked twice (a normal and a strict question)
  3. confirmed boxes -> 3D: median depth inside the box, back-projected with K and the camera pose
  4. 3D hits within `merge_m` are one object; most photos first

Result: [{"centroid", "bbox_min", "bbox_max", "n_photos", "score", "photos"}], ready for an object goal.
"""

from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

LOOKALIKES = ["trash can", "potted plant", "plant pot", "flower pot", "planter", "lamp", "bottle", "cup", "chair"]
ASK = 'Is this a {target}? Answer with one word: yes or no.'
STRICT = ('Look closely at the object in the middle of this photo. Is it really a {target}? A pot or planter '
          'with a plant in it, a trash can, bin, lamp, bottle or decoration is not a {target}. '
          'Answer with one word: yes or no.')


def load_keyframes(folder: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "kf_[0-9][0-9][0-9][0-9].json"))):
        m = json.load(open(p))
        base = p[:-5]
        if m.get("camera_pose") and m.get("K") and os.path.exists(base + "_rgb.png"):
            out.append({"base": base, "pose": m.get("pose"), "camera": m.get("camera", "front"),
                        "T": np.asarray(m["camera_pose"], float), "K": np.asarray(m["K"], float)})
    return out


def _inside(poly, xy) -> bool:
    import cv2
    return cv2.pointPolygonTest(np.asarray(poly, np.float32), (float(xy[0]), float(xy[1])), False) >= 0


def order_by_rooms(kfs, rooms: list[dict]):
    """Photos taken in the given rooms first (in that order), then the rest."""
    first, seen = [], set()
    for r in rooms:
        for i, k in enumerate(kfs):
            if i not in seen and k["pose"] and _inside(r["polygon"], k["pose"][:2]):
                first.append(k)
                seen.add(i)
    return first + [k for i, k in enumerate(kfs) if i not in seen]


def box_to_3d(box, depth, K, T, max_depth: float = 8.0, min_z: float = 0.05, max_z: float = 2.5, stride: int = 2):
    """3D centre and rough half-size of what is inside the box: every depth pixel back-projected to the
    world, keeping points above the floor. A glossy floor mirrors objects, and the low front camera's
    boxes take in the reflection: their middle lands on the floor (all front hits came out at z = 0)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = depth.shape
    x0, x1, y0, y1 = max(x0, 0), min(x1, w), max(y0, 0), min(y1, h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    vv, uu = np.mgrid[y0:y1:stride, x0:x1:stride]
    d = depth[y0:y1:stride, x0:x1:stride]
    ok = np.isfinite(d) & (d > 0.2) & (d < max_depth)
    if ok.sum() < 5:
        return None
    fx, fy, px, py = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pc = np.stack([(uu[ok] - px) / fx * d[ok], (vv[ok] - py) / fy * d[ok], d[ok]], axis=1)
    # the object is what the middle of the box shows: the depth seen through the box's centre, and the
    # points at about that depth (a counter in the foreground or the wall behind are other depths)
    cu, cv = (x0 + x1) / 2, (y0 + y1) / 2
    mid = (np.abs(uu[ok] - cu) <= 0.2 * (x1 - x0) + 2) & (np.abs(vv[ok] - cv) <= 0.2 * (y1 - y0) + 2)
    pc_all = pc
    world = pc_all @ T[:3, :3].T + T[:3, 3]
    keep = (world[:, 2] > min_z) & (world[:, 2] < max_z)
    if (mid & keep).sum() < 3:
        return None
    d_mid = np.median(pc_all[mid & keep, 2])
    near = world[keep & (np.abs(pc_all[:, 2] - d_mid) < max(0.3, 0.1 * d_mid))]
    if len(near) < 5:
        return None
    c = np.median(near, axis=0)
    half = np.clip((np.percentile(near, 90, axis=0) - np.percentile(near, 10, axis=0)) / 2, 0.05, 0.6)
    return c, half


def recall(target: str, kfs: list[dict], detector, vlm, rooms_first=(), stride: int = 1,
           max_checks: int = 40, enough: int = 2, merge_m: float = 0.8, min_score: float = 0.10,
           known=(), known_m: float = 0.6, log=print) -> list[dict]:
    """Search the photo memory for `target`. detector: findit_core.perception.pipeline._Detector (YOLO-World);
    vlm: findit_core.reasoning.vlm.VLM. Stops after `enough` confirmed objects or `max_checks` VLM checks.
    known: objects already in the map; a hit on top of one of another class is that object (a plant's
    pot is not a vase: first live test)."""
    from PIL import Image
    prompts = [target] + [w for w in LOOKALIKES if w != target]
    photos = order_by_rooms(kfs, rooms_first)[::stride]
    hits, checks, t0, n_det = [], 0, time.perf_counter(), 0
    for k in photos:
        rgb = Image.open(k["base"] + "_rgb.png").convert("RGB")
        boxes, scores, labels = detector.raw(rgb, prompts)
        cand = [(float(s), b.tolist()) for b, s, l in zip(boxes, scores, labels) if l == target and s >= min_score]
        n_det += len(cand)
        for score, box in sorted(cand, reverse=True)[:2]:
            x0, y0, x1, y1 = box
            pw, ph = 0.6 * (x1 - x0) + 20, 0.6 * (y1 - y0) + 20
            crop = rgb.crop((max(x0 - pw, 0), max(y0 - ph, 0), min(x1 + pw, rgb.width), min(y1 + ph, rgb.height)))
            crop = crop.resize((max(crop.width, 224), max(crop.height, 224)))
            checks += 1
            a1 = vlm.ask([crop], ASK.format(target=target), max_new_tokens=5).strip().lower()
            ok = a1.startswith("yes") and vlm.ask([crop], STRICT.format(target=target),
                                                  max_new_tokens=5).strip().lower().startswith("yes")
            if not ok:
                continue
            depth = np.load(k["base"] + "_depth.npy")
            p = box_to_3d(box, depth, k["K"], k["T"])
            if p is None:
                continue
            c, half = p
            clash = next((o for o in known if o.get("kind", "object") == "object" and o["label"] != target
                          and np.linalg.norm(np.asarray(o["centroid"][:2]) - c[:2]) < known_m), None)
            if clash is not None:
                log(f"  memory: {target}? in {os.path.basename(k['base'])} is mapped #{clash['id']} {clash['label']}: skipped")
                continue
            for h in hits:
                if np.linalg.norm(h["c"][:2] - c[:2]) < merge_m:
                    h["cs"].append(c), h["halves"].append(half), h["photos"].append(os.path.basename(k["base"]))
                    h["score"] = max(h["score"], score)
                    break
            else:
                hits.append({"c": c, "cs": [c], "halves": [half], "photos": [os.path.basename(k["base"])],
                             "score": score})
            log(f"  memory: {target} in {os.path.basename(k['base'])} ({k['camera']}), score {score:.2f} "
                f"-> ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})")
        if checks >= max_checks or sum(len(h["photos"]) >= 2 for h in hits) >= enough:
            break
    out = []
    for i, h in enumerate(sorted(hits, key=lambda h: (-len(h["photos"]), -h["score"]))):
        c = np.median(np.asarray(h["cs"]), axis=0)
        half = np.median(np.asarray(h["halves"]), axis=0)
        out.append({"id": -1 - i, "label": target, "kind": "object", "centroid": c.round(3).tolist(),
                    "bbox_min": (c - half).round(3).tolist(), "bbox_max": (c + half).round(3).tolist(),
                    "n_photos": len(h["photos"]), "score": round(h["score"], 3), "photos": h["photos"][:5],
                    "source": "photo memory"})
    log(f"  memory: {len(photos)} photos scanned, {n_det} boxes, {checks} VLM checks, {len(out)} objects "
        f"in {time.perf_counter() - t0:.0f} s")
    return out

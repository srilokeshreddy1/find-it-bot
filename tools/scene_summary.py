"""Summarise the currently open Isaac Sim stage into a JSON file.

Run inside Isaac Sim: Window -> Script Editor, paste this line and press Ctrl+Enter:
    exec(open('/home/sri-lokesh-reddy/find-it-bot/tools/scene_summary.py').read())

Writes ~/find-it-bot/data/scene_summary.json with:
  - overall bounding box (metres, after metersPerUnit)
  - prim tree to depth 4 with bounding boxes (to find floors, rooms, sections)
  - object vocabulary: word counts from mesh/Xform names (what kinds of things exist)
  - semantic labels if the assets carry any
  - floor detection: histogram of mesh bottom heights
"""

import collections
import json
import os
import re

import omni.usd
from pxr import Usd, UsdGeom

stage = omni.usd.get_context().get_stage()
mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
up = UsdGeom.GetStageUpAxis(stage)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)


def bbox(prim):
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        return None
    mn, mx = r.GetMin(), r.GetMax()
    return {"min": [round(v * mpu, 2) for v in mn], "max": [round(v * mpu, 2) for v in mx],
            "size": [round((b - a) * mpu, 2) for a, b in zip(mn, mx)]}


root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
summary = {"stage": stage.GetRootLayer().identifier, "meters_per_unit": mpu, "up_axis": up,
           "root": str(root.GetPath()), "bbox": bbox(root)}

# prim tree (depth <= 4, only prims with geometry)
tree = []
def walk(prim, depth):
    if depth > 4:
        return
    for c in prim.GetChildren():
        b = bbox(c)
        if b is None:
            continue
        n_desc = sum(1 for _ in Usd.PrimRange(c))
        tree.append({"path": str(c.GetPath()), "type": c.GetTypeName(), "depth": depth,
                     "prims": n_desc, "size": b["size"], "min": b["min"]})
        if n_desc > 20:
            walk(c, depth + 1)
walk(root, 1)
summary["tree"] = tree[:400]

# object vocabulary from names, semantic labels, floor heights
words = collections.Counter()
labels = collections.Counter()
bottoms = collections.Counter()
n_mesh = 0
up_i = {"X": 0, "Y": 1, "Z": 2}[up]
for prim in Usd.PrimRange(root):
    name = prim.GetName()
    for w in re.findall(r"[A-Za-z]{3,}", re.sub(r"([a-z])([A-Z])", r"\1 \2", name)):
        words[w.lower()] += 1
    for attr in prim.GetAttributes():
        an = attr.GetName()
        if "semantic" in an.lower() and ("Data" in an or "labels" in an.lower()):
            v = attr.Get()
            for s in (v if isinstance(v, (list, tuple)) else [v]):
                if s:
                    labels[str(s)] += 1
    if prim.IsA(UsdGeom.Mesh):
        n_mesh += 1
        b = bbox(prim)
        if b:
            bottoms[round(b["min"][up_i] * 2) / 2] += 1   # 0.5 m bins

summary["num_meshes"] = n_mesh
summary["name_words"] = words.most_common(250)
summary["semantic_labels"] = labels.most_common(200)
summary["mesh_bottom_height_hist_m"] = sorted(bottoms.items())

out = os.path.expanduser("~/find-it-bot/data/scene_summary.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(summary, f, indent=1)
print(f"[scene_summary] wrote {out}: bbox {summary['bbox']}, {n_mesh} meshes, "
      f"{len(tree)} tree entries, {len(labels)} semantic labels")

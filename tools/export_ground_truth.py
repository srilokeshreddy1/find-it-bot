"""Export ground-truth object boxes from the open Isaac Sim stage (for evaluating the 3D object map).

Run inside Isaac Sim with the scene loaded and STOPPED (so the robot is at its start pose):
    Window -> Script Editor, paste and press Ctrl+Enter:
    exec(open('/home/sri-lokesh-reddy/find-it-bot/tools/export_ground_truth.py').read())

Writes ~/find-it-bot/data/gt_objects.json:
  - every asset whose name contains a known object word (SM_OfficeChair_12 -> "chair"), the outermost
    matching prim only (not its sub-meshes), on the main floor (z between -0.5 and 3 m)
  - its world box and the same box in the robot's map frame. RTAB-Map's map frame starts at the
    robot's pose when Play is pressed, so map = Rz(-yaw0) * (world - robot0)
"""

import json
import math
import os
import re

import omni.usd
from pxr import Usd, UsdGeom

ROBOT_PRIM = "/World/Nova_Carter_ROS"
OUT = os.path.expanduser("~/find-it-bot/data/gt_objects.json")

# class -> name tokens (names are split at CamelCase / '_' / digits and lower-cased)
# order matters: the first class whose word appears wins (DeskLamp -> lamp, CoffeeTable -> table)
CLASSES = {
    "lamp": {"lamp"},
    "chair": {"chair", "officechair", "stool"},
    "sofa": {"sofa", "couch", "armchair", "lounge"},
    "computer monitor": {"monitor", "screen", "display"},
    "keyboard": {"keyboard"},
    "computer tower": {"pc", "cpu", "tower", "computer"},
    "desk": {"desk", "workstation"},
    "table": {"table"},
    "potted plant": {"plant", "plants", "flower", "flowers", "pot", "planter"},
    "trash can": {"trash", "trashcan", "bin", "garbage", "waste", "wastebasket"},
    "bookshelf": {"bookshelf", "bookcase", "shelf", "shelves", "shelving"},
    "cabinet": {"cabinet", "drawer", "drawers", "locker", "cupboard"},
    "whiteboard": {"whiteboard"},
    "television": {"tv", "television"},
    "clock": {"clock"},
    "coffee machine": {"coffee", "espresso"},
    "fire extinguisher": {"extinguisher"},
    "printer": {"printer", "copier"},
    "sink": {"sink", "washbasin", "basin"},
    "cup": {"cup", "mug"},
    "bottle": {"bottle"},
    "book": {"book", "books"},
    "elevator door": {"elevator", "lift"},
    "door": {"door", "doors"},
}
STRUCTURE = {"door", "elevator door"}


def tokens(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {t.lower() for t in re.split(r"[^A-Za-z]+", name) if t}


def classify(prim):
    t = tokens(prim.GetName())
    if t & {"bookshelf", "bookcase"} or {"book", "shelf"} <= t:   # BookShelf would also say "book"
        return "bookshelf"
    for cls, words in CLASSES.items():
        if t & words:
            return cls
    return None


stage = omni.usd.get_context().get_stage()
mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                          useExtentsHint=True)
xcache = UsdGeom.XformCache(Usd.TimeCode.Default())

robot = stage.GetPrimAtPath(ROBOT_PRIM)
M = xcache.GetLocalToWorldTransform(robot)
rx, ry = M.ExtractTranslation()[0] * mpu, M.ExtractTranslation()[1] * mpu
fwd = M.TransformDir((1, 0, 0))
yaw0 = math.atan2(fwd[1], fwd[0])
c, s = math.cos(-yaw0), math.sin(-yaw0)


def to_map(x, y):
    dx, dy = x - rx, y - ry
    return c * dx - s * dy, s * dx + c * dy


objects, skipped = [], {"too_big": 0, "other_floor": 0, "empty": 0}
it = iter(Usd.PrimRange(stage.GetPrimAtPath("/World")))
for prim in it:
    if str(prim.GetPath()).startswith(ROBOT_PRIM):
        it.PruneChildren()
        continue
    cls = classify(prim)
    if cls is None or not prim.IsA(UsdGeom.Imageable):
        continue
    it.PruneChildren()                                   # outermost match only
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if r.IsEmpty():
        skipped["empty"] += 1
        continue
    lo = [v * mpu for v in r.GetMin()]
    hi = [v * mpu for v in r.GetMax()]
    if max(b - a for a, b in zip(lo, hi)) > 6.0:
        skipped["too_big"] += 1
        continue
    if lo[2] < -0.5 or lo[2] > 3.0:
        skipped["other_floor"] += 1
        continue
    corners = [to_map(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    mlo = [min(p[0] for p in corners), min(p[1] for p in corners), lo[2]]
    mhi = [max(p[0] for p in corners), max(p[1] for p in corners), hi[2]]
    objects.append({
        "path": str(prim.GetPath()), "name": prim.GetName(), "class": cls,
        "kind": "structure" if cls in STRUCTURE else "object",
        "bbox_min": [round(v, 3) for v in mlo], "bbox_max": [round(v, 3) for v in mhi],
        "centroid": [round((a + b) / 2, 3) for a, b in zip(mlo, mhi)],
        "world_bbox_min": [round(v, 3) for v in lo], "world_bbox_max": [round(v, 3) for v in hi],
    })

counts = {}
for o in objects:
    counts[o["class"]] = counts.get(o["class"], 0) + 1
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    json.dump({"robot_start_world": [round(rx, 3), round(ry, 3), round(math.degrees(yaw0), 1)],
               "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
               "skipped": skipped, "objects": objects}, f, indent=1)
print(f"robot start (world): x={rx:.2f} y={ry:.2f} yaw={math.degrees(yaw0):.1f} deg")
print(f"{len(objects)} ground-truth objects -> {OUT}")
for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
    print(f"  {k:20s} {v}")
print("skipped:", skipped)

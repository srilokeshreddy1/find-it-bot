"""Scene graph: rooms (from the occupancy grid), objects (from the 3D object map) and relations.

    rooms      id, name, area, polygon, objects, neighbours (through which door / opening)
    objects    the stable 3D objects, each with its room
    relations  object -> object: "on" (monitor on desk), "near" (chair near desk);
               object -> room "in" is the object's `room` field

Room names come from simple rules on the objects inside (name_source "rules"); a VLM caption can
replace them later (name_source "vlm").
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .rooms import Grid, RoomSegmentation, segment_rooms

DOOR_LABELS = ("door", "elevator door")
# camera-mapped structure that the LiDAR misses (it sees through glass): added to the grid as walls
WALL_LABELS = ("glass partition", "wall", "window")


def add_structure_walls(g: Grid, objects, labels=WALL_LABELS, max_thickness_m: float = 0.4,
                        max_floor_gap_m: float = 0.5) -> tuple[Grid, int]:
    """Draw the floor-plan footprint of thin, floor-standing structure objects (glass partitions, walls
    the camera mapped) into a copy of the grid as occupied cells. Thick or floating boxes are skipped:
    a diagonal partition's axis-aligned box would block a whole area."""
    import cv2
    grid = g.grid.copy()
    n = 0
    for o in objects:
        if o.get("kind") != "structure" or o["label"] not in labels:
            continue
        lo, hi = _box(o)
        if min(hi[0] - lo[0], hi[1] - lo[1]) > max_thickness_m or lo[2] > max_floor_gap_m:
            continue
        r0, c0 = g.to_cell([lo[:2]])
        r1, c1 = g.to_cell([hi[:2]])
        cv2.rectangle(grid, (int(c0[0]), int(r0[0])), (int(c1[0]), int(r1[0])), 100, -1)
        n += 1
    return Grid(grid, g.origin, g.resolution), n


def _box(o):
    return np.asarray(o["bbox_min"], float), np.asarray(o["bbox_max"], float)


def _xy_gap(a, b) -> float:
    """Horizontal distance between two boxes (0 if their footprints overlap)."""
    (alo, ahi), (blo, bhi) = _box(a), _box(b)
    d = np.maximum(0, np.maximum(alo[:2] - bhi[:2], blo[:2] - ahi[:2]))
    return float(np.hypot(*d))


def _xy_area(o) -> float:
    lo, hi = _box(o)
    return float(np.prod(np.maximum(hi[:2] - lo[:2], 0.01)))


def is_on(a, b, below=0.15, above=0.25, inset=0.1) -> bool:
    """a rests on b: a's bottom is near b's top, a's centre is over b's footprint, a is smaller."""
    (alo, ahi), (blo, bhi) = _box(a), _box(b)
    c = np.asarray(a["centroid"], float)
    return (blo[2] < alo[2] and bhi[2] - below <= alo[2] <= bhi[2] + above
            and np.all(c[:2] >= blo[:2] - inset) and np.all(c[:2] <= bhi[:2] + inset)
            and _xy_area(a) < _xy_area(b))


def relations(objects, near_m: float = 1.0, max_near: int = 3) -> list[dict]:
    """objects: dicts with id, label, centroid, bbox_min/max, room. Returns [{subject, relation, object, ...}]."""
    rel = []
    on_pairs = set()
    for a in objects:
        sup = [b for b in objects if b is not a and is_on(a, b)]
        if sup:
            # the support directly under it: the highest top
            b = max(sup, key=lambda b: b["bbox_max"][2])
            rel.append({"subject": a["id"], "relation": "on", "object": b["id"]})
            on_pairs |= {(a["id"], b["id"]), (b["id"], a["id"])}
    near = {}
    for a in objects:
        cand = sorted((_xy_gap(a, b), b["id"]) for b in objects
                      if b is not a and b.get("room") == a.get("room") and (a["id"], b["id"]) not in on_pairs)
        for d, bid in [x for x in cand if x[0] <= near_m][:max_near]:
            near[(min(a["id"], bid), max(a["id"], bid))] = d
    for (i, j), d in sorted(near.items()):
        rel.append({"subject": i, "relation": "near", "object": j, "distance_m": round(d, 2)})
    return rel


# (name, test on label counts and room shape); first match wins
ROOM_RULES = [
    ("toilet", lambda n, r: n["sink"] >= 1),
    ("kitchen", lambda n, r: n["coffee machine"] + n["cup"] + n["bottle"] >= 2),
    # long and narrow (rotated bounding rectangle) with few objects; a strip of sofas is a lounge
    ("corridor", lambda n, r: r["elongation"] >= 2.2 and r["rect_m"][1] <= 5.5
     and sum(n.values()) <= r["area_m2"] / 15),
    ("meeting room", lambda n, r: n["chair"] + n["office chair"] >= 4 and n["table"] + n["desk"] >= 1
     and r["area_m2"] < 80 and n["computer monitor"] + n["television"] <= 2),
    ("open office", lambda n, r: n["desk"] + n["table"] >= 3 or n["computer monitor"] + n["television"] >= 3),
    ("lounge", lambda n, r: n["sofa"] >= 1),
    ("office", lambda n, r: n["desk"] + n["table"] >= 1),
    ("lobby", lambda n, r: r["area_m2"] >= 60),
]


def name_room(labels: list[str], room: dict) -> str:
    n = Counter(labels)
    for name, test in ROOM_RULES:
        if test(n, room):
            return name
    return "room"


def assign_rooms(objects, seg: RoomSegmentation, g: Grid, max_m: float = 1.5) -> None:
    """Sets o["room"]: the room under the object's centroid, or the nearest room cell within max_m
    (furniture stands on occupied cells, so the centroid is often not on a room cell)."""
    import cv2
    lab = seg.labels
    # nearest room cell for every cell (OpenCV numbers the room cells in raster order, from 1)
    d, idx = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                             labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.concatenate([[0], lab[lab > 0]])
    for o in objects:
        r, c = g.to_cell(o["centroid"])
        r, c = int(r[0]), int(c[0])
        if not (0 <= r < lab.shape[0] and 0 <= c < lab.shape[1]) or d[r, c] * g.resolution > max_m:
            o["room"] = None
        else:
            o["room"] = int(lut[idx[r, c]])


def build_scene_graph(g: Grid, objects_json: dict, structure_walls: bool = True, robot_xy=None,
                      **seg_kw) -> tuple[dict, RoomSegmentation]:
    """robot_xy: robot positions during exploration (e.g. keyframe poses); rooms the robot never drove
    into get visited = False (closed rooms it only saw through glass or an open door)."""
    objs = [dict(o) for o in objects_json["objects"]]
    doors = [o for o in objs if o.get("kind") == "structure" and o["label"] in DOOR_LABELS]
    things = [o for o in objs if o.get("kind", "object") == "object"]
    n_walls = 0
    if structure_walls:
        g, n_walls = add_structure_walls(g, objs)
    seg = segment_rooms(g, [o["centroid"][:2] for o in doors], **seg_kw)
    assign_rooms(objs, seg, g)
    rels = relations(things)

    visits = Counter()
    if robot_xy is not None and len(robot_xy):
        rr, cc = g.to_cell(np.asarray(robot_xy, float)[:, :2])
        ok = (rr >= 0) & (rr < seg.labels.shape[0]) & (cc >= 0) & (cc < seg.labels.shape[1])
        visits.update(seg.labels[rr[ok], cc[ok]].tolist())
    rooms = []
    for rid, r in seg.rooms.items():
        inside = [o for o in things if o["room"] == rid]
        rooms.append({"id": rid, "name": name_room([o["label"] for o in inside], r), "name_source": "rules",
                      **r, "visited": None if robot_xy is None else visits[rid] > 0,
                      "robot_poses": None if robot_xy is None else visits[rid],
                      "objects": [o["id"] for o in inside],
                      "label_counts": dict(Counter(o["label"] for o in inside).most_common())})
    connections = []
    for b in seg.borders:
        connections.append({"rooms": [b.a, b.b], "width_m": b.width_m, "position": list(b.centre),
                            "door_objects": [doors[i]["id"] for i in b.door_ids],
                            "kind": "door" if b.door_ids or b.width_m <= 1.6 else "opening"})
    for r in rooms:
        r["neighbours"] = sorted({c["rooms"][1] if c["rooms"][0] == r["id"] else c["rooms"][0]
                                  for c in connections if r["id"] in c["rooms"]})
    keep = ("id", "label", "kind", "room", "centroid", "bbox_min", "bbox_max", "n_views", "best_score",
            "label_votes", "clip_top")
    graph = {
        "frame": "map",
        "map": {"resolution": g.resolution, "origin": g.origin.round(3).tolist(), "shape": list(g.grid.shape)},
        "rooms": rooms,
        "connections": connections,
        "objects": [{k: o[k] for k in keep if k in o} for o in objs],
        "relations": rels,
        "stats": {"rooms": len(rooms), "objects": len(things), "doors": len(doors), "walls_added": n_walls,
                  "objects_without_room": sum(o["room"] is None for o in things),
                  "relations": dict(Counter(r["relation"] for r in rels))},
    }
    return graph, seg


def apply_name_overrides(graph: dict, overrides: list[dict]) -> int:
    """Names a person gave (name_source "user"), stored by position so they survive a rebuild with
    new room ids: [{"xy": [x, y], "name": "open office"}]. The room containing the point gets the name."""
    import cv2
    n = 0
    for ov in overrides:
        for r in graph["rooms"]:
            poly = np.asarray(r["polygon"], np.float32)
            if len(poly) >= 3 and cv2.pointPolygonTest(poly, tuple(map(float, ov["xy"])), False) >= 0:
                r["name"], r["name_source"] = ov["name"], "user"
                n += 1
                break
    return n

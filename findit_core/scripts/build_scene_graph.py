"""Build scene_graph.json from the 2D map and the 3D object map.

    python findit_core/scripts/build_scene_graph.py data/maps/office_run6.npz data/replay_H/objects.json \\
        --out data/scene_graph

grid: .npz from tools/export_rtabmap_grid.py (or a Nav2 .yaml + .pgm map).
Writes <out>/scene_graph.json and <out>/scene_graph.png (rooms coloured and named, doors, objects).
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import time
import zlib

import cv2
import numpy as np

from findit_core.scene_graph import Grid, build_scene_graph


def load_grid(path: str) -> Grid:
    if path.endswith(".npz"):
        return Grid.load(path)
    # Nav2 map: yaml + pgm (row 0 = top)
    meta = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    img = cv2.imread(os.path.join(os.path.dirname(path), meta["image"]), cv2.IMREAD_GRAYSCALE)[::-1]
    grid = np.full(img.shape, -1, np.int8)
    grid[img >= 250], grid[img <= 50] = 0, 100
    origin = [float(v) for v in meta["origin"].strip("[]").split(",")[:2]]
    return Grid(grid, np.array(origin), float(meta["resolution"]))


def colour(i: int):
    h = (zlib.crc32(str(i).encode()) % 360) / 360
    r, g, b = colorsys.hsv_to_rgb(h, 0.45, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw(graph: dict, seg, g: Grid, path: str, scale: int = 2) -> None:
    H, W = g.grid.shape
    img = np.full((H, W, 3), 128, np.uint8)
    img[g.grid == 0] = (235, 235, 235)
    img[g.grid > 50] = (40, 40, 40)
    for r in graph["rooms"]:
        m = seg.labels == r["id"]
        img[m] = colour(r["id"])
        if r.get("visited") is False:                       # not entered: hatched
            yy, xx = np.nonzero(m)
            hatch = ((yy + xx) // 4) % 3 == 0
            img[yy[hatch], xx[hatch]] = (90, 90, 90)
    img = cv2.resize(img[::-1], (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)

    def px(xy):
        r, c = g.to_cell([xy])
        return int((c[0] + 0.5) * scale), int((H - 1 - r[0] + 0.5) * scale)
    for c in graph["connections"]:
        cv2.circle(img, px(c["position"]), 5, (0, 0, 200) if c["kind"] == "door" else (200, 120, 0), -1)
    for o in graph["objects"]:
        if o.get("kind") == "object":
            cv2.circle(img, px(o["centroid"]), 3, (60, 60, 60), -1)
    for r in graph["rooms"]:
        x, y = px(r["centroid"])
        sub = f"{r['area_m2']:.0f} m2, {len(r['objects'])} obj" + (", not entered" if r.get("visited") is False else "")
        for txt, dy, s in ((f"{r['id']} {r['name']}", 0, 0.45), (sub, 14, 0.35)):
            cv2.putText(img, txt, (x - 30, y + dy), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (x - 30, y + dy), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", help=".npz (tools/export_rtabmap_grid.py) or Nav2 map .yaml")
    ap.add_argument("objects", help="objects.json from the perception node or map_replay.py")
    ap.add_argument("--out", default="data/scene_graph")
    ap.add_argument("--seed-dist", type=float, default=0.55, help="m; seeds are further than this from walls")
    ap.add_argument("--max-door", type=float, default=1.6, help="m; wider borders without a door are merged")
    ap.add_argument("--min-room", type=float, default=3.0, help="m^2")
    ap.add_argument("--open-ratio", type=float, default=0.9,
                    help="merge two rooms if their border is wider than this x sqrt(smaller room's area)")
    ap.add_argument("--keyframes", help="keyframe folder: robot poses -> which rooms the robot entered")
    ap.add_argument("--no-structure-walls", action="store_true",
                    help="don't add camera-mapped glass partitions / walls to the LiDAR grid")
    a = ap.parse_args()

    g = load_grid(a.grid)
    objects = json.load(open(a.objects))
    robot_xy = None
    if a.keyframes:
        import glob
        poses = [json.load(open(p)).get("pose")
                 for p in sorted(glob.glob(os.path.join(a.keyframes, "kf_[0-9][0-9][0-9][0-9].json")))]
        robot_xy = [p[:2] for p in poses if p]
        print(f"{len(robot_xy)} robot poses from {a.keyframes}")
    t = time.perf_counter()
    graph, seg = build_scene_graph(g, objects, robot_xy=robot_xy, structure_walls=not a.no_structure_walls, seed_dist=a.seed_dist,
                                   max_door_m=a.max_door, min_room_m2=a.min_room, open_ratio=a.open_ratio)
    dt = time.perf_counter() - t
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "scene_graph.json"), "w") as f:
        json.dump(graph, f, indent=1)
    draw(graph, seg, g, os.path.join(a.out, "scene_graph.png"))

    print(f"{len(graph['rooms'])} rooms, {len(graph['connections'])} connections, {graph['stats']} in {dt:.1f} s")
    print(f"{'id':>3s} {'name':14s} {'m2':>6s} {'size m':>10s} {'obj':>4s} {'entered':>7s}  top labels")
    for r in graph["rooms"]:
        top = ", ".join(f"{k} {v}" for k, v in list(r["label_counts"].items())[:4])
        ent = "-" if r["visited"] is None else ("yes" if r["visited"] else "NO")
        size = f"{r['rect_m'][0]:.0f} x {r['rect_m'][1]:.0f}"
        print(f"{r['id']:3d} {r['name']:14s} {r['area_m2']:6.0f} {size:>10s} {len(r['objects']):4d} {ent:>7s}  {top}")
    kinds = {}
    for c in graph["connections"]:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print("connections:", kinds, f"({sum(bool(c['door_objects']) for c in graph['connections'])} with a detected door)")
    print(f"wrote {a.out}/scene_graph.json and scene_graph.png")


if __name__ == "__main__":
    main()

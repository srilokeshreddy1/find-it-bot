"""Where the robot should stand to reach a goal (plan: "nearest reachable free cell facing the object").

approach_pose(grid, obj)   a free cell 0.6-1.5 m from the object's box, with room for the robot
                           (clearance), facing the object; the one nearest the robot first
room_pose(grid, room)      the most open spot inside a room (largest clearance), facing its centre
look_around(x, y, n)       n headings at one spot (a slow turn to let the cameras see the room)
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from findit_core.scene_graph.rooms import Grid


def clearance_map(g: Grid, objects=(), max_bottom_m: float = 1.0) -> np.ndarray:
    """Metres to the nearest occupied or unknown cell. Mapped objects that reach below max_bottom_m are
    obstacles too: the LiDAR scans under desk tops, so the 2D map shows the space under a desk as free."""
    free = (g.grid == 0).astype(np.uint8)
    for o in objects:
        if o.get("kind", "object") != "object" or "bbox_min" not in o or o["bbox_min"][2] > max_bottom_m:
            continue
        r0, c0 = g.to_cell([o["bbox_min"][:2]])
        r1, c1 = g.to_cell([o["bbox_max"][:2]])
        cv2.rectangle(free, (int(c0[0]), int(r0[0])), (int(c1[0]), int(r1[0])), 0, -1)
    return cv2.distanceTransform(free, cv2.DIST_L2, 5) * g.resolution


def approach_poses(g: Grid, obj: dict, robot_xy=None, clearance: float = 0.45, standoff=(0.6, 1.5),
                   n: int = 5, clear=None) -> list[tuple[float, float, float]]:
    """Up to n (x, y, yaw) standing spots around the object's box, best first: enough clearance for the
    robot, inside the standoff band from the box, nearest the robot (or the object) first."""
    clear = clearance_map(g) if clear is None else clear
    lo, hi = np.asarray(obj["bbox_min"], float), np.asarray(obj["bbox_max"], float)
    c = np.asarray(obj["centroid"], float)[:2]
    pad = standoff[1] + 0.3
    r0, c0 = g.to_cell([lo[:2] - pad])
    r1, c1 = g.to_cell([hi[:2] + pad])
    r0, c0 = max(int(r0[0]), 0), max(int(c0[0]), 0)
    r1, c1 = min(int(r1[0]) + 1, g.grid.shape[0]), min(int(c1[0]) + 1, g.grid.shape[1])
    if r1 <= r0 or c1 <= c0:
        return []
    rr, cc = np.mgrid[r0:r1, c0:c1]
    ok = clear[r0:r1, c0:c1] >= clearance
    xy = g.to_world(rr[ok], cc[ok])
    if not len(xy):
        return []
    # distance from each candidate to the object's box (0 inside)
    d = np.hypot(*np.maximum(0, np.maximum(lo[:2] - xy, xy - hi[:2])).T)
    band = (d >= standoff[0]) & (d <= standoff[1])
    xy, d = xy[band], d[band]
    if not len(xy):
        return []
    ref = np.asarray(robot_xy, float) if robot_xy is not None else c
    cost = np.hypot(*(xy - ref).T) + 2.0 * d          # close to the robot, but also close to the object
    out = []
    for i in np.argsort(cost):
        x, y = xy[i]
        if all(math.hypot(x - a, y - b) > 0.5 for a, b, _ in out):
            out.append((float(x), float(y), math.atan2(c[1] - y, c[0] - x)))
        if len(out) == n:
            break
    return out


def room_pose(g: Grid, room: dict, clear=None) -> tuple[float, float, float] | None:
    """The spot with the most clearance inside the room's outline, facing the room centre."""
    clear = clearance_map(g) if clear is None else clear
    poly = np.asarray(room["polygon"], float)
    rows, cols = g.to_cell(poly)
    mask = np.zeros(g.grid.shape, np.uint8)
    cv2.fillPoly(mask, [np.stack([cols, rows], axis=1).astype(np.int32)], 1)
    vals = np.where(mask > 0, clear, -1)
    r, c = np.unravel_index(np.argmax(vals), vals.shape)
    if vals[r, c] <= 0.3:
        return None
    x, y = g.to_world([r], [c])[0]
    cx, cy = room["centroid"]
    yaw = math.atan2(cy - y, cx - x) if math.hypot(cx - x, cy - y) > 0.5 else 0.0
    return float(x), float(y), yaw


def look_around(x: float, y: float, yaw0: float = 0.0, n: int = 4):
    return [(x, y, yaw0 + k * 2 * math.pi / n) for k in range(n)]


def room_viewpoints(g: Grid, room: dict, clear=None, spacing: float = 4.0, clearance: float = 0.6,
                    max_points: int = 4) -> list[tuple[float, float, float]]:
    """Several standing spots spread over a room (farthest-point sampling over open cells), so a search
    sees the whole room, not just its middle. The most open spot first."""
    clear = clearance_map(g) if clear is None else clear
    poly = np.asarray(room["polygon"], float)
    rows, cols = g.to_cell(poly)
    mask = np.zeros(g.grid.shape, np.uint8)
    cv2.fillPoly(mask, [np.stack([cols, rows], axis=1).astype(np.int32)], 1)
    rr, cc = np.nonzero((mask > 0) & (clear >= clearance))
    if not len(rr):
        p = room_pose(g, room, clear=clear)
        return [p] if p else []
    xy = g.to_world(rr, cc)
    first = int(np.argmax(clear[rr, cc]))
    chosen = [first]
    d = np.hypot(*(xy - xy[first]).T)
    while len(chosen) < max_points:
        i = int(np.argmax(d))
        if d[i] < spacing:
            break
        chosen.append(i)
        d = np.minimum(d, np.hypot(*(xy - xy[i]).T))
    cx, cy = room["centroid"]
    return [(float(xy[i][0]), float(xy[i][1]), math.atan2(cy - xy[i][1], cx - xy[i][0])) for i in chosen]

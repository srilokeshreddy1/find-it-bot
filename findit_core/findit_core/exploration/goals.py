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


def clearance_map(g: Grid, objects=(), max_bottom_m: float = 1.0, max_box_m2: float = 2.5) -> np.ndarray:
    """Metres to the nearest occupied or unknown cell. Mapped objects that reach below max_bottom_m are
    obstacles too: the LiDAR scans under desk tops, so the 2D map shows the space under a desk as free.
    Only boxes up to max_box_m2: the axis-aligned box of a curved reception counter or a row of desks
    covers the free space inside or between them (the LiDAR map has their real outline)."""
    free = (g.grid == 0).astype(np.uint8)
    for o in objects:
        if o.get("kind", "object") != "object" or "bbox_min" not in o or o["bbox_min"][2] > max_bottom_m:
            continue
        r0, c0 = g.to_cell([o["bbox_min"][:2]])
        r1, c1 = g.to_cell([o["bbox_max"][:2]])
        if (o["bbox_max"][0] - o["bbox_min"][0]) * (o["bbox_max"][1] - o["bbox_min"][1]) > max_box_m2:
            # big box: if the LiDAR saw its outline (a counter's solid front panel), the map already has
            # it and the inside may be free; if not (desks: the LiDAR only hits legs), block the whole box
            sub = g.grid[max(int(r0[0]), 0):int(r1[0]) + 1, max(int(c0[0]), 0):int(c1[0]) + 1] > 50
            if sub.size and np.concatenate([sub[0], sub[-1], sub[:, 0], sub[:, -1]]).mean() > 0.3:
                continue
        cv2.rectangle(free, (int(c0[0]), int(r0[0])), (int(c1[0]), int(r1[0])), 0, -1)
    return cv2.distanceTransform(free, cv2.DIST_L2, 5) * g.resolution


def approach_poses(g: Grid, obj: dict, robot_xy=None, clearance: float = 0.45, standoff=(0.6, 1.5),
                   n: int = 5, clear=None, occ: "Occlusion | None" = None, with_views: bool = False,
                   reach=None):
    """Up to n (x, y, yaw) standing spots around the object's box, best first: enough clearance for the
    robot, inside the standoff band from the box, nearest the robot (or the object) first.
    With occ: spots from which a camera sees the target come first (a cup behind a counter's front
    panel is invisible from the front); with_views also returns the cameras that would see it."""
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
    if reach is not None:                               # only spots the robot can actually drive to
        ok &= reach[r0:r1, c0:c1]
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
    seen, blind = [], []
    for i in np.argsort(cost):
        x, y = xy[i]
        pose = (float(x), float(y), math.atan2(c[1] - y, c[0] - x))
        if any(math.hypot(x - a[0], y - a[1]) <= 0.5 for a, _ in seen + blind):
            continue
        views = visible_from(occ, pose, obj) if occ is not None else ["?"]
        (seen if views else blind).append((pose, views))
        if len(seen) >= n or (len(seen) + len(blind) > 60):
            break
    ranked = (seen + blind)[:n]
    return ranked if with_views else [p for p, _ in ranked]


# cameras: height above the floor, pitch (down positive), vertical field of view (Nova Carter + mast, Day 4)
CAMERAS = {"mast": (1.30, 20.0, 64.0), "front": (0.35, 0.0, 64.0)}


class Occlusion:
    """What blocks a camera's line of sight, as height intervals per map cell:
    walls (occupied cells not explained by an object) 0-2.5 m; an object's [bottom, top] on its occupied
    cells (the LiDAR outline of a counter) or over its whole box if it is small (a monitor on a desk)."""

    def __init__(self, g: Grid, objects=(), wall_h: float = 2.5, small_m2: float = 1.0):
        self.g = g
        occ = g.grid > 50
        self.lo = np.where(occ, 0.0, np.inf).astype(np.float32)
        self.hi = np.where(occ, wall_h, -np.inf).astype(np.float32)
        self.ids = np.full(g.grid.shape, -1, np.int64)
        owned = np.zeros(g.grid.shape, bool)           # occupied cells already explained by an object
        for o in objects:
            if o.get("kind", "object") != "object" or "bbox_min" not in o:
                continue
            lo, hi = o["bbox_min"], o["bbox_max"]
            r0, c0 = g.to_cell([lo[:2]])
            r1, c1 = g.to_cell([hi[:2]])
            sl = (slice(max(int(r0[0]), 0), int(r1[0]) + 1), slice(max(int(c0[0]), 0), int(c1[0]) + 1))
            small = (hi[0] - lo[0]) * (hi[1] - lo[1]) <= small_m2
            cells = np.ones_like(occ[sl]) if small else occ[sl]
            fresh = cells & occ[sl] & ~owned[sl]        # a "wall" cell that is really this object: replace
            more = cells & ~fresh                       # otherwise widen the interval
            L, H = self.lo[sl], self.hi[sl]
            L[fresh], H[fresh] = lo[2], hi[2]
            L[more], H[more] = np.minimum(L[more], lo[2]), np.maximum(H[more], hi[2])
            owned[sl] |= cells & occ[sl]
            self.ids[sl][cells] = o["id"]

    def clear(self, a, b, ignore_id=None, skip_end_m: float = 0.15, step: float = 0.04) -> bool:
        """Is the straight line from a (x, y, z) to b free? The last skip_end_m (the target itself) is ignored."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        n = max(int((L - skip_end_m) / step), 1)
        t = np.linspace(0, max(L - skip_end_m, 0) / L, n)
        pts = a + (b - a) * t[:, None]
        r, c = self.g.to_cell(pts[:, :2])
        inside = (r >= 0) & (r < self.lo.shape[0]) & (c >= 0) & (c < self.lo.shape[1])
        r, c, z = r[inside], c[inside], pts[inside, 2]
        hit = (z >= self.lo[r, c]) & (z <= self.hi[r, c])
        if ignore_id is not None:
            hit &= self.ids[r, c] != ignore_id
        return not hit.any()


def visible_from(occ: Occlusion, pose, obj, cameras=CAMERAS) -> list[str]:
    """Cameras that would see the target's top from this standing spot (facing it): inside the vertical
    field of view and with a free line of sight."""
    x, y, yaw = pose
    lo, hi = np.asarray(obj["bbox_min"], float), np.asarray(obj["bbox_max"], float)
    target = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(hi[2] - 0.03, lo[2])])
    out = []
    for name, (h, pitch, vfov) in cameras.items():
        cam = np.array([x + 0.1 * math.cos(yaw), y + 0.1 * math.sin(yaw), h])
        d = target - cam
        elev = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        if not (-pitch - vfov / 2 <= elev <= -pitch + vfov / 2):
            continue
        if occ.clear(cam, target, ignore_id=obj.get("id")):
            out.append(name)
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


def reachable_mask(g: Grid, robot_xy, clear=None, min_clear: float = 0.35) -> np.ndarray | None:
    """Cells the robot can drive to from where it is: the connected free space (clearance >= min_clear)
    around the robot. A closed room seen through glass is not in it."""
    clear = clearance_map(g) if clear is None else clear
    free = (clear >= min_clear).astype(np.uint8)
    r, c = g.to_cell([robot_xy])
    r, c = int(r[0]), int(c[0])
    if not (0 <= r < free.shape[0] and 0 <= c < free.shape[1]):
        return None
    if not free[r, c]:                                  # the robot stands close to something: nearest free cell
        rr, cc = np.nonzero(free)
        if not len(rr):
            return None
        k = int(np.argmin((rr - r) ** 2 + (cc - c) ** 2))
        r, c = int(rr[k]), int(cc[k])
    _, lab = cv2.connectedComponents(free, connectivity=8)
    return lab == lab[r, c]

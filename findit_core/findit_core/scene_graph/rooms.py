"""Split a 2D occupancy grid into rooms.

1. space = free cells (unknown and occupied are walls); specks < `min_space_m2` removed
2. distance to the nearest wall (metres)
3. seeds by progressive erosion: areas further than t from any wall, t rising from `seed_dist`; an area
   becomes a seed as soon as it splits off at <= `max_seed_m2` (narrow doorways split rooms early,
   wider openings later)
4. every space cell joins the seed it can reach in the fewest steps through free space, so two
   rooms meet in the doorway between them
5. merge: two rooms become one when their shared border is an opening, not a door: wider than
   `max_door_m` (`max_detected_door_m` if a detected door sits on it: glass double doors) AND at least
   `open_ratio` x sqrt(area of the smaller room) (two halves of one open area share a border about
   as wide as the area). Rooms smaller than `min_room_m2` join the neighbour with the longest border

Grid convention: int8, rows = y (row 0 = lowest y), -1 unknown, 0 free, 100 occupied
(nav_msgs/OccupancyGrid, tools/export_rtabmap_grid.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Grid:
    grid: np.ndarray            # int8 (H, W), rows = y
    origin: np.ndarray          # world (x, y) of cell (0, 0)'s corner
    resolution: float           # metres per cell

    @classmethod
    def load(cls, path: str) -> "Grid":
        d = np.load(path)
        return cls(d["grid"].astype(np.int8), np.asarray(d["origin"], float), float(d["resolution"]))

    def to_cell(self, xy) -> tuple[np.ndarray, np.ndarray]:
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        c = np.floor((xy - self.origin) / self.resolution).astype(int)
        return c[:, 1], c[:, 0]                     # rows, cols

    def to_world(self, rows, cols) -> np.ndarray:
        return np.stack([self.origin[0] + (np.asarray(cols) + 0.5) * self.resolution,
                         self.origin[1] + (np.asarray(rows) + 0.5) * self.resolution], axis=-1)


@dataclass
class Border:
    a: int
    b: int
    width_m: float              # length of the shared border
    centre: tuple               # world (x, y) of its middle
    door_ids: list = field(default_factory=list)   # detected doors on it


@dataclass
class RoomSegmentation:
    labels: np.ndarray          # int32 (H, W): 0 = not space, 1..N = room id
    rooms: dict                 # id -> {"area_m2", "centroid", "bbox", "polygon", "max_clearance_m", "rect_m",
                                #        "elongation"}
    borders: list               # [Border]


def _clean_space(g: Grid, min_space_m2: float) -> np.ndarray:
    space = (g.grid == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(space, connectivity=4)
    min_cells = min_space_m2 / g.resolution ** 2
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_cells
    return keep[lab]


def _borders(labels: np.ndarray) -> dict:
    """{(a, b): array of (row, col) border cells} for 4-adjacent cells of different rooms (a < b)."""
    out = {}
    H, W = labels.shape
    for dr, dc in ((0, 1), (1, 0)):
        a, b = labels[:H - dr, :W - dc], labels[dr:, dc:]
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        rr, cc = np.nonzero(m)
        lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        key = lo.astype(np.int64) * 1_000_000 + hi
        order = np.argsort(key, kind="stable")
        key, rr, cc = key[order], rr[order], cc[order]
        cuts = np.flatnonzero(np.diff(key)) + 1
        for k, r, c in zip(np.split(key, cuts), np.split(rr, cuts), np.split(cc, cuts)):
            kk = (int(k[0] // 1_000_000), int(k[0] % 1_000_000))
            cells = np.stack([r, c], axis=1)
            out[kk] = np.concatenate([out[kk], cells]) if kk in out else cells
    return out


def _border_info(cells, g: Grid) -> tuple[float, tuple]:
    """Width of a border = number of distinct border cells x cell size (a wall with two gaps counts
    both gaps, not the wall between them); position = the border cell nearest to their mean."""
    pts = np.unique(np.asarray(cells), axis=0)
    width = len(pts) * g.resolution
    mid = pts[np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1))]
    return float(width), tuple(np.round(g.to_world([mid[0]], [mid[1]])[0], 3).tolist())


def segment_rooms(g: Grid, doors_xy=(), seed_dist: float = 0.55, max_door_m: float = 1.6,
                  door_snap_m: float = 0.75, max_detected_door_m: float = 2.6, min_room_m2: float = 3.0,
                  min_space_m2: float = 1.0, door_cut_m: float = 1.0,
                  max_seed_m2: float = 120.0, open_ratio: float = 0.9) -> RoomSegmentation:
    """doors_xy: world (x, y) of detected doors / lift doors (structure objects from the 3D map)."""
    space = _clean_space(g, min_space_m2)
    dist = cv2.distanceTransform(space.astype(np.uint8), cv2.DIST_L2, 5) * g.resolution

    # seeds by progressive erosion (as in ipa_room_segmentation's morphological method): raise the
    # clearance threshold step by step; whenever an area splits off that is small enough to be one room,
    # it becomes a seed and is set aside. Narrow doorways separate rooms early; open-plan areas joined by
    # wider openings separate later, at a higher threshold.
    door_mask = np.ones(dist.shape, np.uint8)
    for x, y in np.asarray(doors_xy, float).reshape(-1, 2):
        # a detected door also cuts (a 2 m glass double door is wider than 2 x seed_dist); a false door
        # in open space is undone by the merge step
        r, c = g.to_cell([(x, y)])
        cv2.circle(door_mask, (int(c[0]), int(r[0])), int(round(door_cut_m / g.resolution)), 0, -1)
    markers = np.zeros(dist.shape, np.int32)
    claimed = np.zeros(dist.shape, bool)
    max_cells = max_seed_m2 / g.resolution ** 2
    min_seed_cells = 0.5 / g.resolution ** 2
    nxt = 1
    thresholds = np.arange(seed_dist, max(seed_dist, float(dist.max())) + 0.1, 0.1)
    for i, t in enumerate(thresholds):
        core = ((dist > t) & ~claimed & (door_mask > 0)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        last = i == len(thresholds) - 1
        for k in range(1, n):
            area = stats[k, cv2.CC_STAT_AREA]
            if area < min_seed_cells:
                continue                                   # a nook: the growth step fills it
            if area <= max_cells or last:
                m = lab == k
                markers[m] = nxt
                nxt += 1
                # set aside the whole area this seed stands for (its core grown back by t)
                grown = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * int(t / g.resolution) + 1,) * 2)) > 0
                claimed |= grown & space
    n_seed = nxt
    n_comp, comp = cv2.connectedComponents(space.astype(np.uint8), connectivity=4)
    seeded = np.zeros(n_comp, bool)
    seeded[np.unique(comp[markers > 0])] = True
    nxt = n_seed
    for k in range(1, n_comp):
        if not seeded[k]:
            m = comp == k
            r, c = np.unravel_index(np.argmax(np.where(m, dist, -1)), dist.shape)
            markers[r, c] = nxt
            nxt += 1

    # grow the seeds through free space one cell per step (geodesic nearest seed): two rooms meet in
    # their doorway. (A watershed on clearance leaks along walls: cells near a wall are "higher" than
    # the doorway, so the first room through the door claims them.)
    labels = np.where(space, markers, 0).astype(np.float32)
    todo = space & (labels == 0)
    k = np.ones((3, 3), np.uint8)
    while todo.any():
        grown = cv2.dilate(labels, k)
        new = todo & (grown > 0)
        if not new.any():
            break
        labels[new] = grown[new]
        todo &= ~new
    labels = labels.astype(np.int32)

    # merge: union-find over rooms
    parent = {int(k): int(k) for k in np.unique(labels) if k > 0}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    doors_xy = np.asarray(doors_xy, float).reshape(-1, 2)
    def relabel():
        lut = np.zeros(labels.max() + 1, np.int32)
        for k in parent:
            lut[k] = find(k)
        return lut[labels]

    for _ in range(10):                                    # repeat: merging changes the borders
        changed = False
        cur = relabel()
        bmap = _borders(cur)
        ids, counts = np.unique(cur[cur > 0], return_counts=True)
        area = dict(zip(ids.tolist(), (counts * g.resolution ** 2).tolist()))
        for (a, b), cells in sorted(bmap.items(), key=lambda kv: -len(kv[1])):
            width, mid = _border_info(cells, g)
            has_door = len(doors_xy) and np.min(np.hypot(*(doors_xy - mid).T)) <= door_snap_m
            # an opening, not a door: wider than a door AND wide compared with the smaller room
            # (two halves of one open area share a border as wide as the area itself)
            opening = width > (max_detected_door_m if has_door else max_door_m) and \
                width >= open_ratio * np.sqrt(min(area[a], area[b]))
            a, b = find(a), find(b)
            if a != b and opening:
                parent[b] = a
                changed = True
        # small rooms join the neighbour they share the longest border with
        cur = relabel()
        ids, counts = np.unique(cur[cur > 0], return_counts=True)
        area = dict(zip(ids.tolist(), (counts * g.resolution ** 2).tolist()))
        bmap = _borders(cur)
        for rid in sorted(area, key=area.get):
            if area[rid] >= min_room_m2 or find(rid) != rid:
                continue
            nb = [(len(c), b if a == rid else a) for (a, b), c in bmap.items() if rid in (a, b)]
            if nb:
                parent[rid] = find(max(nb)[1])
                changed = True
        if not changed:
            break
    labels = relabel()
    # tiny rooms with no neighbour to join are scan leaks (LiDAR through glass, map edges): drop them
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    touching = {k for pair in _borders(labels) for k in pair}
    for rid, cnt in zip(ids, counts):
        if cnt * g.resolution ** 2 < min_room_m2 and rid not in touching:
            labels[labels == rid] = 0

    # renumber 1..N by area (largest first)
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    order = ids[np.argsort(-counts)]
    lut = np.zeros(labels.max() + 1, np.int32)
    lut[order] = np.arange(1, len(order) + 1)
    labels = lut[labels]

    rooms = {}
    for rid in range(1, len(order) + 1):
        m = labels == rid
        rr, cc = np.nonzero(m)
        w = g.to_world(rr, cc)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        poly = cv2.approxPolyDP(cnt, 2, True)[:, 0, :]               # 2 cells = 10 cm tolerance
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rooms[rid] = {
            "area_m2": round(float(m.sum() * g.resolution ** 2), 1),
            "centroid": np.round(w.mean(axis=0), 2).tolist(),
            "bbox": np.round([w[:, 0].min(), w[:, 1].min(), w[:, 0].max(), w[:, 1].max()], 2).tolist(),
            "polygon": np.round(g.to_world(poly[:, 1], poly[:, 0]), 2).tolist(),
            "max_clearance_m": round(float(dist[m].max()), 2),
            # smallest rotated rectangle around the room: [length, width] in metres (furniture inside a
            # room doesn't change it, unlike the clearance)
            "rect_m": [round(float(max(rw, rh) * g.resolution), 1), round(float(min(rw, rh) * g.resolution), 1)],
            "elongation": round(float(max(rw, rh) / max(min(rw, rh), 1)), 1),
        }
    borders = []
    for (a, b), cells in sorted(_borders(labels).items()):
        width, mid = _border_info(cells, g)
        near = [i for i, d in enumerate(doors_xy) if np.hypot(*(d - mid)) <= door_snap_m]
        borders.append(Border(int(a), int(b), round(width, 2), mid, near))
    return RoomSegmentation(labels, rooms, borders)

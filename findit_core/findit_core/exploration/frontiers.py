"""Frontier detection and selection on a 2D occupancy grid.

A frontier cell is a known-free cell next to unknown space. Frontier cells are
grouped into 8-connected clusters; each cluster becomes a candidate goal.

Grid convention (same as nav_msgs/OccupancyGrid): -1 unknown, 0..100 occupancy
probability, row-major with data[row, col], row = y, col = x.

Scoring follows the plan: score = information_gain * semantic_bias / cost.
Information gain is the cluster size; semantic_bias defaults to 1 and is where
the LLM's "how likely is the target there" ranking plugs in later (Day 6).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

UNKNOWN = -1


@dataclass(frozen=True)
class GridInfo:
    resolution: float          # metres per cell
    origin_x: float            # world x of cell (0, 0) corner
    origin_y: float            # world y of cell (0, 0) corner

    def cell_to_world(self, row: float, col: float) -> tuple[float, float]:
        return (self.origin_x + (col + 0.5) * self.resolution,
                self.origin_y + (row + 0.5) * self.resolution)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int((y - self.origin_y) / self.resolution),
                int((x - self.origin_x) / self.resolution))


@dataclass
class Frontier:
    size: int                          # number of frontier cells (information gain proxy)
    centroid: tuple[float, float]      # world (x, y) of the cluster centroid
    goal: tuple[float, float]          # world (x, y) of the reachable cell nearest the centroid
    cells: np.ndarray                  # (N, 2) array of (row, col)
    score: float = 0.0


def _shift_any(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation with a square kernel, using shifts only (no scipy)."""
    out = mask.copy()
    h, w = mask.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            src = mask[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
            out[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)] |= src
    return out


def _neighbour_count(mask: np.ndarray) -> np.ndarray:
    """Number of True cells in each cell's 8-neighbourhood."""
    m = np.pad(mask.astype(np.uint8), 1)
    h, w = mask.shape
    return sum(m[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
               for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0))


def fill_speckles(grid: np.ndarray, free_max: int = 25, min_free_neighbours: int = 5,
                  iterations: int = 2) -> np.ndarray:
    """Mark unknown cells that are mostly surrounded by free cells as free.

    A 3D LiDAR scans the floor in rings; cells between rings stay unknown even
    though the area is clearly explored. Without this, every gap looks like a
    frontier and exploration never ends.
    """
    g = grid.copy()
    for _ in range(iterations):
        free = (g >= 0) & (g <= free_max)
        fill = (g == UNKNOWN) & (_neighbour_count(free) >= min_free_neighbours)
        if not fill.any():
            break
        g[fill] = 0
    return g


def frontier_mask(grid: np.ndarray, free_max: int = 25, occupied_min: int = 65,
                  clearance_cells: int = 0) -> np.ndarray:
    """Boolean mask of frontier cells.

    clearance_cells: drop frontier cells within this many cells of an obstacle,
    so goals are not placed against walls.
    """
    unknown = grid == UNKNOWN
    free = (grid >= 0) & (grid <= free_max)
    near_unknown = _shift_any(unknown, 1) & ~unknown
    mask = free & near_unknown
    if clearance_cells > 0:
        occupied = grid >= occupied_min
        mask &= ~_shift_any(occupied, clearance_cells)
    return mask


def _clusters(mask: np.ndarray) -> list[np.ndarray]:
    """8-connected components of a boolean mask, as arrays of (row, col)."""
    seen = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    out = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        q = deque([(r0, c0)])
        seen[r0, c0] = True
        cells = []
        while q:
            r, c = q.popleft()
            cells.append((r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        q.append((rr, cc))
        out.append(np.array(cells))
    return out


def find_frontiers(grid: np.ndarray, info: GridInfo, min_size: int = 20,
                   clearance_m: float = 0.3, despeckle: bool = True) -> list[Frontier]:
    """All frontier clusters with at least min_size cells."""
    if despeckle:
        grid = fill_speckles(grid)
    clearance = int(round(clearance_m / info.resolution))
    mask = frontier_mask(grid, clearance_cells=clearance)
    frontiers = []
    for cells in _clusters(mask):
        if len(cells) < min_size:
            continue
        cr, cc = cells.mean(axis=0)
        # goal = actual frontier cell closest to the centroid (centroid of a curved
        # frontier can lie in unknown or occupied space)
        i = int(np.argmin(((cells - (cr, cc)) ** 2).sum(axis=1)))
        frontiers.append(Frontier(
            size=len(cells),
            centroid=info.cell_to_world(cr, cc),
            goal=info.cell_to_world(*cells[i]),
            cells=cells,
        ))
    return frontiers


def select_frontier(
    frontiers: Sequence[Frontier],
    robot_xy: tuple[float, float],
    blacklist: Iterable[tuple[float, float]] = (),
    blacklist_radius: float = 0.75,
    min_distance: float = 0.6,
    semantic_bias: Callable[[Frontier], float] | None = None,
) -> Frontier | None:
    """Pick the best frontier: largest gain per metre, skipping failed goals."""
    blacklist = list(blacklist)
    best, best_score = None, -np.inf
    rx, ry = robot_xy
    for f in frontiers:
        gx, gy = f.goal
        dist = float(np.hypot(gx - rx, gy - ry))
        if dist < min_distance:
            continue
        if any(np.hypot(gx - bx, gy - by) < blacklist_radius for bx, by in blacklist):
            continue
        bias = semantic_bias(f) if semantic_bias else 1.0
        f.score = f.size * bias / (dist + 1.0)
        if f.score > best_score:
            best, best_score = f, f.score
    return best

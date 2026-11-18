"""Point-cloud helpers for 3D object mapping (pure numpy).

Conventions
- Depth images are in metres, distance to the image plane (ROS / Isaac "depth"), NaN or 0 = no data.
- The camera frame is an *optical* frame: x right, y down, z forward.
- T_world_cam is a 4x4 matrix that maps camera-frame points into the world (map) frame.
"""

from __future__ import annotations

import numpy as np

_OFF = 1 << 20          # voxel index offset so that keys are non-negative (+-1M voxels = +-50 km at 5 cm)
_NEIGHBOURS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)])


def erode(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """4-neighbour binary erosion (drops the mask border, where SAM 2 bleeds into the background)."""
    m = mask.astype(bool)
    for _ in range(iterations):
        p = np.pad(m, 1, constant_values=False)
        m = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m


def backproject(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray,
                stride: int = 2, erode_px: int = 2, min_depth: float = 0.2,
                max_depth: float = 6.0) -> np.ndarray:
    """Pixels inside `mask` with valid depth -> (N, 3) points in the world frame."""
    m = erode(mask, erode_px) if erode_px > 0 else mask.astype(bool)
    if stride > 1:
        sub = np.zeros_like(m)
        sub[::stride, ::stride] = True
        m = m & sub
    v, u = np.nonzero(m)
    z = depth[v, u].astype(np.float64)
    ok = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    u, v, z = u[ok], v[ok], z[ok]
    if z.size == 0:
        return np.zeros((0, 3))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    return pts @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def voxel_index(points: np.ndarray, voxel: float) -> np.ndarray:
    return np.floor(points / voxel).astype(np.int64)


def voxel_codes(idx: np.ndarray) -> np.ndarray:
    """(N, 3) integer voxel indices -> one int64 code per voxel (for set operations)."""
    i = idx + _OFF
    return (i[:, 0] << 42) | (i[:, 1] << 21) | i[:, 2]


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """One point (the mean) per occupied voxel."""
    if len(points) == 0:
        return points.reshape(0, 3)
    codes = voxel_codes(voxel_index(points, voxel))
    _, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, points)
    return out / counts[:, None]


_OFF_CODES = (_NEIGHBOURS[:, 0] << 42) + (_NEIGHBOURS[:, 1] << 21) + _NEIGHBOURS[:, 2]


def near_fraction(a: np.ndarray, b: np.ndarray, voxel: float) -> float:
    """Fraction of points in `a` whose voxel touches (26-neighbourhood) a voxel occupied by `b`."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    ca = voxel_codes(voxel_index(a, voxel))
    cb = np.unique(voxel_codes(voxel_index(b, voxel)))
    hit = np.isin(ca[:, None] + _OFF_CODES[None, :], cb).any(axis=1)
    return float(hit.mean())


def clusters(points: np.ndarray, voxel: float) -> np.ndarray:
    """Connected components of occupied voxels (26-neighbourhood): a voxel-grid DBSCAN
    with eps ~ one voxel and min_samples = 1. Returns a label per point (0 = largest).

    Vectorised: each voxel repeatedly takes the smallest component id among its
    neighbours (with pointer jumping), until nothing changes."""
    if len(points) == 0:
        return np.zeros(0, dtype=int)
    codes = voxel_codes(voxel_index(points, voxel))
    ucodes, inv = np.unique(codes, return_inverse=True)
    m = len(ucodes)
    nc = ucodes[:, None] + _OFF_CODES[None, :]
    pos = np.clip(np.searchsorted(ucodes, nc), 0, m - 1)
    nbr = np.where(ucodes[pos] == nc, pos, np.arange(m)[:, None])   # missing neighbour -> self
    lab = np.arange(m)
    while True:
        new = lab[nbr].min(axis=1)
        new = new[new]                                                  # pointer jumping
        if np.array_equal(new, lab):
            break
        lab = new
    _, comp = np.unique(lab, return_inverse=True)
    lab = comp[inv]
    order = np.argsort(-np.bincount(lab), kind="stable")             # relabel by size, largest = 0
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[lab]


def largest_cluster(points: np.ndarray, voxel: float) -> np.ndarray:
    """Keep only the biggest connected blob (drops background bleed and flying pixels)."""
    if len(points) == 0:
        return points
    return points[clusters(points, voxel) == 0]


def denoise(points: np.ndarray, voxel: float, min_frac: float = 0.2) -> np.ndarray:
    """Drop connected blobs smaller than `min_frac` of the largest one."""
    if len(points) == 0:
        return points
    lab = clusters(points, voxel)
    sizes = np.bincount(lab)
    keep = sizes >= max(1, min_frac * sizes[0])
    return points[keep[lab]]

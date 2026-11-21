"""Export the 2D occupancy grid saved inside an RTAB-Map database (no ROS, no Isaac needed).

    python tools/export_rtabmap_grid.py data/maps/office_run6.db --out data/maps/office_run6

RTAB-Map stores the optimized 2D map in the database's Admin table when it shuts down
(columns opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution). The blob is a zlib-compressed
cv::Mat followed by three ints (rows, cols, type); cells are int8: -1 unknown, 0 free, 100 occupied.
Row 0 is the lowest y (like nav_msgs/OccupancyGrid).

Writes:
  <out>.npz   grid (int8, rows = y), origin (x_min, y_min), resolution   <- used by the scene graph
  <out>.pgm + <out>.yaml   the same map in Nav2 map_server format
  <out>.png   picture (white free, black occupied, grey unknown; y up)
"""

from __future__ import annotations

import argparse
import sqlite3
import struct
import zlib

import numpy as np

CV_TYPES = {0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16, 4: np.int32, 5: np.float32, 6: np.float64}


def uncompress_mat(blob: bytes) -> np.ndarray:
    rows, cols, cv_type = struct.unpack("<3i", blob[-12:])
    raw = zlib.decompress(blob[:-12])
    depth, channels = cv_type & 7, (cv_type >> 3) + 1
    arr = np.frombuffer(raw, dtype=CV_TYPES[depth])
    return arr.reshape(rows, cols, channels)[..., 0] if channels == 1 else arr.reshape(rows, cols, channels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--out", required=True, help="output prefix, e.g. data/maps/office_run6")
    a = ap.parse_args()

    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(Admin)")]
    if "opt_map" not in cols:
        raise SystemExit(f"this database has no saved 2D map (Admin columns: {cols}); "
                         "save it from a running RTAB-Map with map_saver_cli instead")
    row = con.execute("SELECT opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution FROM Admin").fetchone()
    if row is None or row[0] is None or len(row[0]) < 13:
        raise SystemExit("the Admin table has no 2D map (RTAB-Map saves it on a clean shutdown)")
    blob, x_min, y_min, res = row
    grid = uncompress_mat(bytes(blob)).astype(np.int8)
    h, w = grid.shape
    print(f"grid {w} x {h} cells, {res:.3f} m/cell = {w * res:.1f} x {h * res:.1f} m, origin ({x_min:.2f}, {y_min:.2f})")
    vals, counts = np.unique(grid, return_counts=True)
    print("cell values:", dict(zip(vals.tolist(), counts.tolist())))
    free, occ = grid == 0, grid > 50
    print(f"free {free.sum() * res * res:.0f} m^2, occupied {occ.sum() * res * res:.0f} m^2")

    np.savez_compressed(a.out + ".npz", grid=grid, origin=np.array([x_min, y_min]), resolution=res)
    img = np.full(grid.shape, 205, np.uint8)          # map_server convention: 254 free, 0 occupied, 205 unknown
    img[free], img[occ] = 254, 0
    img = img[::-1]                                    # image row 0 = top = highest y
    with open(a.out + ".pgm", "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(img.tobytes())
    with open(a.out + ".yaml", "w") as f:
        f.write(f"image: {a.out.split('/')[-1]}.pgm\nmode: trinary\nresolution: {res}\n"
                f"origin: [{x_min}, {y_min}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    try:
        from PIL import Image
        Image.fromarray(img).save(a.out + ".png")
    except ImportError:
        pass
    print(f"wrote {a.out}.npz, .pgm, .yaml, .png")


if __name__ == "__main__":
    main()

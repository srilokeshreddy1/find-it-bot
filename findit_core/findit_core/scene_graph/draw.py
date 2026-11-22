"""Top-down picture of a scene graph: rooms coloured and named, doors, objects."""

from __future__ import annotations

import colorsys
import zlib

import cv2
import numpy as np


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

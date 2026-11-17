from __future__ import annotations

import colorsys
import zlib

import cv2
import numpy as np

from .types import Detection


def _color(label: str) -> tuple[int, int, int]:
    h = (zlib.crc32(label.encode()) % 360) / 360.0   # stable colour per label
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_detections(rgb: np.ndarray, dets: list[Detection], alpha: float = 0.45) -> np.ndarray:
    """RGB image with coloured masks, boxes and 'label score' tags."""
    out = rgb.copy()
    for d in dets:
        c = _color(d.label)
        if d.mask is not None and d.mask.shape == out.shape[:2]:
            out[d.mask] = (out[d.mask] * (1 - alpha) + np.array(c) * alpha).astype(np.uint8)
    for d in dets:
        c = _color(d.label)
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        tag = f"{d.label} {d.score:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(out, tag, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return out

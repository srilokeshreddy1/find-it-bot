from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One detected object in one image."""

    label: str                       # prompt that matched, e.g. "chair"
    score: float                     # detector confidence
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels
    mask: np.ndarray | None = None   # bool (H, W), from SAM 2
    clip: np.ndarray | None = None   # L2-normalised CLIP image embedding of the crop
    extra: dict = field(default_factory=dict)

    @property
    def mask_area(self) -> int:
        return int(self.mask.sum()) if self.mask is not None else 0

    def to_dict(self, with_clip: bool = False) -> dict:
        d = {"label": self.label, "score": round(self.score, 3),
             "box": [round(v, 1) for v in self.box], "mask_area": self.mask_area}
        if with_clip and self.clip is not None:
            d["clip"] = self.clip.round(4).tolist()
        return d

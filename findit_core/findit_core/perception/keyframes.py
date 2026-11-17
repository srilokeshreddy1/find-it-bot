"""Keyframe selection: run perception only when the robot has moved enough.

The plan: perception runs when the robot moves ~0.5 m or turns ~15 degrees.
This keeps the GPU free and gives the 3D map views from different poses.
"""

from __future__ import annotations

import math


class KeyframeSelector:
    def __init__(self, min_translation: float = 0.5, min_rotation_deg: float = 15.0,
                 max_interval_s: float | None = 10.0):
        self.min_translation = min_translation
        self.min_rotation = math.radians(min_rotation_deg)
        self.max_interval_s = max_interval_s
        self._last = None          # (x, y, yaw, t)

    def check(self, x: float, y: float, yaw: float, t: float) -> bool:
        """True if (x, y, yaw) at time t should be a keyframe; records it if so."""
        if self._last is None:
            self._last = (x, y, yaw, t)
            return True
        lx, ly, lyaw, lt = self._last
        moved = math.hypot(x - lx, y - ly) >= self.min_translation
        dyaw = math.atan2(math.sin(yaw - lyaw), math.cos(yaw - lyaw))
        turned = abs(dyaw) >= self.min_rotation
        stale = self.max_interval_s is not None and (t - lt) >= self.max_interval_s
        if moved or turned or stale:
            self._last = (x, y, yaw, t)
            return True
        return False

    def reset(self) -> None:
        self._last = None

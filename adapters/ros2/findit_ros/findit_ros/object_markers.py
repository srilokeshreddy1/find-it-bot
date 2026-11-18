"""RViz markers for the 3D object map (no torch needed)."""

from __future__ import annotations

import colorsys
import zlib

import numpy as np
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray


def label_color(label: str, alpha: float = 1.0) -> ColorRGBA:
    """Same colour per label as the 2D overlay (findit_core.perception.visualize)."""
    h = (zlib.crc32(label.encode()) % 360) / 360.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return ColorRGBA(r=r, g=g, b=b, a=alpha)


def object_markers(objects, frame_id: str, stamp, max_points: int = 400) -> MarkerArray:
    """Per object: a translucent box (bbox), a label above it and its point cloud.
    Starts with DELETEALL so that merged / removed objects disappear."""
    arr = MarkerArray()
    clear = Marker()
    clear.header.frame_id = frame_id
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)
    life = DurationMsg(sec=0)                        # forever (until the next DELETEALL)
    for o in objects:
        lo, hi = o.bbox
        size = np.maximum(hi - lo, 0.05)
        centre = (lo + hi) / 2

        box = Marker()
        box.header.frame_id, box.header.stamp = frame_id, stamp
        box.ns, box.id, box.type, box.action = "boxes", o.id, Marker.CUBE, Marker.ADD
        box.pose.position = Point(x=float(centre[0]), y=float(centre[1]), z=float(centre[2]))
        box.pose.orientation.w = 1.0
        box.scale.x, box.scale.y, box.scale.z = (float(v) for v in size)
        structure = getattr(o, "kind", "object") == "structure"
        box.color = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.2) if structure else label_color(o.label, 0.25)
        box.lifetime = life
        arr.markers.append(box)

        text = Marker()
        text.header.frame_id, text.header.stamp = frame_id, stamp
        text.ns, text.id, text.type, text.action = "labels", o.id, Marker.TEXT_VIEW_FACING, Marker.ADD
        text.pose.position = Point(x=float(centre[0]), y=float(centre[1]), z=float(hi[2] + 0.15))
        text.pose.orientation.w = 1.0
        text.scale.z = 0.18
        text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        text.text = f"{o.label} #{o.id} ({o.n_views})"
        text.lifetime = life
        arr.markers.append(text)

        pts = o.points
        if len(pts) > max_points:
            pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(int)]
        cloud = Marker()
        cloud.header.frame_id, cloud.header.stamp = frame_id, stamp
        cloud.ns, cloud.id, cloud.type, cloud.action = "points", o.id, Marker.POINTS, Marker.ADD
        cloud.pose.orientation.w = 1.0
        cloud.scale.x = cloud.scale.y = 0.04
        cloud.color = ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.6) if structure else label_color(o.label, 0.9)
        cloud.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts]
        cloud.lifetime = life
        arr.markers.append(cloud)
    return arr


def transform_to_matrix(t) -> np.ndarray:
    """geometry_msgs/Transform -> 4x4 matrix."""
    q = t.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (t.translation.x, t.translation.y, t.translation.z)
    return T

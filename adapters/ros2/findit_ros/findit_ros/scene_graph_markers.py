"""RViz markers for a scene graph (namespaces can be switched on/off in the MarkerArray display):

  rooms        outline of each room at floor level, coloured per room (dashed look: thinner if not entered)
  room_names   "7 corridor" above the room centre (+ "not entered")
  connections  sphere per shared border: red = door, orange = opening
  on           green line from an object down to what it stands on
  near         thin grey lines between nearby objects (off unless show_near)
"""

from __future__ import annotations

import colorsys
import zlib

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray


def _rgb(i: int):
    h = (zlib.crc32(str(i).encode()) % 360) / 360
    return colorsys.hsv_to_rgb(h, 0.55, 0.95)


def _marker(ns, mid, mtype, frame, stamp, rgba, scale):
    m = Marker()
    m.header.frame_id, m.header.stamp = frame, stamp
    m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
    m.pose.orientation.w = 1.0
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    m.scale.x, m.scale.y, m.scale.z = scale
    return m


def scene_graph_markers(graph: dict, frame: str, stamp, show_near: bool = False) -> MarkerArray:
    arr = MarkerArray()
    clear = Marker()
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)
    for r in graph["rooms"]:
        rgb = _rgb(r["id"])
        entered = r.get("visited") is not False
        line = _marker("rooms", r["id"], Marker.LINE_STRIP, frame, stamp, (*rgb, 1.0 if entered else 0.5),
                       (0.12 if entered else 0.05, 0.0, 0.0))
        line.points = [Point(x=float(x), y=float(y), z=0.05) for x, y in r["polygon"]]
        if line.points:
            line.points.append(line.points[0])
        arr.markers.append(line)
        txt = _marker("room_names", r["id"], Marker.TEXT_VIEW_FACING, frame, stamp, (1.0, 1.0, 1.0, 1.0),
                      (0.0, 0.0, 0.7))
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = *map(float, r["centroid"]), 3.0
        txt.text = f"{r['id']} {r['name']}" + ("" if entered else " (not entered)")
        arr.markers.append(txt)
    for i, c in enumerate(graph.get("connections", [])):
        door = c["kind"] == "door"
        s = _marker("connections", i, Marker.SPHERE, frame, stamp,
                    (0.9, 0.1, 0.1, 0.9) if door else (1.0, 0.6, 0.0, 0.9), (0.4, 0.4, 0.4))
        s.pose.position.x, s.pose.position.y, s.pose.position.z = float(c["position"][0]), float(c["position"][1]), 0.2
        arr.markers.append(s)
    cent = {o["id"]: o["centroid"] for o in graph.get("objects", [])}
    on = _marker("on", 0, Marker.LINE_LIST, frame, stamp, (0.2, 1.0, 0.3, 1.0), (0.04, 0.0, 0.0))
    near = _marker("near", 0, Marker.LINE_LIST, frame, stamp, (0.7, 0.7, 0.7, 0.6), (0.015, 0.0, 0.0))
    for rel in graph.get("relations", []):
        a, b = cent.get(rel["subject"]), cent.get(rel["object"])
        if a is None or b is None:
            continue
        target = on if rel["relation"] == "on" else near
        if target is near and not show_near:
            continue
        target.points += [Point(x=float(a[0]), y=float(a[1]), z=float(a[2])),
                          Point(x=float(b[0]), y=float(b[1]), z=float(b[2]))]
    for m in (on, near):
        if m.points:
            arr.markers.append(m)
    return arr

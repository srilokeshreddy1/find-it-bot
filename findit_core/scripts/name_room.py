"""Correct a room's name by hand (the person knows the building better than the VLM).

    python findit_core/scripts/name_room.py data/scene_graph/scene_graph.json 4 "open office"

The correction is stored by position in <scene graph folder>/room_names.json, so it is applied again
after a rebuild or new captions (caption_rooms.py applies it last), even if the room ids change.
"""

from __future__ import annotations

import argparse
import json
import os

from findit_core.scene_graph.graph import apply_name_overrides


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("room", type=int, help="room id as shown in RViz / the picture")
    ap.add_argument("name")
    a = ap.parse_args()
    graph = json.load(open(a.scene_graph))
    room = next((r for r in graph["rooms"] if r["id"] == a.room), None)
    if room is None:
        raise SystemExit(f"no room {a.room}; rooms: {[r['id'] for r in graph['rooms']]}")
    path = os.path.join(os.path.dirname(a.scene_graph), "room_names.json")
    overrides = json.load(open(path)) if os.path.exists(path) else []
    # a point inside the room: the cell nearest its centroid that is inside the outline
    xy = room["centroid"]
    overrides = [o for o in overrides if not _inside(room, o["xy"])] + [{"xy": xy, "name": a.name}]
    json.dump(overrides, open(path, "w"), indent=1)
    old = room["name"]
    apply_name_overrides(graph, overrides)
    json.dump(graph, open(a.scene_graph, "w"), indent=1)
    print(f"room {a.room}: {old} -> {a.name} (saved in {path}, {len(overrides)} corrections)")


def _inside(room, xy):
    import cv2
    import numpy as np
    return cv2.pointPolygonTest(np.asarray(room["polygon"], np.float32), tuple(map(float, xy)), False) >= 0


if __name__ == "__main__":
    main()

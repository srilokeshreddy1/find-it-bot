"""Room segmentation and relations on small synthetic maps."""

import numpy as np

from findit_core.scene_graph import Grid, build_scene_graph, relations, segment_rooms

RES = 0.05


def _grid(w_m, h_m):
    g = np.full((int(h_m / RES), int(w_m / RES)), 0, np.int8)
    g[:2, :], g[-2:, :], g[:, :2], g[:, -2:] = 100, 100, 100, 100
    return g


def _wall_x(g, x_m, gaps=()):
    """Vertical wall at x with openings [(y0, y1), ...] in metres."""
    c = int(x_m / RES)
    g[:, c:c + 3] = 100
    for y0, y1 in gaps:
        g[int(y0 / RES):int(y1 / RES), c:c + 3] = 0


def test_two_rooms_split_at_a_door():
    g = _grid(16, 8)
    _wall_x(g, 8, gaps=[(4.0, 4.9)])                 # 0.9 m door
    seg = segment_rooms(Grid(g, np.zeros(2), RES))
    assert len(seg.rooms) == 2
    assert all(55 < r["area_m2"] < 65 for r in seg.rooms.values())
    (b,) = seg.borders
    assert 0.7 <= b.width_m <= 1.1 and abs(b.centre[0] - 8.07) < 0.3 and 3.9 < b.centre[1] < 5.0


def test_wide_opening_is_one_room():
    g = _grid(16, 8)
    _wall_x(g, 8, gaps=[(1.0, 3.5), (5.0, 7.5)])     # furniture row with 2.5 m gaps: open plan
    seg = segment_rooms(Grid(g, np.zeros(2), RES))
    assert len(seg.rooms) == 1


def test_detected_door_keeps_a_wide_doorway():
    g = _grid(16, 8)
    _wall_x(g, 8, gaps=[(3.0, 5.0)])                 # 2 m glass double door
    grid = Grid(g, np.zeros(2), RES)
    assert len(segment_rooms(grid).rooms) == 1
    assert len(segment_rooms(grid, doors_xy=[(8.05, 4.0)]).rooms) == 2


def test_closet_is_kept_or_merged_not_lost():
    g = _grid(10, 6)
    _wall_x(g, 9, gaps=[(2.5, 3.3)])                 # 0.9 x 6 m strip behind a door: below min_room_m2? no, 5.4 m2
    seg = segment_rooms(Grid(g, np.zeros(2), RES))
    labelled = (seg.labels > 0).sum()
    assert labelled >= ((g == 0).sum() * 0.99)


def _o(i, label, lo, hi, room=1):
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    return {"id": i, "label": label, "kind": "object", "centroid": c, "bbox_min": lo, "bbox_max": hi, "room": room}


def test_on_and_near():
    desk = _o(1, "desk", [0, 0, 0], [1.6, 0.8, 0.75])
    monitor = _o(2, "computer monitor", [0.5, 0.2, 0.78], [1.1, 0.4, 1.2])
    chair = _o(3, "chair", [0.5, 1.0, 0], [1.1, 1.6, 1.0])
    far = _o(4, "plant", [5, 5, 0], [5.5, 5.5, 1])
    other_room = _o(5, "chair", [1.7, 0, 0], [2.2, 0.5, 1.0], room=2)
    rel = relations([desk, monitor, chair, far, other_room])
    assert {"subject": 2, "relation": "on", "object": 1} in rel
    near = {(r["subject"], r["object"]) for r in rel if r["relation"] == "near"}
    assert (1, 3) in near and (2, 1) not in near and (1, 2) not in near
    assert not any(4 in p or 5 in p for p in near)


def test_build_scene_graph():
    g = _grid(16, 8)
    _wall_x(g, 8, gaps=[(4.0, 4.9)])
    objs = {"objects": [
        _o(1, "sofa", [1, 1, 0], [3, 2, 0.8]), _o(2, "television", [1.5, 6, 0.8], [2.5, 6.2, 1.5]),
        _o(3, "desk", [10, 1, 0], [11.6, 1.8, 0.75]), _o(4, "computer monitor", [10.5, 1.2, 0.78], [11, 1.4, 1.2]),
        _o(5, "desk", [10, 3, 0], [11.6, 3.8, 0.75]), _o(6, "desk", [12, 1, 0], [13.6, 1.8, 0.75]),
        {**_o(7, "door", [7.9, 4.0, 0], [8.2, 4.9, 2.0]), "kind": "structure"}]}
    graph, seg = build_scene_graph(Grid(g, np.zeros(2), RES), objs)
    rooms = {r["name"]: r for r in graph["rooms"]}
    assert set(rooms) == {"lounge", "open office"}
    assert set(rooms["open office"]["objects"]) == {3, 4, 5, 6}
    (c,) = graph["connections"]
    assert c["kind"] == "door" and c["door_objects"] == [7]
    assert graph["stats"]["objects_without_room"] == 0


def test_corridor_and_not_entered():
    g = _grid(20, 8)
    _wall_x(g, 6, gaps=[(3.5, 4.4)])
    g[int(2.5 / RES):int(2.6 / RES), int(6 / RES):] = 100     # corridor 6..20 x 0..2.5 below a wall
    g[int(2.5 / RES):int(2.6 / RES), int(12 / RES):int(13 / RES)] = 0
    graph, _ = build_scene_graph(Grid(g, np.zeros(2), RES), {"objects": []}, robot_xy=[(3, 4), (10, 1.2)])
    by_name = {r["name"]: r for r in graph["rooms"]}
    assert "corridor" in by_name and by_name["corridor"]["visited"] is True
    assert any(r["visited"] is False for r in graph["rooms"])

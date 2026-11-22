"""Query resolution (matcher + LLM answer checking) and approach poses."""

import math

import numpy as np

from findit_core.exploration.goals import approach_poses, room_pose
from findit_core.reasoning import match, resolve, validate
from findit_core.scene_graph import Grid


def _o(i, label, c, room, size=(0.5, 0.5, 0.8)):
    lo = [c[0] - size[0] / 2, c[1] - size[1] / 2, c[2] - size[2] / 2]
    hi = [c[0] + size[0] / 2, c[1] + size[1] / 2, c[2] + size[2] / 2]
    return {"id": i, "label": label, "kind": "object", "room": room, "centroid": list(c),
            "bbox_min": lo, "bbox_max": hi, "n_views": 10, "best_score": 0.8}


GRAPH = {
    "rooms": [{"id": 1, "name": "open office", "visited": True, "area_m2": 50, "objects": [1, 2, 3, 4]},
              {"id": 2, "name": "lounge", "visited": True, "area_m2": 30, "objects": [5, 6]},
              {"id": 3, "name": "meeting room", "visited": True, "area_m2": 20, "objects": []}],
    "objects": [_o(1, "desk", (1, 1, 0.4), 1, (1.6, 0.8, 0.75)), _o(2, "television", (1, 1, 1.0), 1),
                _o(3, "chair", (1, 2, 0.4), 1), _o(4, "television", (5, 5, 1.0), 1),
                _o(5, "sofa", (10, 1, 0.4), 2), _o(6, "potted plant", (11, 1, 0.5), 2),
                {"id": 9, "label": "door", "kind": "structure", "room": 1, "centroid": [0, 0, 1]}],
    "relations": [{"subject": 2, "relation": "on", "object": 1},
                  {"subject": 1, "relation": "near", "object": 3}],
}


def test_tiers_without_llm():
    assert match("find a couch", GRAPH)["object_ids"] == [5]
    g = match("the monitor on the desk", GRAPH)
    assert g["type"] == "object" and g["object_ids"] == [2]
    assert match("the plant in the lounge", GRAPH)["object_ids"] == [6]
    assert match("the chair next to the desk", GRAPH)["object_ids"] == [3]
    g = match("where would people have a meeting?", GRAPH)
    assert g["type"] == "room" and g["room_ids"] == [3]
    g = match("find a coffee mug", GRAPH)
    assert g["type"] == "search" and g["target"] == "coffee mug" and g["room_ids"]


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def ask(self, images, prompt, max_new_tokens=0):
        return self.text


def test_llm_answer_is_checked():
    ok = resolve("the screen on the desk", GRAPH,
                 FakeLLM('{"type": "object", "object_ids": ["#2", 77], "room_ids": [], "target": "screen"}'))
    assert ok["source"] == "llm" and ok["object_ids"] == [2]            # 77 does not exist
    bad = resolve("find a sofa", GRAPH, FakeLLM('{"type": "object", "object_ids": [3]}'))
    assert bad["source"] == "matcher" and bad["object_ids"] == [5]      # LLM picked a chair
    junk = resolve("find a sofa", GRAPH, FakeLLM("I think the sofa is in the lounge."))
    assert junk["source"] == "matcher"
    s = resolve("find a coffee mug", GRAPH,
                FakeLLM('{"type": "search", "object_ids": [], "room_ids": ["R2", 1], "target": "mug"}'))
    assert s["type"] == "search" and s["room_ids"] == [2, 1]
    assert validate({"type": "room", "room_ids": [99]}, GRAPH) is None


def test_approach_pose_and_room_pose():
    g = np.full((200, 200), 0, np.int8)                 # 10 x 10 m, all free, walls around
    g[:3, :], g[-3:, :], g[:, :3], g[:, -3:] = 100, 100, 100, 100
    grid = Grid(g, np.zeros(2), 0.05)
    obj = _o(1, "sofa", (5, 5, 0.4), 1, (2.0, 0.9, 0.8))
    g[int(4.55 / 0.05):int(5.45 / 0.05), int(4 / 0.05):int(6 / 0.05)] = 100   # the sofa is an obstacle
    poses = approach_poses(Grid(g, np.zeros(2), 0.05), obj, robot_xy=(5, 1))
    assert poses
    x, y, yaw = poses[0]
    assert y < 4.55 and 0.6 <= 4.55 - y <= 1.6                       # in front of it, on the robot's side
    assert abs(math.atan2(5 - y, 5 - x) - yaw) < 1e-6
    room = {"polygon": [[0.5, 0.5], [9.5, 0.5], [9.5, 3.5], [0.5, 3.5]], "centroid": [5, 2]}
    rx, ry, _ = room_pose(grid, room)
    assert 0.5 < ry < 3.5


def test_llm_fixes_from_the_first_live_test():
    # "the screen on the desk": LLM says target "desk" -> target stays "screen", only screens on desks
    g = resolve("the monitor on the desk", GRAPH,
                FakeLLM('{"type": "object", "object_ids": [4, 2], "room_ids": [1], "target": "desk"}'))
    assert g["target"] == "screen" and g["object_ids"] == [2]
    # meeting: the LLM picks another room -> the room named "meeting room" comes first
    g = resolve("where would people have a meeting?", GRAPH,
                FakeLLM('{"type": "room", "object_ids": [], "room_ids": [2], "target": "conference table"}'))
    assert g["room_ids"][0] == 3 and g["type"] == "room"
    # an object goal always carries rooms to search if the candidates fail on arrival
    g = resolve("find a couch", GRAPH, FakeLLM('{"type": "object", "object_ids": [5], "room_ids": [2]}'))
    assert g["search_rooms"][0] == 2


def test_room_viewpoints_spread_over_the_room():
    from findit_core.exploration.goals import room_viewpoints
    g = np.full((200, 400), 0, np.int8)                 # 20 x 10 m room
    g[:3, :], g[-3:, :], g[:, :3], g[:, -3:] = 100, 100, 100, 100
    room = {"polygon": [[0, 0], [20, 0], [20, 10], [0, 10]], "centroid": [10, 5]}
    pts = room_viewpoints(Grid(g, np.zeros(2), 0.05), room, max_points=4)
    assert len(pts) == 4
    xs = sorted(p[0] for p in pts)
    assert xs[-1] - xs[0] > 8                           # spread along the room, not all in the middle


def test_cup_behind_a_counter_is_seen_from_the_open_side():
    from findit_core.exploration.goals import Occlusion, approach_poses, visible_from
    g = np.full((200, 200), 0, np.int8)                 # 10 x 10 m
    g[:3, :], g[-3:, :], g[:, :3], g[:, -3:] = 100, 100, 100, 100
    # U-shaped counter (LiDAR outline): front panel along y = 4 (x 3..7), sides x = 3 and x = 7 up to y = 6,
    # open at the back (y = 6)
    g[80:82, 60:140] = 100
    g[80:120, 60:62] = 100
    g[80:120, 138:140] = 100
    grid = Grid(g, np.zeros(2), 0.05)
    counter = {"id": 1, "label": "desk", "kind": "object", "centroid": [5, 5, 0.55],
               "bbox_min": [3, 4, 0.0], "bbox_max": [7, 6, 1.15]}
    cup = {"id": 2, "label": "cup", "kind": "object", "centroid": [5, 4.5, 0.8],
           "bbox_min": [4.95, 4.45, 0.75], "bbox_max": [5.05, 4.55, 0.85]}
    occ = Occlusion(grid, [counter, cup])
    assert visible_from(occ, (5, 3.0, math.pi / 2), cup) == []           # in front of the panel: blocked
    assert "mast" in visible_from(occ, (5, 5.6, -math.pi / 2), cup)     # inside, behind the counter: seen
    poses = approach_poses(grid, cup, robot_xy=(5, 1), occ=occ, with_views=True, standoff=(0.6, 1.5))
    (x, y, _), views = poses[0]
    assert views and y > 4.1                                             # the first choice sees the cup


def test_closed_room_is_not_reachable():
    from findit_core.exploration.goals import approach_poses, clearance_map, reachable_mask
    g = np.full((200, 200), 0, np.int8)
    g[:3, :], g[-3:, :], g[:, :3], g[:, -3:] = 100, 100, 100, 100
    g[:, 100:103] = 100                                  # a wall with no door: right half is closed
    grid = Grid(g, np.zeros(2), 0.05)
    clear = clearance_map(grid)
    reach = reachable_mask(grid, (2, 5), clear=clear)
    vase = _o(1, "vase", (8, 5, 0.9), None, (0.2, 0.2, 0.3))
    assert approach_poses(grid, vase, robot_xy=(2, 5), clear=clear, reach=reach) == []
    assert approach_poses(grid, vase, robot_xy=(2, 5), clear=clear)                       # without the check: spots

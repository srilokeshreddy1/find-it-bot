"""Unit tests for the pure-torch navigation core (run: python -m pytest tests/test_nav_core.py)."""

import math
import sys
from pathlib import Path

import torch

# import the module directly so the test doesn't need Isaac Lab installed
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "findit_policy" / "tasks" / "navigation_direct"))
import nav_core as nc  # noqa: E402

P = nc.NavParams()


def test_raycast_hits_circle_ahead():
    pos = torch.tensor([[0.0, 0.0]])
    yaw = torch.tensor([0.0])
    obs_xy = torch.tensor([[[2.0, 0.0]]])
    obs_r = torch.tensor([[0.5]])
    p = nc.NavParams(num_obstacles=1, arena_half=50.0)
    r = nc.raycast(pos, yaw, obs_xy, obs_r, p)
    assert abs(r[0, 0].item() - 1.5) < 1e-4            # ray 0 (ahead) hits surface at 1.5 m
    assert r[0, p.num_rays // 2].item() == p.ray_max   # ray behind sees nothing


def test_raycast_respects_yaw_and_walls():
    pos = torch.tensor([[0.0, 0.0]])
    obs_xy = torch.full((1, 1, 2), nc.FAR)
    obs_r = torch.zeros(1, 1)
    p = nc.NavParams(arena_half=3.0, ray_max=10.0)
    r = nc.raycast(pos, torch.tensor([math.pi / 2]), obs_xy, obs_r, p)
    assert abs(r[0, 0].item() - 3.0) < 1e-4            # facing +y: wall at y=3
    diag = p.num_rays // 8                             # 45 degrees
    assert abs(r[0, diag].item() - 3.0 * math.sqrt(2)) < 1e-3


def test_clearance_and_collision():
    pos = torch.tensor([[0.0, 0.0], [5.8, 0.0]])
    obs_xy = torch.tensor([[[0.7, 0.0]], [[nc.FAR, nc.FAR]]])
    obs_r = torch.tensor([[0.2], [0.0]])
    c = nc.clearance(pos, obs_xy, obs_r, P)
    assert abs(c[0].item() - 0.1) < 1e-5               # 0.7 - 0.2 - 0.4
    assert c[1].item() < 0                             # 0.2 m from wall < robot radius


def test_unicycle_respects_acceleration_limits():
    pos, yaw = torch.zeros(1, 2), torch.zeros(1)
    v, w = torch.zeros(1), torch.zeros(1)
    pos, yaw, v, w = nc.step_unicycle(pos, yaw, v, w, torch.tensor([1.0]), torch.tensor([1.5]), P)
    assert abs(v.item() - P.v_acc * P.dt) < 1e-6
    assert abs(w.item() - P.w_acc * P.dt) < 1e-6
    for _ in range(200):
        pos, yaw, v, w = nc.step_unicycle(pos, yaw, v, w, torch.tensor([1.0]), torch.tensor([0.0]), P)
    assert abs(v.item() - 1.0) < 1e-5 and abs(w.item()) < 1e-5


def test_action_mapping_covers_limits():
    v, w = nc.action_to_command(torch.tensor([[-1.0, -1.0], [1.0, 1.0], [5.0, 0.0]]), P)
    assert torch.allclose(v, torch.tensor([P.v_limits[0], P.v_limits[1], P.v_limits[1]]))
    assert torch.allclose(w, torch.tensor([-P.w_limit, P.w_limit, 0.0]))


def test_sampled_episodes_are_valid():
    g = torch.Generator().manual_seed(0)
    ep = nc.sample_episodes(2000, P, generator=g)
    d = (ep["goal"] - ep["start"]).norm(dim=-1)
    assert (d >= P.goal_dist[0] - 1e-4).float().mean() > 0.99
    assert (ep["goal"].abs() <= P.arena_half).all()
    # robot starts collision-free and the goal is not inside an obstacle
    assert (nc.clearance(ep["start"], ep["obs_xy"], ep["obs_r"], P) > 0).all()
    assert (nc.clearance(ep["goal"], ep["obs_xy"], ep["obs_r"], P) > 0).all()
    # some envs have obstacles on the path
    assert (ep["obs_r"] > 0).any(dim=-1).float().mean() > 0.5


def test_observation_shape():
    n = 4
    ep = nc.sample_episodes(n, P)
    rays = nc.raycast(ep["start"], ep["yaw"], ep["obs_xy"], ep["obs_r"], P)
    obs = nc.observe(ep["start"], ep["yaw"], torch.zeros(n), torch.zeros(n), ep["goal"], torch.zeros(n, 2), rays, P)
    assert obs.shape == (n, nc.OBS_DIM_BASE + P.num_rays)
    assert torch.isfinite(obs).all()


# ------------------------------------------------------------------ Day 7: walls, body, depth
def test_raycast_hits_wall_segment_and_passes_doorway():
    p = nc.NavParams(arena_half=50.0, ray_max=10.0, num_rays=4)
    pos, yaw = torch.zeros(1, 2), torch.zeros(1)
    none = torch.full((1, 1, 2), nc.FAR), torch.zeros(1, 1)
    # wall at x = 2 from y = 0.5 to 5 and from y = -0.5 to -5: a 1 m doorway on the x axis
    walls = torch.tensor([[[2.0, 0.5, 2.0, 5.0], [2.0, -0.5, 2.0, -5.0]]])
    r = nc.raycast(pos, yaw, *none, p, walls)
    assert r[0, 0].item() == p.ray_max                 # straight through the doorway
    r = nc.raycast(torch.tensor([[0.0, 1.0]]), yaw, *none, p, walls)
    assert abs(r[0, 0].item() - 2.0) < 1e-4            # 1 m to the side: the wall


def test_body_clearance_counts_the_rear():
    p = nc.NavParams(arena_half=50.0)
    none = torch.full((1, 1, 2), nc.FAR), torch.zeros(1, 1)
    wall_behind = torch.tensor([[[-0.8, -5.0, -0.8, 5.0]]])   # 0.8 m behind the rotation point
    c = nc.body_clearance(torch.zeros(1, 2), torch.zeros(1), *none, p, wall_behind)
    assert abs(c.item() - (0.8 - 0.44 - 0.30)) < 1e-5        # the rear disc is 0.06 m from it
    c = nc.body_clearance(torch.zeros(1, 2), torch.tensor([math.pi]), *none, p, wall_behind)
    assert c.item() > 0.4                                     # turned around: the rear points away


def test_door_walls_are_sampled_between_start_and_goal():
    p = nc.NavParams(p_door=1.0)
    g = torch.Generator().manual_seed(0)
    ep = nc.sample_episodes(256, p, generator=g)
    has = ep["walls"][:, 0, 0] < nc.FAR / 2
    assert has.float().mean() > 0.3                           # long enough episodes get a wall
    # start and goal on opposite sides of the wall line
    w = ep["walls"][has, 0]
    a, b = w[:, :2], w[:, 2:]
    side = lambda q: torch.sign((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[:, 0] - a[:, 0]))
    assert (side(ep["start"][has]) != side(ep["goal"][has])).all()
    # nobody starts in a collision
    c = nc.body_clearance(ep["start"], ep["yaw"], ep["obs_xy"], ep["obs_r"], p, ep["walls"])
    assert (c > 0).all()


def test_depth_columns_left_to_right():
    p = nc.NavParams(arena_half=50.0)
    obs_xy = torch.tensor([[[3.0, 1.5]]])                     # an obstacle ahead-left
    obs_r = torch.tensor([[0.5]])
    d = nc.depth_columns(torch.zeros(1, 2), torch.zeros(1), obs_xy, obs_r, p)
    assert d.shape == (1, p.depth_cols)
    left, right = d[0, : p.depth_cols // 2], d[0, p.depth_cols // 2:]
    assert left.min() < 3.5 and (right == p.depth_max).all()
    obs = nc.observe_student(torch.zeros(1, 2), torch.zeros(1), torch.zeros(1), torch.zeros(1),
                             torch.tensor([[4.0, 0.0]]), torch.zeros(1, 2), d, d, p)
    assert obs.shape[1] == nc.STUDENT_OBS_DIM

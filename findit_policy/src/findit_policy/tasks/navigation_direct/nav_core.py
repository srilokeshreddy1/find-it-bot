"""Pure-PyTorch core of the point-goal navigation task (no Isaac Lab imports).

The teacher policy is trained on a kinematic model of Nova Carter:
  - a disc of radius 0.4 m (same footprint radius as Nav2 uses),
  - commands (v, w) like /cmd_vel, followed with acceleration limits,
  - circular obstacles inside a square arena with walls,
  - a 32-ray 360-degree range scan (privileged, exact) and the goal position.

Everything is batched over N environments and runs on the GPU. Kept free of
Isaac Lab so it can be unit tested on its own (tests/test_nav_core.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

FAR = 1.0e3  # where inactive obstacles are parked


@dataclass
class NavParams:
    arena_half: float = 6.0              # arena is [-6, 6] x [-6, 6] m
    robot_radius: float = 0.4
    num_obstacles: int = 8
    obstacle_radius: tuple[float, float] = (0.2, 0.6)
    obstacles_on_path: int = 3           # obstacles placed near the start-goal line
    goal_dist: tuple[float, float] = (2.0, 8.0)
    goal_tolerance: float = 0.35
    clearance_spawn: float = 0.4         # free space kept around start and goal
    v_limits: tuple[float, float] = (-0.3, 1.0)   # m/s
    w_limit: float = 1.5                 # rad/s
    v_acc: float = 1.5                   # m/s^2
    w_acc: float = 4.0                   # rad/s^2
    num_rays: int = 32
    ray_max: float = 5.0
    dt: float = 0.05                     # policy step (20 Hz)


# --------------------------------------------------------------------------- sampling
def sample_episodes(n: int, p: NavParams, device: torch.device | str = "cpu", generator=None) -> dict:
    """Random start pose, goal and obstacles for n environments."""

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    margin = p.robot_radius + 0.3
    lo, hi = -p.arena_half + margin, p.arena_half - margin
    start = lo + (hi - lo) * rand(n, 2)
    yaw = (rand(n) * 2 - 1) * math.pi

    # goal: rejection-sample a direction/distance that stays in the arena
    goal = start.clone()
    ok = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(16):
        d = p.goal_dist[0] + (p.goal_dist[1] - p.goal_dist[0]) * rand(n)
        a = (rand(n) * 2 - 1) * math.pi
        cand = start + torch.stack([d * torch.cos(a), d * torch.sin(a)], dim=-1)
        inside = (cand > lo).all(-1) & (cand < hi).all(-1)
        take = inside & ~ok
        goal[take] = cand[take]
        ok |= inside
    # fallback for the rare env with no valid sample: clamp into the arena
    goal[~ok] = (start[~ok] + torch.tensor([p.goal_dist[0], 0.0], device=device)).clamp(lo, hi)

    # obstacles: some near the straight line (forces avoidance), rest anywhere
    k, kp = p.num_obstacles, min(p.obstacles_on_path, p.num_obstacles)
    r = p.obstacle_radius[0] + (p.obstacle_radius[1] - p.obstacle_radius[0]) * rand(n, k)
    xy = -p.arena_half + 2 * p.arena_half * rand(n, k, 2)
    if kp > 0:
        t = 0.3 + 0.4 * rand(n, kp, 1)
        seg = goal - start
        normal = torch.stack([-seg[:, 1], seg[:, 0]], -1) / seg.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        lateral = (rand(n, kp, 1) * 2 - 1) * 0.6
        xy[:, :kp] = start[:, None] + t * seg[:, None] + lateral * normal[:, None]

    # random number of active obstacles per env (0..k): variety / easy cases
    n_active = torch.randint(0, k + 1, (n, 1), device=device, generator=generator)
    active = torch.arange(k, device=device)[None] < n_active

    # remove obstacles overlapping the start or goal clearance
    need = r + p.robot_radius + p.clearance_spawn
    active &= (xy - start[:, None]).norm(dim=-1) > need
    active &= (xy - goal[:, None]).norm(dim=-1) > need
    xy[~active] = FAR
    r = torch.where(active, r, torch.zeros_like(r))
    return {"start": start, "yaw": yaw, "goal": goal, "obs_xy": xy, "obs_r": r}


# --------------------------------------------------------------------------- geometry
def raycast(pos: torch.Tensor, yaw: torch.Tensor, obs_xy: torch.Tensor, obs_r: torch.Tensor,
            p: NavParams) -> torch.Tensor:
    """Range to the nearest obstacle surface or wall along num_rays directions.

    pos (N,2), yaw (N,), obs_xy (N,K,2), obs_r (N,K) -> (N,R), clipped to ray_max.
    Ray i points at angle yaw + 2*pi*i/R (ray 0 = straight ahead).
    """
    rays = torch.arange(p.num_rays, device=pos.device) * (2 * math.pi / p.num_rays)
    ang = yaw[:, None] + rays[None]                                 # (N,R)
    d = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)        # (N,R,2)

    # circles: |o + t d - c| = r  ->  t = proj - sqrt(r^2 - perp^2)
    oc = obs_xy[:, None] - pos[:, None, None]                        # (N,1,K,2)
    proj = (oc * d[:, :, None]).sum(-1)                              # (N,R,K)
    perp2 = (oc * oc).sum(-1) - proj ** 2                            # (N,R,K)
    r2 = (obs_r ** 2)[:, None]                                       # (N,1,K)
    hit = (perp2 <= r2) & (proj > 0)
    t = proj - torch.sqrt((r2 - perp2).clamp_min(0.0))
    t = torch.where(hit, t.clamp_min(0.0), torch.full_like(t, p.ray_max))
    t_circ = t.min(dim=-1).values                                    # (N,R)

    # walls of the square arena
    L = p.arena_half
    eps = 1e-9
    dx, dy = d[..., 0], d[..., 1]
    px, py = pos[:, None, 0], pos[:, None, 1]
    tx = torch.where(dx > 0, (L - px) / dx.clamp_min(eps), (-L - px) / dx.clamp_max(-eps))
    ty = torch.where(dy > 0, (L - py) / dy.clamp_min(eps), (-L - py) / dy.clamp_max(-eps))
    t_wall = torch.minimum(tx, ty).clamp_min(0.0)

    return torch.minimum(t_circ, t_wall).clamp_max(p.ray_max)


def clearance(pos: torch.Tensor, obs_xy: torch.Tensor, obs_r: torch.Tensor, p: NavParams) -> torch.Tensor:
    """Distance from the robot's edge to the nearest obstacle or wall (negative = collision)."""
    c_obs = ((obs_xy - pos[:, None]).norm(dim=-1) - obs_r).min(dim=-1).values
    c_wall = (p.arena_half - pos.abs()).min(dim=-1).values
    return torch.minimum(c_obs, c_wall) - p.robot_radius


# --------------------------------------------------------------------------- dynamics
def action_to_command(action: torch.Tensor, p: NavParams) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy output in [-1, 1]^2 -> (v, w) command."""
    a = action.clamp(-1.0, 1.0)
    v_lo, v_hi = p.v_limits
    v = v_lo + (a[:, 0] + 1.0) * 0.5 * (v_hi - v_lo)
    w = a[:, 1] * p.w_limit
    return v, w


def step_unicycle(pos, yaw, v, w, cmd_v, cmd_w, p: NavParams, lag: torch.Tensor | None = None):
    """Follow (cmd_v, cmd_w) with acceleration limits, then integrate the pose.

    lag in [0, 1): optional per-env response lag (domain randomization).
    """
    dv = (cmd_v - v).clamp(-p.v_acc * p.dt, p.v_acc * p.dt)
    dw = (cmd_w - w).clamp(-p.w_acc * p.dt, p.w_acc * p.dt)
    if lag is not None:
        dv, dw = dv * (1.0 - lag), dw * (1.0 - lag)
    v = v + dv
    w = w + dw
    yaw_mid = yaw + 0.5 * w * p.dt
    pos = pos + torch.stack([v * torch.cos(yaw_mid), v * torch.sin(yaw_mid)], dim=-1) * p.dt
    yaw = torch.atan2(torch.sin(yaw + w * p.dt), torch.cos(yaw + w * p.dt))
    return pos, yaw, v, w


# --------------------------------------------------------------------------- observation
def goal_in_robot_frame(pos, yaw, goal):
    rel = goal - pos
    c, s = torch.cos(yaw), torch.sin(yaw)
    x = c * rel[:, 0] + s * rel[:, 1]
    y = -s * rel[:, 0] + c * rel[:, 1]
    return x, y


OBS_DIM_BASE = 9  # goal x, y, dist, cos(bearing), sin(bearing), v, w, last action (2)


def observe(pos, yaw, v, w, goal, last_action, rays, p: NavParams) -> torch.Tensor:
    gx, gy = goal_in_robot_frame(pos, yaw, goal)
    dist = torch.sqrt(gx ** 2 + gy ** 2)
    bearing = torch.atan2(gy, gx)
    scale = p.goal_dist[1]
    return torch.cat([
        torch.stack([
            (gx / scale).clamp(-1.5, 1.5),
            (gy / scale).clamp(-1.5, 1.5),
            (dist / scale).clamp(0.0, 1.5),
            torch.cos(bearing),
            torch.sin(bearing),
            v / p.v_limits[1],
            w / p.w_limit,
        ], dim=-1),
        last_action,
        rays / p.ray_max,
    ], dim=-1)

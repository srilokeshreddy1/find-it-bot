"""Pure-PyTorch core of the point-goal navigation task (no Isaac Lab imports).

The teacher policy is trained on a kinematic model of Nova Carter:
  - its body as 3 discs (r 0.30 m) along the chassis: the rotation point is 0.14 m behind the front and
    0.585 m ahead of the rear, so a single disc around it either misses the rear or blocks every doorway
  - commands (v, w) like /cmd_vel, followed with acceleration limits,
  - circular obstacles and (Day 7) a wall across the arena with a doorway, inside a square arena,
  - a 32-ray 360-degree range scan (privileged, exact: the 3D LiDAR in Isaac) and the goal position.
The depth student (Day 7) sees only 64 depth columns of the front camera (90 deg, noisy).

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
    # body: discs along the chassis (x in the robot frame, metres); Nova Carter is 0.725 x 0.52 m
    body_x: tuple[float, ...] = (0.0, -0.22, -0.44)
    body_r: float = 0.30
    # a wall across the start-goal line with one doorway (Day 7: the Day 2 task was too easy)
    p_door: float = 0.0
    door_width: tuple[float, float] = (0.9, 1.6)
    # front depth camera (student): 64 columns over 90 deg, max 6 m, 0.1 m ahead of the rotation point
    depth_cols: int = 64
    depth_hfov: float = math.radians(90.0)
    depth_max: float = 6.0
    depth_x: float = 0.10


# --------------------------------------------------------------------------- sampling
def sample_episodes(n: int, p: NavParams, device: torch.device | str = "cpu", generator=None) -> dict:
    """Random start pose, goal and obstacles for n environments."""

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    reach = max(p.robot_radius, max(abs(x) for x in p.body_x) + p.body_r)   # rear of the body: 0.74 m
    margin = reach + 0.1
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
    need = r + reach + p.clearance_spawn
    active &= (xy - start[:, None]).norm(dim=-1) > need
    active &= (xy - goal[:, None]).norm(dim=-1) > need
    xy[~active] = FAR
    r = torch.where(active, r, torch.zeros_like(r))
    walls = sample_door_walls(start, goal, p, device, generator)
    return {"start": start, "yaw": yaw, "goal": goal, "obs_xy": xy, "obs_r": r, "walls": walls}


def sample_door_walls(start, goal, p: NavParams, device="cpu", generator=None) -> torch.Tensor:
    """(n, 2, 4) wall segments [x0, y0, x1, y1]: with probability p_door a wall across the arena,
    perpendicular to the start-goal line between them, split by one doorway; FAR otherwise."""
    n = start.shape[0]

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    walls = torch.full((n, 2, 4), FAR, device=device)
    if p.p_door <= 0:
        return walls
    seg = goal - start
    L = seg.norm(dim=-1).clamp_min(1e-6)
    u = seg / L[:, None]                                       # along the line
    nrm = torch.stack([-u[:, 1], u[:, 0]], -1)                 # across it
    t = (0.35 + 0.3 * rand(n)) * L                             # wall position along the line
    centre = start + u * t[:, None]
    gap = p.door_width[0] + (p.door_width[1] - p.door_width[0]) * rand(n)
    off = (rand(n) * 2 - 1) * 1.5                              # doorway not always on the straight line
    half_len = 2 * p.arena_half                                # reaches the arena walls
    a_end = centre + nrm * (off - gap / 2)[:, None]
    b_end = centre + nrm * (off + gap / 2)[:, None]
    walls[:, 0, :2], walls[:, 0, 2:] = a_end, centre + nrm * (-half_len)
    walls[:, 1, :2], walls[:, 1, 2:] = b_end, centre + nrm * half_len
    # only where start and goal are clear of the wall line (1 m) and the coin says so
    use = (rand(n) < p.p_door) & (t > 1.3) & (L - t > 1.0)      # the body reaches 0.74 m behind the start
    walls[~use] = FAR
    return walls


# --------------------------------------------------------------------------- geometry
def _cast(pos: torch.Tensor, ang: torch.Tensor, obs_xy, obs_r, walls, p: NavParams, ray_max: float) -> torch.Tensor:
    """Range along absolute angles ang (N,R) from pos (N,2) to circles, wall segments and the arena."""
    d = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)        # (N,R,2)

    # circles: |o + t d - c| = r  ->  t = proj - sqrt(r^2 - perp^2)
    oc = obs_xy[:, None] - pos[:, None, None]                        # (N,1,K,2)
    proj = (oc * d[:, :, None]).sum(-1)                              # (N,R,K)
    perp2 = (oc * oc).sum(-1) - proj ** 2                            # (N,R,K)
    r2 = (obs_r ** 2)[:, None]                                       # (N,1,K)
    hit = (perp2 <= r2) & (proj > 0)
    t = proj - torch.sqrt((r2 - perp2).clamp_min(0.0))
    t = torch.where(hit, t.clamp_min(0.0), torch.full_like(t, ray_max))
    t_hit = t.min(dim=-1).values                                     # (N,R)

    # wall segments a + s (b - a), s in [0, 1]: solve o + t d = a + s e
    if walls is not None and walls.shape[1] > 0:
        a, e = walls[:, None, :, :2], (walls[:, None, :, 2:] - walls[:, None, :, :2])   # (N,1,W,2)
        dd = d[:, :, None]                                            # (N,R,1,2)
        ao = a - pos[:, None, None]
        den = dd[..., 0] * e[..., 1] - dd[..., 1] * e[..., 0]         # cross(d, e)
        ok = den.abs() > 1e-9
        den = torch.where(ok, den, torch.ones_like(den))
        tt = (ao[..., 0] * e[..., 1] - ao[..., 1] * e[..., 0]) / den
        ss = (ao[..., 0] * dd[..., 1] - ao[..., 1] * dd[..., 0]) / den
        hitw = ok & (tt > 0) & (ss >= 0) & (ss <= 1)
        tw = torch.where(hitw, tt, torch.full_like(tt, ray_max)).min(dim=-1).values
        t_hit = torch.minimum(t_hit, tw)

    # walls of the square arena
    L = p.arena_half
    eps = 1e-9
    dx, dy = d[..., 0], d[..., 1]
    px, py = pos[:, None, 0], pos[:, None, 1]
    tx = torch.where(dx > 0, (L - px) / dx.clamp_min(eps), (-L - px) / dx.clamp_max(-eps))
    ty = torch.where(dy > 0, (L - py) / dy.clamp_min(eps), (-L - py) / dy.clamp_max(-eps))
    t_wall = torch.minimum(tx, ty).clamp_min(0.0)
    return torch.minimum(t_hit, t_wall).clamp_max(ray_max)


def raycast(pos: torch.Tensor, yaw: torch.Tensor, obs_xy: torch.Tensor, obs_r: torch.Tensor,
            p: NavParams, walls: torch.Tensor | None = None) -> torch.Tensor:
    """Range to the nearest obstacle surface or wall along num_rays directions.

    pos (N,2), yaw (N,), obs_xy (N,K,2), obs_r (N,K), walls (N,W,4) -> (N,R), clipped to ray_max.
    Ray i points at angle yaw + 2*pi*i/R (ray 0 = straight ahead).
    """
    rays = torch.arange(p.num_rays, device=pos.device) * (2 * math.pi / p.num_rays)
    return _cast(pos, yaw[:, None] + rays[None], obs_xy, obs_r, walls, p, p.ray_max)


def depth_columns(pos, yaw, obs_xy, obs_r, p: NavParams, walls=None, noise: float = 0.0,
                  dropout: float = 0.0, generator=None) -> torch.Tensor:
    """The student's view: range per column of the front depth camera (left to right, 90 deg), as the
    nearest obstacle in a height band of the depth image would give. Noise: relative std; dropout: share
    of columns that read max range (no return)."""
    cam = pos + torch.stack([torch.cos(yaw), torch.sin(yaw)], -1) * p.depth_x
    k = torch.arange(p.depth_cols, device=pos.device)
    rel = p.depth_hfov / 2 - (k + 0.5) * p.depth_hfov / p.depth_cols      # +45 deg (left) .. -45 (right)
    r = _cast(cam, yaw[:, None] + rel[None], obs_xy, obs_r, walls, p, p.depth_max)
    if noise > 0:
        r = r * (1 + noise * torch.randn(r.shape, device=r.device, generator=generator))
    if dropout > 0:
        r = torch.where(torch.rand(r.shape, device=r.device, generator=generator) < dropout,
                        torch.full_like(r, p.depth_max), r)
    return r.clamp(0.0, p.depth_max)


def clearance(pos: torch.Tensor, obs_xy: torch.Tensor, obs_r: torch.Tensor, p: NavParams) -> torch.Tensor:
    """Distance from the robot's edge to the nearest obstacle or wall (negative = collision)."""
    c_obs = ((obs_xy - pos[:, None]).norm(dim=-1) - obs_r).min(dim=-1).values
    c_wall = (p.arena_half - pos.abs()).min(dim=-1).values
    return torch.minimum(c_obs, c_wall) - p.robot_radius


def _seg_dist(pt, walls):
    """Distance from points (N,M,2) to wall segments (N,W,4) -> (N,M)."""
    a, b = walls[:, None, :, :2], walls[:, None, :, 2:]
    e = b - a
    t = (((pt[:, :, None] - a) * e).sum(-1) / (e * e).sum(-1).clamp_min(1e-9)).clamp(0, 1)
    q = a + e * t[..., None]
    return (pt[:, :, None] - q).norm(dim=-1).min(dim=-1).values


def body_clearance(pos, yaw, obs_xy, obs_r, p: NavParams, walls=None) -> torch.Tensor:
    """Distance from the robot's body (3 discs along the chassis) to the nearest obstacle, wall segment
    or arena wall (negative = collision)."""
    bx = torch.tensor(p.body_x, device=pos.device)
    c = pos[:, None] + bx[None, :, None] * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)[:, None]  # (N,D,2)
    d_obs = ((c[:, :, None] - obs_xy[:, None]).norm(dim=-1) - obs_r[:, None]).min(dim=-1).values       # (N,D)
    d = torch.minimum(d_obs, (p.arena_half - c.abs()).min(dim=-1).values)
    if walls is not None and walls.shape[1] > 0:
        d = torch.minimum(d, _seg_dist(c, walls))
    return d.min(dim=-1).values - p.body_r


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


def observe_student(pos, yaw, v, w, goal, last_action, depth, depth_prev, p: NavParams) -> torch.Tensor:
    """Student: the same 9 goal/motion values as the teacher + 2 depth rows (now and 1 step ago),
    no 360-degree scan."""
    gx, gy = goal_in_robot_frame(pos, yaw, goal)
    dist = torch.sqrt(gx ** 2 + gy ** 2)
    bearing = torch.atan2(gy, gx)
    scale = p.goal_dist[1]
    return torch.cat([
        torch.stack([(gx / scale).clamp(-1.5, 1.5), (gy / scale).clamp(-1.5, 1.5), (dist / scale).clamp(0.0, 1.5),
                     torch.cos(bearing), torch.sin(bearing), v / p.v_limits[1], w / p.w_limit], dim=-1),
        last_action, depth / p.depth_max, depth_prev / p.depth_max,
    ], dim=-1)


STUDENT_OBS_DIM = OBS_DIM_BASE + 2 * 64

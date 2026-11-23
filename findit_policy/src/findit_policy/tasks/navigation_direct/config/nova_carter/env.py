"""Point-goal navigation with obstacle avoidance: the PPO *teacher* for Find-It Bot.

The robot is a kinematic model of Nova Carter (see ``nav_core``): commands are
(v, w) like /cmd_vel, observations are privileged (exact goal position and a
32-ray range scan). The depth-only *student* is distilled from this on Day 7.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv

from ... import nav_core as nc

if TYPE_CHECKING:
    from .env_cfg import NavigationEnvCfg


class NavigationEnv(DirectRLEnv):
    """Nova Carter point-goal navigation among random obstacles."""

    cfg: NavigationEnvCfg

    def __init__(self, cfg: NavigationEnvCfg, render_mode: str | None = None, **kwargs):
        self.p = nc.NavParams(
            arena_half=cfg.arena_half,
            robot_radius=cfg.robot_radius,
            num_obstacles=cfg.num_obstacles,
            goal_dist=cfg.goal_dist,
            goal_tolerance=cfg.goal_tolerance,
            num_rays=cfg.num_rays,
            ray_max=cfg.ray_max,
            dt=cfg.sim.dt * cfg.decimation,
            p_door=cfg.p_door,
            door_width=cfg.door_width,
        )
        super().__init__(cfg, render_mode, **kwargs)
        n, k, dev = self.num_envs, self.p.num_obstacles, self.device

        self.pos = torch.zeros(n, 2, device=dev)
        self.yaw = torch.zeros(n, device=dev)
        self.v = torch.zeros(n, device=dev)
        self.w = torch.zeros(n, device=dev)
        self.goal = torch.zeros(n, 2, device=dev)
        self.obs_xy = torch.full((n, k, 2), nc.FAR, device=dev)
        self.obs_r = torch.zeros(n, k, device=dev)
        self.walls = torch.full((n, 2, 4), nc.FAR, device=dev)     # a wall with a doorway (or none)
        self.lag = torch.zeros(n, device=dev)

        self.actions = torch.zeros(n, 2, device=dev)
        self.prev_actions = torch.zeros(n, 2, device=dev)
        self.prev_dist = torch.zeros(n, device=dev)
        self.dist = torch.zeros(n, device=dev)
        self.rays = torch.full((n, self.p.num_rays), self.p.ray_max, device=dev)
        self.clear = torch.ones(n, device=dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.collided = torch.zeros(n, dtype=torch.bool, device=dev)
        self.has_door = torch.zeros(n, dtype=torch.bool, device=dev)

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions = self.actions.clone()
        self.actions = actions.clamp(-1.0, 1.0)
        cmd_v, cmd_w = nc.action_to_command(self.actions, self.p)
        self.pos, self.yaw, self.v, self.w = nc.step_unicycle(
            self.pos, self.yaw, self.v, self.w, cmd_v, cmd_w, self.p, lag=self.lag)

    def _apply_action(self) -> None:
        pass  # the robot model is kinematic (integrated once per policy step above)

    # ------------------------------------------------------------- termination
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.dist = (self.goal - self.pos).norm(dim=-1)
        self.clear = nc.body_clearance(self.pos, self.yaw, self.obs_xy, self.obs_r, self.p, self.walls)
        self.rays = nc.raycast(self.pos, self.yaw, self.obs_xy, self.obs_r, self.p, self.walls)
        self.success = self.dist < self.p.goal_tolerance
        self.collided = self.clear < 0.0
        time_out = self.episode_length_buf >= self.max_episode_length
        return self.success | self.collided, time_out

    # ------------------------------------------------------------------ reward
    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        progress = (self.prev_dist - self.dist) * c.rew_progress
        self.prev_dist = self.dist.clone()
        near = (c.near_distance - self.clear).clamp(min=0.0, max=c.near_distance) * c.rew_near
        action_rate = ((self.actions - self.prev_actions) ** 2).sum(-1) * c.rew_action_rate
        reverse = (-self.v).clamp(min=0.0) * c.rew_reverse
        return (
            progress
            + near
            + action_rate
            + reverse
            + c.rew_time
            + self.success.float() * c.rew_success
            + self.collided.float() * c.rew_collision
        )

    # -------------------------------------------------------------- observation
    def _get_observations(self) -> dict:
        obs = nc.observe(self.pos, self.yaw, self.v, self.w, self.goal, self.actions, self.rays, self.p)
        return {"policy": obs}

    # ------------------------------------------------------------------- reset
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        super()._reset_idx(env_ids)

        # episode statistics of the envs that just finished (logged by rsl_rl);
        # read before the per-env buffers are overwritten below
        if len(env_ids) > 0:
            self.extras["log"] = {
                "Episode/success_rate": self.success[env_ids].float().mean().item(),
                "Episode/collision_rate": self.collided[env_ids].float().mean().item(),
                "Episode/final_goal_distance": self.dist[env_ids].mean().item(),
                "Episode/door_success_rate": (self.success[env_ids] & self.has_door[env_ids]).float().sum().item()
                / max(self.has_door[env_ids].sum().item(), 1),
            }

        ep = nc.sample_episodes(len(env_ids), self.p, device=self.device)
        self.pos[env_ids] = ep["start"]
        self.yaw[env_ids] = ep["yaw"]
        self.goal[env_ids] = ep["goal"]
        self.obs_xy[env_ids] = ep["obs_xy"]
        self.obs_r[env_ids] = ep["obs_r"]
        self.walls[env_ids] = ep["walls"]
        self.has_door[env_ids] = ep["walls"][:, 0, 0] < nc.FAR / 2
        self.v[env_ids] = 0.0
        self.w[env_ids] = 0.0
        lo, hi = self.cfg.lag_range
        self.lag[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0

        self.dist[env_ids] = (self.goal[env_ids] - self.pos[env_ids]).norm(dim=-1)
        self.prev_dist[env_ids] = self.dist[env_ids]
        self.clear[env_ids] = nc.body_clearance(self.pos[env_ids], self.yaw[env_ids], self.obs_xy[env_ids],
                                                self.obs_r[env_ids], self.p, self.walls[env_ids])
        self.rays[env_ids] = nc.raycast(self.pos[env_ids], self.yaw[env_ids],
                                        self.obs_xy[env_ids], self.obs_r[env_ids], self.p, self.walls[env_ids])
        self.success[env_ids] = False
        self.collided[env_ids] = False

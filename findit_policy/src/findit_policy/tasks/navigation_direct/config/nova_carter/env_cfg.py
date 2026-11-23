# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration for the Nova Carter point-goal navigation teacher."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import KaminoPADMMSolverCfg, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from ... import nav_core as nc


@configclass
class NavigationPhysicsCfg(PresetCfg):
    """Physics presets (kept from the template; the teacher's robot model is kinematic)."""

    isaacsim_physx: PhysxCfg = PhysxCfg()
    ovphysx: OvPhysxCfg = OvPhysxCfg()
    physx: PhysxAutoCfg = PhysxAutoCfg(isaacsim_physx=isaacsim_physx, ovphysx=ovphysx)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=5, nconmax=3, cone="pyramidal", impratio=1, integrator="implicitfast"),
        num_substeps=1,
        debug_mode=False,
        use_cuda_graph=True,
    )
    newton_kamino: NewtonCfg = NewtonCfg(
        solver_cfg=KaminoPADMMSolverCfg(sparse_jacobian=True),
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class NavigationSceneCfg(InteractiveSceneCfg):
    """The teacher's robot motion and obstacles live in nav_core tensors.

    The scene still needs one moving body: Newton's MuJoCo solver refuses a world
    without joints ("The model must have at least one joint"). This cylinder has
    Nova Carter's footprint; gravity and collisions are off, so it never affects
    the task. The Day 7 depth-camera student mounts its camera on it.
    """

    robot: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=0.4,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
    )

    ground: AssetBaseCfg = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class NavigationEnvCfg(DirectRLEnvCfg):
    """Nova Carter point-goal navigation among random obstacles (teacher, privileged observations)."""

    # env: 20 Hz policy (sim dt 1/60, decimation 3), 30 s episodes
    decimation = 3
    episode_length_s = 30.0
    num_rays = 32
    action_space = 2                                   # [v, w] in [-1, 1], mapped to /cmd_vel limits
    observation_space = nc.OBS_DIM_BASE + num_rays     # 9 + 32 = 41
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=1 / 60, render_interval=decimation, physics=NavigationPhysicsCfg())
    scene: NavigationSceneCfg = NavigationSceneCfg(num_envs=4096, env_spacing=15.0, replicate_physics=True)

    # task
    arena_half = 6.0               # m
    robot_radius = 0.4             # m (Nova Carter footprint, same as Nav2)
    num_obstacles = 10
    p_door = 0.6                   # Day 7: a wall with one doorway (0.9-1.6 m) in 60 % of episodes
    door_width = (0.9, 1.6)        # m; Nova Carter is 0.52 m wide, 0.73 m long
    goal_dist = (2.0, 8.0)         # m
    goal_tolerance = 0.35          # m
    ray_max = 5.0                  # m
    lag_range = (0.0, 0.4)         # domain randomization of the response to commands

    # reward
    rew_progress = 2.0             # per metre closer to the goal
    rew_success = 10.0
    rew_collision = -10.0
    near_distance = 0.5            # penalize clearance below this (m)
    rew_near = -1.0                # per metre inside near_distance, per step
    rew_action_rate = -0.02
    rew_reverse = -0.05
    rew_time = -0.01               # per step

    def __post_init__(self) -> None:
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(8.0, 0.0, 5.0))

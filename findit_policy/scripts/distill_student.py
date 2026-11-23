"""Distil the depth-only student from the PPO teacher (DAgger), evaluate both, export to ONNX/TorchScript.

Pure PyTorch on nav_core (no Isaac Lab needed, but runs fine in env_isaaclab):

    python scripts/distill_student.py --teacher logs/rsl_rl/nova_carter_nav_teacher/<run>/exported/policy.pt
    python scripts/distill_student.py --teacher logs/rsl_rl/nova_carter_nav_teacher/<run>/model_2999.pt

Teacher: 41 inputs (goal + motion + exact 32-ray 360 deg scan = the 3D LiDAR on Nova Carter).
Student: 137 inputs (goal + motion + 2 x 64 depth columns of the front camera, 90 deg, noisy).
DAgger: the student drives (the teacher at first, handing over), the teacher labels every step; MSE on
the action. Writes exported/{teacher.pt, student.pt, student.onnx, metrics.json}.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src" / "findit_policy" / "tasks" / "navigation_direct"))
import nav_core as nc  # noqa: E402


# ------------------------------------------------------------------------------------- teacher
class MLPPolicy(nn.Module):
    def __init__(self, layers, mean=None, std=None):
        super().__init__()
        mods = []
        for i, (w, b) in enumerate(layers):
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(b)
            mods.append(lin)
            if i < len(layers) - 1:
                mods.append(nn.ELU())
        self.net = nn.Sequential(*mods)
        n = layers[0][0].shape[1]
        self.register_buffer("mean", mean if mean is not None else torch.zeros(n))
        self.register_buffer("std", std if std is not None else torch.ones(n))

    def forward(self, x):
        return self.net((x - self.mean) / (self.std + 1e-2))


def load_teacher(path: str, device):
    """TorchScript policy.pt (Isaac Lab play export, normalizer included) or an rsl_rl checkpoint."""
    try:
        m = torch.jit.load(path, map_location=device).eval()
        print(f"teacher: TorchScript {path}")
        return m
    except Exception:  # noqa: BLE001
        pass
    ck = torch.load(path, map_location=device, weights_only=False)
    flat = {}

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{prefix}{k}.")
            elif torch.is_tensor(v):
                flat[f"{prefix}{k}"] = v
    walk(ck)
    actor = {k: v for k, v in flat.items() if "actor" in k and "critic" not in k}
    ws = sorted([k for k in actor if k.endswith("weight") and actor[k].dim() == 2],
                key=lambda k: [int(x) for x in re.findall(r"\d+", k)] or [0])
    layers = [(actor[k], actor[k[:-6] + "bias"]) for k in ws]
    mean = next((v for k, v in actor.items() if "normalizer" in k and k.endswith("mean")), None)
    var = next((v for k, v in actor.items() if "normalizer" in k and k.endswith("var")), None)
    std = next((v for k, v in actor.items() if "normalizer" in k and k.endswith("std")), None)
    if std is None and var is not None:
        std = var.sqrt()
    if not layers or layers[0][0].shape[1] != nc.OBS_DIM_BASE + 32:
        raise SystemExit(f"could not find the actor in {path}; tensors: {sorted(flat)[:40]}")
    print(f"teacher: checkpoint {path}, layers {[tuple(w.shape) for w, _ in layers]}, "
          f"normalizer {'yes' if mean is not None else 'no'}")
    return MLPPolicy(layers, mean, std).to(device).eval()


# ------------------------------------------------------------------------------------- simulation
class Sim:
    """Batched nav_core episodes: the same task as the Isaac Lab env (doors, body footprint, lag)."""

    def __init__(self, n, p: nc.NavParams, device, max_steps=600):
        self.n, self.p, self.dev, self.max_steps = n, p, device, max_steps
        self.reset(torch.arange(n, device=device), first=True)

    def reset(self, ids, first=False):
        p, dev = self.p, self.dev
        ep = nc.sample_episodes(len(ids), p, device=dev)
        if first:
            n, k = self.n, p.num_obstacles
            self.pos = torch.zeros(n, 2, device=dev)
            self.yaw = torch.zeros(n, device=dev)
            self.v = torch.zeros(n, device=dev)
            self.w = torch.zeros(n, device=dev)
            self.goal = torch.zeros(n, 2, device=dev)
            self.obs_xy = torch.zeros(n, k, 2, device=dev)
            self.obs_r = torch.zeros(n, k, device=dev)
            self.walls = torch.zeros(n, 2, 4, device=dev)
            self.lag = torch.zeros(n, device=dev)
            self.act = torch.zeros(n, 2, device=dev)
            self.steps = torch.zeros(n, dtype=torch.long, device=dev)
            self.depth_prev = torch.zeros(n, p.depth_cols, device=dev)
        self.pos[ids], self.yaw[ids], self.goal[ids] = ep["start"], ep["yaw"], ep["goal"]
        self.obs_xy[ids], self.obs_r[ids], self.walls[ids] = ep["obs_xy"], ep["obs_r"], ep["walls"]
        self.v[ids] = 0
        self.w[ids] = 0
        self.lag[ids] = 0.4 * torch.rand(len(ids), device=dev)
        self.act[ids] = 0
        self.steps[ids] = 0
        d = nc.depth_columns(self.pos[ids], self.yaw[ids], self.obs_xy[ids], self.obs_r[ids], p, self.walls[ids])
        self.depth_prev[ids] = d

    def observe(self, noise=0.02, dropout=0.02):
        p = self.p
        rays = nc.raycast(self.pos, self.yaw, self.obs_xy, self.obs_r, p, self.walls)
        t_obs = nc.observe(self.pos, self.yaw, self.v, self.w, self.goal, self.act, rays, p)
        depth = nc.depth_columns(self.pos, self.yaw, self.obs_xy, self.obs_r, p, self.walls, noise, dropout)
        s_obs = nc.observe_student(self.pos, self.yaw, self.v, self.w, self.goal, self.act, depth,
                                   self.depth_prev, p)
        self.depth_now = depth
        return t_obs, s_obs

    def step(self, action):
        p = self.p
        self.act = action.clamp(-1, 1)
        cv, cw = nc.action_to_command(self.act, p)
        self.pos, self.yaw, self.v, self.w = nc.step_unicycle(self.pos, self.yaw, self.v, self.w, cv, cw, p, self.lag)
        self.depth_prev = self.depth_now
        self.steps += 1
        dist = (self.goal - self.pos).norm(dim=-1)
        clear = nc.body_clearance(self.pos, self.yaw, self.obs_xy, self.obs_r, p, self.walls)
        success, collided = dist < p.goal_tolerance, clear < 0
        timeout = self.steps >= self.max_steps
        done = success | collided | timeout
        return done, success, collided, timeout


def evaluate(policy_fn, p, device, n=4096, which="teacher"):
    sim = Sim(n, p, device)
    has_door = sim.walls[:, 0, 0] < nc.FAR / 2
    result = torch.zeros(n, dtype=torch.long, device=device)      # 0 running, 1 success, 2 collision, 3 timeout
    steps = torch.zeros(n, device=device)
    with torch.no_grad():
        for _ in range(sim.max_steps):
            t_obs, s_obs = sim.observe()
            a = policy_fn(t_obs if which == "teacher" else s_obs)
            done, succ, coll, tout = sim.step(a)
            new = (result == 0) & done
            result[new & succ] = 1
            result[new & coll & ~succ] = 2
            result[new & tout & ~succ & ~coll] = 3
            steps[new] = sim.steps[new].float()
            if (result > 0).all():
                break
            # freeze finished envs (park them at the goal)
            fin = result > 0
            sim.pos[fin] = sim.goal[fin]
            sim.v[fin] = 0
            sim.w[fin] = 0
    def rates(mask):
        m = mask.sum().clamp_min(1).item()
        return {"episodes": int(mask.sum()), "success": round((result[mask] == 1).sum().item() / m, 3),
                "collision": round((result[mask] == 2).sum().item() / m, 3),
                "timeout": round((result[mask] == 3).sum().item() / m, 3),
                "mean_time_s": round((steps[mask & (result == 1)].mean().item() if (mask & (result == 1)).any() else 0)
                                     * p.dt, 1)}
    return {"all": rates(torch.ones_like(has_door)), "with_door": rates(has_door), "no_door": rates(~has_door)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", default=str(HERE / "exported"))
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--steps", type=int, default=48, help="steps per rollout")
    ap.add_argument("--p-door", type=float, default=0.6)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = nc.NavParams(num_obstacles=10, p_door=a.p_door)
    teacher = load_teacher(a.teacher, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    m_teacher = evaluate(lambda o: teacher(o), p, dev, which="teacher")
    print(f"teacher: {m_teacher}  ({time.time() - t0:.0f} s)")

    student = nn.Sequential(nn.Linear(nc.STUDENT_OBS_DIM, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                            nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 2)).to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    sim = Sim(a.envs, p, dev)
    buf_s, buf_t = [], []
    for it in range(a.iters):
        beta = max(0.0, 1.0 - it / (0.3 * a.iters))       # teacher drives at first, then the student
        with torch.no_grad():
            for _ in range(a.steps):
                t_obs, s_obs = sim.observe()
                ta = teacher(t_obs).clamp(-1, 1)
                sa = student(s_obs).clamp(-1, 1)
                buf_s.append(s_obs)
                buf_t.append(ta)
                drive = torch.where((torch.rand(sim.n, 1, device=dev) < beta), ta, sa)
                done, *_ = sim.step(drive)
                if done.any():
                    sim.reset(done.nonzero().squeeze(1))
        S, T = torch.cat(buf_s[-a.steps * 20:]), torch.cat(buf_t[-a.steps * 20:])   # recent data (aggregated)
        buf_s, buf_t = buf_s[-a.steps * 20:], buf_t[-a.steps * 20:]
        for _ in range(4):
            idx = torch.randperm(len(S), device=dev)[:16384]
            loss = ((student(S[idx]) - T[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if it % 25 == 0 or it == a.iters - 1:
            print(f"iter {it:4d}  beta {beta:.2f}  loss {loss.item():.4f}  ({time.time() - t0:.0f} s)")

    student.eval()
    m_student = evaluate(lambda o: student(o), p, dev, which="student")
    print(f"student: {m_student}")

    # export
    try:
        torch.jit.save(teacher if isinstance(teacher, torch.jit.ScriptModule) else torch.jit.script(teacher),
                       str(out / "teacher.pt"))
    except Exception as e:  # noqa: BLE001
        print(f"teacher TorchScript export skipped: {e}")
    student_cpu = student.cpu()
    torch.jit.save(torch.jit.script(student_cpu), str(out / "student.pt"))
    try:
        torch.onnx.export(student_cpu, torch.zeros(1, nc.STUDENT_OBS_DIM), str(out / "student.onnx"),
                          input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "n"}})
    except Exception as e:  # noqa: BLE001
        print(f"ONNX export skipped: {e}")
    json.dump({"teacher": m_teacher, "student": m_student, "p_door": a.p_door, "iters": a.iters,
               "obs": {"teacher": nc.OBS_DIM_BASE + 32, "student": nc.STUDENT_OBS_DIM},
               "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(p).items()}},
              open(out / "metrics.json", "w"), indent=1)
    print(f"wrote {out}/teacher.pt, student.pt, student.onnx, metrics.json")


if __name__ == "__main__":
    main()

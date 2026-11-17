"""Plot training curves from the latest rsl_rl run and save them as a PNG.

Usage (env_isaaclab active):
    python scripts/plot_training.py                       # latest run of the teacher
    python scripts/plot_training.py --run logs/rsl_rl/nova_carter_nav_teacher/<run> --out ../media/x.png

Prints a summary table too, so it works without opening any window.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

TAGS = [
    ("Episode/success_rate", "Success rate"),
    ("Episode/collision_rate", "Collision rate"),
    ("Train/mean_reward", "Mean reward"),
    ("Train/mean_episode_length", "Mean episode length (steps)"),
]

parser = argparse.ArgumentParser()
parser.add_argument("--run", default=None, help="run directory (default: latest teacher run)")
parser.add_argument("--out", default=os.path.join("..", "media", "teacher_training.png"))
args = parser.parse_args()

run = args.run or max(glob.glob("logs/rsl_rl/nova_carter_nav_teacher/*/"), key=os.path.getmtime)
acc = EventAccumulator(run, size_guidance={"scalars": 0})
acc.Reload()
available = acc.Tags()["scalars"]
print(f"Run: {run}")

tags = [(t, name) for t, name in TAGS if t in available]
if len(tags) < len(TAGS):
    print("Available scalar tags:", ", ".join(sorted(available)))

fig, axes = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 3.4))
for ax, (tag, name) in zip(axes, tags):
    ev = acc.Scalars(tag)
    steps, vals = [e.step for e in ev], [e.value for e in ev]
    ax.plot(steps, vals, linewidth=1.5)
    ax.set_title(name)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
    first, last = vals[0], vals[-1]
    best = max(vals) if "success" in tag or "reward" in tag else min(vals)
    print(f"  {name:32s} first {first:9.4f}   last {last:9.4f}   best {best:9.4f}   ({len(vals)} points)")
fig.suptitle("Nova Carter navigation teacher (PPO, 4096 envs)")
fig.tight_layout()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=130)
print(f"Saved {os.path.abspath(args.out)}")

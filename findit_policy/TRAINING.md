# Training the Nova Carter navigation teacher

Teacher = PPO with privileged observations (exact goal position + 32-ray range scan), kinematic Nova Carter model (`src/findit_policy/tasks/navigation_direct/nav_core.py`). Output = (v, w) like `/cmd_vel`.

Run everything with the Isaac environment active (`source ~/isaac/env_isaaclab/bin/activate`) and **Isaac Sim closed** (the simulator and training never share the GPU).

```bash
cd ~/find-it-bot/findit_policy
uv pip install -e . --no-deps                  # once: register the task in env_isaaclab
python -m pytest tests -q                      # nav_core unit tests + task registration
isaaclab list_envs                             # should list FinditPolicy-Navigation-Nova-Carter-Direct
isaaclab random_agent --task FinditPolicy-Navigation-Nova-Carter-Direct --num_envs 16
isaaclab train --rl_library rsl_rl --task FinditPolicy-Navigation-Nova-Carter-Direct
```

No `--viz` flag = headless (fastest). Add `--viz kit` to watch.

Logs and checkpoints are written under `logs/rsl_rl/nova_carter_nav_teacher/<date-time>/`. Watch with
`tensorboard --logdir logs/rsl_rl`: the key curves are `Episode/success_rate` (should rise towards 0.9+),
`Episode/collision_rate` (should fall) and the mean reward.

## Day 7: harder task, depth student, switchable controller

**Task changes** (`nav_core.py`, `env_cfg.py`): Nova Carter's body is 3 discs (r 0.30 m at x = 0, −0.22, −0.44 m) instead
of one 0.4 m disc (the rear sticks out 0.585 m behind the rotation point); in 60 % of episodes a wall crosses the
start–goal line with one doorway of 0.9–1.6 m; 10 obstacles; 3,000 iterations.

```bash
source ~/isaac/env_isaaclab/bin/activate && cd ~/find-it-bot/findit_policy
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q        # nav_core incl. walls, body, depth columns
isaaclab train --rl_library rsl_rl --task FinditPolicy-Navigation-Nova-Carter-Direct   # ~15 min, Isaac Sim closed
python scripts/plot_training.py                                    # curves incl. Episode/door_success_rate
```

**Student** (`scripts/distill_student.py`, pure PyTorch on nav_core): DAgger from the teacher; the student sees the goal,
its motion and 2 × 64 depth columns of the front camera (90°, 6 m, 2 % noise, 2 % dropout), no 360° scan.

```bash
python scripts/distill_student.py --teacher logs/rsl_rl/nova_carter_nav_teacher/<run>/model_2999.pt
# -> exported/teacher.pt, student.pt, student.onnx, metrics.json (success / collision / timeout, with and without doors)
```

**In Isaac** (one parameter): `ros2 launch findit_bringup exploration.launch.py controller:=nav2|teacher|student`.
Nav2 keeps planning, the behaviour tree and recoveries; with teacher/student its controller output goes to
/cmd_vel_nav2 (used as the "controller active" gate) and `findit_ros.learned_controller` drives /cmd_vel towards a
carrot 2 m along Nav2's path.

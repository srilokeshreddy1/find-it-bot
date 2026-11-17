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

# STATUS: handoff between sessions

**Updated:** 2026-12-01 · **Repo:** `~/find-it-bot` (GitHub `srilokeshreddy1/find-it-bot`, branch `main`, last commit `7f54811`)

A new session starts by reading this file, then the day doc for the current day. Finished days are documented in `docs/01_setup.md` … `docs/07_day6.md`; this file holds only what's in progress.

## 1. The goal

Find-It Bot: a robot in Isaac Sim (Nova Carter, Office scene) takes a natural-language request ("find a sofa", "the plant next to the sofa", "where would people have a meeting?"), resolves it against a scene graph built while exploring, and drives there. The 10-day plan is in the project PDF. Stack: Ubuntu 24.04, ROS 2 Jazzy, Isaac Sim 6.2 + Isaac Lab (`~/isaac/env_isaaclab`), Nav2, RTAB-Map, YOLO-World + Grounding DINO + SAM 2.1 + CLIP, Qwen2.5-VL-3B (4-bit), RTX 5080 laptop 16 GB.

| Day | Done when | Status |
|---|---|---|
| 1 | teleop + topics | ✅ |
| 2 | maps the whole scene on its own | ✅ |
| 3 | labelled masks at 2–5 Hz | ✅ |
| 4 | stable 3D objects in RViz | ✅ coverage 78 %, precision 0.60 |
| 5 | `scene_graph.json` with rooms, objects, relations | ✅ 16 rooms, names 16/16 after one hand correction |
| 6 | all three query tiers reach the target, incl. unseen | ✅ mostly; see loose ends |
| **7** | **one parameter switches Nav2's controller ↔ learned policy** | **🔄 in progress** |
| 8 | HM3D-OVON episodes in Habitat | ⏳ |
| 9 | results + ablation tables | ⏳ |
| 10 | public repo, video, write-up | ⏳ |

## 2. Where things stand (Day 7)

- **Teacher policy** (PPO, 32 LiDAR rays, Isaac Lab, 3,000 iterations, 11 min), run `findit_policy/logs/rsl_rl/nova_carter_nav_teacher/2026-11-23_20-01-28/model_2999.pt`.
- **Student policy** (front depth only, 64 columns over 90°, DAgger, 300 iterations, 1 min), in `findit_policy/exported/{teacher.pt, student.pt, student.onnx, metrics.json}`.

Simulated evaluation, 4,096 episodes:

| | Teacher | Student |
|---|---|---|
| Success, all | 78.3 % | 67.6 % |
| Success, wall with doorway | 56.3 % | 36.8 % |
| Success, no wall | 99.5 % | 94.7 % |
| Collision, all | 1.3 % | 3.9 % |

**Isaac controller comparison** (`nav_benchmark`, the same tour of 8 room spots, 7 scored legs):

| Controller | Success | Mean time / leg | Mean path / leg | Recoveries | Min body clearance |
|---|---|---|---|---|---|
| nav2 (RPP) | 7/7 | 86.0 s | 41.2 m | 0 | 0.135 m |
| teacher | not run yet | | | | |
| student | not run yet | | | | |

The tour is saved in `data/nav_bench/goals.json` (rooms 11 → 3, 6, 2, 17, 5, 4, 1). The nav2 result is in `data/nav_bench/nav2_20261123_213103.json`.

## 3. Files involved (Day 7)

| File | What |
|---|---|
| `findit_policy/src/findit_policy/tasks/navigation_direct/nav_core.py` | pure-PyTorch task: body as 3 discs, door walls, raycast, `depth_columns`, `observe`, `observe_student` |
| `findit_policy/src/findit_policy/tasks/navigation_direct/config/nova_carter/{env.py, env_cfg.py, rsl_rl_ppo_cfg.py}` | Isaac Lab env (10 obstacles, `p_door` 0.6, 3,000 iterations) |
| `findit_policy/scripts/distill_student.py` | DAgger student, evaluation, TorchScript/ONNX export |
| `findit_policy/tests/test_nav_core.py` | unit tests |
| `findit_policy/TRAINING.md` | training commands |
| `adapters/ros2/findit_ros/findit_ros/learned_controller.py` | ROS node: carrot 2 m along Nav2's `/plan` → policy → `/cmd_vel` |
| `adapters/ros2/findit_ros/findit_ros/nav_benchmark.py` | same tour per controller → `data/nav_bench/<label>_<time>.json` |
| `findit_bringup/launch/nav2.launch.py`, `exploration.launch.py` | `controller:=nav2 \| teacher \| student` |

## 4. What changed last (commit `7f54811`, not tested yet)

- `learned_controller` registers `nav_core` in `sys.modules` before loading it.
- Within 0.8 m of the path's end, Nav2's own command passes through (final approach + goal heading).
- The node logs `state: …` (who drives and why).
- With `controller:=teacher|student`, RPP's `use_collision_detection` is off.

## 5. What failed and why

- **First teacher run in Isaac: the robot moved a little, then stopped.**
  - **Cause:** `learned_controller` crashed at start. Python 3.12 `@dataclass` with `from __future__ import annotations` needs the module in `sys.modules`, and `nav_core` was loaded by file path without it.
  - **Effect:** Nav2's output went to `/cmd_vel_nav2` with nothing forwarding it. Only the recovery moves (backup, spin) reached the robot.
  - **Fix:** commit `7f54811`.
- **`nav_benchmark` first start:** `map_topic` was declared twice. Fixed in `32e795c`.
- **The student is weak with doorways** (37 %). It sees only 90° ahead. In Isaac it follows Nav2's path through the door, so that should matter less. To verify.

## 6. Next step

1. Run the tour with `teacher`, then `student` (commands below). Collect the three `SUMMARY` lines.
   - If the robot stops or spins: send the T2 lines with `learned_controller` / `state:`.
   - Suspects if it misbehaves: LiDAR or depth input not matching training, the policy being too cautious in narrow office corridors (training arena is open), or a wrong carrot frame.
2. Fill the Isaac table above. Write `docs/08_day7.md` (training, distillation, controller switch, comparison) and mirror it to the project.
3. **Day 6 loose ends:**
   - The tier-3 retest "where would people have a meeting?" was never run.
   - "Find a vase" is parked by the user.
4. **Day 8:** Habitat + HM3D-OVON adapter (LLM-ranked frontiers recorded as an idea).
5. **Day 9:** query suite and ablations:
   - oracle ground-truth scene graph (evaluation only)
   - no LLM
   - no photo memory
   - small vs large objects

### Commands (Day 7 tour)

```bash
# T1: Isaac
cd ~/isaac && source env_isaaclab/bin/activate && isaacsim
#     open sim/scenes/office_carter.usd, press Play (always before ROS)

# T2: Nav2 + run 7 map; controller:=nav2 | teacher | student
cd ~/find-it-bot && git pull
ros2 launch findit_bringup exploration.launch.py explore:=false localization:=true controller:=teacher

# T3: tour (after "Managed nodes are active"); label = controller name
source ~/find-it-bot/.venv-perception/bin/activate && cd ~/find-it-bot
python -m findit_ros.nav_benchmark --ros-args -p use_sim_time:=true -p label:=teacher \
    -p scene_graph_file:=$HOME/find-it-bot/data/scene_graph_live/scene_graph.json
```

Between runs: Ctrl+C in T2, relaunch with the next controller, rerun T3 with the matching label. Isaac can keep playing; the drive to the first goal is not scored.

## Standing rules

- **Git:** commit as `349022495+srilokeshreddy1@users.noreply.github.com`. The user's own email is never shared.
- **Secrets:**
  - The Matterport token lives only in `~/.config/findit/matterport.env` (chmod 600).
  - Hugging Face tokens go only into `hf auth login`.
  - Never commit either, never paste either in chat.
- **Isaac / RViz "save on close":** Don't Save, unless we deliberately changed the scene.
- **Ground truth from Isaac:** only for evaluation, training and the oracle ablation, never for the deployed robot.
- **Docs:** `docs/0X_*.md`, mirrored to the claude.ai project. The assistant commits and pushes; the user runs `git pull`. Give commands per terminal.
- **Data on the user's machine:**
  - maps: `data/maps/office_run{6,7}.{db,npz}`; `~/.ros/findit_rtabmap.db` = run 7
  - keyframes: `data/keyframes_office{6,7}`
  - scene graphs: `data/scene_graph{,_live}`
  - agent photos: `data/agent`
  - benchmarks: `data/nav_bench`

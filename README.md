# Find-It Bot

An open-vocabulary semantic navigation agent. The robot explores an unknown building, builds a 3D scene graph of rooms and objects, and drives to whatever you ask for in plain language:

- "find a sofa": **objects**
- "the plant next to the sofa": **relations**
- "where would people have a meeting?": **activities**

It runs in NVIDIA Isaac Sim on a Nova Carter robot in a two-level office scene (about 1,900 m² on the main floor), entirely on one laptop (RTX 5080 laptop GPU, 16 GB).

![The office the robot mapped on its own (RTAB-Map grid in RViz, green line = robot path)](media/day3_office_exploration_map_tuned.png)

## How it works

```
Isaac Sim (RGB-D, 3D LiDAR, odometry)
        │  ROS 2 Jazzy
        ▼
Exploration ──► RTAB-Map SLAM ──► Perception ──► 3D object map ──► Scene graph ──► Reasoning ──► Goal
(frontiers)     (2D grid, poses)  YOLO-World       voxels, multi-    rooms, doors,    LLM/VLM +     standing spot
                                  Grounding DINO   view fusion       objects,         photo memory  with line of
                                  SAM 2.1, CLIP                      relations                      sight
                                                                                                       │
                          Isaac Sim ◄── /cmd_vel ◄── Local controller ◄── Nav2 planner ◄───────────────┘
                                                     Nav2 RPP  |  learned policy (PPO teacher / DAgger depth student)
```

1. **Exploration:** frontier-based exploration with Nav2 and RTAB-Map maps the building with no human input.
2. **Perception:** two cameras (front, 0.35 m; mast, 1.3 m) run open-vocabulary detection (YOLO-World + Grounding DINO), segmentation (SAM 2.1) and CLIP embeddings on keyframes.
3. **3D mapping:** detections are projected with depth, fused in voxels, and kept only after several consistent views.
4. **Scene graph:** rooms are segmented from the occupancy grid, named by a local vision-language model (Qwen2.5-VL, 4-bit) voting over photos, and linked to objects with `on` / `near` / `in` relations.
5. **Reasoning:** an LLM resolves the request against the graph into a fixed JSON schema, checked against the graph, with a rule-based fallback. Objects that weren't mapped are searched for in a photo memory of keyframes, then by visiting the likely rooms.
6. **Getting there:** standing spots are chosen for reachability and camera line of sight. On arrival the VLM confirms the target on a close-up crop.
7. **Local control:** one launch parameter, `controller:=nav2|teacher|student`, picks the local controller:
   - `nav2`: Nav2's Regulated Pure Pursuit controller
   - `teacher`: a PPO policy trained in Isaac Lab, using 32 LiDAR rays
   - `student`: a policy distilled from the teacher with DAgger, using only the front depth camera

## What it looks like

**1. It explores and maps the building on its own.** Above: the occupancy grid of the office after autonomous exploration. The depth and camera views are in the left panel.

**2. It sees objects by name, with no fixed class list.** Below, from an early test in the warehouse scene: the RGB camera, the depth image, and open-vocabulary detection with segmentation (22 objects in 537 ms).

![RGB, depth and open-vocabulary detection + segmentation](media/day3_rgb_depth_perception.png)

**3. It turns detections into a 3D map of objects.** Detections from several views are fused into labelled 3D objects: sofas, lamps, plants, bookshelves, monitors, a TV in the office lobby. Each label shows the object's id and, in brackets, the number of views that confirmed it.

![3D object map of the office lobby in RViz](media/day4_objects_lobby.png)

**4. It learns to drive.** PPO training in Isaac Lab with 4,096 robots in parallel. This is the first, easier version of the task (Day 2), learned within about 100 iterations. That's why Day 7 added the robot's real shape and walls with doorways.

![Teacher policy training curves](media/teacher_training.png)

## Results so far

| Stage | Result |
|---|---|
| Autonomous mapping | ≈ 1,900 m² office mapped autonomously (96 goals, 62 min) |
| 3D objects vs simulator ground truth | 78 % coverage, 0.60 precision |
| Scene graph | 16 rooms, 14/16 named correctly by the VLM (16/16 after one correction by hand) |
| Language queries in Isaac | "find a sofa" ✓ (51 s), "the plant next to the sofa" ✓ (153 s) |
| GPU budget | Isaac 5.3 GB + perception 3.7 GB + VLM 2.4 GiB on one 16 GB GPU |

**Learned navigation policy** (4,096 simulated episodes):

| | Success | Success, wall with doorway | Collisions |
|---|---|---|---|
| Teacher (360° LiDAR, PPO) | 78 % | 56 % | 1.3 % |
| Student (front depth only, DAgger) | 68 % | 37 % | 3.9 % |

Nav2 baseline on a fixed 7-leg tour of the office: 7/7 legs reached, 86 s per leg on average. The learned controllers' runs on the same tour are in progress.

## Repository layout

| Path | What |
|---|---|
| `findit_core/` | Simulator-independent pipeline in pure Python: perception, mapping, scene graph, reasoning, exploration, evaluation |
| `adapters/ros2/findit_ros/` | ROS 2 nodes: explorer, perception, scene graph, agent, learned controller, benchmark |
| `findit_bringup/` | Launch files, Nav2 / RTAB-Map configs, RViz layouts |
| `findit_policy/` | Isaac Lab navigation task, PPO training, DAgger distillation, export (see `TRAINING.md`) |
| `sim/scenes/` | Isaac Sim scenes (Office + Nova Carter) |
| `tools/` | Isaac and RTAB-Map utilities: ground-truth export, map export, scene summary |
| `docs/` | One write-up per day: setup, results, problems hit, how to run |

## Running it

Setup is in [`docs/01_setup.md`](docs/01_setup.md); each day's doc has its own run commands. The basic loop uses three terminals:

```bash
# T1: Isaac Sim: open sim/scenes/office_carter.usd and press Play
# T2: Nav2 + RTAB-Map (reuse a saved map) with the chosen local controller
ros2 launch findit_bringup exploration.launch.py explore:=false localization:=true controller:=nav2
# T3: perception + agent, then ask:
ros2 topic pub --once /findit/query std_msgs/String "data: 'the plant next to the sofa'"
```

## Stack

Ubuntu 24.04 · ROS 2 Jazzy · Isaac Sim 6.2 · Isaac Lab · Nav2 · RTAB-Map · YOLO-World · Grounding DINO · SAM 2.1 · CLIP · Qwen2.5-VL · PyTorch · rsl_rl · OpenCV · Habitat + HM3D-OVON (in progress)

## Status

🚧 Work in progress, following a 10-day plan.

| Day | Topic | Status |
|---|---|---|
| 1 | Isaac Sim + ROS 2 bring-up | ✅ |
| 2 | Autonomous exploration | ✅ |
| 3 | Open-vocabulary perception | ✅ |
| 4 | 3D object mapping | ✅ |
| 5 | Scene graph | ✅ |
| 6 | Language reasoning and goal reaching | ✅ |
| 7 | Learned policy as a switchable controller | 🔄 |
| 8 | Habitat HM3D-OVON benchmark | ⏳ |
| 9 | Query suite and ablations | ⏳ |
| 10 | Demo video and write-up | ⏳ |

The current state of work is in [`docs/STATUS.md`](docs/STATUS.md).

## How it was built

Built with Claude (Anthropic) as an AI pair programmer. The design decisions, system integration, simulation runs, testing, evaluation and debugging are my own. The day-by-day docs record what was tried, what failed and why.

## License

BSD-3-Clause, see [`LICENSE`](LICENSE). Third-party models, datasets and simulator assets keep their own licences. HM3D scenes are not included and must be requested from Matterport.

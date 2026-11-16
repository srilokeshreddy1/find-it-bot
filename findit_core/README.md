# findit_core

Simulator-independent core of Find-It Bot. Plain Python with no ROS or simulator imports, so the same code runs behind the ROS 2 adapter (Isaac Sim) and the Habitat adapter (HM3D-OVON).

| Module | Status |
|---|---|
| `exploration` | ✅ frontier detection and selection (Day 2) |
| `perception` | Day 3 |
| `mapping` | Day 4 |
| `scene_graph` | Day 5 |
| `reasoning` | Day 6 |

Run the tests with `cd findit_core && python3 -m pytest -q tests`.

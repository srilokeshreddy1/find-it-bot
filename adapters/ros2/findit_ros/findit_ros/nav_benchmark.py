"""Controller comparison in Isaac (Day 7): the same tour of room goals with each local controller.

  1. first run: picks one standing spot per visited, reachable room of the scene graph (most clearance,
     `room_pose`), keeps `n_goals` of them spread over the map, and saves them to `goals_file`
  2. later runs load `goals_file`, so nav2 / teacher / student drive exactly the same tour
  3. goal 0 is the start: the robot drives there first, that leg isn't scored
  4. per leg: success, time, path length (odometry), Nav2 recoveries, and the clearance between the
     robot's body (the 3 discs used in training) and the LiDAR points 0.05-0.8 m above the floor
  5. writes data/nav_bench/<label>_<time>.json and prints a summary

Run (Nav2 + chosen controller already running):
  python -m findit_ros.nav_benchmark --ros-args -p use_sim_time:=true -p label:=nav2 \
      -p scene_graph_file:=$HOME/find-it-bot/data/scene_graph_live/scene_graph.json
"""

from __future__ import annotations

import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

from findit_core.exploration.goals import clearance_map, reachable_mask, room_pose
from findit_core.scene_graph.graph import add_structure_walls

from .scene_graph_node import grid_from_msg

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
BODY_X, BODY_R = (0.0, -0.22, -0.44), 0.30          # as in nav_core.NavParams (training)


def _tf_matrix(t):
    q, tr = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    M = np.eye(4)
    M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    M[:3, 3] = [tr.x, tr.y, tr.z]
    return M


def body_clearance(pts_xy: np.ndarray) -> float:
    """Smallest distance from the robot's body (3 discs along x) to points in base_link."""
    if len(pts_xy) == 0:
        return float("inf")
    d = min(np.hypot(pts_xy[:, 0] - bx, pts_xy[:, 1]).min() for bx in BODY_X)
    return float(d - BODY_R)


def spread(poses, n):
    """Farthest-point selection: n goals spread over the map, starting from the first."""
    if len(poses) <= n:
        return poses
    xy = np.array([p[:2] for p in poses])
    keep = [0]
    d = np.hypot(*(xy - xy[0]).T)
    while len(keep) < n:
        i = int(np.argmax(d))
        keep.append(i)
        d = np.minimum(d, np.hypot(*(xy - xy[i]).T))
    return [poses[i] for i in keep]


class NavBenchmark(Node):
    def __init__(self):
        super().__init__("nav_benchmark")
        p = self.declare_parameter
        self.label = p("label", "nav2").value
        self.graph_file = os.path.expanduser(p("scene_graph_file", "").value)
        self.goals_file = os.path.expanduser(p("goals_file", "~/find-it-bot/data/nav_bench/goals.json").value)
        self.out_dir = os.path.expanduser(p("out_dir", "~/find-it-bot/data/nav_bench").value)
        self.n_goals = p("n_goals", 8).value
        self.timeout = p("nav_timeout_s", 180.0).value
        self.frame, self.base = p("global_frame", "map").value, p("robot_frame", "base_link").value
        cb = ReentrantCallbackGroup()
        self.grid_msg = None
        map_topic = p("map_topic", "/rtabmap/map").value
        for qos in (1, LATCHED):
            self.create_subscription(OccupancyGrid, map_topic,
                                     lambda m: setattr(self, "grid_msg", m), qos, callback_group=cb)
        self.create_subscription(Odometry, "/chassis/odom", self._on_odom, 10, callback_group=cb)
        self.create_subscription(PointCloud2, "/front_3d_lidar/lidar_points", self._on_lidar, 2, callback_group=cb)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=cb)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.odom_xy, self.path_m, self.clear = None, 0.0, []
        self.recoveries = 0
        self.done = False
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------------------------------------------ sensors
    def _on_odom(self, m):
        xy = (m.pose.pose.position.x, m.pose.pose.position.y)
        if self.odom_xy is not None:
            self.path_m += math.hypot(xy[0] - self.odom_xy[0], xy[1] - self.odom_xy[1])
        self.odom_xy = xy

    def _on_lidar(self, msg):
        try:
            M = _tf_matrix(self.tf_buffer.lookup_transform(self.base, msg.header.frame_id, Time()))
        except Exception:  # noqa: BLE001
            return
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        pts = pts @ M[:3, :3].T + M[:3, 3]
        pts = pts[(pts[:, 2] > 0.05) & (pts[:, 2] < 0.8)]
        self.clear.append(body_clearance(pts[:, :2]))

    def _robot_xy(self):
        try:
            t = self.tf_buffer.lookup_transform(self.frame, self.base, Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------------------------ goals
    def _goals(self):
        if os.path.exists(self.goals_file):
            goals = json.load(open(self.goals_file))["goals"]
            self.get_logger().info(f"{len(goals)} goals from {self.goals_file}")
            return goals
        graph = json.load(open(self.graph_file))
        while self.grid_msg is None or self._robot_xy() is None:
            self.get_logger().info("waiting for the map and map->base_link ...", throttle_duration_sec=5)
            time.sleep(0.5)
        g, _ = add_structure_walls(grid_from_msg(self.grid_msg), graph["objects"])
        clear = clearance_map(g, graph["objects"])
        robot = self._robot_xy()
        reach = reachable_mask(g, robot, clear=clear)
        poses = []
        for r in sorted(graph["rooms"], key=lambda r: r["id"]):
            if r.get("visited") is False:
                continue
            pose = room_pose(g, r, clear=clear)
            if pose is None:
                continue
            rr, cc = g.to_cell([pose[:2]])
            if reach is not None and not reach[rr[0], cc[0]]:
                continue
            poses.append({"room": r["id"], "name": r.get("name", ""), "x": pose[0], "y": pose[1], "yaw": pose[2]})
        # start at the goal nearest the robot, then spread the rest
        poses.sort(key=lambda q: math.hypot(q["x"] - robot[0], q["y"] - robot[1]))
        goals = spread([(q["x"], q["y"], q) for q in poses], self.n_goals)
        goals = [q for _, _, q in goals]
        os.makedirs(os.path.dirname(self.goals_file), exist_ok=True)
        json.dump({"goals": goals}, open(self.goals_file, "w"), indent=1)
        self.get_logger().info(f"saved {len(goals)} goals to {self.goals_file} (rooms {[q['room'] for q in goals]})")
        return goals

    # ------------------------------------------------------------------------------------ driving
    def _feedback(self, fb):
        self.recoveries = fb.feedback.number_of_recoveries

    def _go(self, q):
        if not self.nav.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("Nav2 navigate_to_pose not available")
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = self.frame, self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(q["x"]), float(q["y"])
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(q["yaw"] / 2), math.cos(q["yaw"] / 2)
        goal.pose = ps
        self.recoveries = 0
        fut = self.nav.send_goal_async(goal, feedback_callback=self._feedback)
        while not fut.done():
            time.sleep(0.05)
        handle = fut.result()
        if not handle.accepted:
            return "rejected"
        res, t0 = handle.get_result_async(), time.monotonic()
        while not res.done():
            if time.monotonic() - t0 > self.timeout:
                handle.cancel_goal_async()
                return "timeout"
            time.sleep(0.1)
        return "success" if res.result().status == GoalStatus.STATUS_SUCCEEDED else "failed"

    def _run(self):
        try:
            goals = self._goals()
            self.get_logger().info(f"[{self.label}] driving to the start (room {goals[0]['room']}), not scored")
            self._go(goals[0])
            legs = []
            for i, q in enumerate(goals[1:], 1):
                self.path_m, self.clear = 0.0, []
                t0 = self.get_clock().now()
                result = self._go(q)
                dt = (self.get_clock().now() - t0).nanoseconds * 1e-9
                c = np.array(self.clear) if self.clear else np.array([np.inf])
                leg = {"leg": i, "room": q["room"], "name": q["name"], "result": result, "time_s": round(dt, 1),
                       "path_m": round(self.path_m, 2), "recoveries": int(self.recoveries),
                       "min_clear_m": round(float(c.min()), 3),
                       "close_frac": round(float((c < 0.10).mean()), 3)}       # share of scans < 10 cm
                legs.append(leg)
                self.get_logger().info(f"[{self.label}] leg {i}/{len(goals) - 1} -> room {q['room']} {q['name']}: "
                                       f"{result}, {leg['time_s']} s, {leg['path_m']} m, "
                                       f"{leg['recoveries']} recoveries, min clearance {leg['min_clear_m']} m")
            ok = [l for l in legs if l["result"] == "success"]
            summary = {"label": self.label, "legs": len(legs), "success": round(len(ok) / max(len(legs), 1), 3),
                       "mean_time_s": round(float(np.mean([l["time_s"] for l in ok])), 1) if ok else None,
                       "mean_path_m": round(float(np.mean([l["path_m"] for l in ok])), 2) if ok else None,
                       "recoveries": sum(l["recoveries"] for l in legs),
                       "min_clear_m": min(l["min_clear_m"] for l in legs) if legs else None,
                       "close_frac": round(float(np.mean([l["close_frac"] for l in legs])), 3) if legs else None}
            os.makedirs(self.out_dir, exist_ok=True)
            out = os.path.join(self.out_dir, f"{self.label}_{time.strftime('%Y%m%d_%H%M%S')}.json")
            json.dump({"summary": summary, "legs": legs, "goals": goals}, open(out, "w"), indent=1)
            self.get_logger().info(f"SUMMARY {json.dumps(summary)}")
            self.get_logger().info(f"wrote {out}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"benchmark failed: {e!r}")
        self.done = True


def main():
    rclpy.init()
    node = NavBenchmark()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        while rclpy.ok() and not node.done:
            ex.spin_once(timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

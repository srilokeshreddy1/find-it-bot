"""Learned local controller: drives Nav2's path with the policy trained in Isaac Lab (Day 7).

Nav2 keeps planning, the behaviour tree, recoveries and the goal check. Only the local controller is
swapped: with `controller:=teacher|student` the launch file remaps Nav2's controller output to
/cmd_vel_nav2, and this node publishes /cmd_vel instead:

  carrot   a point `lookahead` metres along Nav2's global path (/plan) = the policy's goal
  teacher  32 ranges over 360 deg from the 3D LiDAR (points 0.05-0.8 m above the floor, in base_link)
  student  2 x 64 depth columns of the front camera (90 deg), like the student was trained on
  policy   TorchScript (exported/teacher.pt or student.pt) -> action in [-1, 1]^2 -> (v, w) as in training
  gate     publishes only while Nav2's controller is active (a /cmd_vel_nav2 message in the last 0.3 s);
           Nav2's own zero command when the goal is reached passes through

Run inside .venv-perception (torch). Observations are built by nav_core (the training code), loaded
from findit_policy by path so the ROS side can't drift from what the policy was trained on.
"""

from __future__ import annotations

import importlib.util
import math
import os
import time

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformListener

from .ros_image import depth_to_m


def _load_nav_core(path):
    spec = importlib.util.spec_from_file_location("nav_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tf_matrix(t):
    q, tr = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, [tr.x, tr.y, tr.z]
    return M


class LearnedController(Node):
    def __init__(self):
        super().__init__("learned_controller")
        p = self.declare_parameter
        self.mode = p("mode", "teacher").value                       # teacher | student
        root = os.path.expanduser(p("policy_dir", "~/find-it-bot/findit_policy").value)
        self.nc = _load_nav_core(os.path.join(root, "src/findit_policy/tasks/navigation_direct/nav_core.py"))
        self.P = self.nc.NavParams()
        model = os.path.expanduser(p("model", os.path.join(root, "exported", f"{self.mode}.pt")).value)
        self.policy = torch.jit.load(model, map_location="cpu").eval()
        self.lookahead = p("lookahead", 2.0).value
        self.frame = p("global_frame", "map").value
        self.base = p("robot_frame", "base_link").value
        self.band = (p("min_height", 0.05).value, p("max_height", 0.8).value)

        self.path = None
        self.v = self.w = 0.0
        self.last_action = torch.zeros(1, 2)
        self.nav2_cmd_t = 0.0
        self.nav2_cmd = Twist()
        self.rays = None
        self.depth = self.depth_prev = None
        self.info = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(Path, p("plan_topic", "/plan").value, lambda m: setattr(self, "path", m), 2)
        self.create_subscription(Odometry, "/chassis/odom", self._on_odom, 10)
        self.create_subscription(Twist, "/cmd_vel_nav2", self._on_nav2, 10)
        if self.mode == "teacher":
            self.create_subscription(PointCloud2, p("lidar_topic", "/front_3d_lidar/lidar_points").value,
                                     self._on_lidar, 2)
        else:
            self.create_subscription(Image, "/front_stereo_camera/left/depth", self._on_depth, 2)
            self.create_subscription(CameraInfo, "/front_stereo_camera/left/camera_info",
                                     lambda m: setattr(self, "info", m), 2)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_timer(self.P.dt, self._tick)
        self.n_ticks, self.t_report = 0, time.monotonic()
        self.get_logger().info(f"learned controller: {self.mode} policy {model}, lookahead {self.lookahead} m")

    # ------------------------------------------------------------------ inputs
    def _on_odom(self, m):
        self.v, self.w = m.twist.twist.linear.x, m.twist.twist.angular.z

    def _on_nav2(self, m):
        self.nav2_cmd, self.nav2_cmd_t = m, time.monotonic()

    def _points_in_base(self, frame, pts):
        try:
            M = _tf_matrix(self.tf_buffer.lookup_transform(self.base, frame, Time()))
        except Exception:  # noqa: BLE001
            return None
        return pts @ M[:3, :3].T + M[:3, 3]

    def _on_lidar(self, msg):
        pts = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        pts = self._points_in_base(msg.header.frame_id, pts.astype(np.float64))
        if pts is None:
            return
        pts = pts[(pts[:, 2] > self.band[0]) & (pts[:, 2] < self.band[1])]
        R, rmax = self.P.num_rays, self.P.ray_max
        rays = np.full(R, rmax)
        if len(pts):
            ang = np.arctan2(pts[:, 1], pts[:, 0])
            k = np.round(ang / (2 * math.pi / R)).astype(int) % R      # ray 0 = straight ahead, CCW
            np.minimum.at(rays, k, np.hypot(pts[:, 0], pts[:, 1]))
        self.rays = torch.tensor(np.clip(rays, 0, rmax), dtype=torch.float32)[None]

    def _on_depth(self, msg):
        if self.info is None:
            return
        d = depth_to_m(msg).astype(np.float32)
        h, w = d.shape
        K = np.array(self.info.k).reshape(3, 3)
        K[:2] *= np.array([[w / self.info.width], [h / self.info.height]])
        s = 4
        vv, uu = np.mgrid[0:h:s, 0:w:s]
        z = d[::s, ::s]
        ok = np.isfinite(z) & (z > 0.1) & (z < self.P.depth_max)
        pc = np.stack([(uu[ok] - K[0, 2]) / K[0, 0] * z[ok], (vv[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1)
        pts = self._points_in_base(msg.header.frame_id, pc.astype(np.float64))
        if pts is None:
            return
        pts = pts[(pts[:, 2] > self.band[0]) & (pts[:, 2] < self.band[1])]
        P = self.P
        cols = np.full(P.depth_cols, P.depth_max)
        if len(pts):
            cam = np.array([P.depth_x, 0.0])
            rel = pts[:, :2] - cam
            ang = np.arctan2(rel[:, 1], rel[:, 0])
            k = np.floor((P.depth_hfov / 2 - ang) / (P.depth_hfov / P.depth_cols)).astype(int)   # left -> right
            m = (k >= 0) & (k < P.depth_cols)
            np.minimum.at(cols, k[m], np.hypot(rel[m, 0], rel[m, 1]))
        new = torch.tensor(np.clip(cols, 0, P.depth_max), dtype=torch.float32)[None]
        self.depth_prev = self.depth if self.depth is not None else new
        self.depth = new

    # ------------------------------------------------------------------ control
    def _carrot(self, pose_xy):
        """The point `lookahead` metres further along the path than the robot's closest point."""
        if self.path is None or not self.path.poses:
            return None
        pts = np.array([[q.pose.position.x, q.pose.position.y] for q in self.path.poses])
        i = int(np.argmin(np.hypot(*(pts - pose_xy).T)))
        acc = 0.0
        for j in range(i, len(pts) - 1):
            acc += float(np.hypot(*(pts[j + 1] - pts[j])))
            if acc >= self.lookahead:
                return pts[j + 1]
        return pts[-1]

    def _tick(self):
        if time.monotonic() - self.nav2_cmd_t > 0.3:
            return                                         # Nav2's controller isn't running: stay quiet
        nav2_stop = abs(self.nav2_cmd.linear.x) < 1e-4 and abs(self.nav2_cmd.angular.z) < 1e-4
        sensed = self.rays if self.mode == "teacher" else self.depth
        try:
            t = self.tf_buffer.lookup_transform(self.frame, self.base, Time())
        except Exception:  # noqa: BLE001
            return
        x, y = t.transform.translation.x, t.transform.translation.y
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        goal = self._carrot(np.array([x, y]))
        if nav2_stop or goal is None or sensed is None:
            self.cmd_pub.publish(self.nav2_cmd)           # Nav2 says stop (goal reached), or no input yet
            return
        nc = self.nc
        pos, yw = torch.tensor([[x, y]], dtype=torch.float32), torch.tensor([yaw], dtype=torch.float32)
        v, w = torch.tensor([self.v], dtype=torch.float32), torch.tensor([self.w], dtype=torch.float32)
        g = torch.tensor([goal], dtype=torch.float32)
        if self.mode == "teacher":
            obs = nc.observe(pos, yw, v, w, g, self.last_action, self.rays, self.P)
        else:
            obs = nc.observe_student(pos, yw, v, w, g, self.last_action, self.depth, self.depth_prev, self.P)
        with torch.no_grad():
            a = self.policy(obs).clamp(-1, 1)
        self.last_action = a
        cv, cw = nc.action_to_command(a, self.P)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(cv[0]), float(cw[0])
        self.cmd_pub.publish(cmd)
        self.n_ticks += 1
        if time.monotonic() - self.t_report > 10:
            self.get_logger().info(f"{self.n_ticks / (time.monotonic() - self.t_report):.0f} Hz, "
                                   f"cmd v {cmd.linear.x:+.2f} w {cmd.angular.z:+.2f}, carrot "
                                   f"({goal[0]:.1f}, {goal[1]:.1f}), nearest {float(sensed.min()):.2f} m")
            self.n_ticks, self.t_report = 0, time.monotonic()


def main():
    rclpy.init()
    node = LearnedController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

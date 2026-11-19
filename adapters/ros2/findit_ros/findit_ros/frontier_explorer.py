"""Autonomous frontier exploration: RTAB-Map grid in, Nav2 goals out.

Loop (1 Hz):
  - no active goal  -> find frontiers on /rtabmap/map, pick the best, send NavigateToPose
  - active goal     -> cancel it if its frontier has been mapped already, or after a timeout
  - goal failed     -> blacklist that spot so it is not chosen again
  - no frontiers for a few cycles -> exploration complete

The frontier logic lives in findit_core.exploration (plain Python, unit tested);
this node only does ROS I/O.
"""

import math
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from findit_core.exploration import GridInfo, find_frontiers, select_frontier

# Marker for "goal sent, waiting for Nav2 to accept". Compared with `is` only:
# rclpy's ClientGoalHandle overrides __eq__ and crashes when compared with
# anything that is not a goal handle, so never use ==, != or `in` on it.
PENDING = object()


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("frontier_explorer")
        p = self.declare_parameter
        self.map_topic = p("map_topic", "/rtabmap/map").value
        self.global_frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.min_frontier_size = p("min_frontier_size", 20).value       # cells (20 = 1 m at 5 cm)
        # goals at least this far from obstacles: Nova Carter's body reaches 0.6 m behind the wheels,
        # so goals hugging a wall (0.3 m) led into spots where it couldn't turn round and get out
        self.clearance_m = p("clearance_m", 0.45).value
        # goal timeout in ROS (sim) time, scaled with distance: a fixed wall-clock
        # timeout killed every goal > ~20 m away (0.5 m/s at ~0.7x real time)
        self.goal_timeout_s = p("goal_timeout_s", 40.0).value          # base, sim seconds
        self.goal_timeout_per_m = p("goal_timeout_per_m", 4.0).value   # + per metre of straight-line distance
        self.explored_radius_m = p("explored_radius_m", 0.75).value
        self.empty_cycles_to_finish = p("empty_cycles_to_finish", 5).value
        # a failed goal blacklists this whole area: frontier goal points shift as
        # the map grows, so a small radius makes the robot retry the same spot
        self.blacklist_radius_m = p("blacklist_radius_m", 2.0).value
        # when only blacklisted frontiers are left, forget the blacklist and try them again this many times:
        # the map (and so Nav2's plan) has usually changed since they failed, e.g. a corridor that looked
        # blocked from far away is open once the area next to it is mapped
        self.retry_rounds = p("retry_rounds", 1).value
        self.n_failed = 0

        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, self.map_topic, self._on_map, map_qos)
        self.marker_pub = self.create_publisher(MarkerArray, "explore/frontiers", 1)
        done_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.done_pub = self.create_publisher(Bool, "explore/done", done_qos)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")

        self.grid = None
        self.info = None
        self.goal_handle = None
        self.goal_xy = None
        self.goal_sent_at = 0.0
        self.goal_timeout_cur = self.goal_timeout_s
        self.cancelled_by_us = False
        self.blacklist = []
        self.empty_cycles = 0
        self.finished = False
        self.goals_sent = 0
        self.goal_seq = 0
        self.start_time = time.monotonic()

        self.create_timer(1.0, self._tick)
        self.get_logger().info(f"Frontier explorer ready, map: {self.map_topic}")

    # ------------------------------------------------------------------ inputs
    def _on_map(self, msg: OccupancyGrid):
        h, w = msg.info.height, msg.info.width
        self.grid = np.asarray(msg.data, dtype=np.int8).reshape(h, w)
        o = msg.info.origin.position
        self.info = GridInfo(msg.info.resolution, o.x, o.y)

    def _robot_xy(self):
        try:
            t = self.tf_buffer.lookup_transform(self.global_frame, self.robot_frame, Time(),
                                                timeout=Duration(seconds=0.2))
        except Exception as e:  # noqa: BLE001 - any TF failure means "not yet"
            self.get_logger().info(f"Waiting for TF {self.global_frame}->{self.robot_frame}: {e}",
                                   throttle_duration_sec=5.0)
            return None
        return t.transform.translation.x, t.transform.translation.y

    # -------------------------------------------------------------------- loop
    def _tick(self):
        if self.finished or self.grid is None:
            return
        robot = self._robot_xy()
        if robot is None:
            return
        if not self.nav.wait_for_server(timeout_sec=0.0):
            self.get_logger().info("Waiting for Nav2 navigate_to_pose ...", throttle_duration_sec=5.0)
            return

        frontiers = find_frontiers(self.grid, self.info, self.min_frontier_size, self.clearance_m)
        self._publish_markers(frontiers)

        if self.goal_handle is not None:
            self._check_active_goal(frontiers)
            return

        target = select_frontier(frontiers, robot, self.blacklist, blacklist_radius=self.blacklist_radius_m)
        if target is None:
            self.empty_cycles += 1
            if self.empty_cycles >= self.empty_cycles_to_finish:
                if frontiers and self.blacklist and self.retry_rounds > 0:
                    self.retry_rounds -= 1
                    self.get_logger().info(
                        f"Only blacklisted frontiers left ({len(frontiers)}): clearing {len(self.blacklist)} "
                        f"blacklisted areas and retrying them once (the map has grown since they failed)")
                    self.blacklist = []
                    self.empty_cycles = 0
                    return
                self._finish()
            return
        self.empty_cycles = 0
        self._send_goal(target.goal, robot, target.size, len(frontiers))

    def _sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _check_active_goal(self, frontiers):
        timed_out = self._sim_now() - self.goal_sent_at > self.goal_timeout_cur
        if not self._goal_still_frontier(frontiers):
            self.get_logger().info("Goal area already mapped, choosing a new frontier")
            self._cancel()
        elif timed_out:
            self.get_logger().warn("Goal timed out, blacklisting it")
            self._fail()
            self._cancel()

    def _goal_still_frontier(self, frontiers):
        """True if any frontier cell is still within explored_radius_m of the goal."""
        if not frontiers:
            return False
        cells = np.concatenate([f.cells for f in frontiers]).astype(float)
        xs = self.info.origin_x + (cells[:, 1] + 0.5) * self.info.resolution
        ys = self.info.origin_y + (cells[:, 0] + 0.5) * self.info.resolution
        gx, gy = self.goal_xy
        return bool(np.min(np.hypot(xs - gx, ys - gy)) < self.explored_radius_m)

    # ----------------------------------------------------------------- actions
    def _send_goal(self, xy, robot, size, n_frontiers):
        pose = PoseStamped()
        pose.header.frame_id = self.global_frame
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y = xy
        yaw = math.atan2(xy[1] - robot[1], xy[0] - robot[0])  # face away from the robot = into the unknown
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)

        self.goal_xy = xy
        self.goal_sent_at = self._sim_now()
        self.cancelled_by_us = False
        self.goals_sent += 1
        dist = math.hypot(xy[0] - robot[0], xy[1] - robot[1])
        self.goal_timeout_cur = self.goal_timeout_s + self.goal_timeout_per_m * dist
        self.get_logger().info(
            f"Goal #{self.goals_sent}: ({xy[0]:.2f}, {xy[1]:.2f}), {dist:.1f} m away, "
            f"frontier size {size}, {n_frontiers} frontiers left, timeout {self.goal_timeout_cur:.0f} s")
        self.goal_handle = PENDING
        self.goal_seq += 1
        seq = self.goal_seq
        fut = self.nav.send_goal_async(NavigateToPose.Goal(pose=pose))
        fut.add_done_callback(lambda f: self._on_goal_response(f, seq))

    def _on_goal_response(self, fut, seq):
        handle = fut.result()
        if seq != self.goal_seq or self.goal_handle is None:
            # we gave up on this goal while it was being sent: cancel it now
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if not handle.accepted:
            self.get_logger().warn("Goal rejected by Nav2, blacklisting it")
            self._fail()
            self.goal_handle = None
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._on_result(f, seq))

    def _on_result(self, fut, seq):
        if seq != self.goal_seq:
            return  # result of an old goal
        status = fut.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("Reached frontier")
        elif status == GoalStatus.STATUS_CANCELED and self.cancelled_by_us:
            pass
        else:
            self.get_logger().warn(f"Navigation failed (status {status}), blacklisting goal")
            self._fail()
        self.goal_handle = None

    def _fail(self):
        self.blacklist.append(self.goal_xy)
        self.n_failed += 1

    def _cancel(self):
        self.cancelled_by_us = True
        if self.goal_handle is not None and self.goal_handle is not PENDING:
            self.goal_handle.cancel_goal_async()
        self.goal_handle = None

    def _finish(self):
        self.finished = True
        mins = (time.monotonic() - self.start_time) / 60
        known = np.count_nonzero(self.grid >= 0) * self.info.resolution ** 2
        remaining = find_frontiers(self.grid, self.info, self.min_frontier_size, self.clearance_m)
        summary = (f"{self.goals_sent} goals ({self.n_failed} failed) in {mins:.1f} min "
                   f"(wall clock), {known:.0f} m^2 mapped")
        if remaining:
            self.get_logger().warn(
                f"Exploration stopped: {len(remaining)} frontiers left but all unreachable "
                f"(blacklisted). {summary}")
        else:
            self.get_logger().info(f"Exploration complete: {summary}")
        self.done_pub.publish(Bool(data=True))

    # ------------------------------------------------------------------- RViz
    def _publish_markers(self, frontiers):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for i, f in enumerate(frontiers):
            m = Marker()
            m.header.frame_id = self.global_frame
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = "frontiers", i, Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y = f.goal
            m.pose.position.z = 0.2
            m.pose.orientation.w = 1.0
            s = 0.15 + min(f.size, 200) / 400
            m.scale.x = m.scale.y = m.scale.z = s
            is_goal = self.goal_xy is not None and math.hypot(f.goal[0] - self.goal_xy[0],
                                                              f.goal[1] - self.goal_xy[1]) < 0.3
            m.color.r, m.color.g, m.color.b, m.color.a = (0.1, 0.9, 0.1, 1.0) if is_goal else (0.1, 0.5, 1.0, 0.8)
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main():
    rclpy.init()
    node = FrontierExplorer()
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

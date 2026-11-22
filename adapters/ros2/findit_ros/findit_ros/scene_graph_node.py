"""Scene graph node: rooms, objects and relations, live during exploration or from a saved file.

Live (alongside mapping + perception), inside .venv-perception:
    python -m findit_ros.scene_graph_node --ros-args -p use_sim_time:=true
  subscribes  /rtabmap/map (OccupancyGrid), /findit/objects (JSON from the perception node), TF map->base_link
  every `period_s` seconds: build_scene_graph() -> /findit/scene_graph (JSON), /findit/scene_graph/markers
  on Ctrl+C: final build -> <out_dir>/scene_graph.json + scene_graph.png

Viewer (no Isaac, no mapping), e.g. after caption_rooms.py:
    ros2 launch findit_bringup scene_graph_view.launch.py
  -p load:=data/scene_graph/scene_graph.json -p grid_file:=data/maps/office_run6.npz
  publishes the saved graph's markers and the 2D map on /findit/scene_graph/grid (latched)
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray

from findit_core.scene_graph import Grid, build_scene_graph
from findit_core.scene_graph.draw import draw

from .scene_graph_markers import scene_graph_markers

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def grid_from_msg(msg: OccupancyGrid) -> Grid:
    h, w = msg.info.height, msg.info.width
    data = np.asarray(msg.data, dtype=np.int8).reshape(h, w)
    o = msg.info.origin.position
    return Grid(data, np.array([o.x, o.y]), float(msg.info.resolution))


def grid_to_msg(g: Grid, frame: str, stamp) -> OccupancyGrid:
    m = OccupancyGrid()
    m.header.frame_id, m.header.stamp = frame, stamp
    m.info.resolution = float(g.resolution)
    m.info.height, m.info.width = g.grid.shape
    m.info.origin.position.x, m.info.origin.position.y = float(g.origin[0]), float(g.origin[1])
    m.info.origin.orientation.w = 1.0
    m.data = g.grid.astype(np.int8).ravel().tolist()
    return m


class SceneGraphNode(Node):
    def __init__(self):
        super().__init__("findit_scene_graph")
        p = self.declare_parameter
        self.frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.period = p("period_s", 30.0).value
        self.out_dir = os.path.expanduser(p("out_dir", "~/find-it-bot/data/scene_graph").value)
        self.show_near = p("show_near", False).value
        load = p("load", "").value
        grid_file = p("grid_file", "").value

        self.marker_pub = self.create_publisher(MarkerArray, "/findit/scene_graph/markers", LATCHED)
        self.graph_pub = self.create_publisher(String, "/findit/scene_graph", LATCHED)
        self.grid_pub = self.create_publisher(OccupancyGrid, "/findit/scene_graph/grid", LATCHED)
        self.graph = None

        if load:                                           # viewer: publish a saved graph and stop
            self.graph = json.load(open(os.path.expanduser(load)))
            if grid_file:
                self.grid_pub.publish(grid_to_msg(Grid.load(os.path.expanduser(grid_file)), self.frame,
                                                  self.get_clock().now().to_msg()))
            self._publish()
            self.get_logger().info(f"published {load}: {self._summary()}")
            return

        self.grid = None
        self.objects = None
        self.robot_xy = []
        map_topic = p("map_topic", "/rtabmap/map").value
        # both QoS flavours: a latched map (sent once) and a regularly published one
        self.create_subscription(OccupancyGrid, map_topic, self._on_grid, 1)
        self.create_subscription(OccupancyGrid, map_topic, self._on_grid, LATCHED)
        self.create_subscription(String, "/findit/objects", self._on_objects, 2)
        objects_file = os.path.expanduser(p("objects_file", "").value)
        if objects_file:                                   # e.g. data/objects/objects.json after perception stopped
            self.objects = json.load(open(objects_file))
            self.get_logger().info(f"objects from {objects_file}: {len(self.objects['objects'])}")
        keyframes = os.path.expanduser(p("keyframes", "").value)
        if keyframes:                                      # the robot's path so far (rooms entered)
            import glob
            for f in sorted(glob.glob(os.path.join(keyframes, "kf_[0-9][0-9][0-9][0-9].json"))):
                pose = json.load(open(f)).get("pose")
                if pose:
                    self.robot_xy.append(tuple(pose[:2]))
            self.get_logger().info(f"{len(self.robot_xy)} robot poses from {keyframes}")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0, self._track_robot)
        self.create_timer(self.period, self.build)
        self.get_logger().info(f"building the scene graph every {self.period:.0f} s once map + objects arrive")

    def _on_grid(self, msg):
        self.grid = msg

    def _on_objects(self, msg):
        self.objects = json.loads(msg.data)

    def _track_robot(self):
        try:
            t = self.tf_buffer.lookup_transform(self.frame, self.robot_frame, Time())
        except Exception:  # noqa: BLE001
            return
        xy = (t.transform.translation.x, t.transform.translation.y)
        if not self.robot_xy or math.dist(xy, self.robot_xy[-1]) > 0.2:
            self.robot_xy.append(xy)

    def build(self, publish=True):
        if self.grid is None or self.objects is None:
            self.get_logger().info("waiting for /rtabmap/map and /findit/objects", throttle_duration_sec=30.0)
            return None
        t = time.perf_counter()
        g = grid_from_msg(self.grid)
        self.graph, self._seg = build_scene_graph(g, self.objects, robot_xy=self.robot_xy or None)
        self._grid = g
        if publish:
            self._publish()
            self.get_logger().info(f"scene graph in {time.perf_counter() - t:.1f} s: {self._summary()}")
        else:
            print(f"scene graph in {time.perf_counter() - t:.1f} s: {self._summary()}")
        return self.graph

    def _summary(self):
        names = {}
        for r in self.graph["rooms"]:
            names[r["name"]] = names.get(r["name"], 0) + 1
        s = self.graph["stats"]
        return (f"{s['rooms']} rooms ({', '.join(f'{n} {k}' for k, n in sorted(names.items(), key=lambda kv: -kv[1]))}), "
                f"{s['objects']} objects, {s['relations']}")

    def _publish(self):
        self.graph_pub.publish(String(data=json.dumps(self.graph)))
        self.marker_pub.publish(scene_graph_markers(self.graph, self.frame, self.get_clock().now().to_msg(),
                                                    show_near=self.show_near))

    def save(self):
        if self.graph is None or not hasattr(self, "_grid"):
            return
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "scene_graph.json")
        with open(path, "w") as f:
            json.dump(self.graph, f, indent=1)
        np.savez_compressed(os.path.join(self.out_dir, "grid.npz"), grid=self._grid.grid,
                            origin=self._grid.origin, resolution=self._grid.resolution)
        try:
            draw(self.graph, self._seg, self._grid, os.path.join(self.out_dir, "scene_graph.png"))
        except Exception as e:  # noqa: BLE001  (the picture is a convenience)
            print(f"no scene_graph.png: {e}")
        print(f"saved {path} (+ grid.npz, scene_graph.png)")


def main():
    rclpy.init()
    node = SceneGraphNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # after Ctrl+C the ROS context is gone: build once more without publishing, then save
        if hasattr(node, "grid") and node.grid is not None and node.objects is not None:
            try:
                node.build(publish=False)
            except Exception as e:  # noqa: BLE001
                print(f"final build failed ({e}); saving the last one")
            node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

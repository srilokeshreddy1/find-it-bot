"""Find-It agent: a text request -> a goal in the scene graph -> drive there -> check with the VLM.

Run inside .venv-perception, next to mapping + Nav2 + perception + the scene graph node:
    python -m findit_ros.agent_node --ros-args -p use_sim_time:=true
Ask:
    ros2 topic pub --once /findit/query std_msgs/String "data: 'the screen on the desk'"

Per request:
  1. resolve(): local VLM (4-bit) as the reasoner over the scene graph, checked against the graph;
     rule-based matcher if it fails (use_llm:=false for the ablation)
  2. object  -> for the best candidates: stand 0.6-1.5 m from it, facing it; on arrival ask the VLM
                "is there a <target> in this photo?" (front + mast camera); yes = found, no = next candidate
     room    -> drive to the most open spot of the room = done
     search  -> the word is added to the detector's prompts; visit the likely rooms, look around (4 x 90 deg),
                ask the VLM at each heading; also watch the 3D map for a new object with that label
  3. status as JSON on /findit/agent/status; target + standing spot on /findit/agent/markers
The VLM only runs while the robot stands still, so it shares the GPU's time with perception, not its
memory budget beyond ~3 GB (Day 6 measurement: Isaac 5.3 GB + perception 3.7 GB + VLM 4-bit ~3 GB).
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
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from findit_core.exploration.goals import (Occlusion, approach_poses, clearance_map, look_around, reachable_mask,
                                          room_pose, room_viewpoints)
from findit_core.reasoning import resolve
from findit_core.scene_graph.graph import add_structure_walls
from findit_core.reasoning.query import norm_class

from .ros_image import image_to_rgb
from .scene_graph_node import grid_from_msg

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
VERIFY = ('Is there a {target} in this photo? Look carefully, it may be small or partly hidden. '
          'Answer with one word: yes or no.')
# a "yes" is asked again, strictly: the 3B model calls a metal trash can a "cup" (first live test)
CONFIRM = ('Look at this photo closely. Is there really a {target} in it? Answer no if it is something else '
           'that looks similar, for example a trash can, bin, vase, bottle, lamp, or a pot or planter with a plant. '
           'Answer with one word: yes or no.')
# close-ups are cut around where the target should be: ask about the middle, not the background
CENTER = ('Is the object in the middle of this photo a {target}? A pot or planter with a plant, a trash can or a '
          'lamp is not a {target}. Answer with one word: yes or no.')


class Agent(Node):
    def __init__(self):
        super().__init__("findit_agent")
        p = self.declare_parameter
        self.frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.use_llm = p("use_llm", True).value
        self.verify = p("verify", True).value
        self.max_candidates = p("max_candidates", 3).value
        self.max_search_rooms = p("max_search_rooms", 4).value
        self.views_per_room = p("views_per_room", 3).value
        self.nav_timeout = p("nav_timeout_s", 180.0).value
        graph_file = p("scene_graph_file", "").value
        cb = ReentrantCallbackGroup()

        self.graph = json.load(open(graph_file)) if graph_file else None
        self.grid_msg = None
        self.live_objects = []
        self.images = {}
        if self.graph is None:          # no file: follow the live scene graph node
            self.create_subscription(String, "/findit/scene_graph", self._on_graph, LATCHED, callback_group=cb)
        map_topic = p("map_topic", "/rtabmap/map").value
        for qos in (1, LATCHED):        # a regularly published or a latched map
            self.create_subscription(OccupancyGrid, map_topic, lambda m: setattr(self, "grid_msg", m), qos,
                                     callback_group=cb)
        self.create_subscription(String, "/findit/objects", self._on_objects, 2, callback_group=cb)
        self.infos = {}
        for name, topic, info in (("front", "/front_stereo_camera/left/image_raw", "/front_stereo_camera/left/camera_info"),
                                  ("mast", "/mast_camera/image_raw", "/mast_camera/camera_info")):
            self.create_subscription(Image, topic, lambda m, n=name: self.images.__setitem__(n, m), 2,
                                     callback_group=cb)
            self.create_subscription(CameraInfo, info, lambda m, n=name: self.infos.__setitem__(n, m), 2,
                                     callback_group=cb)
        self.create_subscription(String, "/findit/query", self._on_query, 5, callback_group=cb)
        self.status_pub = self.create_publisher(String, "/findit/agent/status", LATCHED)
        self.marker_pub = self.create_publisher(MarkerArray, "/findit/agent/markers", LATCHED)
        self.prompt_pub = self.create_publisher(String, "/findit/perception/add_prompts", 5)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=cb)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.busy = threading.Lock()
        self.photo_dir = os.path.expanduser(p("photo_dir", "~/find-it-bot/data/agent").value)
        # photo memory (keyframes saved while exploring): searched before driving
        self.memory_dir = os.path.expanduser(p("keyframes", "").value)
        self.memory, self.detector = None, None
        self.n_photo = 0

        self.vlm = None
        if self.use_llm or self.verify:
            from findit_core.reasoning.vlm import VLM
            self.get_logger().info("loading the VLM ...")
            self.vlm = VLM(p("model", "Qwen/Qwen2.5-VL-3B-Instruct").value, four_bit=p("four_bit", True).value)
            self.get_logger().info(f"VLM loaded in {self.vlm.load_s:.0f} s, {self.vlm.gpu_gib():.1f} GiB")
        self.get_logger().info('ready: ros2 topic pub --once /findit/query std_msgs/String "data: \'a sofa\'"')

    # ---------------------------------------------------------------------------------- inputs
    def _on_graph(self, msg):
        self.graph = json.loads(msg.data)

    def _on_objects(self, msg):
        self.live_objects = json.loads(msg.data).get("objects", [])

    def _on_query(self, msg):
        if not self.busy.acquire(blocking=False):
            self._status("busy", query=msg.data, note="still working on the previous request")
            return
        threading.Thread(target=self._run, args=(msg.data,), daemon=True).start()

    # ---------------------------------------------------------------------------------- helpers
    def _status(self, state, **kw):
        d = {"state": state, **kw}
        self.status_pub.publish(String(data=json.dumps(d)))
        self.get_logger().info(f"[{state}] " + ", ".join(f"{k}={v}" for k, v in kw.items()))

    def _robot_xy(self):
        try:
            t = self.tf_buffer.lookup_transform(self.frame, self.robot_frame, Time())
            return t.transform.translation.x, t.transform.translation.y
        except Exception:  # noqa: BLE001
            return None

    def _grid(self):
        """The LiDAR map plus the glass partitions / walls the cameras mapped (the LiDAR sees through
        glass: a glass-walled closed room would look reachable)."""
        if self.grid_msg is None:
            return None
        g = grid_from_msg(self.grid_msg)
        if self.graph is not None:
            g, _ = add_structure_walls(g, self.graph["objects"])
        return g

    def _go(self, x, y, yaw) -> bool:
        if not self.nav.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 navigate_to_pose not available")
            return False
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = self.frame, self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        goal.pose = ps
        fut = self.nav.send_goal_async(goal)
        t0 = time.monotonic()
        while not fut.done():
            time.sleep(0.05)
        handle = fut.result()
        if not handle.accepted:
            return False
        res = handle.get_result_async()
        while not res.done():
            if time.monotonic() - t0 > self.nav_timeout:
                handle.cancel_goal_async()
                return False
            time.sleep(0.1)
        return res.result().status == GoalStatus.STATUS_SUCCEEDED

    def _photos(self, obj=None, tiles=False):
        """Per camera: a close-up around the target's 3D box (if known and in view), the whole image, and
        with tiles=True 2 x 2 overlapping tiles at full resolution (searching: small things far away)."""
        from PIL import Image as PILImage
        out = []
        for name in ("front", "mast"):
            m = self.images.get(name)
            if m is None:
                continue
            rgb = image_to_rgb(m)
            if obj is not None:
                crop = self._crop(name, m, rgb, obj)
                if crop is not None:
                    out.append((f"{name} close-up", PILImage.fromarray(crop).resize((448, 448))))
            out.append((name, PILImage.fromarray(rgb).resize((640, 400))))
            if tiles:
                h, w = rgb.shape[:2]
                th, tw = int(h * 0.6), int(w * 0.6)
                for i, (y, x) in enumerate([(0, 0), (0, w - tw), (h - th, 0), (h - th, w - tw)]):
                    out.append((f"{name} tile {i + 1}", PILImage.fromarray(rgb[y:y + th, x:x + tw]).resize((640, 400))))
        return out

    def _crop(self, name, msg, rgb, obj, pad=0.6, min_px=120):
        info = self.infos.get(name)
        if info is None or "bbox_min" not in obj:
            return None
        try:
            t = self.tf_buffer.lookup_transform(msg.header.frame_id, self.frame, Time())
        except Exception:  # noqa: BLE001
            return None
        q, tr = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        lo, hi = np.asarray(obj["bbox_min"], float), np.asarray(obj["bbox_max"], float)
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        pc = corners @ R.T + np.array([tr.x, tr.y, tr.z])
        if (pc[:, 2] <= 0.2).any():
            return None
        K = np.array(info.k).reshape(3, 3)
        sx, sy = rgb.shape[1] / info.width, rgb.shape[0] / info.height       # camera_info may be full size
        u = (K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]) * sx
        v = (K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]) * sy
        cx, cy = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        half = max((u.max() - u.min()), (v.max() - v.min()), min_px) * (1 + pad) / 2
        h, w_ = rgb.shape[:2]
        x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w_))
        y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
        if x1 - x0 < 40 or y1 - y0 < 40:
            return None                                       # not in this camera's view
        return rgb[y0:y1, x0:x1]

    def _sees(self, target, obj=None, tiles=False) -> bool:
        if not self.verify or self.vlm is None:
            return True
        time.sleep(1.0)                                    # let the cameras settle after stopping
        os.makedirs(self.photo_dir, exist_ok=True)
        self.n_photo += 1
        for name, img in self._photos(obj, tiles):
            q = CENTER if "close-up" in name else VERIFY
            ans = self.vlm.ask([img], q.format(target=target), max_new_tokens=5).strip().lower().strip(".")
            if ans.startswith("yes"):
                ans2 = self.vlm.ask([img], CONFIRM.format(target=target), max_new_tokens=5).strip().lower().strip(".")
                ans = "yes" if ans2.startswith("yes") else "yes-then-no"
            img.save(os.path.join(self.photo_dir, f"{self.n_photo:03d}_{name.replace(' ', '_')}_{ans}.jpg"))
            self.get_logger().info(f"  VLM ({name}): is there a {target}? -> {ans}  [{self.n_photo:03d}]")
            if ans == "yes":
                return True
        return False

    def _markers(self, target_xyz=None, stand=None):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for i, (xyz, mtype, rgba, scale) in enumerate(
                [(target_xyz, Marker.SPHERE, (1.0, 0.2, 0.9, 0.9), 0.5),
                 (stand, Marker.ARROW, (0.2, 0.9, 1.0, 0.9), 0.8)]):
            if xyz is None:
                continue
            m = Marker()
            m.header.frame_id, m.header.stamp = self.frame, self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = "agent", i, mtype, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(xyz[0]), float(xyz[1]), \
                float(xyz[2]) if mtype == Marker.SPHERE else 0.3
            yaw = xyz[2] if mtype == Marker.ARROW else 0.0
            m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            m.scale.x = scale
            m.scale.y = m.scale.z = scale if mtype == Marker.SPHERE else 0.15
            m.color.r, m.color.g, m.color.b, m.color.a = rgba
            arr.markers.append(m)
        self.marker_pub.publish(arr)

    # ---------------------------------------------------------------------------------- the request
    def _run(self, query):
        t0 = time.monotonic()
        try:
            if self.graph is None or self._grid() is None:
                self._status("failed", query=query, note="no scene graph or map yet")
                return
            goal = resolve(query, self.graph, self.vlm if self.use_llm else None, log=self.get_logger().info)
            self._status("planned", query=query, type=goal["type"], objects=goal["object_ids"][:5],
                         rooms=goal["room_ids"][:5], target=goal["target"], source=goal["source"],
                         reason=goal["reason"])
            ok, note = {"object": self._object, "room": self._room, "search": self._search}[goal["type"]](goal)
            if not ok and goal["type"] == "object" and goal.get("search_rooms"):
                # every candidate failed the check: look for it in the likely rooms instead
                self._status("searching", query=query, note=f"{note}; searching rooms for {goal['target']}")
                ok, note = self._search({**goal, "room_ids": goal["search_rooms"]})
            self._status("found" if ok else "failed", query=query, note=note,
                         seconds=round(time.monotonic() - t0))
        except Exception as e:  # noqa: BLE001
            self._status("failed", query=query, note=f"error: {e}")
        finally:
            self.busy.release()

    def _object(self, goal, extra=()):
        g = self._grid()
        objs = {o["id"]: o for o in [*self.graph["objects"], *extra]}
        clear = clearance_map(g, self.graph["objects"])
        target = goal["target"] or objs[goal["object_ids"][0]]["label"]
        occ = Occlusion(g, list(objs.values()))
        robot = self._robot_xy()
        reach = reachable_mask(g, robot, clear=clear) if robot else None
        retry = None
        unreachable = []
        for oid in goal["object_ids"][:self.max_candidates]:
            o = objs[oid]
            ranked = approach_poses(g, o, robot_xy=robot, clear=clear, n=3, occ=occ, with_views=True, reach=reach)
            if not ranked:
                # nothing connected to the robot near it: a closed room (seen through glass) or a dead end
                self.get_logger().info(f"#{oid} {o['label']}: no reachable spot near it (closed room?), skipping")
                unreachable.append(oid)
                continue
            retry = retry or (o, ranked[0][0])
            if not ranked[0][1]:
                self.get_logger().info(f"#{oid} {o['label']}: no reachable spot with a clear view of it "
                                       "(hidden behind something); trying the nearest spots anyway")
            for pose, views in ranked:
                self._markers(o["centroid"], pose)
                self._status("driving", to=f"#{oid} {o['label']} in room {o.get('room')}",
                             stand=[round(v, 2) for v in pose], sees_it=views or "no camera")
                reached = self._go(*pose)
                if not reached:
                    # Nav2 couldn't get there (tight spot, goal in the inflated costmap): if the robot is
                    # close anyway, look from where it is; the close-up crop works from a few metres
                    here = self._robot_xy()
                    dist = math.dist(here, o["centroid"][:2]) if here else 99.0
                    self.get_logger().info(f"  couldn't reach that spot (robot {dist:.1f} m from the object)")
                    if dist > 3.5:
                        continue
                if self._sees(target, o):
                    how = "" if reached else " (from where the robot stopped)"
                    return True, f"#{oid} {o['label']} in room {o.get('room')}, confirmed by the VLM{how}"
                self.get_logger().info(f"#{oid}: the VLM doesn't see a {target} from here")
                if views and reached:          # a clear view and still no: the object isn't what we look for
                    break
        if retry is not None:
            # the robot may have been stuck and freed itself since (seen live): one more try at the best spot
            o, pose = retry
            self.get_logger().info(f"  one more try at the best spot for #{o['id']}")
            time.sleep(3.0)
            if self._go(*pose) and self._sees(target, o):
                return True, f"#{o['id']} {o['label']} in room {o.get('room')}, confirmed by the VLM (second try)"
        if unreachable and len(unreachable) == len(goal["object_ids"][:self.max_candidates]):
            return False, f"{target} seen at {unreachable} but no way to get there (closed room)"
        return False, f"none of {goal['object_ids'][:self.max_candidates]} confirmed"

    def _room(self, goal):
        g = self._grid()
        rooms = {r["id"]: r for r in self.graph["rooms"]}
        clear = clearance_map(g, self.graph["objects"])
        for rid in goal["room_ids"][:3]:
            r = rooms[rid]
            if r.get("visited") is False:
                self.get_logger().info(f"room {rid} {r['name']}: closed (never entered), skipping")
                continue
            pose = room_pose(g, r, clear=clear)
            if pose is None:
                continue
            self._markers(None, pose)
            self._status("driving", to=f"room {rid} {r['name']}", stand=[round(v, 2) for v in pose])
            if self._go(*pose):
                return True, f"in room {rid} {r['name']}"
        return False, "could not reach the room"

    def _recall(self, goal):
        """Look for the target in the photos taken while exploring; returns objects to drive to."""
        if not self.memory_dir or self.vlm is None:
            return []
        from findit_core.reasoning.memory import load_keyframes, recall
        if self.memory is None:
            from findit_core.perception.pipeline import _Detector
            self.memory = load_keyframes(self.memory_dir)
            self.detector = _Detector("yoloworld:yolov8x-worldv2.pt", 0.05, 0.25, "cuda")
            self.get_logger().info(f"photo memory: {len(self.memory)} keyframes from {self.memory_dir}")
        rooms = {r["id"]: r for r in self.graph["rooms"]}
        self._status("remembering", target=goal["target"], photos=len(self.memory))
        return recall(goal["target"], self.memory, self.detector, self.vlm,
                      rooms_first=[rooms[i] for i in goal["room_ids"] if i in rooms], known=self.graph["objects"],
                      log=self.get_logger().info)

    def _search(self, goal):
        target = goal["target"]
        self.prompt_pub.publish(String(data=target))          # perception starts looking for it too
        # 1. photo memory: has the robot already seen one while exploring?
        cands = self._recall(goal)
        if cands:
            self._status("remembered", target=target, n=len(cands),
                         at=[[round(v, 1) for v in c["centroid"][:2]] for c in cands], photos=cands[0]["photos"][:3])
            ok, note = self._object({**goal, "object_ids": [c["id"] for c in cands]}, extra=cands)
            if ok:
                return ok, note + " (found in the photo memory)"
            self.get_logger().info(f"  photo memory leads didn't work out ({note}); searching rooms")
        # 2. drive around the likely rooms and look
        g = self._grid()
        rooms = {r["id"]: r for r in self.graph["rooms"]}
        clear = clearance_map(g, self.graph["objects"])
        visited = 0
        for rid in goal["room_ids"]:
            r = rooms[rid]
            if r.get("visited") is False:
                continue
            found = self._new_object(target)
            if found:                       # perception has mapped one since the word was added: go to it
                self._status("mapped", target=target, at=np.round(found["centroid"][:2], 1).tolist())
                return self._object({**goal, "object_ids": [found["id"]]}, extra=[found])
            points = room_viewpoints(g, r, clear=clear, max_points=self.views_per_room)
            self._status("searching", room=f"{rid} {r['name']}", target=target, viewpoints=len(points))
            reached = False
            for pose in points:
                self._markers(None, pose)
                if not self._go(*pose):
                    continue
                reached = True
                for view in look_around(*pose, n=4):
                    if view != pose and not self._go(*view):
                        continue
                    if self._sees(target, tiles=True):
                        # a yes from afar is only a lead: the detector (which now knows the word) has to
                        # place it in the 3D map, then it is checked up close (the 3B VLM sees cups in
                        # building models and bins)
                        found = self._wait_for_detection(target, pose)
                        if found:
                            self._status("lead", target=target, at=np.round(found["centroid"][:2], 1).tolist())
                            ok, note = self._object({**goal, "object_ids": [found["id"]]}, extra=[found])
                            if ok:
                                return ok, note
                        else:
                            self.get_logger().info("  VLM yes, but the detector doesn't find it: ignored")
                    found = self._new_object(target)
                    if found:
                        self._status("mapped", target=target, at=np.round(found["centroid"][:2], 1).tolist())
                        return self._object({**goal, "object_ids": [found["id"]]}, extra=[found])
            visited += reached
            if visited >= self.max_search_rooms:
                break
        return False, f"no {target} in {visited} rooms searched"

    def _wait_for_detection(self, target, pose, wait_s: float = 8.0):
        """After a VLM yes: turn a little left and right (new keyframes for the detector) and wait for a
        mapped object with the target's label within 8 m."""
        x, y, yaw = pose
        t0 = time.monotonic()
        for dyaw in (0.0, 0.3, -0.3):
            if dyaw:
                self._go(x, y, yaw + dyaw)
            while time.monotonic() - t0 < wait_s * (1 + abs(dyaw) * 3):
                o = self._new_object(target, near=(x, y), max_m=8.0)
                if o:
                    return o
                time.sleep(0.5)
        return None

    def _new_object(self, target, near=None, max_m=None):
        hits = [o for o in self.live_objects
                if o.get("kind", "object") == "object" and norm_class(o["label"]) == norm_class(target)]
        if near is not None:
            hits = [o for o in hits if math.dist(o["centroid"][:2], near) <= (max_m or 1e9)]
            hits.sort(key=lambda o: math.dist(o["centroid"][:2], near))
        return hits[0] if hits else None


def main():
    rclpy.init()
    node = Agent()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

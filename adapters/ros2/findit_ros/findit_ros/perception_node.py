"""Live open-vocabulary perception and 3D object mapping on keyframes.

RGB from the robot's front-left camera -> (keyframe?) -> Grounding DINO + SAM 2 + CLIP
-> /findit/perception/image (overlay for RViz) and /findit/perception/detections (JSON)
-> (Day 4) masks + depth + camera pose -> findit_core.mapping.ObjectMap
-> /findit/objects/markers (RViz boxes, labels, points) and /findit/objects (JSON),
   saved to <objects_dir>/objects.json + objects.npz every few keyframes and on exit.

With -p save_dir:=<folder>, every keyframe is also saved as a matched set:
    kf_0007_rgb.png        camera image (as fed to the pipeline)
    kf_0007_depth.png      depth, colour-coded (near = warm, far = cool, black = no data)
    kf_0007_depth.npy      depth in metres (float32), same size as the RGB
    kf_0007_overlay.png    boxes + labels + scores + SAM 2 masks
    kf_0007_panel.png      the three side by side (for reports)
    kf_0007.json           detections, pose, camera pose + intrinsics, timings
    kf_0007_masks.npz      SAM 2 masks + CLIP features (offline replay of the 3D mapping)

Runs inside .venv-perception (torch, transformers), with ROS sourced:
    source ~/find-it-bot/.venv-perception/bin/activate
    python -m findit_ros.perception_node --ros-args -p use_sim_time:=true
"""

import json
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray

from findit_core.mapping import ObjectMap
from findit_core.perception import KeyframeSelector, PerceptionPipeline, draw_detections
from findit_core.perception.prompts import CLIP_TEMPLATE, OFFICE_PROMPTS, STRUCTURE

from .object_markers import object_markers, transform_to_matrix
from .ros_image import depth_to_m, image_to_rgb, rgb_to_image

# Office scene objects + "catch" words for building parts (findit_core.perception.prompts).
# Warehouse (Day 3): findit_core.perception.prompts.WAREHOUSE_PROMPTS
DEFAULT_PROMPTS = ", ".join(OFFICE_PROMPTS)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("findit_perception")
        p = self.declare_parameter
        self.prompts = [s.strip() for s in p("prompts", DEFAULT_PROMPTS).value.split(",") if s.strip()]
        rgb_topic = p("rgb_topic", "/front_stereo_camera/left/image_raw").value
        depth_topic = p("depth_topic", "/front_stereo_camera/left/depth").value
        self.save_dir = os.path.expanduser(p("save_dir", "").value)
        self.depth_max_vis = p("depth_max_vis", 8.0).value      # metres mapped to the end of the colour scale
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
        self.global_frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.scale = p("image_scale", 0.5).value               # 1920x1200 -> 960x600
        self.every_frame = p("every_frame", False).value       # True: ignore keyframe logic (benchmark)
        self.keyframes = KeyframeSelector(p("min_translation", 0.5).value,
                                          p("min_rotation_deg", 15.0).value,
                                          p("max_interval_s", 10.0).value)
        # 3D object mapping (Day 4)
        self.map_objects = p("map_objects", True).value
        info_topic = p("camera_info_topic", "/front_stereo_camera/left/camera_info").value
        self.objects_dir = os.path.expanduser(p("objects_dir", "~/find-it-bot/data/objects").value)
        self.objects = ObjectMap(voxel=p("voxel", 0.05).value,
                                 max_depth=p("max_depth", 6.0).value,
                                 min_views=p("min_views", 3).value,
                                 min_score=p("min_score", 0.4).value,
                                 min_z=p("min_z", 0.05).value, max_z=p("max_z", 2.5).value)
        self.save_objects_every = p("save_objects_every", 5).value
        self.clip_weight = p("clip_weight", 0.0).value          # CLIP second opinion on labels: off, it did not help (Day 4 eval)
        self.cam_info = None
        if self.map_objects:
            os.makedirs(self.objects_dir, exist_ok=True)

        self.get_logger().info(f"Loading models (prompts: {', '.join(self.prompts)}) ...")
        t = time.perf_counter()
        # detector: YOLO-World since the Day 4 comparison (same F1 as Grounding DINO tiny, higher precision,
        # 20 Hz vs 5.8 Hz, less GPU). Grounding DINO: -p detector:=IDEA-Research/grounding-dino-tiny -p box_threshold:=0.3
        detector = p("detector", "yoloworld:yolov8x-worldv2.pt").value
        box_threshold = p("box_threshold", 0.10).value
        # optional second detector, e.g. -p second_detector:=IDEA-Research/grounding-dino-tiny
        #   ensemble "split": it only looks for doors / lifts / walls (every `second_every` keyframes)
        #   ensemble "union": both detectors look for everything
        second = p("second_detector", "").value or None
        self.pipe = PerceptionPipeline(detector_id=detector, box_threshold=box_threshold,
                                       second_detector_id=second,
                                       second_threshold=p("second_threshold", 0.30).value,
                                       ensemble=p("ensemble", "split").value,
                                       second_every=p("second_every", 3).value)
        self.get_logger().info(f"Models loaded in {time.perf_counter() - t:.1f} s on {self.pipe.device}")
        if self.map_objects and self.clip_weight > 0:
            feats = self.pipe.encode_text([CLIP_TEMPLATE.format(x) for x in self.prompts])
            self.objects.structure_labels = set(STRUCTURE)
            self.objects.set_text_features(self.prompts, feats, self.clip_weight)
            self.get_logger().info(f"CLIP label check on (weight {self.clip_weight}, {len(self.prompts)} labels)")

        self.img_pub = self.create_publisher(Image, "/findit/perception/image", 2)
        self.det_pub = self.create_publisher(String, "/findit/perception/detections", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/findit/objects/markers", 2)
        self.objects_pub = self.create_publisher(String, "/findit/objects", 2)
        self.create_subscription(CameraInfo, info_topic, lambda m: setattr(self, "cam_info", m), 2)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest = None
        self.create_subscription(Image, rgb_topic, lambda m: setattr(self, "latest", m), 2)
        self.depth_buf = deque(maxlen=10)                       # recent depth images, matched by stamp
        # (lambda, not depth_buf.append: rclpy inspects the callback signature and
        # cannot do that for builtin methods)
        self.create_subscription(Image, depth_topic, lambda m: self.depth_buf.append(m), 5)

        self.worker = ThreadPoolExecutor(max_workers=1)
        self.busy = threading.Event()
        self.n_done, self.t_start, self.pipe_times = 0, time.monotonic(), []
        self.create_timer(0.05, self._tick)
        self.create_timer(10.0, self._report)

    def _pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.global_frame, self.robot_frame, Time(),
                                                timeout=Duration(seconds=0.05))
        except Exception:  # noqa: BLE001
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def _tick(self):
        if self.latest is None or self.busy.is_set():
            return
        pose = self._pose()
        if pose is None and not self.every_frame:
            self.get_logger().info(f"Waiting for TF {self.global_frame}->{self.robot_frame}",
                                   throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.every_frame and not self.keyframes.check(*pose, now):
            return
        self.busy.set()
        self.worker.submit(self._process, self.latest, pose)

    def _matching_depth(self, msg):
        """Depth image with the stamp closest to the RGB image (None if > 0.1 s apart)."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        best, best_dt = None, 0.1
        for d in list(self.depth_buf):
            dt = abs(d.header.stamp.sec + d.header.stamp.nanosec * 1e-9 - t)
            if dt <= best_dt:
                best, best_dt = d, dt
        return best

    def _process(self, msg, pose):
        try:
            from PIL import Image as PILImage
            rgb = image_to_rgb(msg)
            if self.scale != 1.0:
                h, w = rgb.shape[:2]
                rgb = np.asarray(PILImage.fromarray(rgb).resize((int(w * self.scale), int(h * self.scale))))
            dets = self.pipe(rgb, self.prompts)
            self.pipe_times.append(self.pipe.timings["total"])
            overlay = draw_detections(rgb, dets)
            self.img_pub.publish(rgb_to_image(overlay, msg.header))
            h, w = rgb.shape[:2]
            depth_msg = self._matching_depth(msg)
            depth = None
            if depth_msg is not None:
                import cv2
                depth = cv2.resize(depth_to_m(depth_msg), (w, h), interpolation=cv2.INTER_NEAREST)
            K = self._intrinsics(w, h)
            T_cam = self._camera_pose(msg)
            payload = {
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame_id": msg.header.frame_id,
                "pose": None if pose is None else [round(v, 3) for v in pose],
                "camera_pose": None if T_cam is None else np.round(T_cam, 5).tolist(),
                "K": None if K is None else np.round(K, 3).tolist(),
                "image_scale": self.scale,
                "timings_ms": {k: round(v * 1000, 1) for k, v in self.pipe.timings.items()},
                "detections": [d.to_dict() for d in dets],
            }
            self.det_pub.publish(String(data=json.dumps(payload)))
            map_note = ""
            if self.map_objects:
                map_note = self._update_map(dets, depth, K, T_cam, msg.header.stamp)
            if self.save_dir:
                self._save(rgb, overlay, depth, depth_msg, dets, payload)
            self.n_done += 1
            labels = ", ".join(f"{d.label} {d.score:.2f}" for d in dets) or "nothing"
            self.get_logger().info(f"keyframe {self.n_done}: {len(dets)} objects in "
                                   f"{self.pipe.timings['total'] * 1000:.0f} ms -> {labels}{map_note}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"perception failed: {e!r}")
        finally:
            self.busy.clear()

    # ------------------------------------------------------------ 3D mapping
    def _intrinsics(self, w, h):
        """Camera matrix scaled from the camera_info size to the processed image size."""
        info = self.cam_info
        if info is None or info.width == 0:
            return None
        K = np.array(info.k, dtype=np.float64).reshape(3, 3)
        sx, sy = w / info.width, h / info.height
        K[0, 0] *= sx
        K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        K[1, 1] *= sy
        K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        return K

    def _camera_pose(self, msg):
        """map <- camera optical frame, at the time the image was taken."""
        try:
            t = self.tf_buffer.lookup_transform(self.global_frame, msg.header.frame_id,
                                                Time.from_msg(msg.header.stamp),
                                                timeout=Duration(seconds=0.3))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no camera pose for this keyframe: {e}", throttle_duration_sec=5.0)
            return None
        return transform_to_matrix(t.transform)

    def _update_map(self, dets, depth, K, T_cam, stamp):
        missing = [n for n, v in (("depth", depth), ("camera_info", K), ("camera pose", T_cam)) if v is None]
        if missing:
            self.get_logger().warn(f"3D mapping skipped: no {', '.join(missing)}", throttle_duration_sec=5.0)
            return " | map: skipped"
        t = time.perf_counter()
        self.objects.integrate(dets, depth, K, T_cam)
        ms = (time.perf_counter() - t) * 1000
        stable = self.objects.stable_objects()
        self.marker_pub.publish(object_markers(stable, self.global_frame, stamp))
        self.objects_pub.publish(String(data=json.dumps(self.objects.to_json())))
        if self.save_objects_every and self.objects.n_frames % self.save_objects_every == 0:
            self.save_objects()
        return f" | map: {len(stable)} stable / {len(self.objects.objects)} objects ({ms:.0f} ms)"

    def save_objects(self):
        if not self.map_objects or self.objects.n_frames == 0:
            return
        prefix = os.path.join(self.objects_dir, "objects")
        self.objects.save(prefix)
        self.objects.save(prefix + "_all", stable_only=False)

    def _save(self, rgb, overlay, depth, depth_msg, dets, payload):
        import cv2
        from PIL import Image as PILImage

        h, w = rgb.shape[:2]
        base = os.path.join(self.save_dir, f"kf_{self.n_done:04d}")
        if dets:
            np.savez_compressed(base + "_masks.npz",
                                masks=np.stack([d.mask for d in dets]),
                                clip=np.stack([d.clip for d in dets]) if dets[0].clip is not None else np.zeros(0),
                                labels=np.array([d.label for d in dets]),
                                scores=np.array([d.score for d in dets]))
        if depth is not None:
            np.save(base + "_depth.npy", depth.astype(np.float32))
            valid = np.isfinite(depth) & (depth > 0)
            d8 = (255 * (1 - np.clip(np.nan_to_num(depth) / self.depth_max_vis, 0, 1))).astype(np.uint8)
            depth_vis = cv2.cvtColor(cv2.applyColorMap(d8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
            depth_vis[~valid] = 0
            payload["depth_stamp_dt_ms"] = round(abs(
                (depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9) - payload["stamp"]) * 1000, 1)
        else:
            depth_vis = np.zeros_like(rgb)
            payload["depth_stamp_dt_ms"] = None
        PILImage.fromarray(rgb).save(base + "_rgb.png")
        PILImage.fromarray(depth_vis).save(base + "_depth.png")
        PILImage.fromarray(overlay).save(base + "_overlay.png")

        def titled(img, title):
            img = img.copy()
            cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 0), -1)
            cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            return img
        n = len(payload["detections"])
        panel = np.concatenate([
            titled(rgb, "RGB camera"),
            titled(depth_vis, f"Depth (0-{self.depth_max_vis:.0f} m: near warm, far cool)"),
            titled(overlay, f"Grounding DINO + SAM 2: {n} objects, {payload['timings_ms']['total']:.0f} ms"),
        ], axis=1)
        PILImage.fromarray(panel).save(base + "_panel.png")
        with open(base + ".json", "w") as f:
            json.dump(payload, f, indent=1)

    def _report(self):
        if not self.pipe_times:
            return
        import torch
        mean = sum(self.pipe_times) / len(self.pipe_times)
        rate = self.n_done / (time.monotonic() - self.t_start)
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        self.get_logger().info(f"pipeline {mean * 1000:.0f} ms ({1 / mean:.1f} Hz max), "
                               f"keyframes processed {rate:.2f}/s, peak GPU {mem:.2f} GiB")
        self.pipe_times.clear()


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.worker.shutdown(wait=True)
        if node.map_objects and node.objects.n_frames:
            node.objects.refine(full=True)             # final clean-up pass over the whole map
        node.save_objects()
        if node.map_objects and node.objects.n_frames:
            node.get_logger().info(f"saved {len(node.objects.stable_objects())} stable objects to "
                                   f"{node.objects_dir}/objects.json")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

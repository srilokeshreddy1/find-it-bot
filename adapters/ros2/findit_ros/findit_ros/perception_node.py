"""Live open-vocabulary perception and 3D object mapping on keyframes, from one or more cameras.

Cameras (-p cameras:="front,mast"; table CAMERAS below):
    front  front Hawk, left eye: low (0.35 m), 1920x1200 -> processed at 960x600
    mast   virtual mast camera (tools/add_mast_camera.py): 1.3 m, tilted 20 deg down, 960x600
On every keyframe (robot moved 0.5 m / turned 15 deg / 10 s), each camera's latest image goes through
the detector -> SAM 2 -> CLIP and into ONE shared 3D object map.

RGB -> (keyframe?) -> detector + SAM 2 + CLIP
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
    kf_0007.json           camera name, detections, pose, camera pose + intrinsics, timings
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

from findit_core.eval.metrics import parse_gates
from findit_core.mapping import ObjectMap
from findit_core.perception import KeyframeSelector, PerceptionPipeline, draw_detections
from findit_core.perception.prompts import CLIP_TEMPLATE, OFFICE_PROMPTS, STRUCTURE

from .object_markers import object_markers, transform_to_matrix
from .ros_image import depth_to_m, image_to_rgb, rgb_to_image

# Office scene objects + "catch" words for building parts (findit_core.perception.prompts).
# Warehouse (Day 3): findit_core.perception.prompts.WAREHOUSE_PROMPTS
DEFAULT_PROMPTS = ", ".join(OFFICE_PROMPTS)

# name -> (rgb topic, depth topic, camera_info topic, scale applied before perception)
CAMERAS = {
    "front": ("/front_stereo_camera/left/image_raw", "/front_stereo_camera/left/depth",
              "/front_stereo_camera/left/camera_info", 0.5),          # 1920x1200 -> 960x600
    "mast": ("/mast_camera/image_raw", "/mast_camera/depth", "/mast_camera/camera_info", 1.0),  # 960x600
}


class _Camera:
    """Latest image, recent depth images and intrinsics of one camera."""

    def __init__(self, name, scale):
        self.name, self.scale = name, scale
        self.latest = None
        self.info = None
        self.depth_buf = deque(maxlen=30)   # ~1 s at 30 Hz
        self.n_done = 0


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("findit_perception")
        p = self.declare_parameter
        self.prompts = [s.strip() for s in p("prompts", DEFAULT_PROMPTS).value.split(",") if s.strip()]
        cam_names = [c.strip() for c in p("cameras", "front").value.split(",") if c.strip()]
        unknown = [c for c in cam_names if c not in CAMERAS]
        if unknown:
            raise ValueError(f"unknown cameras {unknown}; known: {list(CAMERAS)}")
        self.save_dir = os.path.expanduser(p("save_dir", "").value)
        self.depth_max_vis = p("depth_max_vis", 8.0).value      # metres mapped to the end of the colour scale
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
        self.global_frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.every_frame = p("every_frame", False).value       # True: ignore keyframe logic (benchmark)
        self.keyframes = KeyframeSelector(p("min_translation", 0.5).value,
                                          p("min_rotation_deg", 15.0).value,
                                          p("max_interval_s", 10.0).value)
        # 3D object mapping (Day 4)
        self.map_objects = p("map_objects", True).value
        self.objects_dir = os.path.expanduser(p("objects_dir", "~/find-it-bot/data/objects").value)
        self.objects = ObjectMap(voxel=p("voxel", 0.05).value,
                                 max_depth=p("max_depth", 6.0).value,
                                 min_views=p("min_views", 3).value,
                                 min_score=p("min_score", 0.4).value,
                                 min_z=p("min_z", 0.05).value, max_z=p("max_z", 2.5).value,
                                 # noisy labels kept out of the stable map (still in objects_all.json):
                                 # YOLO-World's "cabinet" was wrong 21 of 22 times (walls, desk fronts, doors)
                                 label_gates=parse_gates(
                                     [g for g in p("label_gates", "cabinet=drop").value.split(",") if g.strip()]))
        self.save_objects_every = p("save_objects_every", 5).value
        self.clip_weight = p("clip_weight", 0.0).value          # CLIP second opinion on labels: off, it did not help (Day 4 eval)
        if self.map_objects:
            os.makedirs(self.objects_dir, exist_ok=True)

        self.get_logger().info(f"Loading models (prompts: {', '.join(self.prompts)}) ...")
        t = time.perf_counter()
        # detector: YOLO-World since the Day 4 comparison (same F1 as Grounding DINO tiny, higher precision,
        # 20 Hz vs 5.8 Hz, less GPU). Grounding DINO: -p detector:=IDEA-Research/grounding-dino-tiny -p box_threshold:=0.3
        detector = p("detector", "yoloworld:yolov8x-worldv2.pt").value
        box_threshold = p("box_threshold", 0.10).value
        # second detector (default: Grounding DINO tiny, split mode; -p second_detector:="" turns it off)
        #   ensemble "split": it only looks for doors / lifts / walls (every `second_every` keyframes)
        #   ensemble "union": both detectors look for everything
        second = p("second_detector", "IDEA-Research/grounding-dino-tiny").value or None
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
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cams = []
        self.cam_img_pubs = {}
        for name in cam_names:
            rgb_t, depth_t, info_t, scale = CAMERAS[name]
            cam = _Camera(name, scale)
            # (lambdas with default args bind each camera; rclpy cannot inspect builtin methods like append)
            self.create_subscription(Image, rgb_t, lambda m, c=cam: setattr(c, "latest", m), 2)
            self.create_subscription(Image, depth_t, lambda m, c=cam: c.depth_buf.append(m), 5)
            self.create_subscription(CameraInfo, info_t, lambda m, c=cam: setattr(c, "info", m), 2)
            self.cam_img_pubs[name] = self.create_publisher(Image, f"/findit/perception/{name}/image", 2)
            self.cams.append(cam)
        # open vocabulary at run time: the agent adds words it is asked to find ("coffee mug")
        self.create_subscription(String, "/findit/perception/add_prompts", self._on_add_prompts, 5)
        self.get_logger().info("cameras: " + ", ".join(f"{c.name} ({CAMERAS[c.name][0]})" for c in self.cams))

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
        if self.busy.is_set() or not any(c.latest is not None for c in self.cams):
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
        # Pick each camera's depth NOW. The second camera is processed ~0.5 s later (after the first
        # camera's detector, map update and save), by which time its depth buffer has moved past the
        # RGB stamp. That bug left the mast camera with no depth in run 5.
        jobs = [(c, c.latest, self._matching_depth(c, c.latest)) for c in self.cams if c.latest is not None]
        self.worker.submit(self._process_all, jobs, pose)

    def _process_all(self, jobs, pose):
        try:
            for cam, msg, depth_msg in jobs:
                self._process(cam, msg, depth_msg, pose)
        finally:
            self.busy.clear()

    def _report_depth_gap(self, cam, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        stamps = [d.header.stamp.sec + d.header.stamp.nanosec * 1e-9 for d in list(cam.depth_buf)]
        if not stamps:
            why = f"no depth received on {CAMERAS[cam.name][1]}"
        else:
            why = (f"closest depth is {min(abs(s - t) for s in stamps) * 1000:.0f} ms from the RGB "
                   f"({len(stamps)} buffered, {min(stamps) - t:+.2f} to {max(stamps) - t:+.2f} s)")
        self.get_logger().warn(f"[{cam.name}] no matching depth: {why}", throttle_duration_sec=5.0)

    @staticmethod
    def _matching_depth(cam, msg):
        """Depth image with the stamp closest to the RGB image (None if > 0.1 s apart)."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        best, best_dt = None, 0.1
        for d in list(cam.depth_buf):
            dt = abs(d.header.stamp.sec + d.header.stamp.nanosec * 1e-9 - t)
            if dt <= best_dt:
                best, best_dt = d, dt
        return best

    def _process(self, cam, msg, depth_msg, pose):
        try:
            from PIL import Image as PILImage
            rgb = image_to_rgb(msg)
            if cam.scale != 1.0:
                h, w = rgb.shape[:2]
                rgb = np.asarray(PILImage.fromarray(rgb).resize((int(w * cam.scale), int(h * cam.scale))))
            dets = self.pipe(rgb, self.prompts)
            self.pipe_times.append(self.pipe.timings["total"])
            overlay = draw_detections(rgb, dets)
            out = rgb_to_image(overlay, msg.header)
            self.cam_img_pubs[cam.name].publish(out)
            if cam is self.cams[0]:
                self.img_pub.publish(out)                       # RViz "Perception" panel: first camera
            h, w = rgb.shape[:2]
            depth = None
            if depth_msg is None:
                self._report_depth_gap(cam, msg)
            else:
                import cv2
                depth = cv2.resize(depth_to_m(depth_msg), (w, h), interpolation=cv2.INTER_NEAREST)
            K = self._intrinsics(cam, w, h)
            T_cam = self._camera_pose(msg)
            payload = {
                "camera": cam.name,
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame_id": msg.header.frame_id,
                "pose": None if pose is None else [round(v, 3) for v in pose],
                "camera_pose": None if T_cam is None else np.round(T_cam, 5).tolist(),
                "K": None if K is None else np.round(K, 3).tolist(),
                "image_scale": cam.scale,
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
            cam.n_done += 1
            labels = ", ".join(f"{d.label} {d.score:.2f}" for d in dets) or "nothing"
            self.get_logger().info(f"[{cam.name}] keyframe {self.n_done}: {len(dets)} objects in "
                                   f"{self.pipe.timings['total'] * 1000:.0f} ms -> {labels}{map_note}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"[{cam.name}] perception failed: {e!r}")

    # ------------------------------------------------------------ 3D mapping
    @staticmethod
    def _intrinsics(cam, w, h):
        """Camera matrix scaled from the camera_info size to the processed image size."""
        info = cam.info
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

    def _on_add_prompts(self, msg):
        new = [w.strip().lower() for w in msg.data.split(",") if w.strip() and w.strip().lower() not in self.prompts]
        if new:
            self.prompts += new
            for w in new:       # a searched-for word: one sighting is enough to report it (the agent checks it)
                self.objects.label_gates[w] = (1, 0.2)
                self.objects.label_min_points[w] = 5
            self.get_logger().info(f"added prompts {new} ({len(self.prompts)} in total)")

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
            titled(overlay, f"{payload['camera']}: detector + SAM 2: {n} objects, "
                            f"{payload['timings_ms']['total']:.0f} ms"),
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
        per_cam = ", ".join(f"{c.name} {c.n_done}" for c in self.cams)
        self.get_logger().info(f"pipeline {mean * 1000:.0f} ms ({1 / mean:.1f} Hz max), "
                               f"images processed {rate:.2f}/s ({per_cam}), peak GPU {mem:.2f} GiB")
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

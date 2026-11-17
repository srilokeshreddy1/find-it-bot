"""Live open-vocabulary perception on keyframes.

RGB from the robot's front-left camera -> (keyframe?) -> Grounding DINO + SAM 2 + CLIP
-> /findit/perception/image (overlay for RViz) and /findit/perception/detections (JSON).

Runs inside .venv-perception (torch, transformers), with ROS sourced:
    source ~/find-it-bot/.venv-perception/bin/activate
    python -m findit_ros.perception_node --ros-args -p use_sim_time:=true
"""

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from findit_core.perception import KeyframeSelector, PerceptionPipeline, draw_detections

from .ros_image import image_to_rgb, rgb_to_image

DEFAULT_PROMPTS = ("forklift, cardboard box, barrel, pallet, shelf, fire extinguisher, "
                   "trash bin, crate, bucket, ladder, chair, table")


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("findit_perception")
        p = self.declare_parameter
        self.prompts = [s.strip() for s in p("prompts", DEFAULT_PROMPTS).value.split(",") if s.strip()]
        rgb_topic = p("rgb_topic", "/front_stereo_camera/left/image_raw").value
        self.global_frame = p("global_frame", "map").value
        self.robot_frame = p("robot_frame", "base_link").value
        self.scale = p("image_scale", 0.5).value               # 1920x1200 -> 960x600
        self.every_frame = p("every_frame", False).value       # True: ignore keyframe logic (benchmark)
        self.keyframes = KeyframeSelector(p("min_translation", 0.5).value,
                                          p("min_rotation_deg", 15.0).value,
                                          p("max_interval_s", 10.0).value)

        self.get_logger().info(f"Loading models (prompts: {', '.join(self.prompts)}) ...")
        t = time.perf_counter()
        self.pipe = PerceptionPipeline()
        self.get_logger().info(f"Models loaded in {time.perf_counter() - t:.1f} s on {self.pipe.device}")

        self.img_pub = self.create_publisher(Image, "/findit/perception/image", 2)
        self.det_pub = self.create_publisher(String, "/findit/perception/detections", 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest = None
        self.create_subscription(Image, rgb_topic, lambda m: setattr(self, "latest", m), 2)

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

    def _process(self, msg, pose):
        try:
            rgb = image_to_rgb(msg)
            if self.scale != 1.0:
                from PIL import Image as PILImage
                h, w = rgb.shape[:2]
                rgb = np.asarray(PILImage.fromarray(rgb).resize((int(w * self.scale), int(h * self.scale))))
            dets = self.pipe(rgb, self.prompts)
            self.pipe_times.append(self.pipe.timings["total"])
            self.img_pub.publish(rgb_to_image(draw_detections(rgb, dets), msg.header))
            payload = {
                "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                "frame_id": msg.header.frame_id,
                "pose": None if pose is None else [round(v, 3) for v in pose],
                "image_scale": self.scale,
                "timings_ms": {k: round(v * 1000, 1) for k, v in self.pipe.timings.items()},
                "detections": [d.to_dict() for d in dets],
            }
            self.det_pub.publish(String(data=json.dumps(payload)))
            self.n_done += 1
            labels = ", ".join(f"{d.label} {d.score:.2f}" for d in dets) or "nothing"
            self.get_logger().info(f"keyframe {self.n_done}: {len(dets)} objects in "
                                   f"{self.pipe.timings['total'] * 1000:.0f} ms -> {labels}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"perception failed: {e!r}")
        finally:
            self.busy.clear()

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
        node.worker.shutdown(wait=False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

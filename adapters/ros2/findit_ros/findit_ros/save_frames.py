"""Save RGB + depth + camera_info frames from the robot's camera for offline testing.

Run inside .venv-perception (needs Pillow) while Isaac Sim is playing:
    python -m findit_ros.save_frames --ros-args -p use_sim_time:=true -p count:=10 -p every_s:=2.0
Writes ~/find-it-bot/data/frames/frame_XXX.png, frame_XXX_depth.npy, camera_info.json.
"""

import json
import os
import time

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .ros_image import depth_to_m, image_to_rgb


class SaveFrames(Node):
    def __init__(self):
        super().__init__("save_frames")
        p = self.declare_parameter
        self.out = os.path.expanduser(p("out_dir", "~/find-it-bot/data/frames").value)
        self.count = p("count", 10).value
        self.every_s = p("every_s", 2.0).value
        cam = p("camera", "/front_stereo_camera/left").value
        os.makedirs(self.out, exist_ok=True)
        self.rgb = self.depth = None
        self.saved, self.last = 0, 0.0
        self.create_subscription(Image, f"{cam}/image_raw", lambda m: setattr(self, "rgb", m), 2)
        self.create_subscription(Image, f"{cam}/depth", lambda m: setattr(self, "depth", m), 2)
        self.create_subscription(CameraInfo, f"{cam}/camera_info", self._on_info, 2)
        self.create_timer(0.2, self._tick)
        self.get_logger().info(f"Saving {self.count} frames every {self.every_s} s to {self.out}")

    def _on_info(self, m: CameraInfo):
        path = os.path.join(self.out, "camera_info.json")
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump({"width": m.width, "height": m.height, "frame_id": m.header.frame_id,
                           "distortion_model": m.distortion_model, "d": list(m.d), "k": list(m.k)}, f, indent=2)

    def _tick(self):
        if self.rgb is None or self.depth is None or time.monotonic() - self.last < self.every_s:
            return
        self.last = time.monotonic()
        name = os.path.join(self.out, f"frame_{self.saved:03d}")
        rgb = image_to_rgb(self.rgb)
        PILImage.fromarray(rgb).save(name + ".png")
        np.save(name + "_depth.npy", depth_to_m(self.depth))
        self.saved += 1
        self.get_logger().info(f"saved {name}.png ({rgb.shape[1]}x{rgb.shape[0]}, "
                               f"rgb enc {self.rgb.encoding}, depth enc {self.depth.encoding})")
        if self.saved >= self.count:
            self.get_logger().info("done")
            raise SystemExit


def main():
    rclpy.init()
    node = SaveFrames()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

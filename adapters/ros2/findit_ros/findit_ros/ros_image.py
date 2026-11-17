"""sensor_msgs/Image <-> numpy without cv_bridge.

cv_bridge is compiled against Ubuntu's numpy 1.x; the perception venv uses numpy 2.x,
so we convert by hand.
"""

import numpy as np
from sensor_msgs.msg import Image

_CHANNELS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}


def image_to_rgb(msg: Image) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc not in _CHANNELS:
        raise ValueError(f"unsupported image encoding {msg.encoding}")
    ch = _CHANNELS[enc]
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch)
    if enc == "mono8":
        return np.repeat(a, 3, axis=2)
    if enc.startswith("bgr"):
        a = a[..., [2, 1, 0]]
    return np.ascontiguousarray(a[..., :3])


def depth_to_m(msg: Image) -> np.ndarray:
    """Depth image in metres (float32). Supports 32FC1 (m) and 16UC1 (mm)."""
    enc = msg.encoding.upper()
    if enc == "32FC1":
        a = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width]
        return a.copy()
    if enc == "16UC1":
        a = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return a.astype(np.float32) / 1000.0
    raise ValueError(f"unsupported depth encoding {msg.encoding}")


def rgb_to_image(rgb: np.ndarray, header) -> Image:
    msg = Image()
    msg.header = header
    msg.height, msg.width = rgb.shape[:2]
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return msg

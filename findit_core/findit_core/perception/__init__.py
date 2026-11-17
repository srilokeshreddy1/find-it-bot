"""Open-vocabulary perception: Grounding DINO boxes -> SAM 2 masks -> CLIP features.

Heavy modules (torch, transformers, open_clip) are imported lazily so that
lightweight parts (keyframes, types) can be used and tested without a GPU stack.
"""

from .keyframes import KeyframeSelector
from .types import Detection

__all__ = ["Detection", "KeyframeSelector", "PerceptionPipeline", "draw_detections"]


def __getattr__(name):
    if name == "PerceptionPipeline":
        from .pipeline import PerceptionPipeline
        return PerceptionPipeline
    if name == "draw_detections":
        from .visualize import draw_detections
        return draw_detections
    raise AttributeError(name)

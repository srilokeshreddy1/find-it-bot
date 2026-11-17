import math

from findit_core.perception.keyframes import KeyframeSelector


def test_first_frame_is_keyframe():
    k = KeyframeSelector()
    assert k.check(0, 0, 0, 0.0)


def test_translation_and_rotation_thresholds():
    k = KeyframeSelector(0.5, 15.0, max_interval_s=None)
    assert k.check(0, 0, 0, 0)
    assert not k.check(0.3, 0, 0, 1)                    # 0.3 m: no
    assert k.check(0.55, 0, 0, 2)                       # 0.55 m from the last keyframe: yes
    assert not k.check(0.55, 0, math.radians(10), 3)    # 10 deg: no
    assert k.check(0.55, 0, math.radians(16), 4)        # 16 deg: yes


def test_yaw_wraparound():
    k = KeyframeSelector(0.5, 15.0, max_interval_s=None)
    k.check(0, 0, math.radians(179), 0)
    assert not k.check(0, 0, math.radians(-179), 1)     # only 2 deg apart across +-180


def test_stale_refresh():
    k = KeyframeSelector(0.5, 15.0, max_interval_s=10.0)
    k.check(0, 0, 0, 0)
    assert not k.check(0, 0, 0, 5)
    assert k.check(0, 0, 0, 10.5)

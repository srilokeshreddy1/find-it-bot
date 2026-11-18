"""Tests for findit_core.mapping with a tiny ray-cast renderer (axis-aligned boxes, pinhole camera)."""

from dataclasses import dataclass

import numpy as np

from findit_core.mapping import ObjectMap as _ObjectMap
from findit_core.mapping import geometry as g

W, H = 160, 100


def ObjectMap(**kw):
    """Test scenes use the camera frame as the world (z = forward): no height band, no score gate
    unless a test asks for them."""
    kw.setdefault("min_z", -1e9)
    kw.setdefault("max_z", 1e9)
    kw.setdefault("min_score", 0.0)
    kw.setdefault("min_views", 2)
    return _ObjectMap(**kw)
K = np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]])


@dataclass
class Det:
    label: str
    score: float
    mask: np.ndarray
    clip: np.ndarray | None = None


def pose(x=0.0, y=0.0, z=0.0):
    """Camera optical frame looking along world +z, translated by (x, y, z)."""
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def render(boxes, T, background=8.0):
    """Depth image + per-box masks for axis-aligned boxes [(lo, hi), ...] given in the world frame."""
    v, u = np.mgrid[0:H, 0:W]
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    dirs_w = dirs @ T[:3, :3].T
    origin = T[:3, 3]
    depth = np.full((H, W), background)
    ids = -np.ones((H, W), int)
    for i, (lo, hi) in enumerate(boxes):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (np.asarray(lo) - origin) / dirs_w
            t2 = (np.asarray(hi) - origin) / dirs_w
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= tmin) & (tmin > 0)
        z = tmin                                # dirs have z = 1 in the camera frame -> t is the depth
        closer = hit & (z < depth)
        depth[closer] = z[closer]
        ids[closer] = i
    return depth, [ids == i for i in range(len(boxes))]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


CHAIR = ((-0.3, -0.2, 2.0), (0.3, 0.4, 2.5))


def test_backproject_plane():
    depth = np.full((H, W), 2.0)
    pts = g.backproject(depth, np.ones((H, W), bool), K, pose(1.0, 0, 0), stride=1, erode_px=0)
    assert np.allclose(pts[:, 2], 2.0)
    assert np.isclose(pts[:, 0].mean(), 1.0 - 2.0 * 0.5 / 100, atol=0.02)   # centred on the camera x
    assert len(pts) == W * H


def test_backproject_ignores_invalid_depth():
    depth = np.full((H, W), np.nan)
    depth[:, :10] = 3.0
    depth[:, 10:20] = 50.0                                      # beyond max_depth
    pts = g.backproject(depth, np.ones((H, W), bool), K, pose(), stride=1, erode_px=0)
    assert len(pts) == 10 * H


def test_clusters_and_denoise():
    blob = np.random.default_rng(0).uniform(0, 0.5, (400, 3))
    speck = np.array([[3.0, 3.0, 3.0]])
    pts = np.concatenate([blob, speck])
    lab = g.clusters(pts, 0.05)
    assert lab[-1] != 0 and np.all(lab[:-1] == 0)
    assert len(g.denoise(pts, 0.05)) == 400


def test_one_object_seen_twice_is_merged():
    m = ObjectMap(min_views=2)
    for x in (0.0, 0.15):                                       # robot moved 15 cm sideways
        depth, (mask,) = render([CHAIR], pose(x))
        m.integrate([Det("chair", 0.6, mask, unit([1, 0, 0]))], depth, K, pose(x))
    assert len(m.objects) == 1
    (o,) = m.stable_objects()
    assert o.label == "chair" and o.n_views == 2
    assert np.allclose(o.centroid[:2], [0.0, 0.1], atol=0.08)    # front face of the box


def test_two_far_apart_objects_stay_separate():
    a = ((-1.5, -0.2, 2.0), (-1.0, 0.3, 2.4))
    b = ((1.0, -0.2, 2.0), (1.5, 0.3, 2.4))
    m = ObjectMap(min_views=1)
    depth, (ma, mb) = render([a, b], pose())
    m.integrate([Det("chair", 0.5, ma, unit([1, 0, 0])), Det("chair", 0.5, mb, unit([1, 0, 0]))],
                depth, K, pose())
    assert len(m.objects) == 2


def test_touching_objects_with_different_meaning_stay_separate():
    table = ((-0.6, 0.0, 2.0), (0.0, 0.4, 2.5))
    chair = ((0.0, 0.0, 2.0), (0.4, 0.4, 2.5))                 # shares a face with the table
    m = ObjectMap(min_views=1)
    depth, (mt, mc) = render([table, chair], pose())
    m.integrate([Det("table", 0.5, mt, unit([1, 0, 0])), Det("chair", 0.5, mc, unit([0, 1, 0]))],
                depth, K, pose())
    assert sorted(o.label for o in m.objects.values()) == ["chair", "table"]


def test_background_bleed_is_removed():
    depth, (mask,) = render([CHAIR], pose())
    bleed = np.zeros_like(mask)
    bleed[:, :3] = True                                         # a strip of wall far behind the chair
    m = ObjectMap(min_views=1, erode_px=0)
    m.integrate([Det("chair", 0.5, mask | bleed, unit([1, 0, 0]))], depth, K, pose())
    (o,) = m.objects.values()
    assert o.bbox[1][2] < 3.0                                   # nothing from the 8 m background


def test_single_view_is_not_stable_and_huge_blobs_are_dropped():
    m = ObjectMap(min_views=2)
    depth, (mask,) = render([CHAIR], pose())
    m.integrate([Det("chair", 0.5, mask, None)], depth, K, pose())
    assert m.stable_objects() == []
    floor = np.full((H, W), 3.0)
    m.integrate([Det("rug", 0.5, np.ones((H, W), bool), None)], floor, K, pose())
    assert m.stats["too_big"] == 1


def test_partial_views_merge_despite_label_noise():
    # two overlapping partial views of one sofa, with label noise between the views
    left = ((-1.0, 0.0, 2.0), (0.2, 0.4, 2.6))
    right = ((-0.2, 0.0, 2.0), (1.0, 0.4, 2.6))
    m = ObjectMap(min_views=1, refine_every=0)
    for box, label in ((left, "sofa"), (right, "couch")):
        depth, (mask,) = render([box], pose())
        m.integrate([Det(label, 0.5, mask, unit([1, 0.1, 0]))], depth, K, pose())
    assert len(m.objects) == 1                                   # matched on overlap + CLIP similarity
    (o,) = m.objects.values()
    assert set(o.label_votes) == {"sofa", "couch"}


def test_save(tmp_path):
    m = ObjectMap(min_views=1)
    depth, (mask,) = render([CHAIR], pose())
    m.integrate([Det("chair", 0.5, mask, unit([1, 0, 0]))], depth, K, pose())
    m.save(str(tmp_path / "objects"))
    data = np.load(tmp_path / "objects.npz")
    assert "points_0" in data and "clip_0" in data
    assert (tmp_path / "objects.json").read_text().count('"label": "chair"') == 1


def test_refine_joins_objects_bridged_by_a_later_view():
    left = ((-1.0, 0.0, 2.0), (-0.4, 0.4, 2.6))
    right = ((0.4, 0.0, 2.0), (1.0, 0.4, 2.6))
    middle = ((-0.6, 0.0, 2.0), (0.6, 0.4, 2.6))
    m = ObjectMap(min_views=1, refine_every=0)
    for box in (left, right, middle):
        depth, (mask,) = render([box], pose())
        m.integrate([Det("bench", 0.5, mask, unit([1, 0, 0]))], depth, K, pose())
    assert len(m.objects) == 2           # the middle view joined one side only
    m.refine()
    assert len(m.objects) == 1 and m.stats["refine_merges"] == 1


def test_height_band_drops_floor_and_ceiling_detections():
    # world z = camera z here, so put the "floor" and "ceiling" planes at z = 0.02 and 3.0
    m = ObjectMap(min_views=1, min_z=0.05, max_z=2.5)
    floor = np.full((H, W), 0.3)                       # depth irrelevant: shift the pose instead
    T = pose(0, 0, -0.28)                              # points end up at world z = 0.02
    m.integrate([Det("table", 0.5, np.ones((H, W), bool), None)], floor, K, T)
    T = pose(0, 0, 2.7)                                # points at world z = 3.0
    m.integrate([Det("lamp", 0.5, np.ones((H, W), bool), None)], floor, K, T)
    assert len(m.objects) == 0 and m.stats["outside_height_band"] == 2


def test_stable_needs_views_and_a_confident_detection():
    m = ObjectMap(min_views=2, min_score=0.4)
    for x, score in ((0.0, 0.32), (0.1, 0.35)):
        depth, (mask,) = render([CHAIR], pose(x))
        m.integrate([Det("chair", score, mask, unit([1, 0, 0]))], depth, K, pose(x))
    assert len(m.objects) == 1 and m.stable_objects() == []    # seen twice, but only weakly
    depth, (mask,) = render([CHAIR], pose(0.2))
    m.integrate([Det("chair", 0.55, mask, unit([1, 0, 0]))], depth, K, pose(0.2))
    assert len(m.stable_objects()) == 1


def test_clip_second_opinion_relabels_and_marks_structure():
    labels = ["bookshelf", "elevator door", "chair"]
    text = np.eye(3, 8)                                   # toy text embeddings, one axis per label
    m = ObjectMap(min_views=1)
    depth, (mask,) = render([CHAIR], pose())
    looks_like_lift = unit([0.05, 1, 0, 0, 0, 0, 0, 0])  # crop feature close to "elevator door"
    m.integrate([Det("bookshelf", 0.4, mask, looks_like_lift)], depth, K, pose())
    (o,) = m.objects.values()
    assert o.label == "bookshelf" and o.kind == "object"  # no CLIP check yet
    m.set_text_features(labels, text, weight=0.7)
    assert o.det_label == "bookshelf" and o.label == "elevator door" and o.kind == "structure"
    assert m.stable_objects(include_structure=False) == []
    m.set_text_features(labels, text, weight=0.0)        # weight 0 = detector only
    assert o.label == "bookshelf"

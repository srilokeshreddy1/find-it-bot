"""Scoring helpers: footprint matching for big objects, per-label stable gates."""

from findit_core.eval.metrics import apply_gates, evaluate, footprint_overlap, parse_gates


def _box(cls, lo, hi, **kw):
    return {"class": cls, "kind": "object", "bbox_min": lo, "bbox_max": hi, **kw}


def _obj(i, label, lo, hi, **kw):
    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    return {"id": i, "label": label, "kind": "object", "centroid": c, "bbox_min": lo, "bbox_max": hi,
            "n_views": 5, "best_score": 0.5, **kw}


def test_spread_desk_matches_by_overlap_only():
    # box_dist is already 0 for a centroid anywhere inside the GT box; the overlap rule is for map objects
    # whose centroid lies outside it, e.g. a desk merged with its neighbour (centroid in the gap, 1 m out)
    gt = [_box("desk", [0, 0, 0], [3.0, 0.8, 0.75])]
    part = _obj(1, "desk", [2.0, 0.0, 0.0], [6.0, 0.8, 0.75])
    _, _, tp, _, fp, _, _ = evaluate([part], gt, dist=0.2, lenient=True)
    assert sum(tp.values()) == 0 and sum(fp.values()) == 1
    _, _, tp, _, fp, _, _ = evaluate([part], gt, dist=0.2, lenient=True, overlap=0.3)
    assert sum(tp.values()) == 1 and sum(fp.values()) == 0


def test_overlap_needs_height_and_class():
    g = _box("desk", [0, 0, 0], [1, 1, 0.75])
    assert footprint_overlap(_obj(1, "lamp", [0, 0, 2.0], [1, 1, 2.5]), g) == 0.0   # far above
    gt = [g]
    chair = _obj(1, "chair", [0, 0, 0], [1, 1, 0.75])
    _, _, tp, _, _, _, _ = evaluate([chair], gt, dist=0.2, lenient=True, overlap=0.3)
    assert sum(tp.values()) == 0


def test_gates():
    gates = parse_gates(["cabinet=5:0.6", "clock=drop"])
    objs = [_obj(1, "cabinet", [0, 0, 0], [1, 1, 1], n_views=6, best_score=0.7),
            _obj(2, "cabinet", [0, 0, 0], [1, 1, 1], n_views=3, best_score=0.7),
            _obj(3, "clock", [0, 0, 0], [1, 1, 1]),
            _obj(4, "chair", [0, 0, 0], [1, 1, 1])]
    assert [o["id"] for o in apply_gates(objs, gates)] == [1, 4]

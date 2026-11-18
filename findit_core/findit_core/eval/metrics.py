"""Scoring a 3D object map against ground truth (used by eval_objects.py and compare_detectors.py)."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .gt_classes import MAIN, STRUCTURE, classify_name

# predicted label -> ground-truth class
SAME = {"office chair": "chair", "chair": "chair", "elevator": "elevator door"}
# classes we accept as the same thing for a lenient score
LENIENT = {"desk": "desk/table", "table": "desk/table"}


def gt_class(label: str, lenient: bool) -> str:
    c = SAME.get(label, label)
    return LENIENT.get(c, c) if lenient else c


def box_dist(p, g, z_margin=0.3):
    """Horizontal distance from point p to box g (0 inside); inf if p's height is outside the box."""
    lo, hi = np.array(g["bbox_min"]), np.array(g["bbox_max"])
    if not (lo[2] - z_margin <= p[2] <= hi[2] + z_margin):
        return np.inf
    d = np.maximum(0, np.maximum(lo[:2] - p[:2], p[:2] - hi[:2]))
    return float(np.hypot(*d))


def reclassify(gt):
    """Ground-truth classes from the asset names with the current rules (not the ones stored at export)."""
    out = []
    for g in gt:
        c = classify_name(g["name"])
        if c is not None:
            out.append({**g, "class": c, "kind": "structure" if c in STRUCTURE else "object"})
    return out


def evaluate(pred, gt, dist=0.5, lenient=False, classes=None):
    gts = [g for g in gt if g.get("kind", "object") == "object" and (classes is None or g["class"] in classes)]
    if classes is not None:
        pred = [o for o in pred if SAME.get(o["label"], o["label"]) in classes]
    by_cls = defaultdict(list)
    for i, g in enumerate(gts):
        by_cls[gt_class(g["class"], lenient)].append(i)
    matched = {}                                   # gt index -> pred id
    tp, dup, fp = Counter(), Counter(), Counter()
    offsets, confusion = [], Counter()
    # most confident / most seen objects first
    for o in sorted(pred, key=lambda o: (-o.get("n_views", 1), -o.get("best_score", 0))):
        if o.get("kind") == "structure":
            continue
        c = gt_class(o["label"], lenient)
        p = np.array(o["centroid"])
        cands = [(box_dist(p, gts[i]), i) for i in by_cls.get(c, [])]
        cands = [(d, i) for d, i in cands if d <= dist]
        if cands:
            free = [(d, i) for d, i in cands if i not in matched]
            if free:
                d, i = min(free)
                matched[i] = o["id"]
                tp[c] += 1
                offsets.append(p[:2] - (np.array(gts[i]["bbox_min"][:2]) + np.array(gts[i]["bbox_max"][:2])) / 2)
            else:
                dup[c] += 1
            continue
        fp[c] += 1
        # what is really there?
        near = [(box_dist(p, g), g["class"]) for g in gt]
        near = [x for x in near if x[0] <= dist]
        confusion[(o["label"], min(near)[1] if near else "nothing (wall / unlabelled)")] += 1
    n_gt = Counter(gt_class(g["class"], lenient) for g in gts)
    n_pred = Counter(gt_class(o["label"], lenient) for o in pred if o.get("kind") != "structure")
    return n_gt, n_pred, tp, dup, fp, confusion, offsets



def summary(pred, gt, dist=0.75, lenient=True, classes=MAIN) -> dict:
    """Headline numbers: precision, recall, F1, per-class recall."""
    n_gt, n_pred, tp, dup, fp, _, _ = evaluate(pred, gt, dist, lenient, classes)
    T, P, G = sum(tp.values()), sum(n_pred.values()), sum(n_gt.values())
    prec, rec = T / max(P, 1), T / max(G, 1)
    return {"n_map": P, "tp": T, "dup": sum(dup.values()), "fp": sum(fp.values()), "n_gt": G,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "recall_by_class": {c: round(tp[c] / n_gt[c], 2) for c in n_gt if n_gt[c]},
            "precision_by_class": {c: round(tp[c] / n_pred[c], 2) for c in n_pred if n_pred[c]}}


def visible_gt(gt, keyframes, max_depth=6.0, min_frames=2, margin=0.3):
    """Ground-truth objects whose box centre was in view (inside the image, 0.3-max_depth m away and not
    hidden behind something nearer) in at least `min_frames` keyframes. keyframes: iterable of
    (depth (H, W), K, T_map_cam). Returns {gt index: number of keyframes it was seen in}."""
    centres = np.array([[(a + b) / 2 for a, b in zip(g["bbox_min"], g["bbox_max"])] for g in gt])
    half = np.array([np.linalg.norm(np.subtract(g["bbox_max"], g["bbox_min"])) / 2 for g in gt])
    seen = np.zeros(len(gt), dtype=int)
    for depth, K, T in keyframes:
        h, w = depth.shape
        Tinv = np.linalg.inv(T)
        pc = centres @ Tinv[:3, :3].T + Tinv[:3, 3]
        z = pc[:, 2]
        ok = (z > 0.3) & (z < max_depth)
        u = np.full(len(gt), -1)
        v = np.full(len(gt), -1)
        u[ok] = np.round(K[0, 0] * pc[ok, 0] / z[ok] + K[0, 2]).astype(int)
        v[ok] = np.round(K[1, 1] * pc[ok, 1] / z[ok] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.flatnonzero(ok)
        d = depth[v[idx], u[idx]]
        # visible if the first surface along the ray is this object (or behind it), not something nearer
        vis = ~(np.isfinite(d) & (d > 0) & (d < z[idx] - half[idx] - margin))
        seen[idx[vis]] += 1
    return {i: int(n) for i, n in enumerate(seen) if n >= min_frames}

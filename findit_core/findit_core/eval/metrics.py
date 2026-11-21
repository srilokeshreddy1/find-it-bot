"""Scoring a 3D object map against ground truth (used by eval_objects.py and compare_detectors.py)."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .gt_classes import MAIN, STRUCTURE, classify_name, modular_family

# predicted label -> ground-truth class
SAME = {"office chair": "chair", "chair": "chair", "elevator": "elevator door"}
# classes we accept as the same thing for a lenient score
LENIENT = {"desk": "desk/table", "table": "desk/table",
           # YOLO-World learnt one "Monitor/TV" class (Objects365) and can't tell them apart
           "computer monitor": "screen", "television": "screen"}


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


def footprint_overlap(o, g, z_margin=0.3):
    """Floor-plan overlap of map object o and GT box g, as a share of the smaller footprint
    (0 if their height ranges don't meet). For big objects (desks, sofas) seen from one side, whose
    centroid can sit far from the GT box centre although the boxes clearly cover the same thing."""
    if "bbox_min" not in o:
        return 0.0
    plo, phi = np.array(o["bbox_min"]), np.array(o["bbox_max"])
    glo, ghi = np.array(g["bbox_min"]), np.array(g["bbox_max"])
    if phi[2] < glo[2] - z_margin or plo[2] > ghi[2] + z_margin:
        return 0.0
    inter = np.prod(np.clip(np.minimum(phi[:2], ghi[:2]) - np.maximum(plo[:2], glo[:2]), 0, None))
    small = min(np.prod(np.maximum(phi[:2] - plo[:2], 1e-3)), np.prod(np.maximum(ghi[:2] - glo[:2], 1e-3)))
    return float(inter / small)


def reclassify(gt):
    """Ground-truth classes from the asset names with the current rules (not the ones stored at export)."""
    out = []
    for g in gt:
        c = classify_name(g["name"])
        if c is not None:
            out.append({**g, "class": c, "kind": "structure" if c in STRUCTURE else "object"})
    return out


def merge_fragments(gt, gap=0.15, lenient=True):
    """Join ground-truth pieces of one piece of furniture: same modular asset family (gt_classes.MODULAR),
    boxes touching (within `gap` metres). The Office builds a round meeting table from ~17 SM_TableRound_*
    modules and the reception counter from ~11 pieces; the map rightly finds one table there, which could
    only ever match one piece. Separate desks, chairs and sofas that merely stand side by side stay separate."""
    n = len(gt)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    lo = np.array([g["bbox_min"] for g in gt]) if n else np.zeros((0, 3))
    hi = np.array([g["bbox_max"] for g in gt]) if n else np.zeros((0, 3))
    fam = [modular_family(g.get("name", "")) for g in gt]
    for i in range(n):
        touch = np.all((lo <= hi[i] + gap) & (hi >= lo[i] - gap), axis=1)
        for j in np.flatnonzero(touch):
            if j > i and fam[i] is not None and fam[j] == fam[i]:
                parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        g0 = gt[idx[0]]
        if len(idx) == 1:
            out.append(g0)
            continue
        out.append({**g0, "name": f"{g0['name']} (+{len(idx) - 1} pieces)",
                    "bbox_min": lo[idx].min(axis=0).tolist(), "bbox_max": hi[idx].max(axis=0).tolist(),
                    "pieces": len(idx)})
    return out


def evaluate(pred, gt, dist=0.5, lenient=False, classes=None, overlap=0.0):
    """overlap > 0: a map object also matches a same-class GT box whose floor-plan footprint it covers by at
    least this share (of the smaller footprint), even if its centroid is further than `dist` away."""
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
        cands = [(d, i) for d, i in cands
                 if d <= dist or (overlap > 0 and footprint_overlap(o, gts[i]) >= overlap)]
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



def summary(pred, gt, dist=0.75, lenient=True, classes=MAIN, overlap=0.0) -> dict:
    """Headline numbers: precision, recall, F1, per-class recall."""
    n_gt, n_pred, tp, dup, fp, _, _ = evaluate(pred, gt, dist, lenient, classes, overlap)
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


def apply_gates(pred, gates):
    """Stricter stable rule for noisy labels: gates = {label: (min_views, min_score)}; objects with that
    label that don't meet it are removed (what-if for ObjectMap(label_gates=...))."""
    out = []
    for o in pred:
        g = gates.get(o.get("label"))
        if g and (o.get("n_views", 0) < g[0] or o.get("best_score", 0) < g[1]):
            continue
        out.append(o)
    return out


def parse_gates(items):
    """["cabinet=5:0.6", "clock=drop"] -> {"cabinet": (5, 0.6), "clock": (10**9, 2.0)}"""
    gates = {}
    for it in items or []:
        lab, rule = it.split("=", 1)
        if rule == "drop":
            gates[lab.replace("_", " ")] = (10 ** 9, 2.0)
        else:
            v, sc = rule.split(":")
            gates[lab.replace("_", " ")] = (int(v), float(sc))
    return gates


def door_recall(pred, gt, dist=0.75):
    """Share of ground-truth doors / lift doors that have a mapped structure object (door or elevator
    door) within `dist` metres. Doors matter for splitting the map into rooms (Day 5)."""
    doors = [g for g in gt if g["class"] in ("door", "elevator door")]
    cand = [np.array(o["centroid"]) for o in pred if o.get("label") in ("door", "elevator door")]
    if not doors:
        return float("nan")
    hit = sum(1 for g in doors if any(box_dist(c, g, z_margin=1.0) <= dist for c in cand))
    return round(hit / len(doors), 3)

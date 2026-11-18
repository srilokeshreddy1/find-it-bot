"""Precision / recall of the 3D object map against ground truth exported from Isaac Sim.

    python findit_core/scripts/eval_objects.py data/objects_replay/objects.json data/gt_objects.json

A mapped object counts as correct (true positive) when its centroid lies within `--dist` metres
(horizontally) of a ground-truth box of the same class and its height falls inside that box
(+- 0.3 m). Each ground-truth object can be matched once; further hits on it are duplicates.
Also prints what is really under each wrong object (e.g. "bookshelf" -> elevator door).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from findit_core.eval.gt_classes import MAIN, STRUCTURE, classify_name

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("gt")
    ap.add_argument("--dist", type=float, default=0.75,
                    help="metres; centroids of objects seen from one side sit off the box centre")
    ap.add_argument("--all-classes", action="store_true",
                    help="also score small things (cups, books, keyboards, bottles) the map can't hold")
    ap.add_argument("--lenient", action="store_true", help="desk and table count as one class")
    a = ap.parse_args()
    pred = json.load(open(a.pred))["objects"]
    gt = reclassify(json.load(open(a.gt))["objects"])
    classes = None if a.all_classes else MAIN
    n_gt, n_pred, tp, dup, fp, confusion, offsets = evaluate(pred, gt, a.dist, a.lenient, classes)
    n_struct = sum(1 for o in pred if o.get("kind") == "structure")
    print(f"map: {len(pred)} objects ({n_struct} structure, not scored); GT: {len(gt)} assets; "
          f"match distance {a.dist} m{'; desk = table' if a.lenient else ''}\n")

    print(f"{'class':20s} {'GT':>4s} {'map':>4s} {'TP':>4s} {'dup':>4s} {'FP':>4s} {'prec':>6s} {'recall':>6s}")
    T = P = G = 0
    for c in sorted(set(n_gt) | set(n_pred), key=lambda c: -(n_gt[c] + n_pred[c])):
        prec = tp[c] / n_pred[c] if n_pred[c] else float("nan")
        rec = tp[c] / n_gt[c] if n_gt[c] else float("nan")
        print(f"{c:20s} {n_gt[c]:4d} {n_pred[c]:4d} {tp[c]:4d} {dup[c]:4d} {fp[c]:4d} {prec:6.2f} {rec:6.2f}")
        T, P, G = T + tp[c], P + n_pred[c], G + n_gt[c]
    print(f"{'ALL':20s} {G:4d} {P:4d} {T:4d} {sum(dup.values()):4d} {sum(fp.values()):4d} "
          f"{T / max(P, 1):6.2f} {T / max(G, 1):6.2f}")
    if offsets:
        off = np.median(np.array(offsets), axis=0)
        print(f"\nmedian offset of matches (map - GT box centre): dx={off[0]:+.2f} dy={off[1]:+.2f} m "
              "(large values = frames not aligned)")
    print("\nwrong objects, by what is really there:")
    for (lab, real), n in confusion.most_common(15):
        print(f"  {lab:20s} -> {real:28s} {n}")


if __name__ == "__main__":
    main()

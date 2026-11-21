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
import numpy as np

from findit_core.eval.gt_classes import MAIN
from findit_core.eval.metrics import (apply_gates, evaluate, merge_fragments, parse_gates, reclassify,
                                      visible_gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("gt")
    ap.add_argument("--dist", type=float, default=0.75,
                    help="metres; centroids of objects seen from one side sit off the box centre")
    ap.add_argument("--keep-pieces", action="store_true",
                    help="don't join touching ground-truth pieces of one piece of furniture")
    ap.add_argument("--all-classes", action="store_true",
                    help="also score small things (cups, books, keyboards, bottles) the map can't hold")
    ap.add_argument("--lenient", action="store_true", help="desk = table and monitor = television (one class each)")
    ap.add_argument("--keyframes", help="keyframe folder: also report recall over the objects the camera "
                                        "actually saw (unoccluded, < 6 m, in >= 2 keyframes)")
    ap.add_argument("--cameras", default="", help="coverage from these cameras only (default: all)")
    ap.add_argument("--overlap", type=float, default=0.0,
                    help="also match a same-class GT box whose floor-plan footprint the object covers by at "
                         "least this share (e.g. 0.3; for big objects seen from one side)")
    ap.add_argument("--gate", nargs="*", default=[],
                    help="stricter stable rule per label, e.g. cabinet=5:0.6 (views:score) or cabinet=drop")
    a = ap.parse_args()
    pred = json.load(open(a.pred))["objects"]
    gates = parse_gates(a.gate)
    if gates:
        n0 = len(pred)
        pred = apply_gates(pred, gates)
        print(f"gates {gates}: removed {n0 - len(pred)} objects")
    gt = reclassify(json.load(open(a.gt))["objects"])
    n_raw = len(gt)
    if not a.keep_pieces:
        gt = merge_fragments(gt, lenient=a.lenient)
    classes = None if a.all_classes else MAIN
    n_gt, n_pred, tp, dup, fp, confusion, offsets = evaluate(pred, gt, a.dist, a.lenient, classes, a.overlap)
    n_struct = sum(1 for o in pred if o.get("kind") == "structure")
    print(f"map: {len(pred)} objects ({n_struct} structure, not scored); GT: {len(gt)} objects "
          f"({n_raw} assets{'' if a.keep_pieces else ', touching pieces joined'}); "
          f"match distance {a.dist} m{f' or footprint overlap >= {a.overlap}' if a.overlap else ''}"
          f"{'; desk = table, monitor = TV' if a.lenient else ''}\n")

    print(f"{'class':20s} {'GT':>4s} {'map':>4s} {'TP':>4s} {'dup':>4s} {'FP':>4s} {'prec':>6s} {'recall':>6s}")
    T = P = G = 0
    for c in sorted(set(n_gt) | set(n_pred), key=lambda c: -(n_gt[c] + n_pred[c])):
        prec = tp[c] / n_pred[c] if n_pred[c] else float("nan")
        rec = tp[c] / n_gt[c] if n_gt[c] else float("nan")
        print(f"{c:20s} {n_gt[c]:4d} {n_pred[c]:4d} {tp[c]:4d} {dup[c]:4d} {fp[c]:4d} {prec:6.2f} {rec:6.2f}")
        T, P, G = T + tp[c], P + n_pred[c], G + n_gt[c]
    print(f"{'ALL':20s} {G:4d} {P:4d} {T:4d} {sum(dup.values()):4d} {sum(fp.values()):4d} "
          f"{T / max(P, 1):6.2f} {T / max(G, 1):6.2f}")
    if a.keyframes:
        import glob
        import os
        cams = [c.strip() for c in a.cameras.split(",") if c.strip()]

        def frames():
            for path in sorted(glob.glob(os.path.join(a.keyframes, "kf_[0-9][0-9][0-9][0-9].json"))):
                meta = json.load(open(path))
                if cams and meta.get("camera", "front") not in cams:
                    continue
                if meta.get("camera_pose") and meta.get("K") and os.path.exists(path[:-5] + "_depth.npy"):
                    yield np.load(path[:-5] + "_depth.npy"), np.array(meta["K"]), np.array(meta["camera_pose"])
        objs = [g for g in gt if g.get("kind", "object") == "object" and (classes is None or g["class"] in classes)]
        vis = visible_gt(objs, frames())
        seen_gt = [objs[i] for i in vis]
        n_gt_v, _, tp_v, _, _, _, _ = evaluate(pred, seen_gt, a.dist, a.lenient, classes, a.overlap)
        print(f"\nCOVERAGE ({a.cameras or 'all cameras'}): the camera saw {len(seen_gt)} of {len(objs)} ground-truth objects "
              f"({len(seen_gt) / max(len(objs), 1):.0%}); recall over those: "
              f"{sum(tp_v.values()) / max(len(seen_gt), 1):.2f}")
        print(f"{'class':20s} {'GT':>4s} {'seen':>5s} {'found':>6s}")
        for c in sorted(n_gt, key=lambda c: -n_gt[c]):
            print(f"{c:20s} {n_gt[c]:4d} {n_gt_v[c]:5d} {tp_v[c]:6d}")
    if offsets:
        off = np.median(np.array(offsets), axis=0)
        print(f"\nmedian offset of matches (map - GT box centre): dx={off[0]:+.2f} dy={off[1]:+.2f} m "
              "(large values = frames not aligned)")
    print("\nwrong objects, by what is really there:")
    for (lab, real), n in confusion.most_common(15):
        print(f"  {lab:20s} -> {real:28s} {n}")


if __name__ == "__main__":
    main()

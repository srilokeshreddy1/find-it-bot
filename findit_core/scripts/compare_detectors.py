"""Compare open-vocabulary detectors on saved keyframes: same images, same depth and poses, same
3D mapping, scored against Isaac ground truth. No Isaac and no driving needed.

    python findit_core/scripts/compare_detectors.py data/keyframes_office data/gt_objects.json \
        --out data/compare --detectors gdino-tiny gdino-base owlv2 yoloworld

For each detector: perception on every saved RGB keyframe (detector -> SAM 2 -> CLIP), 3D mapping with
the saved depth + camera pose, then precision / recall on the main classes (desk = table, 0.75 m).
Detectors' scores are not on the same scale (OWLv2 and YOLO-World score lower than Grounding DINO), so
the "stable object" score gate is swept and the best-F1 setting is reported next to the default 0.4.
Writes <out>/<detector>/objects_all.json, <out>/results.json and a Markdown table <out>/results.md.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import time

import numpy as np
from PIL import Image

from findit_core.eval.metrics import door_recall, merge_fragments, reclassify, summary
from findit_core.mapping import ObjectMap
from findit_core.perception.prompts import OFFICE_PROMPTS

# name -> (detector_id, detection threshold, extra PerceptionPipeline arguments).
# Thresholds are each model's usual operating point.
YOLO, DINO = "yoloworld:yolov8x-worldv2.pt", "IDEA-Research/grounding-dino-tiny"
DETECTORS = {
    "gdino-tiny": (DINO, 0.30, {}),
    "gdino-base": ("IDEA-Research/grounding-dino-base", 0.30, {}),
    "owlv2": ("owlv2:google/owlv2-base-patch16-ensemble", 0.10, {}),
    "yoloworld": (YOLO, 0.10, {}),
    # YOLO-World for objects, Grounding DINO only for doors / lifts / walls, on every 3rd keyframe
    "yolo+dino-split": (YOLO, 0.10, {"second_detector_id": DINO, "second_threshold": 0.30,
                                     "ensemble": "split", "second_every": 3}),
    # both look for everything on every keyframe; overlapping boxes merged by NMS
    "yolo+dino-union": (YOLO, 0.10, {"second_detector_id": DINO, "second_threshold": 0.30,
                                     "ensemble": "union", "second_every": 1}),
}
WARMUP = 3                                                 # keyframes left out of the timings
SCORE_GATES = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]


def keyframes(folder, stride=1, limit=None):
    paths = sorted(glob.glob(os.path.join(folder, "kf_[0-9][0-9][0-9][0-9].json")))[::stride]
    for path in paths[:limit]:
        base = path[:-5]
        meta = json.load(open(path))
        if meta.get("camera_pose") is None or meta.get("K") is None:
            continue
        if not (os.path.exists(base + "_rgb.png") and os.path.exists(base + "_depth.npy")):
            continue
        yield (np.asarray(Image.open(base + "_rgb.png").convert("RGB")), np.load(base + "_depth.npy"),
               np.array(meta["K"]), np.array(meta["camera_pose"]))


def run_detector(name, args, gt):
    import torch

    from findit_core.perception import PerceptionPipeline

    det_id, thr, extra = DETECTORS[name]
    out_dir = os.path.join(args.out, name)
    os.makedirs(out_dir, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    pipe = PerceptionPipeline(detector_id=det_id, box_threshold=thr, **extra)
    load_s = time.perf_counter() - t

    m = ObjectMap(min_views=3, min_score=0.0)              # score gate applied below (swept)
    times = {"detect": [], "segment": [], "embed": [], "total": [], "map": []}
    n_dets, n = 0, 0
    for rgb, depth, K, T in keyframes(args.keyframes, args.stride, args.limit):
        dets = pipe(rgb, OFFICE_PROMPTS)
        warm = n >= WARMUP                              # first calls include one-time setup (CUDA, text encoding)
        for k in ("detect", "segment", "embed", "total"):
            if warm:
                times[k].append(pipe.timings[k])
        t = time.perf_counter()
        m.integrate(dets, depth, K, T)
        if warm:
            times["map"].append(time.perf_counter() - t)
        n_dets += len(dets)
        n += 1
        if n % 100 == 0 and times["total"]:
            print(f"  [{name}] {n} keyframes, {np.mean(times['total']) * 1000:.0f} ms/kf, "
                  f"{len(m.objects)} objects", flush=True)
    m.refine(full=True)
    m.save(os.path.join(out_dir, "objects_all"), stable_only=False)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0

    all_objs = [o.to_dict() for o in m.objects.values()]
    sweep = []
    for gate in SCORE_GATES:
        pred = [o for o in all_objs if o["n_views"] >= 3 and o["best_score"] >= gate and o["kind"] == "object"]
        sweep.append({"min_score": gate, **summary(pred, gt)})
    best = max(sweep, key=lambda r: r["f1"])
    structure = [o for o in all_objs if o["n_views"] >= 3 and o["kind"] == "structure"]
    doors = door_recall(structure, gt)
    at_default = next(r for r in sweep if r["min_score"] == 0.4)
    res = {
        "detector": name, "detector_id": det_id, "threshold": thr, "keyframes": n,
        "detections_per_kf": round(n_dets / max(n, 1), 1), "load_s": round(load_s, 1),
        "ms": {k: round(float(np.mean(v)) * 1000, 1) for k, v in times.items() if v},
        "hz": round(1 / max(np.mean(times["total"]), 1e-9), 2), "peak_gpu_gib": round(peak, 2),
        "best": best, "at_0.4": at_default, "sweep": sweep,
        "structure_objects": len(structure), "door_recall": doors,
    }
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    del pipe, m
    gc.collect()
    return res


def table(results):
    lines = ["| Detector | ms / keyframe (detect) | Hz | Peak GPU | Dets / kf | Best gate | Objects | "
             "Precision | Recall | F1 | F1 @ 0.4 | Structure | Door recall |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        b, d = r["best"], r["at_0.4"]
        lines.append(f"| {r['detector']} | {r['ms']['total']:.0f} ({r['ms']['detect']:.0f}) | {r['hz']:.1f} | "
                     f"{r['peak_gpu_gib']:.2f} GiB | {r['detections_per_kf']} | {b['min_score']} | {b['n_map']} | "
                     f"{b['precision']:.2f} | {b['recall']:.2f} | **{b['f1']:.2f}** | {d['f1']:.2f} | "
                     f"{r.get('structure_objects', 0)} | {r.get('door_recall', float('nan')):.2f} |")
    classes = sorted({c for r in results for c in r["best"]["recall_by_class"]},
                     key=lambda c: -max(r["best"]["recall_by_class"].get(c, 0) for r in results))
    lines += ["", "Recall per class at each detector's best gate:", "",
              "| Class | " + " | ".join(r["detector"] for r in results) + " |",
              "|---|" + "---|" * len(results)]
    for c in classes:
        lines.append(f"| {c} | " + " | ".join(f"{r['best']['recall_by_class'].get(c, 0):.2f}" for r in results) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyframes")
    ap.add_argument("gt")
    ap.add_argument("--out", default="data/compare")
    ap.add_argument("--detectors", nargs="+", default=["gdino-tiny", "gdino-base", "owlv2", "yoloworld"],
                    choices=list(DETECTORS))
    ap.add_argument("--stride", type=int, default=1, help="use every n-th keyframe (quick tests)")
    ap.add_argument("--limit", type=int, default=None, help="stop after n keyframes (quick tests)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gt = merge_fragments(reclassify(json.load(open(a.gt))["objects"]))

    results = []
    for name in a.detectors:
        print(f"== {name}", flush=True)
        try:
            r = run_detector(name, a, gt)
        except Exception as e:  # noqa: BLE001  (a missing package must not stop the other detectors)
            print(f"  {name} failed: {e!r}")
            continue
        results.append(r)
        b = r["best"]
        print(f"  {name}: {r['ms']['total']:.0f} ms/kf ({r['hz']:.1f} Hz), peak {r['peak_gpu_gib']:.2f} GiB, "
              f"best gate {b['min_score']}: P {b['precision']:.2f} R {b['recall']:.2f} F1 {b['f1']:.2f}", flush=True)
        json.dump(results, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    md = table(results)
    open(os.path.join(a.out, "results.md"), "w").write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()

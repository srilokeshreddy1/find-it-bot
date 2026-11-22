"""Incremental 3D object map: per-keyframe detections -> stable, de-duplicated 3D objects.

For every detection on a keyframe:
  1. back-project the (eroded) SAM 2 mask with depth into the map frame
  2. voxel-downsample (5 cm) and keep the largest connected blob (drops background bleed)
  3. associate with an existing object: 3D overlap (voxels touching) AND
     (same label OR CLIP similarity above a threshold); otherwise start a new object
  4. merge: union of points (re-voxelised), view-weighted mean CLIP feature, score-weighted label votes
Every few keyframes all objects are compared again (two partial views of one object can
only be seen to overlap once both have grown) and denoised (small blobs dropped).
Only objects seen in >= min_views keyframes are reported as stable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import geometry as g


@dataclass
class MapObject:
    id: int
    points: np.ndarray                      # (N, 3) map-frame points, one per 5 cm voxel
    clip: np.ndarray | None                 # L2-normalised fused CLIP feature
    label_votes: dict = field(default_factory=dict)
    n_views: int = 1
    n_detections: int = 1
    first_seen: int = 0                     # keyframe index
    last_seen: int = 0
    best_score: float = 0.0
    clip_label: str | None = None           # final label after the CLIP second opinion (if enabled)
    clip_probs: dict = field(default_factory=dict)
    kind: str = "object"                    # "object" or "structure" (door, elevator door, wall, ...)

    @property
    def det_label(self) -> str:
        """Label from the detector votes alone."""
        return max(self.label_votes, key=self.label_votes.get)

    @property
    def label(self) -> str:
        return self.clip_label or self.det_label

    @property
    def confidence(self) -> float:
        """Share of the detector votes that went to the detector's label."""
        total = sum(self.label_votes.values())
        return self.label_votes[self.det_label] / total if total else 0.0

    @property
    def centroid(self) -> np.ndarray:
        return self.points.mean(axis=0)

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)

    def to_dict(self) -> dict:
        lo, hi = self.bbox
        return {
            "id": self.id, "label": self.label, "kind": self.kind, "det_label": self.det_label,
            "confidence": round(self.confidence, 3),
            "clip_top": {k: round(v, 3) for k, v in sorted(self.clip_probs.items(), key=lambda kv: -kv[1])[:3]},
            "label_votes": {k: round(v, 3) for k, v in sorted(self.label_votes.items(), key=lambda kv: -kv[1])},
            "centroid": [round(float(v), 3) for v in self.centroid],
            "bbox_min": [round(float(v), 3) for v in lo], "bbox_max": [round(float(v), 3) for v in hi],
            "n_points": int(len(self.points)), "n_views": self.n_views, "n_detections": self.n_detections,
            "first_seen": self.first_seen, "last_seen": self.last_seen, "best_score": round(self.best_score, 3),
        }


class ObjectMap:
    def __init__(self, voxel: float = 0.05, cluster_voxel: float = 0.1, stride: int = 2, erode_px: int = 2,
                 min_depth: float = 0.2, max_depth: float = 6.0, min_points: int = 15,
                 max_extent: float = 4.0, merge_overlap: float = 0.25, merge_clip: float = 0.8,
                 min_views: int = 3, min_score: float = 0.4, min_z: float = 0.05, max_z: float = 2.5,
                 refine_every: int = 5, structure_labels=("door", "elevator door", "wall", "window",
                                                          "glass partition"),
                 label_gates: dict | None = None):
        self.voxel, self.stride, self.erode_px = voxel, stride, erode_px
        # connectivity grid for blob clustering: coarser than `voxel`, because far away the
        # sampled pixels are further apart than 5 cm and an object would fall apart
        self.cluster_voxel = cluster_voxel
        self.min_depth, self.max_depth, self.min_points = min_depth, max_depth, min_points
        self.max_extent = max_extent            # metres: bigger blobs are floor/wall false positives
        self.merge_overlap, self.merge_clip = merge_overlap, merge_clip
        self.min_views, self.refine_every = min_views, refine_every
        self.min_score = min_score              # stable objects need one detection at least this confident
        # height band in the map frame (floor at z = 0): drops floor "tables"/"rugs" and ceiling lights
        self.min_z, self.max_z = min_z, max_z
        self.structure_labels = set(structure_labels)
        # stricter stable rule for noisy labels: {label: (min_views, min_score)}
        self.label_gates = dict(label_gates or {})
        # fewer points for small things the robot is searching for (a vase 3 m away: a handful of 5 cm voxels)
        self.label_min_points: dict[str, int] = {}
        self.text_labels: list[str] = []        # CLIP second opinion: label vocabulary ...
        self.text_feats: np.ndarray | None = None   # ... and its L2-normalised text embeddings
        self.clip_weight = 0.0                   # 0 = detector votes only, 1 = CLIP only
        self.objects: dict[int, MapObject] = {}
        self._dirty: set[int] = set()           # objects created / grown since the last refine()
        self._next_id = 0
        self.n_frames = 0
        self.stats = {"detections": 0, "too_few_points": 0, "too_big": 0, "outside_height_band": 0, "new": 0, "merged": 0,
                      "refine_merges": 0}

    # ------------------------------------------------------------------ public
    def integrate(self, detections, depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray) -> list[int]:
        """Add one keyframe. `detections` need .label, .score, .mask (H, W) and .clip;
        `depth` must have the same (H, W) as the masks and `K` must match that size."""
        frame = self.n_frames
        self.n_frames += 1
        touched = []
        for det in detections:
            self.stats["detections"] += 1
            if det.mask is None:
                continue
            pts = g.backproject(depth, det.mask, K, T_world_cam, self.stride, self.erode_px,
                                self.min_depth, self.max_depth)
            n_raw = len(pts)
            min_pts = self.label_min_points.get(det.label, self.min_points)
            pts = pts[(pts[:, 2] >= self.min_z) & (pts[:, 2] <= self.max_z)]
            if n_raw >= min_pts and len(pts) < min_pts:
                self.stats["outside_height_band"] += 1
                continue
            pts = g.largest_cluster(g.voxel_downsample(pts, self.voxel), self.cluster_voxel)
            if len(pts) < min_pts:
                self.stats["too_few_points"] += 1
                continue
            if np.max(pts.max(axis=0) - pts.min(axis=0)) > self.max_extent:
                self.stats["too_big"] += 1
                continue
            obj = self._match(pts, det.label, det.clip)
            if obj is None:
                obj = self._new(pts, det, frame)
                self.stats["new"] += 1
            else:
                self._absorb(obj, pts, det, frame)
                self.stats["merged"] += 1
            touched.append(obj.id)
            self._dirty.add(obj.id)
        if self.refine_every and self.n_frames % self.refine_every == 0:
            self.refine()
        self.update_labels(touched)
        return touched

    # ----------------------------------------------------- labels (CLIP check)
    def set_text_features(self, labels, feats, weight: float = 0.5) -> None:
        """Enable the CLIP second opinion: per object, final label = argmax over `labels` of
        (1 - weight) * detector vote share + weight * CLIP probability (softmax of 100 * cos)."""
        self.text_labels = list(labels)
        f = np.asarray(feats, dtype=np.float64)
        self.text_feats = f / np.linalg.norm(f, axis=1, keepdims=True)
        self.clip_weight = weight
        self.update_labels()

    def update_labels(self, ids=None) -> None:
        objs = self.objects.values() if ids is None else [self.objects[i] for i in ids if i in self.objects]
        for o in objs:
            o.clip_label, o.clip_probs = None, {}
            if self.text_feats is not None and o.clip is not None and self.clip_weight > 0:
                logits = 100.0 * (self.text_feats @ o.clip)
                p = np.exp(logits - logits.max())
                p /= p.sum()
                total = sum(o.label_votes.values()) or 1.0
                score = {lab: (1 - self.clip_weight) * o.label_votes.get(lab, 0.0) / total
                         + self.clip_weight * float(pk) for lab, pk in zip(self.text_labels, p)}
                o.clip_label = max(score, key=score.get)
                o.clip_probs = {lab: float(pk) for lab, pk in zip(self.text_labels, p)}
            o.kind = "structure" if o.label in self.structure_labels else "object"

    def refine(self, full: bool = False) -> None:
        """Merge objects that now overlap, then drop small detached blobs.

        Only objects that changed since the last refine are checked (against all others,
        pre-filtered by bounding box), so the cost grows with what was just seen, not with
        the size of the whole map. full=True checks everything (used before saving)."""
        todo = set(self.objects) if full else set(self._dirty) & set(self.objects)
        self._dirty.clear()
        checked = set()
        ids = list(self.objects)
        row = {oid: k for k, oid in enumerate(ids)}
        lo = np.array([self.objects[i].points.min(axis=0) for i in ids]).reshape(-1, 3)
        hi = np.array([self.objects[i].points.max(axis=0) for i in ids]).reshape(-1, 3)
        while todo:
            oid = todo.pop()
            a = self.objects.get(oid)
            if a is None:
                continue
            checked.add(oid)
            r = row[oid]
            near = np.all((lo <= hi[r] + self.voxel) & (hi >= lo[r] - self.voxel), axis=1)
            near[r] = False
            for k in np.flatnonzero(near):
                b = self.objects.get(ids[k])
                if b is None or not self._similar(a, b.points, b.label, b.clip):
                    continue
                keep, drop = (a, b) if len(a.points) >= len(b.points) else (b, a)
                self._fuse(keep, drop)
                del self.objects[drop.id]
                self.stats["refine_merges"] += 1
                kr, dr = row[keep.id], row[drop.id]
                lo[kr], hi[kr] = keep.points.min(axis=0), keep.points.max(axis=0)
                lo[dr], hi[dr] = np.inf, -np.inf               # dropped: never "near" again
                todo.add(keep.id)                               # it grew: check it again
                todo.discard(drop.id)
                checked.add(keep.id)
                break
        for oid in checked:
            o = self.objects.get(oid)
            if o is not None:
                o.points = g.denoise(o.points, self.cluster_voxel)
        self.update_labels(checked)

    def stable_objects(self, include_structure: bool = True) -> list[MapObject]:
        out = []
        for o in self.objects.values():
            # a gate replaces the default rule for its label: stricter for noisy labels ("cabinet"), looser
            # for a word the robot was just asked to find (one sighting is enough to go and check it)
            views, score = self.label_gates.get(o.label, (self.min_views, self.min_score))
            if o.n_views >= views and o.best_score >= score \
                    and (include_structure or o.kind == "object"):
                out.append(o)
        return out

    def to_json(self, stable_only: bool = True) -> dict:
        objs = self.stable_objects() if stable_only else list(self.objects.values())
        return {"frames": self.n_frames, "voxel": self.voxel, "min_views": self.min_views,
                "min_score": self.min_score, "height_band": [self.min_z, self.max_z],
                "n_objects_total": len(self.objects), "stats": dict(self.stats),
                "objects": [o.to_dict() for o in sorted(objs, key=lambda o: o.id)]}

    def save(self, path_prefix: str, stable_only: bool = True) -> None:
        """Writes <prefix>.json (summary) and <prefix>.npz (points and CLIP features per object)."""
        with open(path_prefix + ".json", "w") as f:
            json.dump(self.to_json(stable_only), f, indent=1)
        objs = self.stable_objects() if stable_only else list(self.objects.values())
        arrays = {}
        for o in objs:
            arrays[f"points_{o.id}"] = o.points.astype(np.float32)
            if o.clip is not None:
                arrays[f"clip_{o.id}"] = o.clip.astype(np.float32)
        np.savez_compressed(path_prefix + ".npz", **arrays)

    # ----------------------------------------------------------------- helpers
    def _compare(self, obj: MapObject, pts: np.ndarray, label: str, clip) -> float | None:
        """Association score (overlap + CLIP similarity), or None if they shouldn't merge."""
        lo, hi = obj.bbox
        plo, phi = pts.min(axis=0), pts.max(axis=0)
        if np.any(plo > hi + self.voxel) or np.any(phi < lo - self.voxel):
            return None                                    # bounding boxes don't even touch
        sem = float(np.dot(clip, obj.clip)) if clip is not None and obj.clip is not None else 0.0
        if label not in (obj.label, obj.det_label) and sem < self.merge_clip:
            return None                                    # different meaning: never merge
        geom = g.near_fraction(pts, obj.points, self.voxel)
        if geom < self.merge_overlap:
            geom = max(geom, g.near_fraction(obj.points, pts, self.voxel))
        if geom < self.merge_overlap:
            return None
        return geom + sem

    def _similar(self, obj: MapObject, pts: np.ndarray, label: str, clip) -> bool:
        return self._compare(obj, pts, label, clip) is not None

    def _match(self, pts, label, clip) -> MapObject | None:
        best, best_score = None, -np.inf
        for o in self.objects.values():
            score = self._compare(o, pts, label, clip)
            if score is not None and score > best_score:
                best, best_score = o, score
        return best

    def _new(self, pts, det, frame) -> MapObject:
        o = MapObject(self._next_id, pts, None if det.clip is None else np.asarray(det.clip, dtype=np.float64),
                      {det.label: float(det.score)}, first_seen=frame, last_seen=frame, best_score=float(det.score))
        self.objects[o.id] = o
        self._next_id += 1
        return o

    def _absorb(self, o: MapObject, pts, det, frame) -> None:
        o.points = g.voxel_downsample(np.concatenate([o.points, pts]), self.voxel)
        if det.clip is not None:
            c = np.asarray(det.clip, dtype=np.float64)
            o.clip = c if o.clip is None else _normalise(o.clip * o.n_detections + c)
        o.label_votes[det.label] = o.label_votes.get(det.label, 0.0) + float(det.score)
        o.n_detections += 1
        if frame != o.last_seen:
            o.n_views += 1
        o.last_seen = max(o.last_seen, frame)
        o.best_score = max(o.best_score, float(det.score))

    def _fuse(self, a: MapObject, b: MapObject) -> None:
        a.points = g.voxel_downsample(np.concatenate([a.points, b.points]), self.voxel)
        if b.clip is not None:
            a.clip = b.clip if a.clip is None else _normalise(a.clip * a.n_detections + b.clip * b.n_detections)
        for k, v in b.label_votes.items():
            a.label_votes[k] = a.label_votes.get(k, 0.0) + v
        a.n_detections += b.n_detections
        a.n_views += b.n_views          # upper bound (they may share keyframes); fine for the min_views gate
        a.first_seen, a.last_seen = min(a.first_seen, b.first_seen), max(a.last_seen, b.last_seen)
        a.best_score = max(a.best_score, b.best_score)


def _normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

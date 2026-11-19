"""Open-vocabulary detector -> SAM 2 -> CLIP, on one RGB image.

Models (Hugging Face / open_clip, downloaded on first use):
  detector:  IDEA-Research/grounding-dino-tiny     (open-vocabulary boxes from text; default)
             other choices via `detector_id` (compared offline on Day 4):
               "IDEA-Research/grounding-dino-base"           Grounding DINO, bigger backbone
               "owlv2:google/owlv2-base-patch16-ensemble"    OWLv2 (Transformers)
               "yoloworld:yolov8x-worldv2.pt"                YOLO-World (needs `pip install ultralytics`)
  segmenter: facebook/sam2.1-hiera-small           (pixel mask per box)
  embedder:  OpenCLIP ViT-B-32, laion2b_s34b_b79k  (512-d feature per object crop)
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from .types import Detection


class _Detector:
    """One open-vocabulary box detector (Grounding DINO, OWLv2 or YOLO-World) -> raw boxes/scores/labels."""

    def __init__(self, detector_id: str, threshold: float, text_threshold: float, device: str):
        self.detector_id, self.box_threshold, self.text_threshold, self.device = (
            detector_id, threshold, text_threshold, device)
        if detector_id.startswith("owlv2:"):
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            self.backend = "owlv2"
            self.det_processor = Owlv2Processor.from_pretrained(detector_id.split(":", 1)[1])
            self.detector = Owlv2ForObjectDetection.from_pretrained(detector_id.split(":", 1)[1]).to(device).eval()
        elif detector_id.startswith("yoloworld:"):
            from ultralytics import YOLOWorld
            self.backend = "yoloworld"
            self.detector = YOLOWorld(detector_id.split(":", 1)[1])
            self._yolo_classes = None
        else:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.backend = "gdino"
            self.det_processor = AutoProcessor.from_pretrained(detector_id)
            self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(detector_id).to(device).eval()

    def raw(self, image, prompts):
        if not prompts:
            return torch.zeros((0, 4), device=self.device), torch.zeros(0, device=self.device), []
        fn = {"gdino": self._raw_gdino, "owlv2": self._raw_owlv2, "yoloworld": self._raw_yoloworld}[self.backend]
        boxes, scores, labels = fn(image, prompts)
        return boxes.to(self.device), scores.to(self.device), labels

    def _raw_gdino(self, image, prompts):
        """Grounding DINO: all prompts in one pass, as 'a. b. c.'"""
        text = ". ".join(p.lower().strip() for p in prompts) + "."
        inputs = self.det_processor(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self.detector(**inputs)
        w, h = image.size
        try:
            res = self.det_processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold,
                text_threshold=self.text_threshold, target_sizes=[(h, w)])[0]
        except TypeError:  # older transformers used box_threshold=
            res = self.det_processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_threshold,
                text_threshold=self.text_threshold, target_sizes=[(h, w)])[0]
        labels = res["text_labels"] if "text_labels" in res else res["labels"]
        return res["boxes"].float(), res["scores"].float(), [str(x) for x in labels]

    def _raw_owlv2(self, image, prompts):
        """OWLv2: one query per prompt. It pads the image to a square, so boxes refer to that square."""
        inputs = self.det_processor(text=[[f"a photo of a {p}" for p in prompts]], images=image,
                                    return_tensors="pt").to(self.device)
        outputs = self.detector(**inputs)
        w, h = image.size
        side = max(w, h)
        pp = getattr(self.det_processor, "post_process_grounded_object_detection", None) \
            or self.det_processor.post_process_object_detection
        res = pp(outputs=outputs, threshold=self.box_threshold, target_sizes=torch.tensor([[side, side]]))[0]
        idx = res["labels"].tolist()
        boxes = res["boxes"].float()
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        return boxes, res["scores"].float(), [prompts[i] for i in idx]

    def _raw_yoloworld(self, image, prompts):
        """YOLO-World (ultralytics): the class list is baked into the model once per prompt set."""
        if self._yolo_classes != list(prompts):
            self.detector.set_classes(list(prompts))
            self._yolo_classes = list(prompts)
        r = self.detector.predict(image, conf=self.box_threshold, verbose=False,
                                  device=0 if self.device.startswith("cuda") else "cpu")[0]
        b = r.boxes
        boxes = b.xyxy.float().to(self.device)
        return boxes, b.conf.float().to(self.device), [prompts[int(i)] for i in b.cls.tolist()]


class PerceptionPipeline:
    def __init__(
        self,
        detector_id: str = "IDEA-Research/grounding-dino-tiny",
        segmenter_id: str = "facebook/sam2.1-hiera-small",
        clip_model: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        max_box_area_ratio: float = 0.6,   # drop "whole image" boxes (floor, wall, room)
        nms_iou: float = 0.5,
        max_detections: int = 25,
        cross_label_iou: float = 0.8,
        second_detector_id: str | None = None,   # e.g. "IDEA-Research/grounding-dino-tiny"
        second_threshold: float = 0.30,
        ensemble: str = "split",                 # "split" (second = structure only) or "union"
        second_every: int = 1,                   # run the second detector on every n-th image
        structure_labels=("door", "elevator door", "wall", "window", "glass partition"),
        use_sam: bool = True,
        use_clip: bool = True,
        half: bool = True,                 # fp16 autocast on CUDA (detector + SAM)
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = half and self.device.startswith("cuda")
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.max_box_area_ratio, self.nms_iou, self.max_detections = max_box_area_ratio, nms_iou, max_detections
        self.cross_label_iou = cross_label_iou
        self.timings: dict[str, float] = {}

        self.detector_id = detector_id
        self.det = _Detector(detector_id, box_threshold, text_threshold, self.device)
        self.backend = self.det.backend
        # optional second detector (Day 4): "split" = it looks only for the structure labels (doors, lifts,
        # walls) while the main detector looks for objects; "union" = both look for everything
        self.det2 = None
        self.ensemble, self.structure_labels = ensemble, set(structure_labels)
        self.second_every, self._frame = max(1, second_every), 0
        if second_detector_id:
            self.det2 = _Detector(second_detector_id, second_threshold, text_threshold, self.device)

        self.use_sam = use_sam
        if use_sam:
            from transformers import Sam2Model, Sam2Processor
            self.sam_processor = Sam2Processor.from_pretrained(segmenter_id)
            self.sam = Sam2Model.from_pretrained(segmenter_id).to(self.device).eval()

        self.use_clip = use_clip
        if use_clip:
            import open_clip
            self.clip, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                clip_model, pretrained=clip_pretrained, device=self.device)
            self.clip.eval()
            self.clip_tokenizer = open_clip.get_tokenizer(clip_model)

    # ------------------------------------------------------------------ public
    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray, prompts: list[str]) -> list[Detection]:
        """rgb: (H, W, 3) uint8. prompts: object names, e.g. ["chair", "fridge"]."""
        image = Image.fromarray(rgb)
        amp = torch.autocast("cuda", dtype=torch.float16, enabled=self.half)
        t0 = time.perf_counter()
        with amp:
            dets = self._detect(image, prompts)
        t1 = time.perf_counter()
        if dets and self.use_sam:
            with amp:
                self._segment(image, dets)
        t2 = time.perf_counter()
        if dets and self.use_clip:
            self._embed(image, dets)
        t3 = time.perf_counter()
        self.timings = {"detect": t1 - t0, "segment": t2 - t1, "embed": t3 - t2, "total": t3 - t0}
        return dets

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> np.ndarray:
        """CLIP text embeddings (L2-normalised), for matching queries to objects."""
        tokens = self.clip_tokenizer(texts).to(self.device)
        f = self.clip.encode_text(tokens).float()
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()

    # ----------------------------------------------------------------- stages
    def _detect(self, image: Image.Image, prompts: list[str]) -> list[Detection]:
        import torchvision

        boxes, scores, labels = self._raw_all(image, prompts)
        w, h = image.size
        if len(boxes) == 0:
            return []

        # drop empty labels and boxes covering most of the image
        boxes, scores = boxes.to(self.device), scores.to(self.device)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = (area / (w * h) <= self.max_box_area_ratio)
        keep &= torch.tensor([bool(str(l).strip()) for l in labels], device=keep.device)
        idx = keep.nonzero().flatten()
        boxes, scores = boxes[idx], scores[idx]
        labels = [self._canonical(str(labels[i]), prompts) for i in idx.tolist()]
        if len(boxes) == 0:
            return []

        # per-label NMS, then keep the best max_detections
        label_ids = torch.tensor([prompts.index(l) if l in prompts else -1 for l in labels], device=boxes.device)
        keep = torchvision.ops.batched_nms(boxes, scores, label_ids, self.nms_iou)
        # one region, one label: the same box often comes back as "bookshelf" AND "elevator door";
        # keep only the most confident label when boxes of different labels almost coincide
        keep = keep[torchvision.ops.nms(boxes[keep], scores[keep], self.cross_label_iou)][: self.max_detections]
        return [Detection(labels[i], float(scores[i]), tuple(boxes[i].tolist())) for i in keep.tolist()]

    def _segment(self, image: Image.Image, dets: list[Detection]) -> None:
        boxes = [[list(d.box) for d in dets]]
        inputs = self.sam_processor(images=image, input_boxes=boxes, return_tensors="pt").to(self.device)
        outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        masks = masks.reshape(len(dets), -1, *masks.shape[-2:])[:, 0]       # (N, H, W)
        for d, m in zip(dets, masks):
            d.mask = m.numpy().astype(bool)

    def _embed(self, image: Image.Image, dets: list[Detection]) -> None:
        w, h = image.size
        crops = []
        for d in dets:
            x1, y1, x2, y2 = d.box
            pad_x, pad_y = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            box = (max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y))
            crops.append(self.clip_preprocess(image.crop(box)))
        f = self.clip.encode_image(torch.stack(crops).to(self.device)).float()
        f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
        for d, e in zip(dets, f):
            d.clip = e

    def _raw_all(self, image, prompts):
        if self.det2 is None:
            return self.det.raw(image, prompts)
        run2 = self._frame % self.second_every == 0
        self._frame += 1
        if self.ensemble == "split":
            p1 = [p for p in prompts if p not in self.structure_labels]
            p2 = [p for p in prompts if p in self.structure_labels] if run2 else []
        else:
            p1, p2 = prompts, (prompts if run2 else [])
        b1, s1, l1 = self.det.raw(image, p1)
        b2, s2, l2 = self.det2.raw(image, p2)
        return torch.cat([b1, b2]), torch.cat([s1, s2]), list(l1) + list(l2)

    @staticmethod
    def _canonical(label: str, prompts: list[str]) -> str:
        """Map the detector's text span back to one of the prompts."""
        label = label.lower().strip()
        if label in prompts:
            return label
        for p in sorted(prompts, key=len, reverse=True):
            if p in label or label in p:
                return p
        return label

from __future__ import annotations
import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import SAM, YOLO
from src.schema import DetectionItem, FramePacket


class SegmenterStage:
    def __init__(
        self,
        weights_path: str = "sam2.1_t.pt",
        backend: str = "sam2",
        text_prompts: list[str] | None = None,
        minor_thresh: float = 0.004,
        critical_thresh: float = 0.015,
    ) -> None:
        self.weights_path = weights_path
        self.backend = backend.lower()
        self.text_prompts = text_prompts or ["surface defect", "mounted component"]
        self.minor_thresh = minor_thresh
        self.critical_thresh = critical_thresh

        if self.backend == "sam3":
            from ultralytics.models.sam import SAM3SemanticPredictor

            if not Path(weights_path).exists():
                raise FileNotFoundError(
                    f"SAM 3 weights not found at '{weights_path}'. Download sam3.pt or use backend='sam2'."
                )
            self.predictor = SAM3SemanticPredictor(
                overrides={
                    "conf": 0.25,
                    "task": "segment",
                    "mode": "predict",
                    "model": weights_path,
                    "verbose": False,
                }
            )
            self.model = None
        elif self.backend == "yolo-seg":
            self.model = YOLO(weights_path)
            self.predictor = None
        else:
            self.model = SAM(weights_path)
            self.predictor = None

    def _classify_severity(self, label: str, area_ratio: float) -> str:
        if "defect" not in label.lower() and "scratch" not in label.lower() and "stain" not in label.lower():
            return "ok"
        if area_ratio < self.minor_thresh:
            return "minor"
        if area_ratio < self.critical_thresh:
            return "moderate"
        return "critical"

    @staticmethod
    def _extract_polygons(result, masks_bool: np.ndarray) -> list[list[list[float]]]:
        if getattr(result, "masks", None) is not None and getattr(result.masks, "xyn", None) is not None:
            return [poly.tolist() for poly in result.masks.xyn]

        polys: list[list[list[float]]] = []
        h, w = masks_bool.shape[1], masks_bool.shape[2]
        for mask in masks_bool:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                polys.append([])
                continue
            largest = max(contours, key=cv2.contourArea)
            norm = [[float(pt[0][0]) / w, float(pt[0][1]) / h] for pt in largest]
            polys.append(norm)
        return polys

    def process(
        self, packet: FramePacket
    ) -> tuple[FramePacket, np.ndarray | None]:
        t0 = time.perf_counter()
        source_frame = packet.calibrated_frame if packet.calibrated_frame is not None else packet.raw_frame
        img_h, img_w = source_frame.shape[:2]
        total_pixels = float(img_h * img_w)

        if self.backend == "sam3" and self.predictor is not None:
            self.predictor.set_image(source_frame)
            results = self.predictor(text=self.text_prompts)
            res = results[0]
            if getattr(res, "masks", None) is None or len(res.masks.data) == 0:
                packet.latency_ms["s4_segmenter"] = (time.perf_counter() - t0) * 1000.0
                return packet, None

            raw_masks = res.masks.data.detach().cpu().numpy() > 0.5
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)
            polys = self._extract_polygons(res, raw_masks)

            new_detections: list[DetectionItem] = []
            aligned_masks = np.zeros((len(raw_masks), img_h, img_w), dtype=bool)
            for i, (mask, box, conf, cls_id, poly) in enumerate(zip(raw_masks, boxes, confs, cls_ids, polys)):
                if mask.shape != (img_h, img_w):
                    mask = cv2.resize(mask.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST) > 0
                aligned_masks[i] = mask
                area_ratio = float(mask.sum()) / total_pixels
                label = self.text_prompts[cls_id] if cls_id < len(self.text_prompts) else f"concept_{cls_id}"
                new_detections.append(
                    DetectionItem(
                        bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        label=label,
                        confidence=float(conf),
                        mask_area_ratio=area_ratio,
                        severity=self._classify_severity(label, area_ratio),
                        polygon_xyn=poly,
                    )
                )
            packet.detections = new_detections
            packet.latency_ms["s4_segmenter"] = (time.perf_counter() - t0) * 1000.0
            return packet, aligned_masks

        if not packet.detections:
            packet.latency_ms["s4_segmenter"] = (time.perf_counter() - t0) * 1000.0
            return packet, None

        bboxes = np.array([d.bbox for d in packet.detections], dtype=np.float32)
        results = self.model(source_frame, bboxes=bboxes, verbose=False)
        res = results[0]

        if getattr(res, "masks", None) is None or len(res.masks.data) == 0:
            packet.latency_ms["s4_segmenter"] = (time.perf_counter() - t0) * 1000.0
            return packet, None

        raw_masks = res.masks.data.detach().cpu().numpy() > 0.5
        polys = self._extract_polygons(res, raw_masks)
        aligned_masks = np.zeros((len(packet.detections), img_h, img_w), dtype=bool)

        for idx, det in enumerate(packet.detections):
            if idx >= len(raw_masks):
                break
            mask = raw_masks[idx]
            if mask.shape != (img_h, img_w):
                mask = cv2.resize(mask.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST) > 0
            aligned_masks[idx] = mask
            area_ratio = float(mask.sum()) / total_pixels
            det.mask_area_ratio = area_ratio
            det.severity = self._classify_severity(det.label, area_ratio)
            det.polygon_xyn = polys[idx] if idx < len(polys) else None

        packet.latency_ms["s4_segmenter"] = (time.perf_counter() - t0) * 1000.0
        return packet, aligned_masks
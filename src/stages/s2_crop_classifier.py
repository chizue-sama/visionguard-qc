from __future__ import annotations
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import timm
from src.schema import DetectionItem, FramePacket

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CropClassifierStage:
    def __init__(self, weights_path: str = "models/defect_cls_timm.pt", device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(Path(weights_path), map_location=self.device, weights_only=True)

        self.classes: list[str] = ckpt["classes"]
        self.img_size: int = ckpt.get("img_size", 224)
        self.model = timm.create_model(
            ckpt["backbone"], pretrained=False, num_classes=len(self.classes)
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def _preprocess_crops(self, bgr_frame: np.ndarray, boxes: list[list[float]]) -> tuple[torch.Tensor | None, list[int]]:
        h_img, w_img = bgr_frame.shape[:2]
        tensors: list[np.ndarray] = []
        valid_indices: list[int] = []

        for idx, box in enumerate(boxes):
            x1 = max(0, int(box[0]))
            y1 = max(0, int(box[1]))
            x2 = min(w_img, int(box[2]))
            y2 = min(h_img, int(box[3]))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            crop_bgr = bgr_frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(crop_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            chw = np.transpose(norm, (2, 0, 1))
            tensors.append(chw)
            valid_indices.append(idx)

        if not tensors:
            return None, []
        batch = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
        return batch, valid_indices

    @torch.no_grad()
    def process(self, packet: FramePacket) -> FramePacket:
        t0 = time.perf_counter()
        source_frame = packet.calibrated_frame if packet.calibrated_frame is not None else packet.raw_frame

        if not packet.detections and packet.classical_rois:
            packet.detections = [
                DetectionItem(bbox=[float(x1), float(y1), float(x2), float(y2)], label="roi_candidate", confidence=1.0)
                for (x1, y1, x2, y2) in packet.classical_rois
            ]

        if not packet.detections:
            packet.latency_ms["s2_crop_cls"] = (time.perf_counter() - t0) * 1000.0
            return packet

        boxes = [d.bbox for d in packet.detections]
        batch, valid_indices = self._preprocess_crops(source_frame, boxes)

        if batch is not None:
            probs = torch.softmax(self.model(batch), dim=1)
            confs, pred_ids = probs.max(dim=1)
            for det_idx, cls_id, conf in zip(valid_indices, pred_ids.cpu().tolist(), confs.cpu().tolist()):
                subtype = self.classes[cls_id]
                packet.detections[det_idx].defect_subtype = subtype
                if packet.detections[det_idx].label == "roi_candidate":
                    packet.detections[det_idx].label = subtype
                    packet.detections[det_idx].confidence = float(conf)

        packet.latency_ms["s2_crop_cls"] = (time.perf_counter() - t0) * 1000.0
        return packet
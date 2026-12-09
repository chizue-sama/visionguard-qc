from __future__ import annotations
import time
import numpy as np
from ultralytics import YOLO
import supervision as sv
from src.schema import DetectionItem, FramePacket


class NeuralDetectorStage:
    def __init__(
        self,
        weights_path: str = "yolo26n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
    ) -> None:
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

    def process(self, packet: FramePacket) -> FramePacket:
        t0 = time.perf_counter()
        source_frame = packet.calibrated_frame if packet.calibrated_frame is not None else packet.raw_frame

        result = self.model.predict(
            source=source_frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )[0]

        sv_dets = sv.Detections.from_ultralytics(result)
        detections: list[DetectionItem] = []

        if len(sv_dets) > 0 and sv_dets.xyxy is not None:
            class_ids = sv_dets.class_id if sv_dets.class_id is not None else np.zeros(len(sv_dets), dtype=int)
            confidences = sv_dets.confidence if sv_dets.confidence is not None else np.ones(len(sv_dets), dtype=float)

            for box, cls_id, conf in zip(sv_dets.xyxy, class_ids, confidences):
                class_name = str(result.names.get(int(cls_id), f"class_{int(cls_id)}"))
                detections.append(
                    DetectionItem(
                        bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        label=class_name,
                        confidence=float(conf),
                    )
                )

        packet.detections = detections
        packet.latency_ms["s3_detector"] = (time.perf_counter() - t0) * 1000.0
        return packet
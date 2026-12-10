from __future__ import annotations
from pathlib import Path
import numpy as np
from src.schema import FramePacket
from src.stages.s1_classical_cv import ClassicalStage
from src.stages.s2_crop_classifier import CropClassifierStage
from src.stages.s3_detector import NeuralDetectorStage


class VisionGuardPipeline:
    def __init__(
        self,
        detector_weights: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        classifier_weights: str = "models/defect_cls_timm.pt",
        use_detector: bool = True,
    ) -> None:
        self.s1_classical = ClassicalStage()

        resolved_weights = self._resolve_detector_weights(detector_weights)
        self.s3_detector = (
            NeuralDetectorStage(
                weights_path=resolved_weights,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
            if use_detector
            else None
        )

        self.s2_classifier = (
            CropClassifierStage(classifier_weights) if Path(classifier_weights).exists() else None
        )
        self._frame_id = 0

    @staticmethod
    def _resolve_detector_weights(detector_weights: str | None) -> str:
        custom_default = Path("models/detector_yolo26s.pt")
        if detector_weights is None:
            return str(custom_default) if custom_default.exists() else "yolo26n.pt"
        if Path(detector_weights).exists():
            return detector_weights
        if detector_weights == str(custom_default):
            return "yolo26n.pt"
        return detector_weights

    def run(self, raw_frame: np.ndarray) -> tuple[FramePacket, dict[str, np.ndarray]]:
        packet = FramePacket(frame_id=self._frame_id, raw_frame=raw_frame)
        self._frame_id += 1

        packet, views = self.s1_classical.process(packet)
        if self.s3_detector is not None:
            packet = self.s3_detector.process(packet)
        if self.s2_classifier is not None:
            packet = self.s2_classifier.process(packet)

        return packet, views
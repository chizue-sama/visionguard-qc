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
        detector_weights: str = "yolo26n.pt",
        conf_threshold: float = 0.25,
        classifier_weights: str = "models/defect_cls_timm.pt",
        use_detector: bool = True,
    ) -> None:
        self.s1_classical = ClassicalStage()
        self.s3_detector = (
            NeuralDetectorStage(weights_path=detector_weights, conf_threshold=conf_threshold)
            if use_detector
            else None
        )
        self.s2_classifier = (
            CropClassifierStage(classifier_weights) if Path(classifier_weights).exists() else None
        )
        self._frame_id = 0

    def run(self, raw_frame: np.ndarray) -> tuple[FramePacket, dict[str, np.ndarray]]:
        packet = FramePacket(frame_id=self._frame_id, raw_frame=raw_frame)
        self._frame_id += 1

        packet, views = self.s1_classical.process(packet)
        if self.s3_detector is not None:
            packet = self.s3_detector.process(packet)
        if self.s2_classifier is not None:
            packet = self.s2_classifier.process(packet)

        return packet, views
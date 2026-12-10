from __future__ import annotations
from pathlib import Path
import numpy as np
from src.schema import FramePacket
from src.stages.s1_classical_cv import ClassicalStage
from src.stages.s5_tracker import TrackerStage
from src.stages.s6_onnx_runtime import OnnxCropClassifierStage, OnnxDetectorStage

try:
    from src.stages.s2_crop_classifier import CropClassifierStage
    from src.stages.s3_detector import NeuralDetectorStage
    from src.stages.s4_segmenter import SegmenterStage
    HAS_TORCH_STACK = True
except ImportError:
    HAS_TORCH_STACK = False


class VisionGuardPipeline:
    def __init__(
        self,
        detector_weights: str | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        classifier_weights: str = "models/defect_cls_timm.pt",
        seg_weights: str = "sam2.1_t.pt",
        seg_backend: str = "sam2",
        use_detector: bool = True,
        use_segmenter: bool = True,
        use_tracker: bool = True,
        use_onnx: bool = False,
        onnx_detector_path: str = "models/detector_yolo26s.onnx",
        onnx_classifier_path: str = "models/defect_cls_timm.onnx",
        onnx_device: str = "cpu",
        stream_fps: float = 30.0,
    ) -> None:
        self.s1_classical = ClassicalStage()
        self.use_onnx = use_onnx

        if not use_detector:
            self.s3_detector = None
        elif use_onnx and Path(onnx_detector_path).exists():
            self.s3_detector = OnnxDetectorStage(
                onnx_path=onnx_detector_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                device=onnx_device,
            )
        elif HAS_TORCH_STACK:
            resolved_weights = self._resolve_detector_weights(detector_weights)
            self.s3_detector = NeuralDetectorStage(
                weights_path=resolved_weights,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
        else:
            raise RuntimeError("PyTorch/Ultralytics not installed and ONNX detector weights were not found.")

        self.s4_segmenter = (
            SegmenterStage(weights_path=seg_weights, backend=seg_backend)
            if (use_segmenter and HAS_TORCH_STACK)
            else None
        )

        if use_onnx and Path(onnx_classifier_path).exists():
            self.s2_classifier = OnnxCropClassifierStage(
                onnx_path=onnx_classifier_path,
                device=onnx_device,
            )
        elif HAS_TORCH_STACK and Path(classifier_weights).exists():
            self.s2_classifier = CropClassifierStage(classifier_weights)
        else:
            self.s2_classifier = None

        self.s5_tracker = TrackerStage(fps=stream_fps) if use_tracker else None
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
        if self.s3_detector is not None and self.s4_segmenter is not None and self.s4_segmenter.backend == "sam3":
            packet, masks = self.s4_segmenter.process(packet)
            if masks is not None:
                views["masks"] = masks
        else:
            if self.s3_detector is not None:
                packet = self.s3_detector.process(packet)
            if self.s4_segmenter is not None:
                packet, masks = self.s4_segmenter.process(packet)
                if masks is not None:
                    views["masks"] = masks

        if self.s2_classifier is not None:
            defect_only = [d for d in packet.detections if "defect" in d.label.lower()]
            if defect_only:
                all_dets = packet.detections
                packet.detections = defect_only
                packet = self.s2_classifier.process(packet)
                packet.detections = all_dets

        if self.s5_tracker is not None:
            packet, tracked_sv = self.s5_tracker.process(packet)
            views["tracked"] = self.s5_tracker.annotate(raw_frame, packet, tracked_sv)

        return packet, views
from __future__ import annotations
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from src.pipeline import VisionGuardPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def open_working_camera() -> cv2.VideoCapture | None:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        for idx in range(4):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                continue
            for _ in range(10):
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"Connected to webcam index {idx} (backend {backend}).")
                    return cap
            cap.release()
    return None


def annotate_with_supervision(frame: np.ndarray, detections: list) -> np.ndarray:
    if not detections:
        return frame.copy()

    xyxy = np.array([d.bbox for d in detections], dtype=np.float32)
    confs = np.array([d.confidence for d in detections], dtype=np.float32)
    unique_labels = sorted({d.label for d in detections})
    label_to_id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    class_ids = np.array([label_to_id[d.label] for d in detections], dtype=int)

    sv_dets = sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids)
    labels = [
        f"{d.label} {d.confidence:.0%}" + (f" [{d.defect_subtype}]" if d.defect_subtype else "")
        for d in detections
    ]

    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1, text_padding=4)

    annotated = box_annotator.annotate(scene=frame.copy(), detections=sv_dets)
    annotated = label_annotator.annotate(scene=annotated, detections=sv_dets, labels=labels)
    return annotated


def run_confidence_profile(frame: np.ndarray, weights: str = "yolo26n.pt") -> np.ndarray:
    panels = []
    for conf in (0.15, 0.50):
        pipe = VisionGuardPipeline(detector_weights=weights, conf_threshold=conf)
        packet, _ = pipe.run(frame)
        vis = annotate_with_supervision(frame, packet.detections)

        mean_conf = float(np.mean([d.confidence for d in packet.detections])) if packet.detections else 0.0
        det_ms = packet.latency_ms.get("s3_detector", 0.0)
        header = f"conf={conf:.2f} | Boxes: {len(packet.detections)} | MeanConf: {mean_conf:.0%} | YOLO: {det_ms:.1f}ms"

        cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (20, 20, 20), -1)
        cv2.putText(vis, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2, cv2.LINE_AA)
        panels.append(cv2.resize(vis, (640, 480)))

        print(f"[Profile conf={conf:.2f}] Detections={len(packet.detections)}, Latency={packet.latency_ms}")

    comparison = np.hstack(panels)
    out_path = "reports/day03_conf_comparison.png"
    cv2.imwrite(out_path, comparison)
    print(f"Saved confidence comparison grid -> {out_path}")
    return comparison


def main() -> None:
    source_arg = sys.argv[1] if len(sys.argv) > 1 else None
    weights = sys.argv[2] if len(sys.argv) > 2 else "yolo26n.pt"

    if source_arg and Path(source_arg).suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(source_arg)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source_arg}")
        grid = run_confidence_profile(frame, weights=weights)
        try:
            cv2.imshow("VisionGuard QC - Day 3 Confidence Profiler", grid)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("Display window unavailable (headless OpenCV). Inspect reports/day03_conf_comparison.png.")
        return

    cap = cv2.VideoCapture(source_arg) if source_arg else open_working_camera()
    if cap is None or not cap.isOpened():
        raise RuntimeError(
            "No webcam or video file available. Pass an image/video path: python run_day3_detector.py path/to/video.mp4"
        )

    pipeline = VisionGuardPipeline(detector_weights=weights, conf_threshold=0.25)
    writer = None
    profile_saved = False
    print("Running live detector | Press 's' to save conf=0.15 vs 0.50 comparison | Press 'q' to quit.")

    while True:
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if not profile_saved:
            run_confidence_profile(frame, weights=weights)
            profile_saved = True

        packet, _ = pipeline.run(frame)
        vis = annotate_with_supervision(frame, packet.detections)

        fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
        det_ms = packet.latency_ms.get("s3_detector", 0.0)
        cls_ms = packet.latency_ms.get("s2_crop_cls", 0.0)
        hud = f"FPS: {fps:.1f} | YOLO26: {det_ms:.1f}ms | CropCls: {cls_ms:.1f}ms | Objects: {len(packet.detections)}"

        cv2.rectangle(vis, (0, vis.shape[0] - 32), (vis.shape[1], vis.shape[0]), (20, 20, 20), -1)
        cv2.putText(vis, hud, (10, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2, cv2.LINE_AA)

        if source_arg:
            if writer is None:
                h, w = vis.shape[:2]
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                writer = cv2.VideoWriter(
                    "reports/day03_annotated_demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h)
                )
            writer.write(vis)

        try:
            cv2.imshow("VisionGuard QC - Checkpoint 3 (YOLO26 + Crop Classifier)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                run_confidence_profile(frame, weights=weights)
        except cv2.error:
            pass

    cap.release()
    if writer is not None:
        writer.release()
        print("Saved annotated video -> reports/day03_annotated_demo.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
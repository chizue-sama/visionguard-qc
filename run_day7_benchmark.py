from __future__ import annotations
import platform
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
import torch
from src.pipeline import VisionGuardPipeline
from src.stages.s6_onnx_runtime import export_timm_to_onnx, export_yolo_to_onnx


def load_benchmark_frames(num_frames: int = 200) -> list[np.ndarray]:
    frames: list[np.ndarray] = []

    test_dir = Path("data/dataset/test/images")
    if test_dir.exists():
        for img_path in sorted(test_dir.glob("*.*")):
            img = cv2.imread(str(img_path))
            if img is not None:
                frames.append(img)

    if not frames:
        sim_video = Path("data/raw/day06_conveyor_sim.mp4")
        if sim_video.exists():
            cap = cv2.VideoCapture(str(sim_video))
            while len(frames) < num_frames:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                frames.append(frame)
            cap.release()

    if not frames:
        for i in range(40):
            canvas = np.full((480, 640, 3), 150, dtype=np.uint8)
            cv2.rectangle(canvas, (120 + i * 4, 150), (220 + i * 4, 240), (45, 55, 65), -1)
            cv2.circle(canvas, (360, 260), 24, (35, 40, 190), -1)
            frames.append(canvas)

    return [frames[i % len(frames)].copy() for i in range(num_frames)]


def benchmark_pipeline(pipeline: VisionGuardPipeline, frames: list[np.ndarray], warmup: int = 20) -> dict:
    for f in frames[:warmup]:
        pipeline.run(f)

    e2e_ms: list[float] = []
    stage_logs: dict[str, list[float]] = {
        "s1_classical": [],
        "s3_detector": [],
        "s3_preprocess": [],
        "s3_forward": [],
        "s3_postprocess": [],
        "s2_crop_cls": [],
        "s5_tracker": [],
    }
    first_frame_dets = []

    for idx, f in enumerate(frames):
        t0 = time.perf_counter()
        packet, _ = pipeline.run(f)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

        if idx == 0:
            first_frame_dets = packet.detections

        for key in stage_logs:
            if key in packet.latency_ms:
                stage_logs[key].append(packet.latency_ms[key])

    mean_e2e = float(np.mean(e2e_ms))
    p95_e2e = float(np.percentile(e2e_ms, 95))
    stage_means = {k: float(np.mean(v)) if v else 0.0 for k, v in stage_logs.items()}

    return {
        "mean_e2e_ms": mean_e2e,
        "p95_e2e_ms": p95_e2e,
        "fps": 1000.0 / max(mean_e2e, 1e-6),
        "stages": stage_means,
        "sample_dets": first_frame_dets,
    }


def compute_parity_drift(pt_dets: list, onnx_dets: list) -> tuple[int, int, float, float]:
    count_pt, count_onnx = len(pt_dets), len(onnx_dets)
    if count_pt == 0 or count_onnx == 0:
        return count_pt, count_onnx, 0.0, 0.0

    max_box_diff = 0.0
    max_conf_diff = 0.0
    for d_pt in pt_dets:
        best_box_diff = float("inf")
        best_conf_diff = 0.0
        for d_ox in onnx_dets:
            if d_pt.label != d_ox.label:
                continue
            box_diff = float(np.max(np.abs(np.array(d_pt.bbox) - np.array(d_ox.bbox))))
            if box_diff < best_box_diff:
                best_box_diff = box_diff
                best_conf_diff = abs(d_pt.confidence - d_ox.confidence)
        if best_box_diff < float("inf"):
            max_box_diff = max(max_box_diff, best_box_diff)
            max_conf_diff = max(max_conf_diff, best_conf_diff)

    return count_pt, count_onnx, max_box_diff, max_conf_diff


def main() -> None:
    pt_det_path = Path("models/detector_yolo26s.pt")
    if not pt_det_path.exists():
        pt_det_path = Path("yolo26n.pt")

    onnx_det_path = Path("models/detector_yolo26s.onnx")
    print(f"Exporting detector ({pt_det_path}) -> {onnx_det_path}...")
    export_yolo_to_onnx(pt_det_path, onnx_det_path, imgsz=(480, 640))

    onnx_cls_path = export_timm_to_onnx("models/defect_cls_timm.pt", "models/defect_cls_timm.onnx")
    if onnx_cls_path:
        print(f"Exported crop classifier -> {onnx_cls_path}")

    frames = load_benchmark_frames(num_frames=200)
    print(f"Loaded {len(frames)} frames ({frames[0].shape[1]}x{frames[0].shape[0]}) for benchmarking.")

    pt_pipe = VisionGuardPipeline(
        detector_weights=str(pt_det_path),
        use_segmenter=False,
        use_tracker=True,
        use_onnx=False,
    )
    pt_res = benchmark_pipeline(pt_pipe, frames)

    onnx_pipe = VisionGuardPipeline(
        use_segmenter=False,
        use_tracker=True,
        use_onnx=True,
        onnx_detector_path=str(onnx_det_path),
        onnx_classifier_path=str(onnx_cls_path) if onnx_cls_path else "models/defect_cls_timm.onnx",
        onnx_device="cpu",
    )
    onnx_res = benchmark_pipeline(onnx_pipe, frames)

    speedup = pt_res["mean_e2e_ms"] / max(onnx_res["mean_e2e_ms"], 1e-6)
    c_pt, c_ox, max_px_diff, max_conf_diff = compute_parity_drift(
        pt_res["sample_dets"], onnx_res["sample_dets"]
    )

    det_pt_mb = pt_det_path.stat().st_size / (1024 * 1024) if pt_det_path.exists() else 0.0
    det_ox_mb = onnx_det_path.stat().st_size / (1024 * 1024)

    report = f"""# VisionGuard QC — Checkpoint 7 Latency & Parity Benchmark

- **Host CPU:** {platform.processor() or platform.machine()}
- **PyTorch Version:** {torch.__version__} (CUDA available: {torch.cuda.is_available()})
- **ONNX Runtime Version:** {ort.__version__} (Providers: {", ".join(ort.get_available_providers())})
- **Benchmark Workload:** 200 frames (after 20 warmup frames) at {frames[0].shape[1]}x{frames[0].shape[0]}

## 1. End-to-End Pipeline Comparison (PyTorch `.pt` vs. ONNX Runtime `.onnx`)

| Metric | PyTorch (`.pt`) | ONNX Runtime (`.onnx` FP32) | Delta / Speedup |
| :--- | :---: | :---: | :---: |
| **Detector Artifact Size** | {det_pt_mb:.2f} MB | {det_ox_mb:.2f} MB | {det_ox_mb - det_pt_mb:+.2f} MB |
| **Mean End-to-End Latency** | {pt_res["mean_e2e_ms"]:.2f} ms | {onnx_res["mean_e2e_ms"]:.2f} ms | **{speedup:.2f}x faster** |
| **P95 End-to-End Latency** | {pt_res["p95_e2e_ms"]:.2f} ms | {onnx_res["p95_e2e_ms"]:.2f} ms | {onnx_res["p95_e2e_ms"] - pt_res["p95_e2e_ms"]:+.2f} ms |
| **Throughput (FPS)** | {pt_res["fps"]:.1f} FPS | {onnx_res["fps"]:.1f} FPS | **{onnx_res["fps"] - pt_res["fps"]:+.1f} FPS** |

## 2. Per-Stage Latency Breakdown (Mean ms / frame)

| Pipeline Stage | PyTorch (`.pt`) | ONNX Runtime (`.onnx`) | Notes |
| :--- | :---: | :---: | :--- |
| **Stage 1: Classical CV (`s1_classical`)** | {pt_res["stages"]["s1_classical"]:.2f} ms | {onnx_res["stages"]["s1_classical"]:.2f} ms | Bilateral filter + HSV/Canny + contours |
| **Stage 3: Detector Total (`s3_detector`)** | {pt_res["stages"]["s3_detector"]:.2f} ms | {onnx_res["stages"]["s3_detector"]:.2f} ms | Full detection stage |
| ↳ *Preprocess (Letterbox + Normalize)* | — | {onnx_res["stages"]["s3_preprocess"]:.2f} ms | CPU `cv2.resize` + HWC→CHW |
| ↳ *Neural Forward Pass (`session.run`)* | — | {onnx_res["stages"]["s3_forward"]:.2f} ms | Static ONNX graph execution |
| ↳ *Postprocess (Unscale + Filter)* | — | {onnx_res["stages"]["s3_postprocess"]:.2f} ms | NMS-free `(1, 300, 6)` decoding |
| **Stage 2: Crop Classifier (`s2_crop_cls`)** | {pt_res["stages"]["s2_crop_cls"]:.2f} ms | {onnx_res["stages"]["s2_crop_cls"]:.2f} ms | `timm` defect subtype triage |
| **Stage 5: ByteTrack + LineZone (`s5_tracker`)** | {pt_res["stages"]["s5_tracker"]:.2f} ms | {onnx_res["stages"]["s5_tracker"]:.2f} ms | Kalman filter + Hungarian matching |

## 3. Prediction Parity & Numerical Drift Check

- **Detections on Reference Frame:** PyTorch = `{c_pt}` | ONNX = `{c_ox}`
- **Max Bounding-Box Coordinate Drift:** `{max_px_diff:.4f} px`
- **Max Confidence Score Drift:** `{max_conf_diff:.6f}`
"""

    report_path = Path("reports/benchmarks.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved benchmark report -> {report_path}")


if __name__ == "__main__":
    main()
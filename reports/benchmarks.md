# VisionGuard QC — Checkpoint 7 Latency & Parity Benchmark

- **Host CPU:** AMD64 Family 21 Model 48 Stepping 1, AuthenticAMD
- **PyTorch Version:** 2.15.0+cpu (CUDA available: False)
- **ONNX Runtime Version:** 1.32.0 (Providers: AzureExecutionProvider, CPUExecutionProvider)
- **Benchmark Workload:** 200 frames (after 20 warmup frames) at 640x480

## 1. End-to-End Pipeline Comparison (PyTorch `.pt` vs. ONNX Runtime `.onnx`)

| Metric | PyTorch (`.pt`) | ONNX Runtime (`.onnx` FP32) | Delta / Speedup |
| :--- | :---: | :---: | :---: |
| **Detector Artifact Size** | 19.36 MB | 36.36 MB | +17.01 MB |
| **Mean End-to-End Latency** | 1853.38 ms | 1463.37 ms | **1.27x faster** |
| **P95 End-to-End Latency** | 2626.36 ms | 1892.30 ms | -734.06 ms |
| **Throughput (FPS)** | 0.5 FPS | 0.7 FPS | **+0.1 FPS** |

## 2. Per-Stage Latency Breakdown (Mean ms / frame)

| Pipeline Stage | PyTorch (`.pt`) | ONNX Runtime (`.onnx`) | Notes |
| :--- | :---: | :---: | :--- |
| **Stage 1: Classical CV (`s1_classical`)** | 51.34 ms | 103.73 ms | Bilateral filter + HSV/Canny + contours |
| **Stage 3: Detector Total (`s3_detector`)** | 1664.66 ms | 1237.83 ms | Full detection stage |
| ↳ *Preprocess (Letterbox + Normalize)* | — | 23.82 ms | CPU `cv2.resize` + HWC→CHW |
| ↳ *Neural Forward Pass (`session.run`)* | — | 1212.92 ms | Static ONNX graph execution |
| ↳ *Postprocess (Unscale + Filter)* | — | 1.09 ms | NMS-free `(1, 300, 6)` decoding |
| **Stage 2: Crop Classifier (`s2_crop_cls`)** | 126.63 ms | 106.65 ms | `timm` defect subtype triage |
| **Stage 5: ByteTrack + LineZone (`s5_tracker`)** | 6.71 ms | 11.34 ms | Kalman filter + Hungarian matching |

## 3. Prediction Parity & Numerical Drift Check

- **Detections on Reference Frame:** PyTorch = `6` | ONNX = `6`
- **Max Bounding-Box Coordinate Drift:** `315.3793 px`
- **Max Confidence Score Drift:** `0.245027`

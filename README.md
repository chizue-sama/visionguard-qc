# VisionGuard QC (`v1.0`) — Automated Visual Quality Inspection & Line Analytics

**VisionGuard QC** is a modular, end-to-end computer vision inspection system built across a 9-checkpoint engineering sprint. A single typed `FramePacket` dataclass flows through classical OpenCV pre-processing, custom-trained YOLO26 object/defect detection, SAM 2.1 pixel-area severity scoring, `timm` defect subtype classification, and ByteTrack multi-object line analytics—served via both a **FastAPI** telemetry service and a **Streamlit** operator console.

---

## 1. End-to-End System Architecture

```text
Raw Frame (BGR np.ndarray)
   │
   ▼
[Stage 1: s1_classical_cv.py]   ──► Bilateral denoising, HSV/Canny masks, perspective warp
   │
   ▼
[Stage 3: s3_detector.py]       ──► Fine-tuned YOLO26s (or s6_onnx_runtime.py ONNX graph)
   │
   ├──► [Stage 4: s4_segmenter.py]        ──► SAM 2.1 pixel masks & mask_area_ratio severity
   ├──► [Stage 2: s2_crop_classifier.py]  ──► Fine-tuned MobileNetV3/timm subtype triage
   ▼
[Stage 5: s5_tracker.py]        ──► ByteTrack persistent #IDs, dwell/speed & LineZone counts
   │
   ├──► [app/api.py]            ──► FastAPI REST JSON telemetry (/inspect/image, /inspect/video)
   └──► [app/dashboard.py]      ──► Streamlit live operator UI + CSV/JSON report export
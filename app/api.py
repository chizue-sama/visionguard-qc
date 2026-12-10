from __future__ import annotations
import base64
import tempfile
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from src.pipeline import VisionGuardPipeline
from src.schema import FramePacket

app = FastAPI(
    title="VisionGuard QC API",
    description="Automated Visual Quality Inspection & Line Analytics Service (v0.8)",
    version="0.8.0",
)


class DetectionOut(BaseModel):
    bbox: list[float]
    label: str
    confidence: float
    track_id: int | None = None
    defect_subtype: str | None = None
    severity: str | None = None
    mask_area_ratio: float | None = None
    dwell_seconds: float | None = None
    speed_px_s: float | None = None


class ImageInspectionResponse(BaseModel):
    frame_id: int
    backend: str
    detection_count: int
    defect_count: int
    detections: list[DetectionOut]
    line_counts: dict[str, int]
    latency_ms: dict[str, float]
    total_latency_ms: float
    annotated_image_b64: str | None = None


class VideoInspectionResponse(BaseModel):
    filename: str
    backend: str
    frames_processed: int
    mean_latency_ms: float
    effective_fps: float
    line_counts: dict[str, int]
    severity_totals: dict[str, int]
    crossing_events: list[dict]


@lru_cache(maxsize=8)
def get_cached_pipeline(
    use_onnx: bool,
    use_segmenter: bool,
    use_tracker: bool,
    conf_threshold: float,
) -> VisionGuardPipeline:
    onnx_det = Path("models/detector_yolo26s.onnx")
    if use_onnx and not onnx_det.exists():
        raise HTTPException(
            status_code=400,
            detail="ONNX detector not found at models/detector_yolo26s.onnx. Run run_day7_benchmark.py first.",
        )
    return VisionGuardPipeline(
        conf_threshold=conf_threshold,
        use_segmenter=use_segmenter,
        use_tracker=use_tracker,
        use_onnx=use_onnx,
        onnx_detector_path=str(onnx_det),
        onnx_classifier_path="models/defect_cls_timm.onnx",
        onnx_device="cpu",
    )


def _serialize_packet(
    packet: FramePacket,
    backend: str,
    annotated_frame: np.ndarray | None = None,
) -> ImageInspectionResponse:
    dets_out: list[DetectionOut] = []
    defect_count = 0

    for d in packet.detections:
        is_defect = (
            "defect" in d.label.lower()
            or (d.defect_subtype is not None and d.defect_subtype.lower() != "ok")
            or (d.severity is not None and d.severity.lower() not in {"ok", "none"})
        )
        if is_defect:
            defect_count += 1

        dets_out.append(
            DetectionOut(
                bbox=[round(float(v), 2) for v in d.bbox],
                label=d.label,
                confidence=round(float(d.confidence), 4),
                track_id=d.track_id,
                defect_subtype=d.defect_subtype,
                severity=d.severity,
                mask_area_ratio=round(float(d.mask_area_ratio), 5) if d.mask_area_ratio is not None else None,
                dwell_seconds=round(float(d.dwell_seconds), 2) if d.dwell_seconds is not None else None,
                speed_px_s=round(float(d.speed_px_s), 1) if d.speed_px_s is not None else None,
            )
        )

    b64_str: str | None = None
    if annotated_frame is not None:
        ok, buf = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            b64_str = base64.b64encode(buf.tobytes()).decode("ascii")

    latencies = {k: round(float(v), 2) for k, v in packet.latency_ms.items()}
    total_ms = round(
        latencies.get("s1_classical", 0.0)
        + latencies.get("s3_detector", 0.0)
        + latencies.get("s4_segmenter", 0.0)
        + latencies.get("s2_crop_cls", 0.0)
        + latencies.get("s5_tracker", 0.0),
        2,
    )

    return ImageInspectionResponse(
        frame_id=packet.frame_id,
        backend=backend,
        detection_count=len(dets_out),
        defect_count=defect_count,
        detections=dets_out,
        line_counts=packet.line_counts,
        latency_ms=latencies,
        total_latency_ms=total_ms,
        annotated_image_b64=b64_str,
    )


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "artifacts": {
            "custom_pt_detector": Path("models/detector_yolo26s.pt").exists(),
            "onnx_detector": Path("models/detector_yolo26s.onnx").exists(),
            "timm_pt_classifier": Path("models/defect_cls_timm.pt").exists(),
            "timm_onnx_classifier": Path("models/defect_cls_timm.onnx").exists(),
        },
    }


@app.post("/inspect/image", response_model=ImageInspectionResponse)
async def inspect_image(
    file: UploadFile = File(...),
    use_onnx: bool = Query(default=True, description="Use ONNX Runtime instead of PyTorch"),
    use_segmenter: bool = Query(default=False, description="Run SAM pixel mask severity stage"),
    conf_threshold: float = Query(default=0.25, ge=0.05, le=0.95),
    include_annotated_b64: bool = Query(default=False, description="Return base64 JPEG overlay"),
) -> ImageInspectionResponse:
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded file as an image.")

    pipeline = get_cached_pipeline(
        use_onnx=use_onnx,
        use_segmenter=use_segmenter,
        use_tracker=False,
        conf_threshold=round(conf_threshold, 2),
    )
    packet, views = pipeline.run(frame)
    vis = views.get("masks", views.get("calibrated", frame)) if include_annotated_b64 else None
    return _serialize_packet(packet, backend="onnx" if use_onnx else "pytorch", annotated_frame=vis)


@app.post("/inspect/video", response_model=VideoInspectionResponse)
async def inspect_video(
    file: UploadFile = File(...),
    use_onnx: bool = Query(default=True),
    conf_threshold: float = Query(default=0.25, ge=0.05, le=0.95),
    max_frames: int = Query(default=150, ge=1, le=1000),
    frame_stride: int = Query(default=1, ge=1, le=10),
) -> VideoInspectionResponse:
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video stream.")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        pipeline = VisionGuardPipeline(
            conf_threshold=conf_threshold,
            use_segmenter=False,
            use_tracker=True,
            use_onnx=use_onnx,
            stream_fps=src_fps / frame_stride,
        )

        frame_latencies: list[float] = []
        severity_totals: dict[str, int] = {}
        final_counts = {"in": 0, "out": 0}
        raw_idx = 0

        while len(frame_latencies) < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            raw_idx += 1
            if (raw_idx - 1) % frame_stride != 0:
                continue

            packet, _ = pipeline.run(frame)
            final_counts = packet.line_counts
            step_ms = sum(
                packet.latency_ms.get(k, 0.0)
                for k in ("s1_classical", "s3_detector", "s2_crop_cls", "s5_tracker")
            )
            frame_latencies.append(step_ms)

            for d in packet.detections:
                sev = (d.severity or d.defect_subtype or "detected").lower()
                severity_totals[sev] = severity_totals.get(sev, 0) + 1

        cap.release()
        mean_ms = float(np.mean(frame_latencies)) if frame_latencies else 0.0
        events = pipeline.s5_tracker.crossing_events if pipeline.s5_tracker is not None else []

        return VideoInspectionResponse(
            filename=file.filename or "uploaded_video",
            backend="onnx" if use_onnx else "pytorch",
            frames_processed=len(frame_latencies),
            mean_latency_ms=round(mean_ms, 2),
            effective_fps=round(1000.0 / max(mean_ms, 1e-6), 2),
            line_counts=final_counts,
            severity_totals=severity_totals,
            crossing_events=events,
        )
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
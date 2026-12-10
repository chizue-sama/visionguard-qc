from __future__ import annotations
import csv
import io
import json
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import VisionGuardPipeline
from src.schema import FramePacket

st.set_page_config(page_title="VisionGuard QC — Operator Console", layout="wide")


def make_synthetic_plate() -> np.ndarray:
    h, w = 480, 640
    grad = np.linspace(95, 210, w, dtype=np.uint8)
    plate = np.tile(grad, (h, 1))
    frame = cv2.merge([plate, plate, plate])
    cv2.line(frame, (110, 120), (310, 260), (45, 45, 45), 3)
    cv2.circle(frame, (460, 170), 36, (50, 50, 75), -1)
    cv2.rectangle(frame, (200, 320), (360, 400), (40, 95, 165), -1)
    return frame


@st.cache_resource
def load_image_pipeline(
    use_onnx: bool,
    use_segmenter: bool,
    conf_threshold: float,
) -> VisionGuardPipeline:
    return VisionGuardPipeline(
        conf_threshold=conf_threshold,
        use_segmenter=use_segmenter,
        use_tracker=False,
        use_onnx=use_onnx,
        onnx_detector_path="models/detector_yolo26s.onnx",
        onnx_classifier_path="models/defect_cls_timm.onnx",
        onnx_device="cpu",
    )


def draw_inspection_overlay(frame: np.ndarray, packet: FramePacket, views: dict[str, np.ndarray]) -> np.ndarray:
    if "tracked" in views:
        return views["tracked"]

    vis = views["masks"].copy() if "masks" in views else frame.copy()
    for d in packet.detections:
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        sev = (d.severity or "ok").lower()
        color = (0, 0, 255) if sev == "critical" else (0, 165, 255) if sev in {"moderate", "minor"} else (0, 220, 120)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        parts = [f"{d.label} {d.confidence:.0%}"]
        if d.defect_subtype:
            parts.append(f"[{d.defect_subtype}]")
        if d.mask_area_ratio is not None:
            parts.append(f"area:{d.mask_area_ratio:.1%}")
        cv2.putText(
            vis,
            " ".join(parts),
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def detections_to_df(packet: FramePacket) -> pd.DataFrame:
    rows = []
    for d in packet.detections:
        rows.append(
            {
                "Track ID": d.track_id if d.track_id is not None else "—",
                "Label": d.label,
                "Subtype": d.defect_subtype or "—",
                "Severity": d.severity or "ok",
                "Confidence": round(float(d.confidence), 3),
                "Mask Area %": round(float(d.mask_area_ratio) * 100, 2) if d.mask_area_ratio is not None else None,
                "Dwell (s)": round(float(d.dwell_seconds), 2) if d.dwell_seconds is not None else None,
                "Speed (px/s)": round(float(d.speed_px_s), 1) if d.speed_px_s is not None else None,
                "BBox [x1,y1,x2,y2]": [round(float(v), 1) for v in d.bbox],
            }
        )
    return pd.DataFrame(rows)


def stage_latency_df(packet: FramePacket) -> pd.DataFrame:
    keys = ["s1_classical", "s3_detector", "s4_segmenter", "s2_crop_cls", "s5_tracker"]
    data = [{"Stage": k, "Latency (ms)": round(float(packet.latency_ms[k]), 2)} for k in keys if k in packet.latency_ms]
    return pd.DataFrame(data)


def main() -> None:
    st.title("VisionGuard QC — Automated Visual Inspection & Line Analytics")
    st.caption("Checkpoint 8 (v0.8) | Modular CV Pipeline: Classical OpenCV → YOLO26 → SAM → timm → ByteTrack")

    onnx_ready = Path("models/detector_yolo26s.onnx").exists()

    with st.sidebar:
        st.header("Pipeline Controls")
        source_mode = st.radio(
            "Input Source",
            ["Upload Image", "Sample / Uploaded Video", "Synthetic Test Plate"],
            index=0,
        )

        backend_choice = st.radio(
            "Inference Runtime",
            ["ONNX Runtime (.onnx)", "PyTorch (.pt)"],
            index=0 if onnx_ready else 1,
            disabled=not onnx_ready,
            help="Run run_day7_benchmark.py first if ONNX option is disabled.",
        )
        use_onnx = onnx_ready and backend_choice.startswith("ONNX")

        conf_threshold = st.slider("Detector Confidence", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
        use_segmenter = st.checkbox(
            "Enable SAM Pixel Severity (s4)",
            value=False,
            help="Adds pixel mask area ratios (~1–3s/frame on CPU).",
        )
        show_classical = st.checkbox("Show Classical CV Calibration View (s1)", value=False)

        if source_mode == "Sample / Uploaded Video":
            frame_stride = st.slider("Video Frame Stride", min_value=1, max_value=5, value=2)
            max_video_frames = st.slider("Max Frames to Process", min_value=20, max_value=300, value=90, step=10)

    if source_mode in {"Upload Image", "Synthetic Test Plate"}:
        frame: np.ndarray | None = None
        if source_mode == "Upload Image":
            uploaded = st.file_uploader("Upload inspection image (.jpg, .png)", type=["jpg", "jpeg", "png", "bmp"])
            if uploaded is not None:
                buf = np.frombuffer(uploaded.read(), dtype=np.uint8)
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            else:
                st.info("Upload an image above, or switch Input Source to 'Synthetic Test Plate' or 'Sample / Uploaded Video'.")
                return
        else:
            frame = make_synthetic_plate()

        pipeline = load_image_pipeline(use_onnx=use_onnx, use_segmenter=use_segmenter, conf_threshold=conf_threshold)
        t0 = time.perf_counter()
        packet, views = pipeline.run(frame)
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        vis = draw_inspection_overlay(frame, packet, views)

        defect_cnt = sum(
            1
            for d in packet.detections
            if "defect" in d.label.lower() or (d.defect_subtype and d.defect_subtype.lower() != "ok")
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detections", len(packet.detections))
        m2.metric("Defect Alerts", defect_cnt)
        m3.metric("End-to-End Latency", f"{e2e_ms:.1f} ms")
        m4.metric("Throughput", f"{1000.0 / max(e2e_ms, 1e-6):.1f} FPS")

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Raw Input")
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col_right:
            st.subheader(f"VisionGuard Output ({'ONNX' if use_onnx else 'PyTorch'})")
            st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)

        if show_classical and "calibrated" in views:
            with st.expander("Stage 1: Classical CV Calibrated & Edge Mask Views", expanded=True):
                c1, c2 = st.columns(2)
                c1.image(cv2.cvtColor(views["calibrated"], cv2.COLOR_BGR2RGB), caption="Calibrated Frame", use_container_width=True)
                if "mask" in views:
                    c2.image(views["mask"], caption="Edges + Adaptive Morph Mask", use_container_width=True)

        tab_det, tab_lat, tab_json = st.tabs(["Detections Table", "Stage Latency Breakdown", "Raw JSON Payload"])
        with tab_det:
            df = detections_to_df(packet)
            if df.empty:
                st.write("No objects detected above the current confidence threshold.")
            else:
                st.dataframe(df, use_container_width=True, hide_index=True)
        with tab_lat:
            lat_df = stage_latency_df(packet)
            if not lat_df.empty:
                st.bar_chart(lat_df.set_index("Stage"))
        with tab_json:
            payload = {
                "frame_id": packet.frame_id,
                "backend": "onnx" if use_onnx else "pytorch",
                "latency_ms": {k: round(v, 2) for k, v in packet.latency_ms.items()},
                "detections": [
                    {
                        "bbox": [round(v, 2) for v in d.bbox],
                        "label": d.label,
                        "confidence": round(d.confidence, 4),
                        "defect_subtype": d.defect_subtype,
                        "severity": d.severity,
                        "mask_area_ratio": d.mask_area_ratio,
                    }
                    for d in packet.detections
                ],
            }
            json_str = json.dumps(payload, indent=2)
            st.download_button("Download Frame JSON", data=json_str, file_name="visionguard_frame.json", mime="application/json")
            st.code(json_str, language="json")

    else:
        uploaded_vid = st.file_uploader("Upload inspection video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        default_sim = Path("data/raw/day06_conveyor_sim.mp4")

        video_path: Path | None = None
        cleanup_temp = False

        if uploaded_vid is not None:
            suffix = Path(uploaded_vid.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_vid.read())
                video_path = Path(tmp.name)
            cleanup_temp = True
        elif default_sim.exists():
            video_path = default_sim
            st.caption(f"Using local sample video: `{default_sim}`")
        else:
            st.warning("Upload a video file or place a clip at `data/raw/day06_conveyor_sim.mp4`.")
            return

        if st.button("Run Live Line Analytics", type="primary"):
            cap = cv2.VideoCapture(str(video_path))
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            pipeline = VisionGuardPipeline(
                conf_threshold=conf_threshold,
                use_segmenter=use_segmenter,
                use_tracker=True,
                use_onnx=use_onnx,
                stream_fps=src_fps / frame_stride,
            )

            kpi_slot = st.empty()
            col_l, col_r = st.columns(2)
            raw_slot = col_l.empty()
            out_slot = col_r.empty()
            progress = st.progress(0)

            processed = 0
            raw_idx = 0
            lat_history: list[float] = []
            last_packet: FramePacket | None = None

            try:
                while processed < max_video_frames:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    raw_idx += 1
                    if (raw_idx - 1) % frame_stride != 0:
                        continue

                    t0 = time.perf_counter()
                    packet, views = pipeline.run(frame)
                    e2e_ms = (time.perf_counter() - t0) * 1000.0
                    lat_history.append(e2e_ms)
                    last_packet = packet
                    processed += 1

                    vis = draw_inspection_overlay(frame, packet, views)
                    mean_ms = float(np.mean(lat_history))

                    with kpi_slot.container():
                        k1, k2, k3, k4 = st.columns(4)
                        k1.metric("Active Tracks", len(packet.detections))
                        k2.metric("Gate Passed (IN)", packet.line_counts.get("in", 0))
                        k3.metric("Mean Latency", f"{mean_ms:.1f} ms")
                        k4.metric("Effective FPS", f"{1000.0 / max(mean_ms, 1e-6):.1f} FPS")

                    raw_slot.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"Raw Frame #{packet.frame_id}", use_container_width=True)
                    out_slot.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Tracked + LineZone Output", use_container_width=True)
                    progress.progress(min(1.0, processed / max_video_frames))
            finally:
                cap.release()
                if cleanup_temp and video_path.exists():
                    video_path.unlink(missing_ok=True)

            st.success(f"Completed {processed} frames ({'ONNX Runtime' if use_onnx else 'PyTorch'}).")
            events = pipeline.s5_tracker.crossing_events if pipeline.s5_tracker is not None else []
            if events:
                ev_df = pd.DataFrame(events)
                st.subheader("Deduplicated Line-Crossing Telemetry Log")
                st.dataframe(ev_df, use_container_width=True, hide_index=True)

                csv_buf = io.StringIO()
                writer = csv.DictWriter(csv_buf, fieldnames=list(events[0].keys()))
                writer.writeheader()
                writer.writerows(events)
                st.download_button(
                    "Download Crossing Events CSV",
                    data=csv_buf.getvalue(),
                    file_name="visionguard_line_events.csv",
                    mime="text/csv",
                )
            elif last_packet is not None:
                st.info("No object centers crossed the virtual LineZone gate during this clip.")


if __name__ == "__main__":
    main()
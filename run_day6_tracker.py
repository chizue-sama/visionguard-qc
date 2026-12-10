from __future__ import annotations
import csv
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from src.pipeline import VisionGuardPipeline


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


def generate_synthetic_conveyor_video(out_path: Path, num_frames: int = 180, fps: float = 30.0) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 800, 480
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    items = [
        (-90, 110, 75, 55, 4.5, False),
        (-240, 250, 42, 42, 4.5, True),
        (-410, 140, 80, 60, 4.5, False),
        (-560, 300, 48, 48, 4.5, True),
    ]

    for f_idx in range(num_frames):
        grad = np.linspace(115, 195, w, dtype=np.uint8)
        belt = np.tile(grad, (h, 1))
        frame = cv2.merge([belt, belt, belt])

        for sx, y, iw, ih, spd, is_defect in items:
            x = int(sx + f_idx * spd)
            if x + iw < 0 or x > w:
                continue
            if is_defect:
                cv2.circle(frame, (x + iw // 2, y + ih // 2), iw // 2, (35, 40, 190), -1)
            else:
                cv2.rectangle(frame, (x, y), (x + iw, y + ih), (45, 55, 65), -1)

        cv2.rectangle(frame, (330, 0), (365, h), (95, 95, 100), -1)
        writer.write(frame)

    writer.release()
    print(f"Generated synthetic conveyor stream -> {out_path}")
    return out_path


def export_telemetry_csv(csv_path: Path, events: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_s",
        "frame_id",
        "track_id",
        "direction",
        "label",
        "defect_subtype",
        "severity",
        "confidence",
        "dwell_seconds",
        "speed_px_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(events)
    print(f"Exported {len(events)} line-crossing events -> {csv_path}")


def main() -> None:
    source_arg = sys.argv[1] if len(sys.argv) > 1 else None
    weights = sys.argv[2] if len(sys.argv) > 2 else None

    is_file = False
    if source_arg:
        cap = cv2.VideoCapture(source_arg)
        is_file = True
    else:
        cap = open_working_camera()
        if cap is None:
            sim_path = generate_synthetic_conveyor_video(Path("data/raw/day06_conveyor_sim.mp4"))
            cap = cv2.VideoCapture(str(sim_path))
            is_file = True

    if cap is None or not cap.isOpened():
        raise RuntimeError("Could not open video stream.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 30.0

    pipeline = VisionGuardPipeline(
        detector_weights=weights,
        conf_threshold=0.35,
        use_segmenter=False,
        use_tracker=True,
        stream_fps=src_fps,
    )

    out_video_path = Path("reports/day06_tracked_demo.mp4")
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None

    print("Running ByteTrack + LineZone stream | Press 'q' to stop and export CSV telemetry.")
    while True:
        t_start = time.perf_counter()
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        packet, views = pipeline.run(frame)
        vis = views.get("tracked", frame)

        fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
        det_ms = packet.latency_ms.get("s3_detector", 0.0)
        trk_ms = packet.latency_ms.get("s5_tracker", 0.0)
        in_cnt = packet.line_counts.get("in", 0)
        out_cnt = packet.line_counts.get("out", 0)

        hud = (
            f"FPS: {fps:.1f} | YOLO: {det_ms:.1f}ms | ByteTrack: {trk_ms:.2f}ms | "
            f"Active IDs: {len(packet.detections)} | Gate IN: {in_cnt} OUT: {out_cnt}"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (20, 20, 20), -1)
        cv2.putText(vis, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 2, cv2.LINE_AA)

        if writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(
                str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h)
            )
        writer.write(vis)

        try:
            cv2.imshow("VisionGuard QC - Checkpoint 6 (ByteTrack + LineZone)", vis)
            if cv2.waitKey(1 if is_file else 1) & 0xFF == ord("q"):
                break
        except cv2.error:
            pass

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved tracked video -> {out_video_path}")
    cv2.destroyAllWindows()

    events = pipeline.s5_tracker.crossing_events if pipeline.s5_tracker else []
    export_telemetry_csv(Path("reports/day06_telemetry.csv"), events)


if __name__ == "__main__":
    main()
from __future__ import annotations
import sys
import cv2
from run_day1_inspector import create_synthetic_sample
from src.pipeline import VisionGuardPipeline

COLORS = {
    "ok": (0, 220, 0),
    "scratch": (0, 165, 255),
    "dent": (255, 180, 0),
    "stain": (60, 60, 255),
}


def main() -> None:
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    frame = cv2.imread(image_path) if image_path else create_synthetic_sample()
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    pipeline = VisionGuardPipeline()
    packet, _ = pipeline.run(frame)

    vis = frame.copy()
    for det in packet.detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        subtype = det.defect_subtype or det.label
        color = COLORS.get(subtype, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"{subtype} ({det.confidence:.0%})",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    timing_str = " | ".join(f"{k}: {v:.1f}ms" for k, v in packet.latency_ms.items())
    cv2.putText(vis, timing_str, (12, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 220), 2)

    out_path = "reports/day02_pipeline_demo.png"
    cv2.imwrite(out_path, vis)
    print(f"Detections: {len(packet.detections)} | {timing_str} -> Saved {out_path}")

    cv2.imshow("VisionGuard QC - Checkpoint 2 (Stage 1 + Stage 2)", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
from __future__ import annotations
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from src.pipeline import VisionGuardPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_TO_ID = {"mounted_part": 0, "surface_defect": 1}


def render_mask_overlay(frame: np.ndarray, packet, masks: np.ndarray | None) -> np.ndarray:
    vis = frame.copy()
    if not packet.detections:
        return vis

    xyxy = np.array([d.bbox for d in packet.detections], dtype=np.float32)
    confs = np.array([d.confidence for d in packet.detections], dtype=np.float32)
    class_ids = np.array([CLASS_TO_ID.get(d.label, 0) for d in packet.detections], dtype=int)

    sv_dets = sv.Detections(
        xyxy=xyxy,
        confidence=confs,
        class_id=class_ids,
        mask=masks if masks is not None and len(masks) == len(packet.detections) else None,
    )

    if sv_dets.mask is not None:
        vis = sv.MaskAnnotator(opacity=0.45).annotate(scene=vis, detections=sv_dets)
        vis = sv.PolygonAnnotator(thickness=2).annotate(scene=vis, detections=sv_dets)
    else:
        vis = sv.BoxAnnotator(thickness=2).annotate(scene=vis, detections=sv_dets)

    labels = []
    for d in packet.detections:
        pct = f"{(d.mask_area_ratio or 0.0) * 100:.2f}%"
        sev = (d.severity or "ok").upper()
        labels.append(f"{d.label} | Area:{pct} [{sev}]")

    vis = sv.LabelAnnotator(text_scale=0.45, text_thickness=1, text_padding=3).annotate(
        scene=vis, detections=sv_dets, labels=labels
    )
    return vis


def export_yolo_polygon_label(label_path: Path, detections: list) -> int:
    lines: list[str] = []
    for det in detections:
        if not det.polygon_xyn or len(det.polygon_xyn) < 3:
            continue
        cls_id = CLASS_TO_ID.get(det.label, 0)
        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in det.polygon_xyn)
        lines.append(f"{cls_id} {coords}")

    label_path.write_text("\n".join(lines), encoding="utf-8")
    return len(lines)


def main() -> None:
    input_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/dataset/test/images")
    backend = sys.argv[2] if len(sys.argv) > 2 else "sam2"
    seg_weights = "sam3.pt" if backend == "sam3" else "sam2.1_t.pt"

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    image_paths = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])[:30]
    if not image_paths:
        raise RuntimeError(f"No images found inside {input_dir}")

    out_img_dir = Path("data/auto_labeled/images")
    out_lbl_dir = Path("data/auto_labeled/labels")
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    pipeline = VisionGuardPipeline(
        conf_threshold=0.40,
        seg_weights=seg_weights,
        seg_backend=backend,
    )

    gallery_panels: list[np.ndarray] = []
    total_polygons = 0

    print(f"Auto-labeling {len(image_paths)} images using backend='{backend}' ({seg_weights})...")
    for idx, img_path in enumerate(image_paths):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        packet, views = pipeline.run(frame)
        masks = views.get("masks")

        shutil.copy2(img_path, out_img_dir / img_path.name)
        poly_count = export_yolo_polygon_label(out_lbl_dir / f"{img_path.stem}.txt", packet.detections)
        total_polygons += poly_count

        if idx < 4:
            overlay = render_mask_overlay(frame, packet, masks)
            seg_ms = packet.latency_ms.get("s4_segmenter", 0.0)
            banner = f"{img_path.name} | Masks:{poly_count} | Seg:{seg_ms:.0f}ms"
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 28), (20, 20, 20), -1)
            cv2.putText(overlay, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 2, cv2.LINE_AA)
            gallery_panels.append(cv2.resize(overlay, (640, 480)))

        if idx == 0:
            for d in packet.detections:
                print(
                    f"  [Sample 0] {d.label:14s} | conf={d.confidence:.2f} | "
                    f"mask_area={(d.mask_area_ratio or 0.0)*100:.2f}% | severity={d.severity}"
                )

    yaml_path = Path("data/auto_labeled/data.yaml")
    yaml_path.write_text(
        f"path: {Path('data/auto_labeled').resolve().as_posix()}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        "  0: mounted_part\n"
        "  1: surface_defect\n",
        encoding="utf-8",
    )

    if len(gallery_panels) >= 4:
        top = np.hstack([gallery_panels[0], gallery_panels[1]])
        bottom = np.hstack([gallery_panels[2], gallery_panels[3]])
        gallery = np.vstack([top, bottom])
        out_gallery = Path("reports/day05_mask_gallery.png")
        cv2.imwrite(str(out_gallery), gallery)
        print(f"Saved 2x2 mask severity gallery -> {out_gallery}")

        try:
            cv2.imshow("VisionGuard QC - Day 5 Pixel Severity Gallery", gallery)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    print(f"Exported {total_polygons} polygon masks across {len(image_paths)} images -> data/auto_labeled/")


if __name__ == "__main__":
    main()
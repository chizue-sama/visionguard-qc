from __future__ import annotations
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO


def ensure_domain_dataset(dataset_dir: Path) -> Path:
    yaml_path = dataset_dir / "data.yaml"
    if yaml_path.exists():
        return yaml_path

    print("No data/dataset/data.yaml found. Generating 300-image industrial inspection dataset...")
    rng = np.random.default_rng(2026)
    splits = {"train": 210, "val": 60, "test": 30}
    img_w, img_h = 640, 480

    for split, num_imgs in splits.items():
        img_out = dataset_dir / split / "images"
        lbl_out = dataset_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for idx in range(num_imgs):
            base = int(rng.integers(95, 195))
            grad = np.clip(np.linspace(base - 20, base + 20, img_w), 35, 235).astype(np.uint8)
            plate = np.tile(grad, (img_h, 1))
            frame = cv2.merge([plate, plate, plate])
            noise = rng.normal(0, 6, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            labels: list[str] = []

            for _ in range(int(rng.integers(2, 5))):
                cx = float(rng.integers(70, img_w - 70))
                cy = float(rng.integers(70, img_h - 70))
                rw = float(rng.integers(28, 68))
                rh = float(rng.integers(18, 42))
                angle = float(rng.uniform(-45, 45))

                rect = ((cx, cy), (rw, rh), angle)
                box_pts = cv2.boxPoints(rect).astype(np.int32)
                cv2.fillPoly(frame, [box_pts], (55, 70, 85))
                cv2.polylines(frame, [box_pts], True, (25, 30, 35), 2)

                x1, y1 = np.clip(box_pts.min(axis=0), [0, 0], [img_w - 1, img_h - 1])
                x2, y2 = np.clip(box_pts.max(axis=0), [0, 0], [img_w - 1, img_h - 1])
                bw, bh = (x2 - x1) / img_w, (y2 - y1) / img_h
                bx, by = ((x1 + x2) / 2.0) / img_w, ((y1 + y2) / 2.0) / img_h
                labels.append(f"0 {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")

            for _ in range(int(rng.integers(1, 4))):
                dx = int(rng.integers(40, img_w - 40))
                dy = int(rng.integers(40, img_h - 40))
                radius = int(rng.integers(8, 18))
                cv2.circle(frame, (dx, dy), radius, (35, 50, 175), -1)

                x1, y1 = max(0, dx - radius), max(0, dy - radius)
                x2, y2 = min(img_w - 1, dx + radius), min(img_h - 1, dy + radius)
                bw, bh = (x2 - x1) / img_w, (y2 - y1) / img_h
                bx, by = ((x1 + x2) / 2.0) / img_w, ((y1 + y2) / 2.0) / img_h
                labels.append(f"1 {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}")

            stem = f"board_{split}_{idx:04d}"
            cv2.imwrite(str(img_out / f"{stem}.jpg"), frame)
            (lbl_out / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")

    yaml_text = (
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: mounted_part\n"
        "  1: surface_defect\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> None:
    dataset_dir = Path("data/dataset")
    data_yaml = ensure_domain_dataset(dataset_dir)

    base_weights = "yolo26s.pt"
    has_gpu = torch.cuda.is_available()
    device = 0 if has_gpu else "cpu"
    epochs = 25 if has_gpu else 10
    batch = 16 if has_gpu else 8

    print(f"Evaluating pretrained {base_weights} baseline on validation set...")
    baseline_model = YOLO(base_weights)
    base_metrics = baseline_model.val(data=str(data_yaml), split="val", imgsz=640, workers=0, verbose=False)
    base_map50 = float(base_metrics.box.map50)
    base_map50_95 = float(base_metrics.box.map)

    print(f"Starting domain fine-tuning on device={device} for {epochs} epochs...")
    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=0,
        mosaic=1.0,
        close_mosaic=min(5, max(1, epochs // 4)),
        degrees=15.0,
        scale=0.35,
        project="runs/detect",
        name="cp4_domain_yolo26s",
        exist_ok=True,
    )

    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    target_weights = Path("models/detector_yolo26s.pt")
    target_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, target_weights)

    tuned_model = YOLO(str(target_weights))
    tuned_metrics = tuned_model.val(data=str(data_yaml), split="val", imgsz=640, workers=0, verbose=False)
    tuned_map50 = float(tuned_metrics.box.map50)
    tuned_map50_95 = float(tuned_metrics.box.map)

    print("\n=== Checkpoint 4 Validation Comparison ===")
    print(f"Pretrained {base_weights} -> mAP50: {base_map50:.4f} | mAP50-95: {base_map50_95:.4f}")
    print(f"Fine-Tuned {target_weights} -> mAP50: {tuned_map50:.4f} | mAP50-95: {tuned_map50_95:.4f}")

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in [
        ("results.png", "day04_training_curves.png"),
        ("confusion_matrix_normalized.png", "day04_val_confusion.png"),
        ("train_batch0.jpg", "day04_mosaic_batch0.jpg"),
    ]:
        src_file = run_dir / src_name
        if src_file.exists():
            shutil.copy2(src_file, reports_dir / dst_name)
            print(f"Exported diagnostic chart -> reports/{dst_name}")


if __name__ == "__main__":
    main()
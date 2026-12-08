from __future__ import annotations
import sys
import cv2
import numpy as np
from src.schema import FramePacket
from src.stages.s1_classical_cv import ClassicalStage


def create_synthetic_sample() -> np.ndarray:
    h, w = 480, 640
    gradient = np.linspace(90, 210, w, dtype=np.uint8)
    plate = np.tile(gradient, (h, 1))
    frame = cv2.merge([plate, plate, plate])

    rng = np.random.default_rng(42)
    noise = rng.normal(0, 8, frame.shape).astype(np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.line(frame, (110, 120), (310, 260), (45, 45, 45), thickness=3)
    cv2.circle(frame, (460, 170), 38, (60, 60, 75), thickness=-1)
    cv2.rectangle(frame, (200, 320), (360, 400), (40, 95, 165), thickness=-1)
    return frame


def build_grid(orig: np.ndarray, hsv_view: np.ndarray, mask: np.ndarray, result: np.ndarray) -> np.ndarray:
    h, w = 300, 400
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    panels = [
        ("1. Raw Input", cv2.resize(orig, (w, h))),
        ("2. HSV Color Space", cv2.resize(hsv_view, (w, h))),
        ("3. Edges + Morph Mask", cv2.resize(mask_bgr, (w, h))),
        ("4. Detected Contour ROIs", cv2.resize(result, (w, h))),
    ]

    labeled = []
    for title, img in panels:
        cv2.rectangle(img, (0, 0), (245, 28), (20, 20, 20), -1)
        cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
        labeled.append(img)

    return np.vstack([np.hstack([labeled[0], labeled[1]]), np.hstack([labeled[2], labeled[3]])])


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    use_synthetic = arg == "--synthetic"
    image_path = arg if (arg and not use_synthetic) else None
    cap = None
    static_frame = None

    if image_path:
        static_frame = cv2.imread(image_path)
        if static_frame is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
    elif not use_synthetic:
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            ret, first_frame = cap.read()
            if not ret or first_frame is None:
                cap.release()
                cap = None
                use_synthetic = True
        else:
            use_synthetic = True

    if use_synthetic:
        print("Webcam unavailable. Running on synthetic surface plate.")
        static_frame = create_synthetic_sample()

    win_name = "VisionGuard QC - Checkpoint 1 Inspector"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    cv2.createTrackbar("Canny Low", win_name, 50, 255, lambda _: None)
    cv2.createTrackbar("Canny High", win_name, 150, 255, lambda _: None)
    cv2.createTrackbar("Min Area", win_name, 250, 5000, lambda _: None)
    cv2.createTrackbar("Morph Kernel", win_name, 3, 15, lambda _: None)
    cv2.createTrackbar("Sat Min (HSV)", win_name, 40, 255, lambda _: None)

    stage = ClassicalStage()
    frame_id = 0
    print("Controls: Drag sliders live | Press 's' to save diagnostic grid | Press 'q' to quit.")

    while True:
        if image_path or use_synthetic:
            frame = static_frame.copy()
        else:
            ret, frame = cap.read()
            if not ret:
                break

        stage.canny_low = cv2.getTrackbarPos("Canny Low", win_name)
        stage.canny_high = cv2.getTrackbarPos("Canny High", win_name)
        stage.min_area = cv2.getTrackbarPos("Min Area", win_name)
        stage.morph_kernel = max(1, cv2.getTrackbarPos("Morph Kernel", win_name))
        stage.sat_min = cv2.getTrackbarPos("Sat Min (HSV)", win_name)

        packet = FramePacket(frame_id=frame_id, raw_frame=frame)
        packet, views = stage.process(packet)
        frame_id += 1

        grid = build_grid(frame, views["hsv"], views["mask"], views["annotated"])
        cv2.imshow(win_name, grid)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out_path = "reports/day01_before_after_grid.png"
            cv2.imwrite(out_path, grid)
            print(f"Saved {out_path} ({packet.latency_ms['s1_classical']:.2f} ms/frame)")

    if cap:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
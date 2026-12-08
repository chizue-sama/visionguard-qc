from __future__ import annotations
import time
import cv2
import numpy as np
from src.schema import FramePacket


class ClassicalStage:
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        min_area: int = 250,
        morph_kernel: int = 3,
        sat_min: int = 40,
    ) -> None:
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_area = min_area
        self.morph_kernel = morph_kernel if morph_kernel % 2 == 1 else morph_kernel + 1
        self.sat_min = sat_min

    @staticmethod
    def warp_perspective(
        image: np.ndarray,
        src_points: list[tuple[float, float]],
        width: int = 640,
        height: int = 480,
    ) -> np.ndarray:
        src = np.array(src_points, dtype=np.float32)
        dst = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, matrix, (width, height))

    def process(self, packet: FramePacket) -> tuple[FramePacket, dict[str, np.ndarray]]:
        t0 = time.perf_counter()
        frame = packet.raw_frame

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
        packet.calibrated_frame = cv2.bilateralFilter(frame, d=7, sigmaColor=50, sigmaSpace=50)

        sat_mask = cv2.inRange(hsv, (0, self.sat_min, 0), (179, 255, 255))
        adapt_mask = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 5
        )
        edges = cv2.Canny(denoised, self.canny_low, self.canny_high)

        combined_mask = cv2.bitwise_or(edges, sat_mask)
        combined_mask = cv2.bitwise_or(combined_mask, adapt_mask)

        k = max(1, self.morph_kernel if self.morph_kernel % 2 == 1 else self.morph_kernel + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        clean_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois: list[tuple[int, int, int, int]] = []
        annotated = frame.copy()

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            rois.append((x, y, x + w, y + h))
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"Area: {int(area)}",
                (x, max(15, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            annotated,
            f"ROIs: {len(rois)}",
            (12, annotated.shape[0] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

        packet.classical_rois = rois
        packet.latency_ms["s1_classical"] = (time.perf_counter() - t0) * 1000.0

        debug_views = {
            "hsv": hsv,
            "mask": clean_mask,
            "annotated": annotated,
        }
        return packet, debug_views
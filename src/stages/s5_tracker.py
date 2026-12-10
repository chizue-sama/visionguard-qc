from __future__ import annotations
import time
import numpy as np
import supervision as sv
from src.schema import FramePacket

try:
    from trackers import ByteTrackTracker
    HAS_TRACKERS_PKG = True
except ImportError:
    HAS_TRACKERS_PKG = False


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter_area
    return np.where(union > 0, inter_area / union, 0.0)


class TrackerStage:

    def __init__(
        self,
        fps: float = 30.0,
        track_activation_threshold: float = 0.25,
        high_conf_det_threshold: float = 0.45,
        lost_track_buffer: int = 30,
        line_x_ratio: float = 0.55,
    ) -> None:
        self.fps = max(fps, 1.0)
        self.line_x_ratio = line_x_ratio

        if HAS_TRACKERS_PKG:
            self.tracker = ByteTrackTracker(
                frame_rate=self.fps,
                track_activation_threshold=track_activation_threshold,
                high_conf_det_threshold=high_conf_det_threshold,
                lost_track_buffer=lost_track_buffer,
                minimum_consecutive_frames=1,
            )
        else:
            self.tracker = sv.ByteTrack(
                track_activation_threshold=track_activation_threshold,
                lost_track_buffer=lost_track_buffer,
                frame_rate=int(self.fps),
            )

        self.line_zone: sv.LineZone | None = None
        self.line_annotator = sv.LineZoneAnnotator(
            thickness=2,
            text_thickness=1,
            text_scale=0.55,
            custom_in_text="PASSED GATE",
            custom_out_text="RETURNED",
        )
        self.trace_annotator = sv.TraceAnnotator(thickness=2, trace_length=40)
        self.box_annotator = sv.BoxAnnotator(thickness=2)
        self.label_annotator = sv.LabelAnnotator(text_scale=0.45, text_thickness=1, text_padding=3)

        self._history: dict[int, dict] = {}
        self.crossing_events: list[dict] = []

    def _ensure_line_zone(self, frame_shape: tuple[int, ...]) -> sv.LineZone:
        if self.line_zone is None:
            h, w = frame_shape[:2]
            gate_x = int(w * self.line_x_ratio)
            self.line_zone = sv.LineZone(
                start=sv.Point(x=gate_x, y=20),
                end=sv.Point(x=gate_x, y=h - 20),
                triggering_anchors=[sv.Position.CENTER],
            )
        return self.line_zone

    def process(self, packet: FramePacket) -> tuple[FramePacket, sv.Detections]:
        t0 = time.perf_counter()
        zone = self._ensure_line_zone(packet.raw_frame.shape)

        if not packet.detections:
            packet.line_counts = {"in": zone.in_count, "out": zone.out_count}
            packet.latency_ms["s5_tracker"] = (time.perf_counter() - t0) * 1000.0
            return packet, sv.Detections.empty()

        xyxy = np.array([d.bbox for d in packet.detections], dtype=np.float32)
        confs = np.array([d.confidence for d in packet.detections], dtype=np.float32)
        unique_labels = sorted({d.label for d in packet.detections})
        label_to_id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        class_ids = np.array([label_to_id[d.label] for d in packet.detections], dtype=int)

        sv_dets = sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids)

        if HAS_TRACKERS_PKG:
            tracked = self.tracker.update(sv_dets)
        else:
            tracked = self.tracker.update_with_detections(sv_dets)

        if tracked.tracker_id is not None and len(tracked) > 0:
            valid_mask = tracked.tracker_id != -1
            tracked = tracked[valid_mask]

        if tracked.tracker_id is None or len(tracked) == 0:
            packet.line_counts = {"in": zone.in_count, "out": zone.out_count}
            packet.latency_ms["s5_tracker"] = (time.perf_counter() - t0) * 1000.0
            return packet, sv.Detections.empty()

        crossed_in, crossed_out = zone.trigger(detections=tracked)

        iou_mat = _box_iou_matrix(xyxy, tracked.xyxy)
        matched_det_indices: list[int | None] = [None] * len(tracked)

        for t_idx in range(len(tracked)):
            best_d_idx = int(np.argmax(iou_mat[:, t_idx]))
            if iou_mat[best_d_idx, t_idx] < 0.30:
                continue

            det = packet.detections[best_d_idx]
            tid = int(tracked.tracker_id[t_idx])
            det.track_id = tid
            matched_det_indices[t_idx] = best_d_idx

            cx = 0.5 * (det.bbox[0] + det.bbox[2])
            cy = 0.5 * (det.bbox[1] + det.bbox[3])

            if tid not in self._history:
                self._history[tid] = {
                    "first_frame": packet.frame_id,
                    "last_frame": packet.frame_id,
                    "last_center": (cx, cy),
                    "speed": 0.0,
                }
            else:
                rec = self._history[tid]
                df = max(1, packet.frame_id - rec["last_frame"])
                dist = float(np.hypot(cx - rec["last_center"][0], cy - rec["last_center"][1]))
                inst_speed = (dist / df) * self.fps
                rec["speed"] = 0.7 * rec["speed"] + 0.3 * inst_speed
                rec["last_center"] = (cx, cy)
                rec["last_frame"] = packet.frame_id

            rec = self._history[tid]
            det.dwell_seconds = (packet.frame_id - rec["first_frame"]) / self.fps
            det.speed_px_s = rec["speed"]

            if crossed_in[t_idx] or crossed_out[t_idx]:
                direction = "IN" if crossed_in[t_idx] else "OUT"
                self.crossing_events.append(
                    {
                        "timestamp_s": round(packet.frame_id / self.fps, 3),
                        "frame_id": packet.frame_id,
                        "track_id": tid,
                        "direction": direction,
                        "label": det.label,
                        "defect_subtype": det.defect_subtype or "none",
                        "severity": det.severity or "ok",
                        "confidence": round(det.confidence, 4),
                        "dwell_seconds": round(det.dwell_seconds or 0.0, 2),
                        "speed_px_s": round(det.speed_px_s or 0.0, 1),
                    }
                )

        tracked.data["matched_det_idx"] = np.array(
            [idx if idx is not None else -1 for idx in matched_det_indices], dtype=int
        )

        packet.line_counts = {"in": zone.in_count, "out": zone.out_count}
        packet.latency_ms["s5_tracker"] = (time.perf_counter() - t0) * 1000.0
        return packet, tracked

    def annotate(self, frame: np.ndarray, packet: FramePacket, tracked: sv.Detections) -> np.ndarray:
        vis = frame.copy()
        zone = self._ensure_line_zone(vis.shape)

        if len(tracked) > 0:
            vis = self.trace_annotator.annotate(scene=vis, detections=tracked)
            vis = self.box_annotator.annotate(scene=vis, detections=tracked)

            labels: list[str] = []
            matched_indices = tracked.data.get("matched_det_idx", [-1] * len(tracked))
            for t_idx, tid in enumerate(tracked.tracker_id):
                d_idx = int(matched_indices[t_idx])
                if 0 <= d_idx < len(packet.detections):
                    d = packet.detections[d_idx]
                    tag = f"#{tid} {d.label}"
                    if d.defect_subtype:
                        tag += f" [{d.defect_subtype}]"
                    if d.dwell_seconds is not None:
                        tag += f" | {d.dwell_seconds:.1f}s"
                    labels.append(tag)
                else:
                    labels.append(f"#{tid}")

            vis = self.label_annotator.annotate(scene=vis, detections=tracked, labels=labels)

        vis = self.line_annotator.annotate(frame=vis, line_counter=zone)
        return vis
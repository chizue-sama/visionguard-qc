from __future__ import annotations
import ast
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from src.schema import DetectionItem, FramePacket


def export_yolo_to_onnx(
    pt_weights: str | Path,
    onnx_out: str | Path = "models/detector_yolo26s.onnx",
    imgsz: int | tuple[int, int] = (480, 640),
    half: bool = False,
) -> Path:
    from ultralytics import YOLO

    pt_path = Path(pt_weights)
    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(pt_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            half=half,
            simplify=True,
            dynamic=False,
            nms=False,
        )
    )
    if exported.resolve() != out_path.resolve():
        out_path.write_bytes(exported.read_bytes())
    return out_path


def export_timm_to_onnx(
    ckpt_path: str | Path = "models/defect_cls_timm.pt",
    onnx_out: str | Path = "models/defect_cls_timm.onnx",
) -> Path | None:
    src_path = Path(ckpt_path)
    if not src_path.exists():
        return None

    import onnx
    import timm
    import torch

    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = torch.load(src_path, map_location="cpu", weights_only=False)
    backbone = payload.get("backbone", "mobilenetv3_small_100")
    classes = payload.get("classes", ["ok", "scratch", "dent", "stain"])
    img_size = int(payload.get("img_size", 128))

    model = timm.create_model(backbone, pretrained=False, num_classes=len(classes))
    model.load_state_dict(payload["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["crop"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    meta_cls = onnx_model.metadata_props.add()
    meta_cls.key = "classes"
    meta_cls.value = repr(list(classes))
    meta_sz = onnx_model.metadata_props.add()
    meta_sz.key = "img_size"
    meta_sz.value = str(img_size)
    onnx.save(onnx_model, str(out_path))
    return out_path


def _select_providers(device: str = "cpu") -> list[str]:
    available = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _letterbox(
    image: np.ndarray, new_shape: tuple[int, int] = (640, 640), color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = image.shape[:2]
    target_h, target_w = new_shape
    scale = min(target_w / w, target_h / h)
    unpad_w, unpad_h = int(round(w * scale)), int(round(h * scale))
    dw, dh = (target_w - unpad_w) / 2.0, (target_h - unpad_h) / 2.0

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (dw, dh)


class OnnxDetectorStage:
    def __init__(
        self,
        onnx_path: str = "models/detector_yolo26s.onnx",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        device: str = "cpu",
    ) -> None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=_select_providers(device)
        )
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.imgsz = (int(in_shape[2]), int(in_shape[3])) if isinstance(in_shape[2], int) else (640, 640)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        meta = self.session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names", "{}")
        self.names: dict[int, str] = ast.literal_eval(raw_names) if raw_names else {}

    def _decode_predictions(
        self, preds: np.ndarray, scale: float, pad_w: float, pad_h: float, orig_w: int, orig_h: int
    ) -> list[DetectionItem]:
        rows = preds[0] if preds.ndim == 3 else preds
        if rows.ndim != 2:
            return []

        detections: list[DetectionItem] = []

        if rows.shape[1] == 6:
            valid = rows[rows[:, 4] >= self.conf_threshold]
            if len(valid) == 0:
                return []
            boxes_xywh = np.column_stack([
                valid[:, 0],
                valid[:, 1],
                valid[:, 2] - valid[:, 0],
                valid[:, 3] - valid[:, 1],
            ])
            keep = cv2.dnn.NMSBoxes(
                boxes_xywh.tolist(), valid[:, 4].tolist(), self.conf_threshold, self.iou_threshold
            )
            for idx in np.array(keep).flatten():
                x1, y1, x2, y2, score, cls_id = valid[idx]
                ux1 = float(np.clip((x1 - pad_w) / scale, 0.0, orig_w))
                uy1 = float(np.clip((y1 - pad_h) / scale, 0.0, orig_h))
                ux2 = float(np.clip((x2 - pad_w) / scale, 0.0, orig_w))
                uy2 = float(np.clip((y2 - pad_h) / scale, 0.0, orig_h))
                cid = int(cls_id)
                detections.append(
                    DetectionItem(
                        bbox=[ux1, uy1, ux2, uy2],
                        label=str(self.names.get(cid, f"class_{cid}")),
                        confidence=float(score),
                    )
                )
            return detections

        if rows.shape[0] >= 5 and rows.shape[1] > rows.shape[0]:
            preds_t = rows.T
            class_scores = preds_t[:, 4:]
            cls_ids = np.argmax(class_scores, axis=1)
            scores = class_scores[np.arange(len(preds_t)), cls_ids]

            mask = scores >= self.conf_threshold
            preds_t = preds_t[mask]
            cls_ids = cls_ids[mask]
            scores = scores[mask]
            if len(preds_t) == 0:
                return []

            cx, cy, bw, bh = preds_t[:, 0], preds_t[:, 1], preds_t[:, 2], preds_t[:, 3]
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            boxes_xywh = np.stack([x1, y1, bw, bh], axis=1)

            indices = cv2.dnn.NMSBoxes(
                boxes_xywh.tolist(), scores.tolist(), self.conf_threshold, self.iou_threshold
            )
            if len(indices) == 0:
                return []

            for idx in np.array(indices).flatten():
                bx, by, w_box, h_box = boxes_xywh[idx]
                ux1 = float(np.clip((bx - pad_w) / scale, 0.0, orig_w))
                uy1 = float(np.clip((by - pad_h) / scale, 0.0, orig_h))
                ux2 = float(np.clip((bx + w_box - pad_w) / scale, 0.0, orig_w))
                uy2 = float(np.clip((by + h_box - pad_h) / scale, 0.0, orig_h))
                cid = int(cls_ids[idx])
                detections.append(
                    DetectionItem(
                        bbox=[ux1, uy1, ux2, uy2],
                        label=str(self.names.get(cid, f"class_{cid}")),
                        confidence=float(scores[idx]),
                    )
                )

        return detections

    def process(self, packet: FramePacket) -> FramePacket:
        t0 = time.perf_counter()
        src = packet.calibrated_frame if packet.calibrated_frame is not None else packet.raw_frame
        orig_h, orig_w = src.shape[:2]

        padded, scale, (pad_w, pad_h) = _letterbox(src, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
        t1 = time.perf_counter()

        preds = self.session.run(None, {self.input_name: blob})[0]
        t2 = time.perf_counter()

        detections = self._decode_predictions(preds, scale, pad_w, pad_h, orig_w, orig_h)
        t3 = time.perf_counter()

        packet.detections = detections
        packet.latency_ms["s3_preprocess"] = (t1 - t0) * 1000.0
        packet.latency_ms["s3_forward"] = (t2 - t1) * 1000.0
        packet.latency_ms["s3_postprocess"] = (t3 - t2) * 1000.0
        packet.latency_ms["s3_detector"] = (t3 - t0) * 1000.0
        return packet


class OnnxCropClassifierStage:
    def __init__(self, onnx_path: str = "models/defect_cls_timm.onnx", device: str = "cpu") -> None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=_select_providers(device)
        )
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map
        self.classes: list[str] = ast.literal_eval(meta.get("classes", "['ok', 'scratch', 'dent', 'stain']"))
        self.img_size = int(meta.get("img_size", "128"))
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def process(self, packet: FramePacket) -> FramePacket:
        t0 = time.perf_counter()
        src = packet.calibrated_frame if packet.calibrated_frame is not None else packet.raw_frame
        h, w = src.shape[:2]

        for det in packet.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = cv2.resize(src[y1:y2, x1:x2], (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = (rgb.transpose(2, 0, 1)[None] - self.mean) / self.std

            logits = self.session.run(None, {self.input_name: blob})[0][0]
            pred_idx = int(np.argmax(logits))
            det.defect_subtype = self.classes[pred_idx]

        packet.latency_ms["s2_crop_cls"] = (time.perf_counter() - t0) * 1000.0
        return packet
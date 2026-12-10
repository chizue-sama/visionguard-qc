from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class DetectionItem:
    bbox: list[float]                               
    label: str                            
    confidence: float
    track_id: int | None = None              
    mask_area_ratio: float | None = None            
    defect_subtype: str | None = None                 
    obb_points: list[list[float]] | None = None       
    severity: str | None = None                      
    polygon_xyn: list[list[float]] | None = None      
    dwell_seconds: float | None = None              
    speed_px_s: float | None = None                 

@dataclass
class FramePacket:
    frame_id: int
    raw_frame: np.ndarray
    calibrated_frame: np.ndarray | None = None
    classical_rois: list[tuple[int, int, int, int]] = field(default_factory=list)
    detections: list[DetectionItem] = field(default_factory=list)
    line_counts: dict[str, int] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
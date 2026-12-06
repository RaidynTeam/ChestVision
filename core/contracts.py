from dataclasses import dataclass
from pathlib import Path

import numpy as np


SIDES = ("right_lung", "left_lung")
ORGANS = (*SIDES, "heart")
ROOT = Path(__file__).resolve().parents[1]
HYBRID_HASH = "b76bbb8c8ad9774cdf3ac81c9edf04bcc800b3c7f7eacf24ce7249038f3c640f"
YOLO_HASH = "1124c262741bbadced89ce7517bf6c8527f9fdb8d38d953fb37403012502dd65"
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float
    side: str
    class_id: int


@dataclass(frozen=True)
class Segmentation:
    landmarks: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    overlay_rgb: np.ndarray

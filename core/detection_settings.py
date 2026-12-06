"""Deployment choices and conservative missing-class recovery for YOLO lung fields."""
from dataclasses import dataclass, asdict
import math

from core.contracts import SIDES
from core.metrics import box_iou

STANDARD = "Article Standard"
ADAPTIVE = "Adaptive Detection"
RECOVERY_THRESHOLDS = (.50, .30, .15)


@dataclass(frozen=True)
class DetectionSettings:
    confidence: float = .70
    nms_iou: float = .60
    resolution: int = 256
    profile: str = STANDARD

    def __post_init__(self):
        if not (math.isfinite(self.confidence) and .10 <= self.confidence <= 1
                and math.isfinite(self.nms_iou) and .10 <= self.nms_iou <= 1):
            raise ValueError("Detector confidence and NMS IoU must be between 0.10 and 1.")
        if self.resolution not in (256, 384, 512, 640) or self.profile not in (STANDARD, ADAPTIVE):
            raise ValueError("Unknown detector resolution or profile.")
        if self.profile == ADAPTIVE and (self.confidence, self.nms_iou, self.resolution) != (.70, .60, 256):
            raise ValueError("Adaptive Detection uses the validated 0.70 / 0.60 / 256 starting point.")

    def record(self):
        return {**asdict(self), "experimental": self != DetectionSettings()}


def recover_lungs(standard, propose, width):
    """Only add a predicted missing class after a laterality and duplicate check."""
    original = {}
    for item in standard:
        original.setdefault(item.side, item)
    selected = original.copy()
    recovered = {}
    rejected = []
    examined = []
    for threshold in RECOVERY_THRESHOLDS:
        missing = [side for side in SIDES if side not in selected]
        if not missing:
            break
        examined.append(threshold)
        candidates = sorted(propose(threshold), key=lambda item: -item.confidence)
        for side in missing:
            for candidate in candidates:
                if candidate.side != side:
                    continue
                x1, _, x2, _ = candidate.box
                viewer_left = (x1 + x2) / 2 < width / 2
                if viewer_left != (side == "right_lung"):
                    reason = "center inconsistent with standard frontal laterality"
                elif any(box_iou(candidate.box, item.box) > .25 for item in selected.values()):
                    reason = "substantial overlap with an already selected opposite lung"
                else:
                    selected[side] = candidate
                    recovered[side] = {"confidence": candidate.confidence, "threshold": threshold,
                                       "xyxy": candidate.box, "source": "adaptive_yolo_candidate"}
                    break
                rejected.append({"side": side, "confidence": candidate.confidence, "xyxy": candidate.box,
                                 "threshold": threshold, "reason": reason})
    return list(selected.values()), {
        "standard": {side: {"confidence": item.confidence, "xyxy": item.box}
                     for side, item in original.items()},
        "recovered": recovered, "rejected": rejected, "examined_thresholds": examined,
        "missing": [side for side in SIDES if side not in selected],
    }


def parse_manual(side, xyxy, width, height):
    if not side and not xyxy:
        return None
    if side not in SIDES:
        raise ValueError("Choose the anatomical side for a manual prompt.")
    try:
        box = tuple(float(part) for part in xyxy.split(","))
    except (AttributeError, ValueError):
        raise ValueError("Enter four comma-separated original pixel coordinates: x1, y1, x2, y2.") from None
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("Enter four finite original-pixel coordinates.")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Manual prompt must have positive area entirely inside the original image.")
    return {"side": side, "xyxy": box, "source": "operator_supplied",
            "label": "Manual SAM Prompt — Not Automatic YOLO Detection"}

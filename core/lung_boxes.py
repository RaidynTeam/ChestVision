"""Continuous exclusive XYXY boxes and lossless original-image ROI artifacts."""
import math

import cv2
import numpy as np

from core.contracts import SIDES
from core.figure5 import SIZE, grayscale, normalize, write_png


def clip_box(box, width, height):
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError("Expected four finite XYXY coordinates")
    x1, y1, x2, y2 = (float(np.clip(value, 0, bound))
                      for value, bound in zip(box, (width, height) * 2, strict=True))
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Box has no area within the image")
    return x1, y1, x2, y2


def scale_box(box, source_width, source_height, target_width, target_height):
    return tuple(value * scale for value, scale in zip(
        box, (target_width / source_width, target_height / source_height) * 2, strict=True
    ))


def yolo_label(box, width, height):
    x1, y1, x2, y2 = scale_box(clip_box(box, width, height), width, height, 1, 1)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def flipped_label(class_id, annotation):
    if class_id not in (0, 1):
        raise ValueError("Unexpected anatomical class")
    x, y, w, h = annotation
    return 1 - class_id, (1 - x, y, w, h)


def enclosing_box(right, left):
    if right is None or left is None:
        return None
    return (min(right[0], left[0]), min(right[1], left[1]),
            max(right[2], left[2]), max(right[3], left[3]))


def roi(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = clip_box(box, w, h)
    edges = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    a, b, c, d = edges
    return edges, image[b:d, a:c]


def group_detections(detections, width, height):
    selected, invalid = {}, []
    for detection in sorted(detections, key=lambda item: -item.confidence):
        if detection.side not in SIDES:
            continue
        try:
            box = clip_box(detection.box, width, height)
        except ValueError as error:
            invalid.append({"side": detection.side, "coordinates": detection.box, "error": str(error)})
            continue
        selected.setdefault(detection.side, (box, detection.confidence))
    return selected, invalid


COLORS = {"both": (24, 183, 255), "right": (95, 220, 65), "left": (255, 160, 45)}


def draw_box(image, key, box, label):
    a, b, c, d = (round(value) for value in box)
    scale = max(image.shape[:2]) / 1200
    stroke = max(2, round(3 * scale))
    cv2.rectangle(image, (a, b), (min(c, image.shape[1] - 1), min(d, image.shape[0] - 1)),
                  COLORS[key], stroke)
    size = max(.5, .76 * scale)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, size, max(1, stroke - 1))
    tx = min(a, max(0, image.shape[1] - tw - 6))
    ty = max(th + 4, b - 2 * stroke)
    cv2.rectangle(image, (tx, ty - th - 3), (tx + tw + 5, ty + base), (20, 27, 38), -1)
    cv2.putText(image, label, (tx + 2, ty),
                cv2.FONT_HERSHEY_SIMPLEX, size, COLORS[key], max(1, stroke - 1), cv2.LINE_AA)


def export_boxes(image, detections, output, checkpoint, diagnostics=None):
    import json

    h, w = image.shape[:2]
    selected, invalid = group_detections(detections, w, h)
    right = selected.get("right_lung")
    left = selected.get("left_lung")
    combined = enclosing_box(right[0] if right else None, left[0] if left else None)
    boxes = {"both": (combined, None) if combined else None, "right": right, "left": left}
    canvas = cv2.cvtColor(normalize(grayscale(image)), cv2.COLOR_GRAY2BGR)
    combined_preview = canvas.copy()
    detection = output / "detection"
    crops = output / "crops"
    detection.mkdir(exist_ok=True, parents=True)
    crops.mkdir(exist_ok=True, parents=True)
    metadata = {
        "width": w, "height": h, "orientation": "standard frontal, patient right at viewer left",
        "model": "Ultralytics YOLOv5m lung fields", "checkpoint": str(checkpoint),
        "status": {0: "failed", 1: "partial", 2: "complete"}[len(selected)],
        "class_labels": {"0": "right_lung", "1": "left_lung"},
        "missing": [side for side in SIDES if side not in selected],
        "invalid": invalid, "boxes": {},
    }
    if diagnostics is not None:
        metadata["diagnostics"] = diagnostics
    recovered = ((diagnostics or {}).get("recovery") or {}).get("recovered", {})
    for key, result in boxes.items():
        if result is None:
            metadata["boxes"][key] = None
            continue
        box, confidence = result
        crop_box, pixels = roi(image, box)
        entry = {"xyxy": box, "normalized_xyxy": scale_box(box, w, h, 1, 1),
                 "preprocessing_xyxy": scale_box(box, w, h, SIZE, SIZE), "crop_xyxy": crop_box}
        if key == "both":
            entry["derivation"] = "smallest enclosing rectangle of both anatomical YOLO predictions"
            label = "Both lungs (derived)"
        else:
            entry["confidence"] = confidence
            side = key + "_lung"
            if side in recovered:
                entry["provenance"] = recovered[side]
            label = f"{key.title()} lung {confidence:.3f}" + (" recovered" if side in recovered else "")
        metadata["boxes"][key] = entry
        panel = canvas.copy()
        draw_box(panel, key, box, label)
        draw_box(combined_preview, key, box, label)
        write_png(detection / f"bbox_{key}.png", panel)
        write_png(crops / f"crop_{key}.png", pixels)
    write_png(detection / "bbox_all.png", combined_preview)
    (detection / "bounding_boxes.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata

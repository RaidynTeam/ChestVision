"""Native presentation artifacts and readable experiment metadata."""
import json
from pathlib import Path
import re

import cv2
import numpy as np

from core.demo_assets import COMPARE
from core.demo_runner import COLORS, METHODS, organ_paths
from core.figure5 import grayscale, normalize, read_native, write_png
from core.lung_boxes import roi
from scripts.segment_lungs import mask_overlay, write_json

OVERLAYS = {"hybridgnet": "segmentation_overlay.png", "single_box": "single_box_overlay.png",
            "dual_box": "sam_overlay.png"}
METRICS = {"dice": "Dice", "iou": "IoU", "precision": "Precision", "recall": "Recall",
           "hausdorff_pixels": "Hausdorff (px)"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def identifiers(root):
    return (read_json(root / "original/detection/bounding_boxes.json"),
            read_json(root / "original/single_box/metadata.json").get("prompt_provenance", {}))


def failure_message(errors, device):
    if device == "cuda" and any(re.search(r"cuda|cudnn|cublas|out of memory", item["error"], re.I)
                                for item in errors):
        return "GPU execution failed. Restart ChestVision in CPU mode."
    return "A model failed to run. Check the local worker logs."


def final_metrics(result):
    stages = result.get("metrics", {})
    return stages.get("postprocessed", stages.get("raw", {})).get("combined", {})


def record_text(root, report):
    boxes, joint = identifiers(root)
    rows = report["results"]["original"]
    height, width = report["shape"]
    provenance = report["provenance"]
    sam = provenance.get("sam") or {}
    hybrid = provenance.get("hybrid") or {}
    lines = ["ChestVision experiment summary", f"Experiment: {report['id']}",
             f"Input: {report['filename']}", f"Dimensions: {width} × {height} pixels",
             f"Model: {report['mode']}", f"Ground truth: {report['reference'] or 'N/A (no paired manual reference)'}"]
    for title, key in (("Original YOLOv5m", "original_yolo_sha256"),
                       ("Fine-tuned YOLOv5m", "dual_yolo_sha256"), ("SAM ViT-B", "meta_sam_sha256")):
        if sam.get(key):
            lines.append(f"{title} SHA-256: {sam[key]}")
    if hybrid.get("weights_sha256"):
        lines.append(f"HybridGNet SHA-256: {hybrid['weights_sha256']}")
    if settings := report["detection_settings"]:
        lines += [f"Detection profile: {settings['profile']}",
                  f"Starting confidence: {settings['confidence']:.2f} | NMS IoU: {settings['nms_iou']:.2f}"
                  f" | Detector input: {settings['resolution']} × {settings['resolution']}"]
        if schedule := report.get("adaptive_recovery_thresholds"):
            lines.append("Recovery thresholds: " + ", ".join(f"{value:.2f}" for value in schedule))
        recovery = (boxes.get("diagnostics") or {}).get("recovery") or {}
        if recovery:
            thresholds = ", ".join(f"{value:.2f}" for value in recovery["examined_thresholds"])
            lines.append(f"Recovery thresholds examined: {thresholds or 'none needed'}")
        for key, label in (("right", "Right lung"), ("left", "Left lung"), ("both", "Derived enclosing box")):
            item = boxes.get("boxes", {}).get(key)
            if not item:
                lines.append(f"{label}: N/A (unavailable)")
                continue
            lines.append(f"{label} native XYXY: " + ", ".join(f"{v:.6f}" for v in item["xyxy"]))
            if "confidence" in item:
                lines.append(f"{label} confidence: {item['confidence']:.9f}")
            if provenance := item.get("provenance"):
                lines.append(f"{label} prompt source: {provenance['source']} at {provenance['threshold']:.2f}")
            if item.get("derivation"):
                lines.append(f"Enclosure source: {item['derivation']}")
        for side in boxes.get("missing", []):
            lines.append(f"Warning: {side.replace('_', ' ').capitalize()} could not be detected.")
    if joint:
        lines.append(f"Joint prompt source: {joint['source']}")
        if joint.get("original_xyxy"):
            lines.append("Joint native XYXY: " + ", ".join(f"{v:.6f}" for v in joint["original_xyxy"]))
            lines.append(f"Joint confidence: {joint['confidence']:.9f}")
        else:
            lines.append("Warning: No joint lung box was detected.")
    for method, result in rows.items():
        scores = final_metrics(result)
        elapsed = result.get("inference_ms")
        lines += ["", f"Segmentation mode: {METHODS[method]}",
                  f"Detection status: {result['detection_status'].replace('_', ' ')}",
                  f"Inference time: {elapsed:.1f} ms" if elapsed is not None else "Inference time: N/A"]
        for key, label in METRICS.items():
            value = scores.get(key)
            lines.append(f"{label}: " + (f"{value:.6f}" if value is not None else "N/A"))
        if result.get("lung_area_px") == 0:
            lines.append("Warning: The final lung mask is empty.")
    if report["errors"]:
        lines += ["", failure_message(report["errors"], report["device"])]
    lines += ["", "Educational research prototype. Not intended for clinical diagnosis.",
              "Accuracy metrics require paired manual masks. Adaptive runs are separate from the frozen benchmark."]
    return "\n".join(lines) + "\n"


def comparison_png(original, overlays, target):
    gray = normalize(grayscale(read_native(original)))
    native = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    scale = max(.25, w / 1250)
    band = max(20, round(34 * scale))
    tiles = [("Original X-ray", native)]
    tiles.extend((METHODS[method], path) for method, path in overlays.items())
    columns = 2
    canvas = np.full((((len(tiles) + 1) // columns) * (h + band), columns * w, 3), 255, np.uint8)
    for index, (label, artifact) in enumerate(tiles):
        y, x = (index // columns) * (h + band), (index % columns) * w
        canvas[y + band:y + band + h, x:x + w] = (native if index == 0 else read_native(artifact))
        cv2.putText(canvas, label, (x + max(2, round(8 * scale)), y + round(.75 * band)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7 * scale, (70, 44, 24), max(1, round(2 * scale)), cv2.LINE_AA)
    write_png(target, canvas)


def hybrid_overlay(image, masks):
    canvas = mask_overlay(image, masks)
    if "heart" in masks:
        heart = masks["heart"]
        canvas[heart] = np.rint(canvas[heart] * .55 + np.asarray(COLORS[2]) * .45).astype(np.uint8)
    return canvas


def export_hybrid_views(folder, image, comparison):
    masks = {key: read_native(path) != 0 for key, path in organ_paths(folder, "hybridgnet").items()
             if path.is_file()}
    if not masks:
        return
    target = folder / "hybridgnet"
    anatomy = hybrid_overlay(image, masks)
    if comparison:
        lungs = {key: mask for key, mask in masks.items() if key != "heart"}
        write_png(target / "lung_overlay.png", hybrid_overlay(image, lungs))
    else:
        write_png(target / OVERLAYS["hybridgnet"], anatomy)
    radius = max(2, round(max(image.shape[:2]) / 365))
    for organ, color in zip(("right_lung", "left_lung", "heart"), COLORS, strict=True):
        coordinates = target / f"{organ}_landmarks.csv"
        if coordinates.is_file():
            for point in np.loadtxt(coordinates, delimiter=",", skiprows=1, ndmin=2, dtype=int):
                cv2.circle(anatomy, tuple(point), radius, color, -1, cv2.LINE_AA)
    write_png(target / "landmarks_overlay.png", anatomy)


def prepare_presentation(root, report):
    folder = root / "original"
    original = next(folder.glob("input.*"))
    boxes, joint = identifiers(root)
    if boxes:
        boxes["checkpoint"] = Path(boxes["checkpoint"]).name
        write_json(folder / "detection/bounding_boxes.json", boxes)
    if joint.get("original_xyxy"):
        _, crop = roi(read_native(original), joint["original_xyxy"])
        crops = folder / "crops"
        crops.mkdir(exist_ok=True)
        write_png(crops / "crop_joint.png", crop)
    if original.suffix.lower() != ".png":
        write_png(folder / "original_lossless.png", read_native(original))
    rows = report["results"]["original"]
    if "hybridgnet" in rows:
        export_hybrid_views(folder, read_native(original), report["mode"] == COMPARE)
    overlays = available_overlays(root, report)
    if report["mode"] == COMPARE and overlays:
        comparison_png(original, overlays, folder / "comparison.png")
    (root / f"{root.name}-summary.txt").write_text(record_text(root, report), encoding="utf-8")
    if report["errors"]:
        write_json(root / "worker-local-errors.json", report["errors"])
        for error in report["errors"]:
            error["error"] = failure_message([error], report["device"])


def available_overlays(root, report):
    folder = root / "original"
    result = {}
    for method, name in OVERLAYS.items():
        if method not in report["results"]["original"]:
            continue
        if method == "hybridgnet" and report["mode"] == COMPARE:
            name = "lung_overlay.png"
        path = folder / method / name
        if path.is_file() and any(path.is_file() for path in organ_paths(folder, method).values()):
            result[method] = path
    return result

"""Display-sized views built from native experiment artifacts."""
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np

from core.contracts import SIDES
from core.demo_assets import BENCH_SAM, BENCH_HYBRID
from core.demo_runner import METHODS, COLORS, organ_paths
from core.figure5 import grayscale, normalize, read_native, write_png


def display(image, limit=1080):
    if image.ndim == 2:
        gray = normalize(image) if image.dtype == np.uint16 else image
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.dtype == np.uint16:
        image = normalize(image)
    h, w = image.shape[:2]
    if max(h, w) > limit:
        scale = limit / max(h, w)
        image = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    return image


def preview(path, output):
    if not path.is_file():
        return None
    out = output / ("--".join(path.parts[-3:]) + ".png")
    if not out.exists():
        write_png(out, display(read_native(path)))
    return str(out)


def gallery_entries(paths, output):
    return [(value, label) for path, label in paths if (value := preview(path, output))]


def visible_organs(masks, right=True, left=True, heart=True):
    hidden = {side for side, show in zip((*SIDES, "heart"), (right, left, heart), strict=True) if not show}
    return {side: path for side, path in masks.items() if side not in hidden}


def paint(image_path, masks, destination, opacity=.43, landmarks=False, contours=False, heart=True,
          right=True, left=True):
    native = read_native(image_path)
    canvas = display(native)
    original_h, original_w = native.shape[:2]
    h, w = canvas.shape[:2]
    for key, path in visible_organs(masks, right, left, heart).items():
        if not path.is_file():
            continue
        color = dict(zip((*SIDES, "heart"), COLORS, strict=True)).get(key, (29, 185, 251))
        mask = cv2.resize(read_native(path), (w, h), interpolation=cv2.INTER_NEAREST) != 0
        canvas[mask] = ((1-opacity)*canvas[mask] + opacity*np.asarray(color)).astype(np.uint8)
        if contours and key != "combined":
            outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, outlines, -1, color, 1)
        if landmarks:
            csv = path.parent / f"{key}_landmarks.csv"
            if csv.is_file():
                points = np.loadtxt(csv, delimiter=",", skiprows=1)
                points = np.round(points * [w/original_w, h/original_h]).astype(int)
                for x, y in points:
                    cv2.circle(canvas, (int(x), int(y)), 3, color, -1)
    write_png(destination, canvas)
    return str(destination)


def original_path(folder):
    return next(folder.glob("input.*"))


def pictures(root, results, opacity=.43, heart=True, landmarks=True, contours=True, right=True, left=True):
    output = root / "_preview"
    output.mkdir(exist_ok=True)
    folder = root / "original"
    img = original_path(folder)
    images = {"original": preview(img, output)}
    for arm, methods in results.items():
        parent = root / arm
        for method in methods:
            masks = organ_paths(parent, method)
            if any(path.is_file() for path in masks.values()):
                filename = f"{arm}-{method}-{opacity:.2f}-{heart}-{right}-{left}.png"
                target = output / filename
                images[f"{arm}-{method}"] = (str(target) if target.is_file() else
                                             paint(original_path(parent), masks, target, opacity, heart=heart, right=right, left=left))
    if "hybridgnet" in results["original"]:
        target = output / f"landmarks-{opacity:.2f}-{landmarks}-{contours}-{heart}-{right}-{left}.png"
        images["landmarks"] = (str(target) if target.is_file() else
                              paint(img, organ_paths(folder, "hybridgnet"), target,
                                    opacity, landmarks, contours, heart, right, left))
    manual = root / "manual_reference"
    if manual.is_dir():
        destination = output / f"reference-{opacity:.2f}.png"
        images["reference"] = (str(destination) if destination.is_file() else
                               paint(img, {side: manual / f"{side}.png" for side in SIDES}, destination, opacity))
    return images, output


def metrics_rows(results):
    rows = []
    for arm, methods in results.items():
        for key, result in methods.items():
            stages = result["metrics"] or {"raw" if key == "hybridgnet" else "prediction": {}}
            for stage, organs in stages.items():
                scores = organs.get("combined", {})
                overlap = result["details"].get("overlap_original_pixels", {})
                mask_status = [item["status"].replace("_", " ") for item in result["mask_details"].values()] if result.get("mask_details") else []
                statuses = ([*mask_status, f"{overlap.get(stage, 0):,} px overlap"] if overlap.get(stage, 0)
                            else mask_status)
                rows.append([arm.title(), METHODS[key], stage, ("N/A · organ masks" if key == "hybridgnet" else result["detection_status"].replace("_", " ")),
                             *[format_value(scores.get(metric)) for metric in
                               ("dice", "iou", "precision", "recall", "pixel_accuracy")],
                             format_value(scores.get("hausdorff_pixels"), 1),
                             format_value(result["inference_ms"], 1), format_value(result["lung_area_px"], 0),
                             "; ".join(statuses) or ("available" if result["lung_area_px"] else "missing or empty")])
    return rows


METRIC_COLUMNS = ["Input", "Method", "Stage", "Detection", "Dice", "IoU", "Precision",
                  "Recall", "Pixel accuracy", "Hausdorff (px)", "Inference (ms)", "Lung area (px)", "Mask status"]
ROBUST_COLUMNS = ["Method", "Original area", "Occluded area", "Δ area (px)", "Agreement Dice",
                  "Original detection", "Occluded detection", "Original masks", "Occluded masks"]


def report_table(columns, rows, label):
    if not rows:
        return ""
    header = "".join(f"<th scope='col'>{escape(column)}</th>" for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return (f'<div class="report-scroll" tabindex="0" aria-label="{escape(label)}">'
            f'<table class="report-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>')


def format_value(value, digits=4):
    return "N/A" if value is None else f"{value:,.{digits}f}"


def current_chart(results):
    rows = []
    for arm, methods in results.items():
        for key, result in methods.items():
            metrics = result["metrics"].get("postprocessed", result["metrics"].get("raw", {}))
            score = metrics.get("combined", {}).get("dice")
            if score is not None:
                rows.append(f'<div class="bar-row"><span>{escape(METHODS[key])} · {arm}</span>'
                            f'<div class="bar-track"><i style="width:{max(0,min(score,1))*100:.3f}%"></i></div>'
                            f'<strong>{score:.3f}</strong></div>')
    return '<div class="metric-chart"><h3>Current combined lung Dice</h3>' + (
        "".join(rows) or "<p>N/A · No paired manual reference is available for this input.</p>") + "</div>"


def benchmark():
    try:
        sam, hybrid = (json.loads(path.read_text()) for path in (BENCH_SAM, BENCH_HYBRID))
    except (OSError, ValueError):
        return "### Previously Evaluated Benchmark Results\nFrozen 19-case report files are unavailable."
    scores = {"hybridgnet": hybrid["summary"]["hybridgnet"]["metrics"]["raw"]["combined"]["dice"],
              **{name: result["metrics"]["postprocessed"]["combined"]["dice"]
                 for name, result in sam["summary"].items()}}
    lines = ["### Previously Evaluated Benchmark Results",
             "Separate from the current input. Combined lung Dice on 19 held-out Montgomery cases.", "",
             "| Method | Mean Dice |", "| --- | ---: |"]
    lines.extend(f"| {METHODS[name]} | {score:.4f} |" for name, score in scores.items())
    lines.extend(["", "HybridGNet achieved the highest mean Dice in this cohort. "
                  "Dual Box improved on Derived Single Box by **0.0746 Dice** in the controlled prompt comparison."])
    return "\n".join(lines)

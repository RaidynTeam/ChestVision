"""Build the current result view from the executed experiment and its artifacts."""
from filecmp import cmp
from html import escape
import logging
import re

import cv2

from core.demo_assets import COMPARE, DUAL_MODE, EXAMPLES, HYBRID, RUNS, SINGLE, Input, resolve_input, route
from core.demo_export import artifacts
from core.detection_settings import ADAPTIVE, DetectionSettings
from core.demo_runner import METHODS, organ_paths, run
from core.figure5 import read_native
from core.presentation_export import (METRICS, available_overlays, failure_message, final_metrics,
                                      identifiers, read_json)
from ui.results import display, format_value, gallery_entries, original_path, preview, report_table

TABS = ("preprocessing", "boxes", "crops", "masks", "landmarks", "evaluation")
PREPROCESSING = (("resized_256", "Resized · 256 × 256"), ("normalized", "Normalized"),
                 ("clahe", "CLAHE"), ("gamma_corrected", "Gamma corrected"),
                 ("stacked_3channel", "Three-channel stack"))
BOX_LABELS = {"both": "Both lungs · derived enclosure", "right": "Right lung", "left": "Left lung"}
ORGAN_LABELS = {"right_lung": "Right lung", "left_lung": "Left lung", "heart": "Heart", "combined": "Combined lungs"}
PAIRED_NOTE = "Accuracy metrics compare combined lung masks with paired manual lung masks."
UNPAIRED_NOTE = "Accuracy metrics are N/A because no paired manual reference is available."
LOGGER = logging.getLogger(__name__)


def safe_run(run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"cv-[a-f0-9]{32}", run_id):
        return None
    root = RUNS / run_id
    return root if root.is_dir() and root.resolve().is_relative_to(RUNS.resolve()) else None


def file_download(run_id, chosen):
    root = safe_run(run_id)
    if root is None or not isinstance(chosen, str):
        return None
    return next((str(path) for path in artifacts(root) if path.relative_to(root).as_posix() == chosen), None)


def png_download(run_id, chosen):
    return file_download(run_id, chosen) if isinstance(chosen, str) and chosen.endswith(".png") else None


def default_heart(mode):
    return mode != COMPARE


def partial_messages(result):
    missing = result.get("mask_details", {})
    labels = [side.replace("_", " ").capitalize() for side, status in missing.items()
              if side in ("left_lung", "right_lung") and status["status"] == "missing_prompt"]
    if not labels:
        return ("", "", "", "")
    missing_text = " ".join(f"{label} not detected." for label in labels)
    return (
        f"{missing_text} Combined bounding box unavailable.",
        f"{missing_text} " + " ".join(f"{label} ROI unavailable." for label in labels) + " Both-lung ROI unavailable.",
        f"{missing_text} " + " ".join(f"SAM {label.lower()} prompt missing." for label in labels),
        missing_text,
    )


def sections(mode):
    if mode == HYBRID:
        return ("masks", "landmarks", "evaluation")
    if mode == COMPARE:
        return TABS
    return ("preprocessing", "boxes", "crops", "masks", "evaluation")


def read_upload(upload):
    source = resolve_input(upload, None)
    if source.path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Choose a PNG or JPEG chest X-ray.")
    image = read_native(source.path)
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 8:
        raise ValueError("Choose a readable PNG or JPEG chest X-ray.")
    return source, image


def verified_reference(source):
    from core.demo_assets import RAW
    for case in EXAMPLES:
        known = Input(RAW / "images" / f"{case}.png", case, case)
        if known.path.is_file() and known.paired and cmp(source.path, known.path, shallow=False):
            return Input(source.path, source.name, case)
    return source


def status(title, detail="", tone="neutral"):
    return (f'<div class="result-status {tone}"><strong>{escape(title)}</strong>'
            + (f"<span>{escape(detail)}</span>" if detail else "") + "</div>")


def empty(message="", tone="neutral"):
    return {"run_id": None, "status": status(message, tone=tone) if message else "",
            "images": [], "tabs": (), "prep": [], "boxes": [], "box_note": "",
            "crops": [], "crop_note": "", "organ_masks": [], "raw": [], "post": [], "mask_note": "",
            "landmark": None, "counts": "", "metrics": "", "evaluation_note": "",
            "choices": [], "png": None, "txt": None, "zip": None}


def upload_changed(upload):
    if not upload:
        return "", empty()
    try:
        source, image = read_upload(upload)
    except (ValueError, OSError, cv2.error):
        return "", empty("Choose a readable PNG or JPEG chest X-ray.", "error")
    h, w = image.shape[:2]
    return (f'<div class="input-caption" title="{escape(source.name)}"><strong>{escape(source.name)}</strong>'
            f"<span>{w:,} × {h:,} px</span></div>",
            {**empty(), "images": [(cv2.cvtColor(display(image), cv2.COLOR_BGR2RGB), "Original X-ray")]})


def mask_entries(folder, method, raw=False):
    paths = organ_paths(folder, method, raw)
    if method == "dual_box" and any(path.is_file() for path in paths.values()):
        paths["combined"] = folder / method / f"sam_{'raw' if raw else 'post'}_combined.png"
    return [(path, f"{METHODS[method]} · {ORGAN_LABELS[organ]}") for organ, path in paths.items()]


def view(root):
    report = read_json(root / "evaluation.json")
    rows = report["results"]["original"]
    mode = report["mode"]
    folder = root / "original"
    cache = root / "_preview"
    cache.mkdir(exist_ok=True)
    native = original_path(folder)
    overlays = available_overlays(root, report)
    images = [(preview(native, cache), "Original X-ray")]
    images.extend((preview(path, cache), METHODS[method]) for method, path in overlays.items())
    box_data, joint = identifiers(root)
    dual = rows.get("dual_box", {})
    notes = partial_messages(dual)
    detail = []
    for key, result in rows.items():
        state = result["detection_status"]
        if state == "complete":
            label = "Masks available" if key == "hybridgnet" else "Standard detection"
            if result["lung_area_px"] == 0:
                label = "Empty lung mask"
        else:
            label = "Partial detection" if state == "partial" else "Detection failed"
        if key == "dual_box" and any(item.get("provenance") for item in box_data["boxes"].values() if item):
            label = "Adaptive recovery" if state == "complete" else "Partial detection with adaptive recovery"
        elapsed = result.get("inference_ms")
        detail.append(f"{METHODS[key]} · {label}" + (f" · {elapsed/1000:.2f} s" if elapsed is not None else ""))
    if notes[0]:
        detail.append(notes[0].split(" Combined bounding box")[0])
    for side, info in ((box_data.get("diagnostics") or {}).get("recovery") or {}).get("recovered", {}).items():
        detail.append(f"{side.replace('_', ' ').capitalize()} recovered using adaptive detection (confidence {info['confidence']:.3f}).")
    if report["errors"]:
        detail.append(failure_message(report["errors"], report["device"]))
    if not overlays:
        detail.insert(0, "No segmentation overlay available.")
    mask_missing = any(result["lung_area_px"] in (None, 0) for result in rows.values())
    tone = "error" if not overlays or report["errors"] else "warning" if notes[0] or mask_missing else "success"
    state = {**empty(), "status": status(mode, " | ".join(detail), tone), "images": images}
    if not rows:
        return state
    active = sections(mode)
    if "single_box" not in rows and "dual_box" not in rows:
        active = sections(HYBRID)
    if "hybridgnet" not in rows:
        active = tuple(name for name in active if name != "landmarks")
    state["tabs"] = active
    state["prep"] = gallery_entries([(native, "Original X-ray")] + [
        (folder / "preprocessing" / f"{key}.png", label) for key, label in PREPROCESSING], cache
    ) if "preprocessing" in active else []

    box_paths, crops = [], []
    for key, label in BOX_LABELS.items():
        item = box_data.get("boxes", {}).get(key)
        if item:
            score = f" · {item['confidence']:.3f}" if "confidence" in item else ""
            recovered = " · recovered" if item.get("provenance") else ""
            box_paths.append((folder / "detection" / f"bbox_{key}.png", label + score + recovered))
            crops.append((folder / "crops" / f"crop_{key}.png", label + " ROI"))
    if box_paths:
        box_paths.append((folder / "detection/bbox_all.png", "All Dual Box detections"))
    if joint.get("original_xyxy"):
        box_paths.append((folder / "single_box/single_box_prompt.png",
                          f"Original Single Box · {joint['confidence']:.3f}"))
        crops.append((folder / "crops/crop_joint.png", "Original Single Box ROI"))
    joint_missing = "No joint lung box was detected." if joint and not joint.get("original_xyxy") else ""
    state.update(boxes=gallery_entries(box_paths, cache), crops=gallery_entries(crops, cache),
                 box_note=" ".join(filter(None, (notes[0], joint_missing))),
                 crop_note=" ".join(filter(None, (notes[1], "Joint ROI unavailable." if joint_missing else ""))),
                 mask_note=" ".join(filter(None, (notes[2], "Single Box mask unavailable." if joint_missing else ""))))
    for method in rows:
        if method == "hybridgnet":
            state["organ_masks"] = gallery_entries(mask_entries(folder, method), cache)
            state["landmark"] = preview(folder / "hybridgnet/landmarks_overlay.png", cache)
            counts = rows[method]["landmark_counts"]
            state["counts"] = (f"Right lung **{counts['right_lung']}** · Left lung **{counts['left_lung']}** · "
                               f"Heart **{counts['heart']}** · Total **{sum(counts.values())}**")
        else:
            state["raw"].extend(gallery_entries(mask_entries(folder, method, True), cache))
            state["post"].extend(gallery_entries(mask_entries(folder, method), cache))
    evaluation = []
    for method, result in rows.items():
        scores = final_metrics(result)
        evaluation.append([METHODS[method], *(format_value(scores.get(key), 1 if key == "hausdorff_pixels" else 4)
                                              for key in METRICS),
                           format_value(result["inference_ms"], 1)])
    state["metrics"] = report_table(["Method", *METRICS.values(), "Inference (ms)"], evaluation, "Current experiment metrics")
    state["evaluation_note"] = " ".join(filter(None, (PAIRED_NOTE if report["reference"] else UNPAIRED_NOTE, notes[3])))
    png_original = native if native.suffix == ".png" else folder / "original_lossless.png"
    choices = [(png_original, "Original X-ray")]
    choices += [(path, f"{METHODS[method]} overlay") for method, path in overlays.items()]
    choices += [(folder / "comparison.png", "Labeled comparison"), *box_paths, *crops]
    choices += [(folder / "preprocessing" / f"{key}.png", label) for key, label in PREPROCESSING]
    for method in rows:
        choices.extend((path, label + " · final") for path, label in mask_entries(folder, method))
        if method != "hybridgnet":
            choices.extend((path, label + " · raw") for path, label in mask_entries(folder, method, raw=True))
    if "hybridgnet" in rows:
        choices.append((folder / "hybridgnet/landmarks_overlay.png", "HybridGNet landmarks"))
    paths = {path: label for path, label in choices if path.is_file()}
    if paths:
        default = folder / "comparison.png" if (folder / "comparison.png").is_file() else next(iter(overlays.values()), next(iter(paths)))
        state.update(run_id=root.name, choices=[(label, path.relative_to(root).as_posix()) for path, label in paths.items()],
                     png=default.relative_to(root).as_posix(),
                     txt=str(root / f"{root.name}-summary.txt"), zip=str(root / f"{root.name}-experiment.zip"))
    return state


def experiment(upload, mode, device, readiness):
    if not upload:
        return empty("Please upload a chest X-ray.", "error")
    try:
        route(mode)
        source, _ = read_upload(upload)
    except (ValueError, OSError, cv2.error):
        return empty("Choose a readable PNG or JPEG chest X-ray and a supported model.", "error")
    needed = {HYBRID: ("HybridGNet",), SINGLE: ("Original YOLOv5m", "Meta SAM ViT-B"),
              DUAL_MODE: ("Fine-tuned YOLOv5m", "Meta SAM ViT-B"), COMPARE: tuple(readiness["models"])}
    missing = [key for key in needed[mode] if readiness["models"].get(key) != "Verified"]
    if missing:
        return empty(f"Required model assets unavailable: {', '.join(missing)}. Run setup and restart ChestVision.", "error")
    if device == "cuda" and not readiness["cuda"]:
        return empty("GPU execution is unavailable. Restart ChestVision in CPU mode.", "error")
    try:
        root = run(verified_reference(source), mode, False, device,
                   detection=DetectionSettings(profile=ADAPTIVE), presentation=True)
        return view(root)
    except (ValueError, TypeError, RuntimeError, OSError, cv2.error):
        LOGGER.exception("ChestVision experiment failed")
        return empty("Segmentation failed. Check the local application log.", "error")

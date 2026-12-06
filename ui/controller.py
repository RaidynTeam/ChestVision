"""Translate a session's current run into Gradio view state."""
import json
import re
from pathlib import Path

import cv2
import gradio as gr

from core.demo_assets import RUNS, resolve_input, EXAMPLES, COMPARE
from core.demo_export import artifacts
from core.detection_settings import DetectionSettings
from core.demo_runner import METHODS, run, organ_paths
from core.figure5 import read_native
from core.occlusion import occlude
from core.lung_boxes import scale_box
from ui.results import (METRIC_COLUMNS, ROBUST_COLUMNS, current_chart, display, format_value,
                        gallery_entries, metrics_rows, original_path, pictures, preview, report_table)


def input_preview(upload, example, enabled, x, y, width, height):
    try:
        source = resolve_input(upload, example)
        image = read_native(source.path)
        h, w = image.shape[:2]
        text = (f"**{source.name}** · {w:,} × {h:,} · {image.itemsize*8}-bit\n\n"
                + (f"NIH Montgomery · {EXAMPLES[example]}" if source.example else "Local upload · source unknown")
                + (" · Manual reference available" if source.paired else " · No manual reference"))
        occluded = None
        if enabled:
            hidden, geometry = occlude(image, x, y, width, height)
            occluded = cv2.cvtColor(display(hidden, 850), cv2.COLOR_BGR2RGB)
            text += f"\n\nOcclusion preview · {geometry['area_px']:,} pixels"
        return cv2.cvtColor(display(image, 850), cv2.COLOR_BGR2RGB), occluded, text
    except (ValueError, OSError, cv2.error) as error:
        return None, None, str(error)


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


def img(value=None, label=None, visible=True):
    return gr.update(value=value, label=label, visible=visible)


# Keep this order identical to layout.build's result bindings.
def empty(status="Choose a local example or upload an image. Results appear here after inference."):
    return [status, img(label="Original radiograph"), img(label="Segmentation overlay"),
            gr.update(visible=False), img(label="Original Single Box"), img(label="Dual Box"),
            img(label="Derived Single Box", visible=False), img(label="Manual lung masks", visible=False),
            img(label="Both lungs · derived"), img(label="Anatomical right"),
            img(label="Anatomical left"), img(label="All boxes"), [], {}, [], "", [], [], {}, [], {}, None, "",
            "", "<p>No current experiment.</p>", [], "", "", gr.update(choices=[], value=None),
            None, None, "", "", "", "", img(label="Manual SAM Prompt — Not Automatic YOLO Detection", visible=False)]


def mask_summary(result):
    states = [f"{organ.replace('_', ' ')}: {item['status'].replace('_', ' ')}"
              for organ, item in result.get("mask_details", {}).items() if item["status"] != "ok"]
    overlap = result["details"].get("overlap_original_pixels", {}).get("postprocessed", 0)
    if overlap:
        states.append(f"{overlap:,} px anatomical overlap")
    if result["lung_area_px"] == 0 and not states:
        states.append("empty mask")
    if result["lung_area_px"] is None and not states:
        states.append("mask unavailable")
    return "; ".join(states) if states else "Mask available"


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
        f"**{missing_text}** Combined bounding box unavailable.",
        f"**{missing_text}** " + " ".join(f"{label} ROI unavailable." for label in labels) + " Both-lung ROI unavailable.",
        f"**{missing_text}** " + " ".join(f"SAM {label.lower()} prompt missing." for label in labels),
        f"**{missing_text}** Available masks remain visible. Manual prompts are separate and do not count as YOLO detections.",
    )


def render(root, opacity=.43, heart=None, landmarks=True, contours=True, show_reference=True,
           right=True, left=True):
    if root is None:
        return empty()
    report = json.loads((root / "evaluation.json").read_text())
    results, main = report["results"], report["results"]["original"]
    if heart is None:
        heart = default_heart(report["mode"])
    images, cache = pictures(root, results, opacity, heart, landmarks, contours, right, left)
    partial = partial_messages(main.get("dual_box", {}))
    folder = root / "original"
    paired = report["reference"] is not None
    notes = []
    for key, result in main.items():
        state = "organ masks" if key == "hybridgnet" else result["detection_status"].replace("_", " ")
        notes.append(f"{METHODS[key]} · {state} · {mask_summary(result)}")
    if partial[0]:
        notes.append(partial[0])
    automatic = main.get("dual_box", {})
    recovered = {}
    box_file = root / "original/detection/bounding_boxes.json"
    if box_file.is_file():
        details = json.loads(box_file.read_text(encoding="utf-8"))
        recovered = ((details.get("diagnostics") or {}).get("recovery") or {}).get("recovered", {})
    if recovered:
        notes.extend(f"Adaptive recovery · {side.replace('_', ' ')} · confidence {item['confidence']:.6f} "
                     f"· admitted at {item['threshold']:.2f}"
                     for side, item in recovered.items())
    manual_request = automatic.get("manual_request")
    if manual_request and not manual_request.get("accepted"):
        notes.append(manual_request["reason"])
    notes.extend(f"{info['engine']} worker · {info.get('arm', 'job')} · {info['error']}"
                 for info in report["errors"])
    status = (f"**{report['filename']} · {report['device'].upper()}** · "
              + ("Paired manual reference" if paired else "No manual reference")
              + f" · {report['job_ms_before_zip']/1000:.1f} s full job before ZIP"
              + (" · Experimental settings" if report["experimental"] else "")
              + "\n\n" + ("\n".join("- " + note for note in notes) or "No model output was generated."))
    comparison = report["mode"] == COMPARE
    first = "hybridgnet" if comparison else next(iter(main), "")
    fifth = images.get("original-derived_single_box")
    box_metadata = folder / "detection/bounding_boxes.json"
    original_prompt = folder / "single_box/metadata.json"
    coordinates = {}
    if box_metadata.is_file():
        coordinates["Fine-tuned detector and derived enclosure"] = json.loads(box_metadata.read_text())
    if original_prompt.is_file():
        joint = json.loads(original_prompt.read_text())["prompt_provenance"]
        h, w = report["shape"]
        if joint["original_xyxy"]:
            joint["normalized_xyxy"] = scale_box(joint["original_xyxy"], w, h, 1, 1)
        coordinates["Actual joint prediction from original detector"] = joint
    boxes = gallery_entries([(folder / "single_box/single_box_prompt.png", "Original YOLO joint prediction")], cache)
    crops, dimensions = [], []
    for key, label in (("both", "Both lungs"), ("right", "Anatomical right"), ("left", "Anatomical left")):
        path = folder / "crops" / f"crop_{key}.png"
        box = coordinates.get("Fine-tuned detector and derived enclosure", {}).get("boxes", {}).get(key)
        if box and path.is_file():
            x, y, a, b = box["crop_xyxy"]
            crops.append((path, f"{label} · {a-x:,} × {b-y:,} px"))
            dimensions.append(f"{label} · {a-x:,} × {b-y:,} px")
    prep = gallery_entries([(original_path(folder), "Original")] + [
        (folder / "preprocessing" / f"{key}.png", label) for key, label in
        (("resized_256", "Resized · 256 × 256"), ("normalized", "Normalized"), ("clahe", "CLAHE"),
         ("gamma_corrected", "Gamma corrected"), ("stacked_3channel", "Three-channel stack"))], cache
    ) if (folder / "preprocessing").is_dir() else []
    raw, post, processing = [], [], {}
    for key, result in main.items():
        group = [(key, path) for key, path in organ_paths(folder, key, True).items()]
        ending = [(key, path) for key, path in organ_paths(folder, key).items()]
        if key == "dual_box":
            group.append(("combined", folder / "dual_box/sam_raw_combined.png"))
            ending.append(("combined", folder / "dual_box/sam_post_combined.png"))
        raw.extend((path, f"{METHODS[key]} · {organ.replace('_', ' ')}") for organ, path in group)
        if key != "hybridgnet":
            post.extend((path, f"{METHODS[key]} · {organ.replace('_', ' ')}") for organ, path in ending)
        if result.get("mask_details"):
            processing[METHODS[key]] = {organ: details["postprocessing"]
                                        for organ, details in result["mask_details"].items()}
    robustness = []
    rob_images = []
    if report["occlusion"] is not None:
        rob_images = [(images["original"], "Original input"),
                      (preview(original_path(root / "occluded"), cache), "Occluded input")]
        for item in report["robustness"]:
            key = item["method"]
            for arm in ("original", "occluded"):
                if image := images.get(f"{arm}-{key}"):
                    rob_images.append((image, f"{METHODS[key]} · {arm}"))
            robustness.append([METHODS[key],
                               format_value(item["original_area_px"], 0),
                               format_value(item["occluded_area_px"], 0),
                               format_value(item["area_change_px"], 0),
                               format_value(item["agreement_dice"]),
                               item["original_status"], item["occluded_status"],
                               mask_summary(results["original"][key]) if key in results["original"] else "worker failure",
                               mask_summary(results["occluded"][key]) if key in results["occluded"] else "worker failure"])
    fine_tuned_boxes = coordinates.get("Fine-tuned detector and derived enclosure", {}).get("boxes", {})
    box_panels = []
    for key, label in (("both", "Both lungs · derived"), ("right", "Anatomical right"),
                       ("left", "Anatomical left"), ("all", "All boxes")):
        entry = fine_tuned_boxes.get(key)
        if entry and "confidence" in entry:
            label += f" · {entry['confidence']:.3f}" + (" recovered" if entry.get("provenance") else "")
        path = preview(folder / "detection" / f"bbox_{key}.png", cache)
        box_panels.append(img(path, label, bool(path) or not partial[0]))
    match = report["occlusion"]
    rob_note = (f"Applied rectangle in original XYXY pixels: {match['xyxy']}. "
                + ("Both inputs use the same manual anatomy reference." if paired else "Agreement compares predictions.")
                if match else "")
    items = [path.relative_to(root).as_posix() for path in artifacts(root)]
    counts = main.get("hybridgnet", {}).get("landmark_counts") or {}
    landmark_note = (" · ".join(f"{key.replace('_',' ').title()} **{n}**" for key,n in counts.items())
                     + f" · Total **{sum(counts.values())}**" if counts else "Run HybridGNet to display organ landmarks.")
    return [status, img(images["original"], "Original radiograph"),
            img(images.get(f"original-{first}"), METHODS.get(first, "Segmentation overlay")),
            gr.update(visible=comparison), img(images.get("original-single_box"), "Original Single Box"),
            img(images.get("original-dual_box"), "Dual Box"),
            img(fifth, "Derived Single Box", bool(fifth)),
            img(images.get("reference"), "Manual lung masks", paired and show_reference),
            *box_panels,
            boxes, coordinates, gallery_entries(crops, cache), " · ".join(dimensions),
            prep, gallery_entries(raw, cache), processing, gallery_entries(post, cache),
            report["provenance"], images.get("landmarks"), landmark_note, report_table(METRIC_COLUMNS, metrics_rows(results), "Current image metric table"),
            current_chart(results), rob_images, report_table(ROBUST_COLUMNS, robustness, "Occlusion metrics"), rob_note,
            gr.update(choices=items, value=None), None, str(root / "ChestVision-experiment.zip"), *partial,
            img(images.get("original-manual_prompt"), METHODS["manual_prompt"],
                bool(images.get("original-manual_prompt")))]


def experiment(upload, example, mode, derived, device, gamma, clip, tiles, min_area,
               enabled, x, y, width, height, opacity, heart, landmarks, contours, show_reference,
               right, left, profile, confidence, nms_iou, resolution, manual_side, manual_xyxy):
    try:
        source = resolve_input(upload, example)
        root = run(source, mode, derived, device, (gamma, clip, tiles, min_area),
                   (x, y, width, height) if enabled else None,
                   detection=DetectionSettings(confidence, nms_iou, int(resolution), profile),
                   manual_side=manual_side, manual_xyxy=manual_xyxy)
        return root.name, *render(root, opacity, heart, landmarks, contours, show_reference, right, left)
    except (ValueError, TypeError, RuntimeError, OSError, cv2.error) as error:
        return None, *empty(f"**Experiment stopped.** {error}")


def filter_metrics(run_id, stage):
    root = safe_run(run_id)
    if root is None:
        return ""
    row = json.loads((root / "evaluation.json").read_text())
    rows = metrics_rows(row["results"])
    if stage == "Final masks":
        rows = [item for item in rows if item[2] != "raw" or item[1] == "HybridGNet"]
    elif stage == "Raw masks":
        rows = [item for item in rows if item[2] != "postprocessed"]
    return report_table(METRIC_COLUMNS, rows, "Current image metric table")

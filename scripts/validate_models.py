"""Execute one pretrained engine and save the research validation outputs."""
import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from core.contracts import HYBRID_HASH, ROOT, SIDES, YOLO_HASH
from core.metrics import box_iou, mask_box
from core.visualization import detection_overlay


EXAMPLES = ROOT / "assets" / "examples" / "montgomery" / "CXR_png"
GROUND_TRUTH = ROOT / "assets" / "ground_truth" / "montgomery"


def read_image(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot decode {path}")
    return gray


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    encoded.tofile(path)


def reference_masks(folder, image_path, shape, convention):
    if folder is None:
        return {}
    masks = {}
    for side in SIDES:
        anatomical = side.split("_")[0]
        if convention == "viewer":
            folder_side = "left" if anatomical == "right" else "right"
        else:
            folder_side = anatomical
        path = folder / (folder_side + "Mask") / image_path.name
        if not path.is_file():
            continue
        mask = read_image(path)
        if mask.shape != shape:
            raise ValueError(f"Reference shape mismatch for {path}")
        masks[side] = mask != 0
    return masks


def record_yolo(detections, gray, masks, folder):
    reference_boxes = {side: mask_box(mask) for side, mask in masks.items()}
    selected = {}
    bilateral = []
    for detection in detections:
        if detection.side in SIDES:
            selected.setdefault(detection.side, detection)
        else:
            bilateral.append(detection)
    scores = {
        side: box_iou(selected[side].box, box) if side in selected else None
        for side, box in reference_boxes.items()
    }
    combined_iou = None
    if bilateral and len(reference_boxes) == 2:
        right, left = (reference_boxes[side] for side in SIDES)
        combined = (min(right[0], left[0]), min(right[1], left[1]),
                    max(right[2], left[2]), max(right[3], left[3]))
        combined_iou = box_iou(bilateral[0].box, combined)
    save_png(folder / "detections.png",
             detection_overlay(gray, selected, reference_boxes, bilateral))
    return {
        "detections_after_nms": [asdict(detection) for detection in detections],
        "selected": {side: asdict(detection) for side, detection in selected.items()},
        "reference_xyxy": reference_boxes,
        "reference_box_iou": scores,
        "top_bilateral_box_iou_with_joint_reference": combined_iou,
    }


def record_hybrid(prediction, masks, folder):
    save_png(folder / "overlay.png", cv2.cvtColor(prediction.overlay_rgb, cv2.COLOR_RGB2BGR))
    for organ, mask in prediction.masks.items():
        save_png(folder / f"{organ}_mask.png", mask)
        np.savetxt(folder / f"{organ}_landmarks.csv", prediction.landmarks[organ],
                   fmt="%d", delimiter=",", header="x,y", comments="")
    dice = {}
    for side, reference in masks.items():
        foreground = prediction.masks[side] != 0
        dice[side] = float(2 * np.count_nonzero(foreground & reference)
                           / (np.count_nonzero(foreground) + np.count_nonzero(reference)))
    return {
        "landmark_counts": {organ: len(points) for organ, points in prediction.landmarks.items()},
        "mask_area_px": {organ: int(np.count_nonzero(mask)) for organ, mask in prediction.masks.items()},
        "reference_mask_dice": dice,
    }


def summarize(model, rows):
    successful = [row for row in rows if "error" not in row]
    result = {"images_tested": len(rows), "execution_errors": len(rows) - len(successful)}
    if successful:
        result["median_inference_ms"] = median(row["inference_ms"] for row in successful)
    if model == "yolo":
        for n, label in enumerate(("zero_lungs", "one_lung", "both_lungs")):
            result[label] = sum(len(row["selected"]) == n for row in successful)
        scores = [score for row in successful for score in row["reference_box_iou"].values()
                  if score is not None]
        result["images_with_any_raw_detection"] = sum(bool(row["detections_after_nms"]) for row in successful)
        result["images_with_bilateral_span"] = sum(
            any(detection["side"] == "bilateral_span" for detection in row["detections_after_nms"])
            for row in successful
        )
        joint_scores = [
            row["top_bilateral_box_iou_with_joint_reference"] for row in successful
            if row["top_bilateral_box_iou_with_joint_reference"] is not None
        ]
        result["mean_top_bilateral_iou_with_joint_reference"] = mean(joint_scores) if joint_scores else None
        annotated = sum(len(row["reference_box_iou"]) for row in successful)
        result["annotated_lungs"] = annotated
        result["scored_predicted_lungs"] = len(scores)
        result["mean_detected_box_iou"] = mean(scores) if scores else None
        result["mean_box_iou_missing_as_zero"] = sum(scores) / annotated if annotated else None
        result["boxes_iou_at_least_0_75"] = sum(score >= .75 for score in scores)
    else:
        result["images_segmented"] = len(successful)
        scores = [score for row in successful for score in row["reference_mask_dice"].values()]
        result["mean_lung_mask_dice"] = mean(scores) if scores else None
    return result


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("hybrid", "yolo"))
    parser.add_argument("--input", type=Path, default=EXAMPLES, help="PNG/JPEG file or directory.")
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--reference-sides", choices=("anatomical", "viewer"),
                        help="Folder labels are anatomical by default, viewer-side for Montgomery.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for output files.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--confidence", type=float, default=.70)
    parser.add_argument("--nms-iou", type=float, default=.60)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--resize", choices=("letterbox", "stretch"), default="letterbox")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.nms_iou <= 1 or args.image_size <= 0:
        parser.error("Thresholds must be in [0, 1] and image size must be positive.")
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    images = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        parser.error("No PNG/JPEG images found. Run scripts/setup_models.py --examples.")
    if len({path.stem.casefold() for path in images}) != len(images):
        parser.error("Input files must have unique stems.")
    reference = args.ground_truth
    if reference is None and args.input.resolve() == EXAMPLES:
        reference = GROUND_TRUTH
    convention = args.reference_sides or (
        "viewer" if reference is not None and reference.resolve() == GROUND_TRUTH else "anatomical"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access a CUDA device.")
    torch.set_num_threads(4)
    if args.model == "yolo":
        from core.yolo_detector import YoloDetector
        engine = YoloDetector(device, args.confidence, args.nms_iou, args.image_size, args.resize)
        settings = {"confidence": args.confidence, "nms_iou": args.nms_iou,
                    "image_size": args.image_size, "resize": args.resize, "sha256": YOLO_HASH}
    else:
        from core.hybridgnet_engine import HybridGNetEngine
        engine = HybridGNetEngine(device)
        settings = {"sha256": HYBRID_HASH, "image_size": 1024}

    settings["reference_sides"] = convention if reference is not None else None
    start = time.perf_counter()
    engine.load()
    load_ms = (time.perf_counter() - start) * 1000
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in images:
        row = {"image": path.name}
        rows.append(row)
        try:
            gray = read_image(path)
            row["height"], row["width"] = gray.shape
            masks = reference_masks(reference, path, gray.shape, convention)
            start = time.perf_counter()
            prediction = engine.predict(gray)
            row["inference_ms"] = round((time.perf_counter() - start) * 1000, 3)
            folder = args.output / path.stem
            folder.mkdir()
            if args.model == "yolo":
                row.update(record_yolo(prediction, gray, masks, folder))
            else:
                row.update(record_hybrid(prediction, masks, folder))
            print(f"{path.name} {row['inference_ms']:.1f} ms", flush=True)
        except (OSError, ValueError, RuntimeError) as error:
            row["error"] = str(error)
            print(f"{path.name} FAILED {error}", file=sys.stderr, flush=True)

    environment = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
        "dependencies": {name: version(name) for name in
                         ("torch", "torchvision", "opencv-python", "numpy", "scipy", "torch-geometric",
                          "pillow", "gradio", "matplotlib")},
    }
    summary = summarize(args.model, rows)
    report = {"model": args.model, "model_metadata": getattr(engine, "metadata", {}),
              "settings": settings, "environment": environment, "model_load_ms": round(load_ms, 3),
              "summary": summary, "images": rows}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(summary["execution_errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())

"""Run independent HybridGNet or article-inspired YOLOv5/SAM experiments."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from core.contracts import ROOT, SIDES, YOLO_HASH
from core.figure5 import (
    SIZE, Preprocessing, grayscale, normalize, prepare, read_native, write_png,
)
from core.lung_boxes import draw_box, export_boxes, scale_box
from core.mask_evaluation import mask_scores, postprocess, resize_mask
from scripts.validate_models import read_image


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def mask_png(path, mask):
    write_png(path, mask.astype(np.uint8) * 255)


def references(raw, case_id):
    return {side: read_native(raw / group / f"{case_id}.png") != 0
            for side, group in zip(SIDES, ("viewer_left", "viewer_right"), strict=True)}


def mask_overlay(image, masks):
    canvas = cv2.cvtColor(normalize(grayscale(image)), cv2.COLOR_GRAY2BGR)
    for side, color in zip(("combined", *SIDES),
                           ((30, 180, 255), (90, 210, 45), (255, 115, 55)), strict=True):
        if side in masks:
            pixels = canvas[masks[side]]
            canvas[masks[side]] = np.rint(pixels * .55 + np.asarray(color) * .45).astype(np.uint8)
    return canvas


def load_operating_point(validation, heldout):
    val, test = (json.loads(path.read_text()) for path in (validation, heldout))
    if (val["partition"] != "val" or test["partition"] != "test"
        or val["checkpoint_sha256"] != test["checkpoint_sha256"]
        or val["selected"]["confidence_threshold"] != test["selected"]["confidence_threshold"]
        or not val["selected"]["acceptance_passed"] or not test["selected"]["acceptance_passed"]):
        raise ValueError("Dual SAM needs a checkpoint that passed validation and untouched-test acceptance")
    checkpoint = Path(test["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    return checkpoint, test["checkpoint_sha256"], val["selected"]["confidence_threshold"]


def record_mask_results(predicted, shape, known, organ_keys, min_area):
    h, w = shape
    raw, cleaned, processing = {}, {}, {}
    for key in organ_keys:
        original, metadata = predicted.get(key, (np.zeros((SIZE, SIZE), dtype=bool), None))
        post, statistics_ = postprocess(original, min_area)
        raw[key], cleaned[key] = resize_mask(original, w, h), resize_mask(post, w, h)
        processing[key] = {
            "sam": metadata, "postprocessing": statistics_,
            "status": "missing_prompt" if metadata is None else
                      "empty_raw" if not original.any() else "empty_post" if not post.any() else "ok",
        }
    if organ_keys == SIDES:
        raw["combined"] = raw[SIDES[0]] | raw[SIDES[1]]
        cleaned["combined"] = cleaned[SIDES[0]] | cleaned[SIDES[1]]
    metrics = {}
    if known is not None:
        gt = {**known, "combined": known[SIDES[0]] | known[SIDES[1]]}
        for stage, predicted_stage in (("raw", raw), ("postprocessed", cleaned)):
            metrics[stage] = {key: mask_scores(mask, gt[key]) for key, mask in predicted_stage.items()}
    return raw, cleaned, processing, metrics


def write_sam_variant(image, run_dir, mode, prompts, prompt_provenance, prediction, gt, min_area):
    run_dir.mkdir()
    h, w = image.shape[:2]
    keys = SIDES if mode == "dual_box" else ("combined",)
    raw, post, processing, metrics = record_mask_results(prediction, (h, w), gt, keys, min_area)
    status = ("manual_prompt_only" if mode == "manual_prompt" else
              "complete" if len(prompts) == len(keys) else "partial" if prompts else "detection_failure")
    metadata = {
        "mode": mode, "detection_status": status, "prompt_provenance": prompt_provenance,
        "prompts_external_256_xyxy": prompts, "mask_details": processing,
    }
    if mode == "dual_box":
        metadata["overlap_original_pixels"] = {
            "raw": int(np.count_nonzero(raw[SIDES[0]] & raw[SIDES[1]])),
            "postprocessed": int(np.count_nonzero(post[SIDES[0]] & post[SIDES[1]])),
        }
        for key, label in zip((*SIDES, "combined"), ("right", "left", "combined"), strict=True):
            if key in prompts or key == "combined" and prompts:
                mask_png(run_dir / f"sam_raw_{label}.png", raw[key])
                mask_png(run_dir / f"sam_post_{label}.png", post[key])
        write_png(run_dir / "sam_overlay.png", mask_overlay(image, {key: post[key] for key in prompts}))
    elif prompts:
        manual = mode == "manual_prompt"
        prefix = "manual" if manual else "single_box"
        mask_png(run_dir / f"{prefix}_raw_mask.png", raw["combined"])
        mask_png(run_dir / f"{prefix}_postprocessed_mask.png", post["combined"])
        overlay = {prompt_provenance["side"]: post["combined"]} if manual else post
        write_png(run_dir / f"{prefix}_overlay.png", mask_overlay(image, overlay))
        preview = cv2.cvtColor(normalize(grayscale(image)), cv2.COLOR_GRAY2BGR)
        box = scale_box(prompts["combined"], SIZE, SIZE, w, h)
        if manual:
            label = "Manual SAM prompt"
        elif mode == "single_box":
            label = f"YOLO joint {prompt_provenance['confidence']:.3f}"
        else:
            label = "Derived joint box"
        draw_box(preview, "both", box, label)
        write_png(run_dir / f"{prefix}_prompt.png", preview)
    write_json(run_dir / "metadata.json", metadata)
    return {"metrics": metrics, "detection_status": status, "mask_details": processing}


def run_sam(path, image, target, gt, settings, sam, predictor, dual, min_area, include_derived=True,
            detection_settings=None, manual=None):
    h, w = image.shape[:2]
    folder = target / "preprocessing"
    folder.mkdir()
    start = time.perf_counter()
    resized, normalized, clahe, gamma, stack = prepare(image, settings)
    base_gray = read_image(path) if predictor is not None else None
    timings = {"preprocessing_ms": (time.perf_counter() - start) * 1000}
    for name, value in (("resized_256", resized), ("normalized", normalized), ("clahe", clahe),
                        ("gamma_corrected", gamma), ("stacked_3channel", cv2.cvtColor(stack, cv2.COLOR_RGB2BGR))):
        write_png(folder / f"{name}.png", value)

    variants = []
    if predictor is not None:
        start = time.perf_counter()
        baseline_candidates = predictor.predict(base_gray)
        joint = baseline_candidates[0] if baseline_candidates else None
        timings["original_yolo_ms"] = (time.perf_counter() - start) * 1000
        variants = [("single_box", {} if joint is None else
                     {"combined": scale_box(joint.box, w, h, SIZE, SIZE)},
                     {"source": "original YOLOv5m actual joint prediction", "checkpoint_sha256": YOLO_HASH,
                      "confidence": joint.confidence if joint else None, "original_xyxy": joint.box if joint else None,
                      "retained_detector_candidates": [asdict(item) for item in baseline_candidates],
                      "diagnostic": None if joint else "no box from the original joint detector at its operating point"})]
    if dual is not None:
        start = time.perf_counter()
        if detection_settings is None:
            detections, diagnostics = dual.predict(normalized, w, h), None
        else:
            detections, diagnostics = dual.predict_configured(image, normalized, detection_settings)
        timings["dual_yolo_ms"] = (time.perf_counter() - start) * 1000
        metadata = export_boxes(image, detections, target, dual.checkpoint, diagnostics)
        boxes = metadata["boxes"]
        variants.extend([
            ("derived_single_box", {"combined": boxes["both"]["preprocessing_xyxy"]} if boxes["both"] else {},
             {"source": "derived envelope of two individual detections", "checkpoint_sha256": dual.checksum}),
            ("dual_box", {side: boxes[key]["preprocessing_xyxy"]
                          for side, key in zip(SIDES, ("right", "left"), strict=True) if boxes[key]},
             {"source": "two individual YOLOv5m detections", "checkpoint_sha256": dual.checksum}),
        ])

    if not include_derived:
        variants = [variant for variant in variants if variant[0] != "derived_single_box"]

    manual_status = None
    if manual:
        manual_status = {**manual, "accepted": dual is not None and manual["side"] in metadata["missing"]}
        if manual_status["accepted"]:
            variants.append(("manual_prompt", {"combined": scale_box(manual["xyxy"], w, h, SIZE, SIZE)},
                             manual_status))
        else:
            manual_status["reason"] = "Manual prompts apply only to a lung missing from automatic Dual Box."
        write_json(target / "manual_prompt_request.json", manual_status)

    embeddings_before = sam.embeddings_computed
    if any(prompts for _, prompts, _ in variants):
        start = time.perf_counter()
        sam.prepare(stack)
        if sam.device.type == "cuda":
            torch.cuda.synchronize(sam.device)
        timings["sam_image_embedding_ms"] = (time.perf_counter() - start) * 1000
    output = {}
    for mode, prompts, provenance in variants:
        start = time.perf_counter()
        masks = sam.predict(prompts) if prompts else {}
        timings[mode + "_prompt_ms"] = (time.perf_counter() - start) * 1000
        output[mode] = write_sam_variant(image, target / mode, mode, prompts, provenance, masks,
                                         None if mode == "manual_prompt" else gt, min_area)
    return {"variants": output, "timings": timings,
            "embeddings_computed": sam.embeddings_computed - embeddings_before, "manual": manual_status}


def run_hybrid(path, target, gt, engine):
    image = read_image(path)
    start = time.perf_counter()
    result = engine.predict(image)
    elapsed = (time.perf_counter() - start) * 1000
    folder = target / "hybridgnet"
    folder.mkdir()
    for organ, mask in result.masks.items():
        write_png(folder / f"{organ}_mask.png", mask)
        np.savetxt(folder / f"{organ}_landmarks.csv", result.landmarks[organ], fmt="%d",
                   delimiter=",", header="x,y", comments="")
    write_png(folder / "overlay.png", cv2.cvtColor(result.overlay_rgb, cv2.COLOR_RGB2BGR))
    scores = {}
    if gt is not None:
        scores = {side: mask_scores(result.masks[side] != 0, gt[side]) for side in SIDES}
        scores["combined"] = mask_scores(
            (result.masks[SIDES[0]] != 0) | (result.masks[SIDES[1]] != 0), gt[SIDES[0]] | gt[SIDES[1]])
    return {"variants": {"hybridgnet": {"metrics": {"raw": scores}, "detection_status": "complete"}},
            "timings": {"hybrid_engine_ms": elapsed},
            "landmark_counts": {organ: len(points) for organ, points in result.landmarks.items()}}


def aggregate(rows):
    method_rows = {}
    for row in rows:
        for method, result in row.get("variants", {}).items():
            method_rows.setdefault(method, []).append(result)
    summary = {}
    for name, results in method_rows.items():
        metric_sets = {}
        for result in results:
            for stage, organs in result["metrics"].items():
                for organ, scores in organs.items():
                    metric_sets.setdefault(stage, {}).setdefault(organ, []).append(scores)
        averaged = {}
        for stage, organs in metric_sets.items():
            averaged[stage] = {}
            for organ, scores in organs.items():
                values = {}
                for metric in scores[0]:
                    numeric = [score[metric] for score in scores if score[metric] is not None]
                    values[metric] = (sum(numeric) if metric == "empty_prediction" else
                                      statistics.mean(numeric) if numeric else None)
                values["defined_hausdorff_cases"] = sum(score["hausdorff_pixels"] is not None for score in scores)
                averaged[stage][organ] = values
        summary[name] = {
            "case_count": len(results), "metrics": averaged,
            "detection_failures": sum(item["detection_status"] == "detection_failure" for item in results),
            "partial_detections": sum(item["detection_status"] == "partial" for item in results),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("hybrid", "sam"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--input", type=Path, help="Single PNG or JPEG with standard frontal orientation")
    parser.add_argument("--dataset", type=Path, default=ROOT / "assets/derived/montgomery-425")
    parser.add_argument("--raw", type=Path, default=ROOT / "assets/montgomery")
    parser.add_argument("--case", help="Limit a paired partition to one case ID")
    parser.add_argument("--partition", choices=("val", "test", "benchmark"), default="test")
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--heldout-detector-report", type=Path)
    parser.add_argument("--gamma", type=float, default=.8)
    parser.add_argument("--clip-limit", type=float, default=2.)
    parser.add_argument("--clahe-tiles", type=int, default=8)
    parser.add_argument("--min-area", type=int, default=64)
    args = parser.parse_args()
    settings = Preprocessing(args.gamma, args.clip_limit, args.clahe_tiles)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    if args.input:
        cases = [(args.input, None)]
    else:
        manifest = json.loads((args.dataset / "manifest.json").read_text())
        cases = [(args.raw / "images" / (item["id"] + ".png"), item["id"])
                 for item in manifest["cases"] if item["partition"] == args.partition
                 and (args.case is None or item["id"] == args.case)]
        if not cases:
            parser.error("No cases match the selected partition")
    model_load_start = time.perf_counter()
    if args.engine == "sam":
        from core.lung_detector import LungFieldDetector
        from core.sam_engine import SamEngine
        from core.yolo_detector import YoloDetector
        from scripts.setup_sam import REVISION, SAM_SHA256

        base = YoloDetector(device)
        sam = SamEngine(device)
        dual = None
        if args.validation_report or args.heldout_detector_report:
            if not args.validation_report or not args.heldout_detector_report:
                parser.error("Provide both validation and untouched-test detector reports")
            checkpoint, checksum, threshold = load_operating_point(
                args.validation_report, args.heldout_detector_report)
            dual = LungFieldDetector(checkpoint, checksum, device, confidence=threshold)
            dual.load()
        base.load()
        sam.load()
        provenance = {"sam_sha256": SAM_SHA256, "sam_revision": REVISION,
                      "base_detector_sha256": YOLO_HASH, "dual_decoder_enabled": dual is not None}
    else:
        from core.hybridgnet_engine import HybridGNetEngine
        from core.contracts import HYBRID_HASH

        hybrid = HybridGNetEngine(device)
        hybrid.load()
        provenance = {"hybridgnet_sha256": HYBRID_HASH}

    load_ms = (time.perf_counter() - model_load_start) * 1000
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path, case_id in cases:
        row = {"id": path.stem}
        rows.append(row)
        target = args.output / path.stem
        target.mkdir()
        try:
            image = read_native(path)
            gt = references(args.raw, case_id) if case_id else None
            write_png(target / "original.png", image)
            if args.engine == "sam":
                result = run_sam(path, image, target, gt, settings, sam, base, dual, args.min_area)
            else:
                result = run_hybrid(path, target, gt, hybrid)
            row.update(result)
            row.update({"original_shape": image.shape, "native_dtype": str(image.dtype)})
            write_json(target / "metadata.json", row)
            print(f"{path.stem} complete", flush=True)
        except (ValueError, RuntimeError, OSError, cv2.error) as error:
            row["error"] = str(error)
            write_json(target / "metadata.json", row)
            print(f"{path.stem} FAILED: {error}", flush=True)
    summary = aggregate(rows)
    timing_samples = {}
    for row in rows:
        for key, ms in row.get("timings", {}).items():
            timing_samples.setdefault(key, []).append(ms)
    timings = {key: {"median_ms": statistics.median(values), "mean_ms": statistics.mean(values)}
               for key, values in timing_samples.items()}
    report = {"device": str(device), "partition": args.partition if not args.input else "external",
              "load_ms": load_ms, "settings": asdict(settings), "provenance": provenance,
              "execution_errors": sum("error" in row for row in rows), "case_count": len(rows),
              "summary": summary, "timing_summary": timings, "images": rows}
    write_json(args.output / "results.json", report)
    print(json.dumps({"summary": summary, "timings": timings}, indent=2))
    return int(report["execution_errors"] > 0)


if __name__ == "__main__":
    sys.exit(main())

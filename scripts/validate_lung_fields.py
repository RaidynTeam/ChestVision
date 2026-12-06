"""Evaluate YOLOv5 class-specific AP and acceptance rules on fixed partitions."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from core.contracts import ROOT, SIDES
from core.figure5 import read_native
from core.lung_detector import LungFieldDetector
from core.lung_boxes import group_detections
from core.metrics import box_iou


def operating_point(records, threshold):
    pair_counts = [0, 0, 0]
    per_side = {side: [] for side in SIDES}
    duplicates = false_positives = matched = 0
    confidence = []
    cases = []
    for case, predictions, _ in records:
        passing = [item for item in predictions if item.confidence >= threshold]
        selected, _ = group_detections(passing, case["width"], case["height"])
        good = 0
        for side in SIDES:
            reference = case["boxes_xyxy"][side]
            if side in selected:
                box, score = selected[side]
                iou = box_iou(box, reference)
                confidence.append(score)
            else:
                iou = 0.
            per_side[side].append(iou)
            good += iou >= .50
            ranked = sorted((p for p in passing if p.side == side), key=lambda p: -p.confidence)
            valid = [item for item in ranked if box_iou(item.box, reference) >= .50]
            matched += bool(valid)
            duplicates += max(0, len(valid) - 1)
            false_positives += len(ranked) - bool(valid)
        pair_counts[good] += 1
        cases.append({
            "id": case["id"], "correct_lungs": good, "selected": selected,
            "right_iou": per_side[SIDES[0]][-1], "left_iou": per_side[SIDES[1]][-1],
        })
    right, left = (statistics.mean(per_side[side]) for side in SIDES)
    both = pair_counts[2] / len(records)
    return {
        "confidence_threshold": threshold, "images": len(records), "both_correct": pair_counts[2],
        "one_correct": pair_counts[1], "zero_correct": pair_counts[0],
        "false_positives_including_duplicates": false_positives, "duplicates": duplicates,
        "right_box_iou": right, "left_box_iou": left, "mean_box_iou": (right + left) / 2,
        "precision_at_iou50": matched / (matched + false_positives) if matched + false_positives else 0.,
        "recall_at_iou50": matched / (2 * len(records)),
        "mean_selected_confidence": statistics.mean(confidence) if confidence else None,
        "acceptance_passed": both >= .90 and (right + left) / 2 >= .80,
        "cases": cases,
    }


def average_precision(records):
    from val import process_batch
    from utils.metrics import ap_per_class

    qualities = torch.linspace(.50, .95, 10)
    matches, scores, predictions, targets = [], [], [], []
    for case, detections, _ in records:
        labels = torch.tensor([[cid, *case["boxes_xyxy"][side]] for cid, side in enumerate(SIDES)])
        predicted = torch.tensor([[*item.box, item.confidence, item.class_id] for item in detections]).reshape(-1, 6)
        matches.append(process_batch(predicted, labels, qualities).numpy())
        scores.extend(predicted[:, 4].tolist())
        predictions.extend(predicted[:, 5].tolist())
        targets.extend(labels[:, 0].tolist())
    _, _, _, _, _, ap, _ = ap_per_class(np.concatenate(matches), np.array(scores),
                                         np.array(predictions), np.array(targets), names=dict(enumerate(SIDES)))
    return {"mAP50": float(ap[:, 0].mean()) if ap.size else 0.,
            "mAP50_95": float(ap.mean()) if ap.size else 0.}


def evaluate(dataset, dataset_partition, checkpoint, digest, device, threshold, output):
    torch.set_num_threads(4)
    examples = json.loads((dataset / "manifest.json").read_text())["cases"]
    detector = LungFieldDetector(checkpoint, digest, device, confidence=.001)
    detector.load()
    records = []
    for sample in examples:
        if sample["partition"] != dataset_partition:
            continue
        image = read_native(dataset / "images" / dataset_partition / (sample["id"] + ".png"))
        start = time.perf_counter()
        predictions = detector.predict(image, sample["width"], sample["height"])
        records.append((sample, predictions, (time.perf_counter() - start) * 1000))
    if not records:
        raise ValueError(f"No cases in {dataset_partition}")
    points = [operating_point(records, value)
              for value in ([.70, .60, .50, .40, .30, .20] if threshold is None else [threshold])]
    best = points[0]
    if threshold is None and not best["acceptance_passed"]:
        best = max(points, key=lambda point: (
            point["acceptance_passed"], point["both_correct"], point["mean_box_iou"],
            -point["false_positives_including_duplicates"], point["confidence_threshold"]
        ))
    report = {
        "partition": dataset_partition, "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest, "device": str(device), "nms_iou": .60, "ap_confidence_floor": .001,
        **average_precision(records), "selected": best,
        "mean_inference_ms": statistics.mean(record[2] for record in records),
        "median_inference_ms": statistics.median(record[2] for record in records),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "trials": [{key: value for key, value in point.items() if key != "cases"} for point in points],
        "predictions": [{"id": case["id"], "reference": case["boxes_xyxy"], "inference_ms": ms,
                         "predictions": [asdict(item) for item in predictions]}
                        for case, predictions, ms in records]
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"predictions", "trials", "selected"}}, indent=2))
    print(json.dumps({key: value for key, value in best.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "assets/derived/montgomery-425")
    parser.add_argument("--partition", choices=("val", "test", "benchmark"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--operating-point", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    digest = json.loads(args.training_summary.read_text())["best_sha256"]
    threshold = None
    if args.partition != "val" and not args.operating_point:
        parser.error("Freeze a threshold on the validation partition before evaluating test cases")
    if args.operating_point:
        calibration = json.loads(args.operating_point.read_text())
        if calibration["partition"] != "val" or calibration["checkpoint_sha256"] != digest:
            parser.error("Operating point must come from this checkpoint's validation partition")
        threshold = calibration["selected"]["confidence_threshold"]
    evaluate(args.dataset, args.partition, args.checkpoint, digest, torch.device(args.device),
             threshold, args.output)

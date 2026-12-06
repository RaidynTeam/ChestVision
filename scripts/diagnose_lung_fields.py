"""Audit the frozen YOLOv5m detector without changing any benchmark."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from core.contracts import SIDES
from core.demo_assets import DUAL, DUAL_HASH
from core.figure5 import read_native, resized_normalized, write_png
from core.lung_boxes import export_boxes, group_detections
from core.lung_detector import LungFieldDetector
from scripts.segment_lungs import write_json

THRESHOLDS = (.70, .60, .50, .40, .30, .20, .15, .10)


def diagnose(image_path, output, device, sizes):
    image = read_native(image_path)
    h, w = image.shape[:2]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(image_path, output / ("original" + image_path.suffix.lower()))
    detector = LungFieldDetector(DUAL, DUAL_HASH, device)
    detector.load()
    from utils.general import xywh2xyxy

    results = []
    for size in sizes:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _, square = resized_normalized(image, size)
        stage = output / str(size)
        stage.mkdir()
        write_png(stage / "normalized.png", square)
        start = time.perf_counter()
        predictions = detector.forward(square)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency = (time.perf_counter()-start)*1000
        data = predictions[0]
        xyxy = xywh2xyxy(data[:, :4]).cpu().numpy()
        scores = (data[:, 4:5]*data[:, 5:7]).cpu().numpy()
        values = data.cpu().numpy()
        best_class = scores.argmax(axis=1)
        columns = ["anchor", "x1", "y1", "x2", "y2", "objectness", "class_right", "class_left",
                   "confidence_right", "confidence_left", "best_class"]
        with (stage / "pre_nms.csv").open("w", newline="", encoding="utf-8") as file:
            table = csv.writer(file)
            table.writerow(columns)
            for i, (box, raw, confidence, cid) in enumerate(zip(xyxy, values, scores, best_class, strict=True)):
                table.writerow([i, *box, *raw[4:], *confidence, SIDES[int(cid)]])
        summary = {"size": size, "forward_ms": latency,
                   "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device)/2**20
                   if device.type == "cuda" else None,
                   "best_class_max": {side: float(scores[best_class==i,i].max(initial=0))
                                      for i,side in enumerate(SIDES)},
                   "all_anchor_class_max": dict(zip(SIDES, scores.max(axis=0).tolist(), strict=True)),
                   "settings": []}
        for threshold in THRESHOLDS:
            subfolder = stage / f"confidence-{threshold:.2f}"
            subfolder.mkdir()
            rows = detector.nms(predictions, threshold, .60)[0].cpu().numpy()
            kept = {tuple(row[:4]) + (int(row[5]),) for row in rows}
            detections, invalid = detector.decode(rows, w, h, size)
            selected, _ = group_detections(detections, w, h)
            outcome = export_boxes(image, detections, subfolder, detector.checkpoint)
            with (subfolder / "filter_audit.csv").open("w", newline="", encoding="utf-8") as file:
                table = csv.writer(file)
                table.writerow(["anchor", "class", "score", "reason"])
                for i, (box, raw, confidence, cid) in enumerate(zip(xyxy, values, scores, best_class, strict=True)):
                    reason = ("objectness below threshold" if raw[4] <= threshold else
                              "class confidence below threshold" if confidence[cid] <= threshold else
                              "retained after NMS" if tuple(box)+(int(cid),) in kept else
                              "suppressed by NMS or candidate limit")
                    table.writerow([i, SIDES[int(cid)], confidence[cid], reason])
            details = {"confidence": threshold, "post_nms_detector_rows": rows.tolist(),
                       "post_nms_valid": [asdict(item) for item in detections],
                       "invalid_after_clipping": invalid, "selected": selected, "missing": outcome["missing"]}
            write_json(subfolder / "filter_audit.json", details)
            summary["settings"].append({key: details[key] for key in ("confidence", "selected", "missing")})
        results.append(summary)
    with image_path.open("rb") as file:
        digest = hashlib.file_digest(file,"sha256").hexdigest()
    write_json(output / "summary.json", {"source":str(image_path), "sha256":digest,
             "ground_truth": None, "dimensions":[w,h], "device":str(device), "nms_iou":.60, "runs":results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sizes", nargs="+", type=int, default=[256], choices=[256,384,512,640])
    args = parser.parse_args()
    torch.set_num_threads(4)
    diagnose(args.image, args.output, torch.device(args.device), args.sizes)

"""Evaluate Adaptive Detection on the frozen validation split, not test or benchmark cases."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from core.contracts import ROOT, SIDES
from core.demo_assets import DUAL, DUAL_HASH, RAW
from core.detection_settings import ADAPTIVE, DetectionSettings
from core.figure5 import read_native, resized_normalized
from core.lung_boxes import group_detections
from core.lung_detector import LungFieldDetector
from core.metrics import box_iou
from core.occlusion import occlude
from scripts.segment_lungs import write_json

STRESS_RECTANGLE = (50, 18, 20, 24)


def evaluate(output, device):
    manifest = json.loads((ROOT / "assets/derived/montgomery-425/manifest.json").read_text())
    cases = [case for case in manifest["cases"] if case["partition"] == "val"]
    detector = LungFieldDetector(DUAL, DUAL_HASH, device)
    detector.load()
    rows = []
    for case in cases:
        original = read_native(RAW / "images" / (case["id"]+".png"))
        hidden, geometry = occlude(original, *STRESS_RECTANGLE)
        for arm, image in (("original", original), ("occluded", hidden)):
            h, w = image.shape[:2]
            _, square = resized_normalized(image)
            for settings in (DetectionSettings(), DetectionSettings(profile=ADAPTIVE)):
                started = time.perf_counter()
                detections, diag = detector.predict_configured(image, square, settings)
                selected, _ = group_detections(detections, w, h)
                metrics = {side: box_iou(selected[side][0], case["boxes_xyxy"][side])
                           if side in selected else 0. for side in SIDES}
                recovered = (diag["recovery"] or {}).get("recovered", {})
                rows.append({"id": case["id"], "arm": arm, "profile": settings.profile,
                             "selected": selected, "iou_by_side": metrics, "recovered": recovered,
                             "inference_ms": (time.perf_counter()-started)*1000,
                             "occlusion_xyxy": geometry["xyxy"] if arm == "occluded" else None})
    summary = {}
    for arm in ("original", "occluded"):
        for profile in (DetectionSettings().profile, ADAPTIVE):
            subset = [item for item in rows if item["arm"] == arm and item["profile"] == profile]
            summary[f"{arm}: {profile}"] = {
                "images": len(subset),
                "both_correct_iou50": sum(all(score >= .50 for score in item["iou_by_side"].values()) for item in subset),
                "mean_anatomical_iou": float(np.mean([list(item["iou_by_side"].values()) for item in subset])),
                "recovered_boxes": sum(len(item["recovered"]) for item in subset),
                "recovery_iou_below_50": sum(item["iou_by_side"][side] < .50
                                            for item in subset for side in item["recovered"]),
            }
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, {"split": "val", "stress_rectangle_pct": STRESS_RECTANGLE, "summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.output, torch.device(args.device))

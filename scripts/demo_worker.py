"""One isolated HybridGNet or YOLO/SAM worker for a local GUI experiment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if os.environ.get("CHESTVISION_OFFLINE") == "1":
    from core.loopback_only import guard
    guard()

import torch

from core.contracts import ROOT, HYBRID_HASH, YOLO_HASH
from core.demo_assets import DUAL, deploy_config, reference_paths
from core.figure5 import Preprocessing, read_native
from core.detection_settings import DetectionSettings
from scripts.segment_lungs import run_hybrid, run_sam, write_json
from scripts.setup_sam import REVISION, SAM_SHA256


def run(request):
    device = torch.device(request["device"])
    report = {"device": str(device), "results": {}}
    started = time.perf_counter()
    if request["engine"] == "hybrid":
        from core.hybridgnet_engine import HybridGNetEngine
        hybrid = HybridGNetEngine(device)
        hybrid.load()
        report["provenance"] = {"weights_sha256": HYBRID_HASH}
    else:
        from core.lung_detector import LungFieldDetector
        from core.sam_engine import SamEngine
        from core.yolo_detector import YoloDetector
        base = YoloDetector(device) if request["single"] else None
        dual = None
        if request["dual"]:
            checksum, confidence = deploy_config()
            dual = LungFieldDetector(DUAL, checksum, device, confidence=confidence, nms_iou=.60)
            dual.load()
        if base:
            base.load()
        sam = SamEngine(device)
        sam.load()
        report["provenance"] = {"meta_sam_revision": REVISION, "meta_sam_sha256": SAM_SHA256,
                                "original_yolo_sha256": YOLO_HASH if base else None,
                                "dual_yolo_sha256": dual.checksum if dual else None}
    report["model_load_ms"] = (time.perf_counter() - started) * 1000
    gt = None
    if request["paired"]:
        gt = dict(zip(("right_lung", "left_lung"),
                      [read_native(path) != 0 for path in reference_paths(request["paired"])], strict=True))
    detection = DetectionSettings(**request["detection"]) if request.get("detection") else None
    for arm, path in request["inputs"].items():
        target = Path(path).parent
        try:
            if request["engine"] == "hybrid":
                result = run_hybrid(Path(path), target, gt, hybrid)
            else:
                result = run_sam(Path(path), read_native(Path(path)), target, gt,
                                 Preprocessing(*request["advanced"][:3]), sam, base, dual,
                                 request["advanced"][3], include_derived=request["derived"],
                                 detection_settings=detection,
                                 manual=request.get("manual") if arm == "original" else None)
            report["results"][arm] = result
        except (RuntimeError, ValueError, OSError) as exc:
            report["results"][arm] = {"error": str(exc)}
    return report


if __name__ == "__main__":
    torch.set_num_threads(4)
    request_file = Path(sys.argv[1])
    request = json.loads(request_file.read_text(encoding="utf-8"))
    write_json(request_file.with_suffix(".report.json"), run(request))

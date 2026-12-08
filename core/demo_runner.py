"""Prepare immutable inputs and run the inference workers sequentially."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from core.contracts import ROOT, SIDES
from core.demo_assets import DEFAULTS, RUNS, route, reference_paths
from core.demo_export import make_archive
from core.detection_settings import ADAPTIVE, RECOVERY_THRESHOLDS, DetectionSettings, parse_manual
from core.figure5 import read_native, write_png
from core.occlusion import occlude
from scripts.segment_lungs import write_json

METHODS = {"hybridgnet": "HybridGNet", "single_box": "Original Single Box",
           "dual_box": "Dual Box", "derived_single_box": "Derived Single Box",
           "manual_prompt": "Manual SAM Prompt — Not Automatic YOLO Detection"}
COLORS = ((82, 205, 83), (255, 157, 36), (110, 93, 229))


class InferenceCancelled(Exception):
    """The caller cancelled the current inference."""


def stop_worker(worker, log):
    if worker.poll() is not None:
        return
    try:
        if os.name == "nt":
            # The Windows venv launcher can own the actual interpreter as a child.
            subprocess.run(
                ["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=15, check=False,
            )
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait()


def execute(root, engine, request, *, command=None, cancel=None, env=None):
    path = root / f"worker-{engine}.json"
    report = path.with_suffix(".report.json")
    log = root / f"worker-{engine}.log"
    write_json(path, request)
    args = command or [sys.executable, str(ROOT / "scripts/demo_worker.py")]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log.open("w", encoding="utf-8") as handle:
        try:
            with subprocess.Popen(
                [*args, str(path)], cwd=ROOT, env=env,
                stdout=handle, stderr=subprocess.STDOUT, creationflags=flags,
            ) as worker:
                try:
                    if cancel is None:
                        code = worker.wait(timeout=360)
                    else:
                        deadline = time.monotonic() + 360
                        while (code := worker.poll()) is None:
                            if cancel.wait(.15):
                                raise InferenceCancelled()
                            if time.monotonic() >= deadline:
                                raise subprocess.TimeoutExpired(args, 360)
                except InferenceCancelled:
                    stop_worker(worker, handle)
                    raise
                except subprocess.TimeoutExpired:
                    stop_worker(worker, handle)
                    return {"error": f"{engine} worker timed out after 6 minutes."}
        except (OSError, subprocess.SubprocessError) as error:
            return {"error": f"{engine} worker could not be executed: {error}"}
    if code or not report.is_file():
        message = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return {"error": message[-1] if message else f"{engine} worker stopped ({code})."}
    return json.loads(report.read_text(encoding="utf-8"))


def organ_paths(folder, method, raw=False):
    if method == "hybridgnet":
        return {key: folder / method / f"{key}_mask.png" for key in (*SIDES, "heart")}
    if method == "dual_box":
        stage = "raw" if raw else "post"
        return dict(zip(SIDES, (folder / method / f"sam_{stage}_{key}.png"
                                for key in ("right", "left")), strict=True))
    if method == "manual_prompt":
        metadata = json.loads((folder / method / "metadata.json").read_text(encoding="utf-8"))
        artifact = "manual_raw_mask.png" if raw else "manual_postprocessed_mask.png"
        return {metadata["prompt_provenance"]["side"]: folder / method / artifact}
    if method in ("single_box", "derived_single_box"):
        file = "single_box_raw_mask.png" if raw else "single_box_postprocessed_mask.png"
        return {"combined": folder / method / file}
    raise ValueError(f"Unknown result {method}")


def combined(folder, method):
    masks = [read_native(path) != 0 for key, path in organ_paths(folder, method).items()
             if key != "heart" and path.is_file()]
    if not masks:
        return None
    for extra in masks[1:]:
        masks[0] |= extra
    return masks[0]


def device_error(message, device):
    if device == "cuda" and any(term in message.lower() for term in
                               ("cuda", "cudnn", "out of memory", "cublas")):
        return f"CUDA failure. Select CPU retry to rerun this input. {message}"
    return message


def valid_reference(masks, shape):
    if not all(mask.shape == shape and np.any(mask) for mask in masks):
        raise ValueError("Reference masks must be nonempty and match the original image dimensions.")


def inference_time(method, timings):
    if method == "hybridgnet":
        return timings.get("hybrid_engine_ms")
    detector = "original_yolo_ms" if method == "single_box" else "dual_yolo_ms"
    return sum(timings.get(key, 0.) for key in
               ("preprocessing_ms", detector, "sam_image_embedding_ms", f"{method}_prompt_ms"))


def outcome(root, arms, workers, device):
    combined_masks = {}
    results = {arm: {} for arm in arms}
    settings_errors = []
    for engine, worker in workers.items():
        if worker.get("error"):
            settings_errors.append({"engine": engine, "error": device_error(worker["error"], device)})
        for arm, report in worker.get("results", {}).items():
            if report.get("error"):
                settings_errors.append({"engine": engine, "arm": arm, "error": device_error(report["error"], device)})
            for method, variant in report.get("variants", {}).items():
                folder = root / arm
                mask = combined(folder, method)
                if len(arms) == 2:
                    combined_masks[(arm, method)] = mask
                metadata = folder / method / "metadata.json"
                details = json.loads(metadata.read_text()) if metadata.is_file() else {}
                results[arm][method] = {
                    **variant, "details": details, "landmark_counts": report.get("landmark_counts"),
                    "manual_request": report.get("manual") if method == "dual_box" else None,
                    "lung_area_px": int(mask.sum()) if mask is not None else None,
                    "inference_ms": inference_time(method, report["timings"]),
                    "worker_model_load_ms": worker.get("model_load_ms"),
                    "embeddings_computed": report.get("embeddings_computed"),
                }
    robustness = []
    if len(arms) == 2:
        for method in dict.fromkeys([*results["original"], *results["occluded"]]):
            if method == "manual_prompt":
                continue
            a, b = combined_masks.get(("original", method)), combined_masks.get(("occluded", method))
            baseline, occluded = results["original"].get(method, {}), results["occluded"].get(method, {})
            intersection = int(np.count_nonzero(a & b)) if a is not None and b is not None else None
            count = int(a.sum() + b.sum()) if intersection is not None else None
            robustness.append({"method": method,
                               "original_area_px": baseline.get("lung_area_px"),
                               "occluded_area_px": occluded.get("lung_area_px"),
                               "area_change_px": int(b.sum()) - int(a.sum()) if count is not None else None,
                               "agreement_dice": (2*intersection/count if count else
                                                  1. if count == 0 else None),
                               "original_status": baseline.get("detection_status", "worker_failure"),
                               "occluded_status": occluded.get("detection_status", "worker_failure")})
    return results, settings_errors, robustness


def run(source, mode, derived, device, advanced=DEFAULTS, rectangle=None, executor=execute,
        *, detection=None, manual_side=None, manual_xyxy=None, presentation=False, runs_dir=None, stage=None):
    start = time.perf_counter()
    routing = route(mode, derived)
    if device not in {"cpu", "cuda"}:
        raise ValueError("Select CPU or CUDA.")
    gamma, clip, tiles, min_area = advanced
    if (not all(math.isfinite(x) for x in advanced) or not .1 <= gamma <= 4 or
            not .1 <= clip <= 16 or not 1 <= tiles <= 32 or not 0 <= min_area <= 8192):
        raise ValueError("Advanced processing values are outside the allowed ranges.")
    advanced = [float(gamma), float(clip), int(tiles), int(min_area)]
    image = read_native(source.path)
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 8:
        raise ValueError("Select a readable grayscale or RGB chest radiograph.")
    shape = image.shape[:2]
    uses_dual = any(dual for _, _, dual, _ in routing)
    manual = parse_manual(manual_side, manual_xyxy, shape[1], shape[0]) if uses_dual else None
    detection = (detection or DetectionSettings()).record() if uses_dual else None
    paired = source.example if source.paired else None
    root = (RUNS if runs_dir is None else runs_dir) / ("cv-" + uuid4().hex)
    baseline = root / "original"
    baseline.mkdir(parents=True)
    source_copy = baseline / f"input{source.path.suffix.lower()}"
    shutil.copyfile(source.path, source_copy)
    inputs, geometry = {"original": str(source_copy)}, None
    if paired:
        gt = [read_native(path) for path in reference_paths(paired)]
        valid_reference(gt, shape)
        references = root / "manual_reference"
        references.mkdir()
        for key, mask in zip(SIDES, gt, strict=True):
            write_png(references / f"{key}.png", mask)
    if rectangle is not None:
        image_b, geometry = occlude(image, *rectangle)
        hidden = root / "occluded"
        hidden.mkdir()
        write_png(hidden / "input.png", image_b)
        inputs["occluded"] = str(hidden / "input.png")
    depth = image.itemsize * 8
    del image
    config = {"id": root.name, "filename": source.name, "example": source.example,
              "reference": paired, "shape": list(shape), "bits": depth,
              "mode": mode, "device": device, "advanced": advanced, "detection_settings": detection, "manual": manual,
              "experimental": advanced != list(DEFAULTS) or bool(manual or detection and detection["experimental"]),
              "orientation": "Standard frontal display, patient right at viewer left",
              "occlusion": geometry, "reference_policy": "same native manual anatomy for both arms" if paired else None}
    if presentation and detection and detection["profile"] == ADAPTIVE:
        config["adaptive_recovery_thresholds"] = RECOVERY_THRESHOLDS
    write_json(root / "configuration.json", config)
    if stage is not None:
        stage("prepared")
    workers = {}
    for engine, single, dual, derived in routing:
        request = {"engine": engine, "single": single, "dual": dual, "derived": derived,
                   "inputs": inputs, "paired": paired, "device": device, "advanced": advanced,
                   "detection": {key: value for key, value in detection.items() if key != "experimental"}
                   if dual else None, "manual": manual if dual else None}
        workers[engine] = executor(root, engine, request)
    results, errors, robustness = outcome(root, inputs, workers, device)
    report = {**config, "results": results, "errors": errors, "robustness": robustness,
              "provenance": {key: value.get("provenance") for key, value in workers.items()},
              "job_ms_before_zip": (time.perf_counter()-start)*1000}
    if stage is not None:
        stage("finishing")
    if presentation:
        from core.presentation_export import prepare_presentation
        prepare_presentation(root, report)
    write_json(root / "evaluation.json", report)
    make_archive(root, f"{root.name}-experiment.zip" if presentation else "ChestVision-experiment.zip")
    return root

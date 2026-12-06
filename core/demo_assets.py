"""Frozen research assets and presentation preflight."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

from core.contracts import ROOT, HYBRID_HASH, YOLO_HASH
from core.runtime import verify_checkpoint
from scripts.setup_models import HYBRID_REF, YOLO_REF
from scripts.setup_sam import CHECKPOINT, SAM_SHA256, verify_source

RUNS = ROOT / "outputs/gui_runs"
UPLOADS = ROOT / ".cache/gradio"
RAW = ROOT / "assets/montgomery"
FROZEN = ROOT / "assets/frozen"
VAL = FROZEN / "detector-validation.json"
TEST = FROZEN / "detector-test.json"
BENCH_SAM = FROZEN / "sam-benchmark.json"
BENCH_HYBRID = FROZEN / "hybridgnet-benchmark.json"
DUAL = ROOT / "models/yolo/yolov5_lung_fields_best.pt"
DUAL_HASH = "828a3600f123a5778709a955ea4ed2036dac052f9f93ac6765fece762fbdd3a3"

HYBRID = "HybridGNet"
SINGLE = "YOLOv5 + SAM ViT-B — Single Box"
DUAL_MODE = "YOLOv5 + SAM ViT-B — Dual Box"
COMPARE = "Compare All"
MODES = (HYBRID, SINGLE, DUAL_MODE, COMPARE)
EXAMPLES = {
    "MCUCXR_0019_0": "Strong example · held-out",
    "MCUCXR_0251_1": "Challenging example · held-out",
    "MCUCXR_0068_0": "Single-box limitations · held-out",
    "MCUCXR_0001_0": "Regression example · prior benchmark",
}
DEFAULTS = (.8, 2., 8, 64)


@dataclass(frozen=True)
class Input:
    path: Path
    name: str
    example: str | None = None

    @property
    def paired(self):
        return bool(self.example and all(path.is_file() for path in reference_paths(self.example)))


def reference_paths(example):
    return [RAW / side / f"{example}.png" for side in ("viewer_left", "viewer_right")]


def resolve_input(upload, example):
    if upload:
        path = Path(upload)
        resolved = path.resolve()
        if not resolved.is_relative_to(UPLOADS.resolve()) or not resolved.is_file():
            raise ValueError("Select an image using the upload control.")
        return Input(resolved, path.name)
    if example in EXAMPLES:
        path = RAW / "images" / f"{example}.png"
        if path.is_file():
            return Input(path, path.name, example)
        raise ValueError(f"Local example {example} is missing.")
    raise ValueError("Choose a local example or upload a PNG or JPEG.")


def route(mode, derived=False):
    if mode == HYBRID:
        return (("hybrid", False, False, False),)
    if mode == SINGLE:
        return (("sam", True, False, False),)
    if mode == DUAL_MODE:
        return (("sam", False, True, False),)
    if mode == COMPARE:
        return (("hybrid", False, False, False), ("sam", True, True, bool(derived)))
    raise ValueError("Unknown model choice.")


def deploy_config():
    from scripts.segment_lungs import load_operating_point

    checkpoint, digest, confidence = load_operating_point(VAL, TEST)
    if checkpoint != DUAL or digest != DUAL_HASH or confidence != .70:
        raise ValueError("The deployment reports no longer match the frozen detector operating point.")
    for report in (VAL, TEST):
        if json.loads(report.read_text())["nms_iou"] != .60:
            raise ValueError("The deployment reports must use frozen NMS IoU 0.60.")
    return digest, confidence


def _validate_yolo_source():
    revision = subprocess.check_output(
        ["git", "-C", str(ROOT / "third_party/yolov5"), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != YOLO_REF:
        raise ValueError(f"Expected YOLOv5 revision {YOLO_REF}, found {revision}.")


def _hybrid_source():
    # The official Space is locally materialized without .git. Pin its three
    # executable model modules by hash, in addition to the documented revision.
    for rel, digest in HYBRID_SOURCE_HASHES.items():
        verify_checkpoint(ROOT / "third_party/hybridgnet" / rel, digest)


HYBRID_SOURCE_HASHES = {
    "app.py": "44ef94e5175010da0d461e5b3dc939b55cfbd6902c76424cda5d428d0fce9149",
    "models/HybridGNet2IGSC.py": "0779fd82e289a99b9d3b53bee7a2d912e89d49b3c2999f38808ca65aec357105",
    "models/modelUtils.py": "f06da365936501202cd98989fb3262fe48a9b685937a4d6fbda09fa1f2cdde28",
    "utils/utils.py": "a92f5ba0fa2f8b4e7f527a6971118878869e915c877a68db7be0d286e85fdb48"
}


def readiness():
    import importlib.metadata
    import torch

    def weights(path, digest, check):
        verify_checkpoint(path, digest)
        check()
    checks = {
        "HybridGNet": lambda: weights(ROOT / "models/hybridgnet/weights.pt", HYBRID_HASH, _hybrid_source),
        "Original YOLOv5m": lambda: weights(ROOT / "models/yolo/lung_detection.pt", YOLO_HASH, _validate_yolo_source),
        "Fine-tuned YOLOv5m": lambda: weights(DUAL, DUAL_HASH, deploy_config),
        "Meta SAM ViT-B": lambda: weights(CHECKPOINT, SAM_SHA256, verify_source),
    }
    status = {}
    for model, check in checks.items():
        try:
            check()
            status[model] = "Verified"
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            status[model] = f"Unavailable: {error}"
    examples = {key: (RAW / "images" / f"{key}.png").is_file() and all(
        path.is_file() for path in reference_paths(key)) for key in EXAMPLES}
    versions = {name: importlib.metadata.version(name) for name in
                ("gradio", "torch", "torchvision", "opencv-python", "numpy", "scipy", "torch-geometric")}
    if versions["gradio"] != "5.42.0":
        raise RuntimeError(f"Expected Gradio 5.42.0, found {versions['gradio']}.")
    return {"models": status, "examples": examples, "dependencies": versions,
            "cuda": torch.cuda.is_available(), "hybrid_revision": HYBRID_REF}

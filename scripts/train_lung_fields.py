"""Fine-tune a validated, pinned Ultralytics YOLOv5m initialization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from core.contracts import ROOT, YOLO_HASH
from core.runtime import activate_upstream, verify_checkpoint


TRAIN_HYP = {
    "lr0": .002, "lrf": .10, "momentum": .9, "weight_decay": .0005,
    "warmup_epochs": 2., "warmup_momentum": .8, "warmup_bias_lr": .02,
    "box": .08, "cls": .5, "cls_pw": 1., "obj": 1., "obj_pw": 1.,
    "iou_t": .20, "anchor_t": 4., "fl_gamma": 0.,
    "hsv_h": 0., "hsv_s": 0., "hsv_v": .18,
    "degrees": 10., "translate": .08, "scale": .15, "shear": 0., "perspective": 0.,
    "flipud": 0., "fliplr": 0., "mosaic": 0., "mixup": 0., "copy_paste": 0.,
}


def local_amp_check(model):
    parameter = next(model.parameters())
    if not parameter.is_cuda:
        return False
    training = model.training
    x = torch.linspace(0, 1, 256 * 256, device=parameter.device).reshape(1, 1, 256, 256)
    x = x.expand(1, 3, 256, 256).contiguous()
    try:
        model.eval()
        with torch.no_grad():
            native = model(x)[0]
            with torch.autocast(device_type="cuda"):
                autocast = model(x)[0]
        return bool(torch.isfinite(autocast).all() and torch.allclose(
            native, autocast.float(), atol=.10, rtol=.06))
    finally:
        model.train(training)


def train_run(args):
    initialization = ROOT / "models/yolo/lung_detection.pt"
    verify_checkpoint(initialization, YOLO_HASH)
    activate_upstream("yolov5")
    if args.output.exists() or not args.output.resolve().is_relative_to(ROOT / "outputs"):
        raise ValueError("Choose a new training directory under outputs/")
    workspace = args.output.resolve()
    workspace.parent.mkdir(parents=True, exist_ok=True)
    data = args.data.resolve()
    hyp = workspace.parent / f"{workspace.name}-hyp.yaml"
    hyp.write_text(yaml.safe_dump(TRAIN_HYP, sort_keys=False), encoding="utf-8")
    config_dir = ROOT / ".cache/yolov5"
    config_dir.mkdir(parents=True, exist_ok=True)
    arial = Path(os.environ["WINDIR"]) / "Fonts" / "arial.ttf"
    if arial.is_file() and not (config_dir / "Arial.ttf").exists():
        shutil.copyfile(arial, config_dir / "Arial.ttf")
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    os.environ["COMET_MODE"] = "DISABLED"
    torch.set_num_threads(4)

    import train as stock
    from utils import general

    # v7.0 predates PyTorch's weights-only default. Permit only the hash-verified
    # publisher checkpoint and best/last files produced by this invocation.
    load = torch.load
    generated = {workspace / "weights" / name for name in ("best.pt", "last.pt")}

    def load_local(file, *positional, **kwargs):
        if isinstance(file, (str, Path)):
            path = Path(file).resolve()
            if path == initialization or path in generated:
                kwargs.setdefault("weights_only", False)
        return load(file, *positional, **kwargs)

    # The v7.0 visualization calls Pillow's removed getsize method.
    from PIL import ImageFont

    def font_size(font, text):
        left, _, right, bottom = font.getbbox(text)
        return right - left, bottom

    if not hasattr(ImageFont.FreeTypeFont, "getsize"):
        ImageFont.FreeTypeFont.getsize = font_size
    amp_checked = False

    def check_amp(model):
        nonlocal amp_checked
        amp_checked = not args.no_amp and local_amp_check(model)
        return amp_checked

    stock.check_git_status = lambda: None
    stock.check_requirements = lambda: None
    stock.check_amp = check_amp
    offline_check_dataset = general.check_dataset
    stock.check_dataset = lambda path: offline_check_dataset(path, autodownload=False)
    torch.load = load_local
    start = time.perf_counter()
    if args.device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    try:
        options = stock.parse_opt(known=True)
        for key, value in {
            "weights": str(initialization), "data": str(data), "epochs": args.epochs,
            "batch_size": args.batch, "imgsz": 256, "hyp": str(hyp), "workers": 0,
            "device": args.device, "seed": args.seed, "patience": args.patience,
            "optimizer": "AdamW", "project": str(workspace.parent), "name": workspace.name,
            "exist_ok": False, "cos_lr": True, "cache": "ram",
        }.items():
            setattr(options, key, value)
        stock.main(options)
    finally:
        torch.load = load
    with (workspace / "weights/best.pt").open("rb") as stream:
        best_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "elapsed_seconds": time.perf_counter() - start, "initialization_sha256": YOLO_HASH,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if args.device != "cpu" else None,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if args.device != "cpu" else None,
        "mixed_precision": amp_checked,
        "best_sha256": best_digest,
    }
    (workspace / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "assets/derived/montgomery-425/montgomery.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=425)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    saved = sys.argv
    sys.argv = [saved[0]]
    train_run(args)

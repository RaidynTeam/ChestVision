"""Generate stratified Montgomery train/validation/test data for YOLOv5."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

from core.contracts import ROOT, SIDES
from core.figure5 import read_native, resized_normalized, write_png
from core.lung_boxes import yolo_label
from core.metrics import mask_box
from scripts.acquire_montgomery import LAYOUT, MONTGOMERY
from scripts.setup_models import CASES


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def case_list(files, seed):
    names = sorted(files)
    patients = [name.split("_")[1] for name in names]
    if len(set(patients)) != len(names):
        raise ValueError("Patient/case group repeated")
    rng = random.Random(seed)
    examined = {f"MCUCXR_{case}" for case in CASES}
    splits = {name: "benchmark" for name in names if name in examined}
    for group in ("0", "1"):
        eligible = [name for name in names if name.endswith("_" + group) and name not in examined]
        rng.shuffle(eligible)
        boundary = round(.70 * len(eligible))
        validation_end = boundary + round(.15 * len(eligible))
        for index, name in enumerate(eligible):
            splits[name] = (
                "train" if index < boundary else "val" if index < validation_end else "test"
            )
    if splits.keys() != set(names):
        raise ValueError("Invalid group suffixes in NIH names")
    return splits


def ensure_unique(records):
    for key in ("image_sha256", "decoded_sha256", "training_pixels_sha256"):
        hashes = [record[key] for record in records]
        if len(set(hashes)) != len(hashes):
            raise ValueError(f"Repeated image under {key}; resolve duplicate case groups before training")


def make_case(task):
    name, split, source, output = task
    paths = {key: source / key / f"{name}.png" for key in LAYOUT}
    image = read_native(paths["images"])
    if image.ndim != 2:
        raise ValueError(f"Unexpected non-grayscale NIH image: {name}")
    height, width = image.shape
    boxes, annotations = {}, []
    centers = []
    for class_id, key in enumerate(("viewer_left", "viewer_right")):
        mask = read_native(paths[key])
        if mask.shape != image.shape:
            raise ValueError(f"Mask size mismatch: {paths[key]}")
        fg = mask != 0
        box = mask_box(fg)
        boxes[SIDES[class_id]] = box
        centers.append(float(np.nonzero(fg)[1].mean()))
        annotations.append(f"{class_id} " + " ".join(
            f"{value:.10f}" for value in yolo_label(box, width, height)))
    if not centers[0] < width / 2 < centers[1]:
        raise ValueError(f"Review viewer-side mask orientation for {name}: {centers}")
    _, normalized = resized_normalized(image)
    write_png(output / "images" / split / f"{name}.png", normalized)
    (output / "labels" / split / f"{name}.txt").write_text("\n".join(annotations) + "\n")
    return {
        "id": name, "patient_group": name.split("_")[1], "partition": split,
        "nih_group": "normal" if name.endswith("_0") else "tb_findings",
        "width": width, "height": height, "boxes_xyxy": boxes,
        "image_sha256": digest(paths["images"]),
        "decoded_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "training_pixels_sha256": hashlib.sha256(normalized.tobytes()).hexdigest(),
        "sources": {key: {"url": f"{MONTGOMERY}/{LAYOUT[key]}/{name}.png",
                          "sha256": digest(path)} for key, path in paths.items()},
    }


def label_sheet(records, destination):
    sheet = Image.new("RGB", (880, 910), "#131c29")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), "Montgomery manual label audit | Green: right lung   Blue: left lung",
              fill="white")
    chosen = [record for partition in ("train", "val") for group in ("normal", "tb_findings")
              for record in [item for item in records
                             if item["partition"] == partition and item["nih_group"] == group][:2]]
    for index, record in enumerate(chosen):
        image = Image.open(destination / "images" / record["partition"] / (record["id"] + ".png")).convert("RGB")
        image.thumbnail((206, 206))
        context = ImageDraw.Draw(image)
        for side, color in zip(SIDES, ("#50dd73", "#579fff"), strict=True):
            box = record["boxes_xyxy"][side]
            context.rectangle([box[0]*image.width/record["width"], box[1]*image.height/record["height"],
                               box[2]*image.width/record["width"], box[3]*image.height/record["height"]],
                              outline=color, width=2)
        x, y = 12 + index % 4 * 218, 48 + index // 4 * 232
        sheet.paste(image, (x, y))
        draw.text((x, y + 208), f"{record['id']}  {record['partition']}", fill="white")
    sheet.crop((0, 0, 880, 514)).save(destination / "label-audit.png")


def prepare(source, destination, seed):
    cv2.setNumThreads(1)
    files = sorted(path.stem for path in (source / "images").glob("*.png"))
    if len(files) != 138:
        raise ValueError(f"Expected 138 Montgomery radiographs, found {len(files)}")
    splits = case_list(files, seed)
    destination.mkdir(parents=True, exist_ok=False)
    for category in ("images", "labels"):
        for split in ("train", "val", "test", "benchmark"):
            (destination / category / split).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(make_case, [(name, splits[name], source, destination) for name in files]))
    ensure_unique(records)
    counts = {split: {group: sum(record["partition"] == split and record["nih_group"] == group
                               for record in records) for group in ("normal", "tb_findings")}
              for split in ("train", "val", "test", "benchmark")}
    (destination / "manifest.json").write_text(json.dumps(
        {"seed": seed, "counts": counts, "cases": records}, indent=2), encoding="utf-8")
    (destination / "montgomery.yaml").write_text(yaml.safe_dump({
        "path": str(destination.resolve()), "train": "images/train", "val": "images/val",
        "test": "images/test", "nc": 2, "names": dict(enumerate(SIDES)),
    }, sort_keys=False), encoding="utf-8")
    label_sheet(records, destination)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "assets/montgomery")
    parser.add_argument("--destination", type=Path, default=ROOT / "assets/derived/montgomery-425")
    parser.add_argument("--seed", type=int, default=425)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.seed)

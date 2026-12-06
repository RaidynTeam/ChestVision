"""Make presentation panels from existing stage outputs without rerunning inference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.contracts import ROOT, SIDES
from core.figure5 import grayscale, normalize, read_native
from scripts.segment_lungs import mask_overlay, references


def to_pil(path):
    if not path.is_file():
        return None
    image = read_native(path)
    if image.dtype == np.uint16:
        image = normalize(grayscale(image))
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(image).convert("RGB")


def sheet(title, subtitle, items, path, columns=3):
    width, height = 452, 405
    row_count = (len(items) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * width + 32, row_count * height + 104), "#121926")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=31)
    text = ImageFont.load_default(size=20)
    draw.text((22, 18), title, font=heading, fill="white")
    draw.text((22, 60), subtitle, font=text, fill="#b9c9df")
    for index, (caption, image) in enumerate(items):
        x = 16 + (index % columns) * width
        y = 100 + (index // columns) * height
        draw.rounded_rectangle((x, y, x + width - 12, y + height - 12),
                               radius=10, fill="#1c293b")
        if image is not None:
            image.thumbnail((width - 26, height - 62), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (width - 12 - image.width) // 2, y + 8 + (height - 62 - image.height) // 2))
        else:
            draw.text((x + 20, y + 150), "Unavailable for this case", font=text, fill="#b9c9df")
        draw.text((x + 12, y + height - 48), caption, font=text, fill="white")
    canvas.save(path)


def comparison(sam_path, hybrid_path, destination, raw):
    sam_report = json.loads((sam_path / "results.json").read_text())
    hybrid_report = json.loads((hybrid_path / "results.json").read_text())
    index = {row["id"]: row for row in hybrid_report["images"]}
    if list(index) != [row["id"] for row in sam_report["images"]]:
        raise ValueError("Comparison requires identical ordered cases")
    cases = [row for row in sam_report["images"] if "variants" in row]
    mode = "dual_box" if "dual_box" in sam_report["summary"] else "single_box"

    def dice(row, key):
        return row["variants"][key]["metrics"]["postprocessed"]["combined"]["dice"]

    ordered = sorted(cases, key=lambda row: dice(row, mode))
    examples = [ordered[0]["id"], ordered[-1]["id"]]
    for key in ("single_box", "derived_single_box"):
        if key in sam_report["summary"]:
            examples.append(min(cases, key=lambda row: dice(row, key))["id"])
    for condition in ("_0", "_1"):
        examples.append(next(row["id"] for row in ordered if row["id"].endswith(condition)))
    selected = list(dict.fromkeys(examples))
    destination.mkdir(parents=True, exist_ok=False)
    for case in selected:
        row = next(item for item in cases if item["id"] == case)
        folder = sam_path / case
        original = to_pil(folder / "original.png")
        truth = references(raw, case)
        gt_bgr = mask_overlay(read_native(folder / "original.png"), truth)
        gt = Image.fromarray(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB))
        method_dice = {key: dice(row, key) for key in row["variants"]}
        hy_dice = index[case]["variants"]["hybridgnet"]["metrics"]["raw"]["combined"]["dice"]
        comp = [("Original radiograph", original.copy()),
                (f"HybridGNet | Dice {hy_dice:.3f}", to_pil(hybrid_path / case / "hybridgnet/overlay.png")),
                (f"Original single prompt | Dice {method_dice['single_box']:.3f}",
                 to_pil(folder / "single_box/single_box_overlay.png")),
                ("Manual lung masks", gt)]
        if "dual_box" in method_dice:
            comp.extend([(f"Derived single prompt | Dice {method_dice['derived_single_box']:.3f}",
                          to_pil(folder / "derived_single_box/single_box_overlay.png")),
                         (f"Dual prompts | Dice {method_dice['dual_box']:.3f}", to_pil(folder / "dual_box/sam_overlay.png"))])
        sheet("ChestVision-425 | Model comparison", case + " / Combined lung Dice", comp,
              destination / f"{case}-comparison.png")
        prep = folder / "preprocessing"
        masks = ("dual_box/sam_raw_combined.png", "dual_box/sam_post_combined.png", "dual_box/sam_overlay.png")
        if mode == "single_box":
            masks = ("single_box/single_box_raw_mask.png", "single_box/single_box_postprocessed_mask.png",
                     "single_box/single_box_overlay.png")
        panels = [("Original", original.copy())] + [
            (label, to_pil(prep / filename)) for label, filename in
            (("Resized 256 px", "resized_256.png"), ("Normalized", "normalized.png"),
             ("CLAHE", "clahe.png"), ("Gamma corrected", "gamma_corrected.png"),
             ("RGB preprocessing stack", "stacked_3channel.png"))]
        panels.extend([("Detector prompts", to_pil(folder / (
            "detection/bbox_all.png" if mode == "dual_box" else "single_box/single_box_prompt.png"))),
                       ("Raw SAM mask", to_pil(folder / masks[0])),
                       ("Postprocessed mask", to_pil(folder / masks[1])),
                       ("Segmentation overlay", to_pil(folder / masks[2]))])
        sheet("ChestVision-425 | Figure 5 pipeline", case + f" / {mode.replace('_', ' ')}", panels,
              destination / f"{case}-pipeline.png", columns=4)
        if mode == "dual_box":
            for label, subdirectory, prefix in (("Bounding boxes", "detection", "bbox"), ("ROI crops", "crops", "crop")):
                artifacts = [(display, to_pil(folder / subdirectory / f"{prefix}_{name}.png"))
                             for name, display in (("both", "Both lungs (derived)"),
                                                  ("right", "Anatomical right"), ("left", "Anatomical left"))]
                sheet(f"ChestVision-425 | {label}", case, artifacts,
                      destination / f"{case}-{prefix}.png")
    report = {"case_order": list(index), "selection": "lowest and highest dual Dice, lowest single-prompt results, and normal/TB-findings examples",
              "presentation_cases": selected, "sam": sam_report["summary"],
              "hybridgnet": hybrid_report["summary"], "sam_timings": sam_report["timing_summary"],
              "hybridgnet_timings": hybrid_report["timing_summary"]}
    (destination / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evidence for {', '.join(selected)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam", required=True, type=Path)
    parser.add_argument("--hybrid", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "assets/montgomery")
    args = parser.parse_args()
    comparison(args.sam, args.hybrid, args.output, args.raw)

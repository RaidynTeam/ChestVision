"""Build panel images and a single composition for preview and PNG export."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

from core.figure5 import grayscale, normalize, read_native

PANELS = ("Article 1", "Original X-ray", "Article 2")
BINARY_MASK = "Binary mask"
ARTICLE_1_LAYERS = ("Boxes", "Raw mask", "Final mask", BINARY_MASK)
ARTICLE_2_LAYERS = ("Mask", "Landmarks", "Mask + landmarks", BINARY_MASK)
LUNG_COLOR = (53, 185, 184)
HEART_COLOR = (230, 156, 80)


def image_from_rgb(pixels):
    h, w, _ = pixels.shape
    return QImage(pixels.data, w, h, int(pixels.strides[0]), QImage.Format.Format_RGB888).copy()


def original_image(path):
    gray = normalize(grayscale(read_native(path)))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def tint(pixels, mask, color):
    if mask is not None and np.any(mask):
        pixels[mask] = np.rint(.68 * pixels[mask] + .32 * np.asarray(color)).astype(np.uint8)


def fit_rect(source_width, source_height, bounds):
    scale = min(bounds.width() / source_width, bounds.height() / source_height)
    width, height = source_width * scale, source_height * scale
    return QRectF(bounds.center().x() - width / 2, bounds.center().y() - height / 2, width, height)


class ResultImages:
    def __init__(self, root: Path):
        self.root = root
        folder = root / "original"
        self.original = original_image(next(folder.glob("input.*")))
        self.report = json.loads((root / "evaluation.json").read_text(encoding="utf-8"))
        self.available = self.report["results"]["original"]
        self.boxes = {}
        boxes = folder / "detection/bounding_boxes.json"
        if boxes.is_file():
            self.boxes = json.loads(boxes.read_text(encoding="utf-8"))["boxes"]
        self.masks = {key: self.load_mask(folder / relative) for key, relative in {
            "raw": "dual_box/sam_raw_combined.png",
            "final": "dual_box/sam_post_combined.png",
            "right": "hybridgnet/right_lung_mask.png",
            "left": "hybridgnet/left_lung_mask.png",
            "heart": "hybridgnet/heart_mask.png",
        }.items()}
        self.points = {}
        for organ in ("right_lung", "left_lung", "heart"):
            path = folder / "hybridgnet" / f"{organ}_landmarks.csv"
            if path.is_file():
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = csv.reader(stream)
                    next(rows, None)
                    self.points[organ] = [tuple(map(int, row[:2])) for row in rows if row]
        self.cache = {}

    def load_mask(self, path):
        if not path.is_file():
            return None
        mask = read_native(path)
        if mask.shape != self.original.shape[:2]:
            raise ValueError(f"Result mask does not match the input dimensions: {path.name}")
        return mask != 0

    def image(self, panel, layer="", heart=False):
        key = (panel, layer, heart and layer != BINARY_MASK)
        if key in self.cache:
            return self.cache[key]
        if layer == BINARY_MASK and panel in ("Article 1", "Article 2"):
            mask_keys = ("final",) if panel == "Article 1" else ("right", "left")
            binary = np.zeros(self.original.shape[:2], dtype=np.uint8)
            for mask_key in mask_keys:
                mask = self.masks[mask_key]
                if mask is not None:
                    binary[mask] = 255
            image = image_from_rgb(cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB))
            self.cache[key] = image
            return image
        pixels = self.original.copy()
        width = max(pixels.shape[:2])
        stroke = max(2, round(width / 410))
        if panel == "Article 1":
            if layer == "Boxes":
                for side in ("right", "left"):
                    box = self.boxes.get(side)
                    if box is None:
                        continue
                    x1, y1, x2, y2 = map(round, box["xyxy"])
                    cv2.rectangle(pixels, (x1, y1), (x2, y2), LUNG_COLOR, stroke, cv2.LINE_AA)
            else:
                tint(pixels, self.masks["raw" if layer == "Raw mask" else "final"], LUNG_COLOR)
        elif panel == "Article 2":
            if "Mask" in layer:
                for organ in ("right", "left"):
                    tint(pixels, self.masks[organ], LUNG_COLOR)
            if heart:
                tint(pixels, self.masks["heart"], HEART_COLOR)
            if "landmarks" in layer.lower():
                for organ, points in self.points.items():
                    if organ == "heart" and not heart:
                        continue
                    color = HEART_COLOR if organ == "heart" else (162, 245, 240)
                    for point in points:
                        cv2.circle(pixels, point, stroke, color, -1, cv2.LINE_AA)
        image = image_from_rgb(pixels)
        self.cache[key] = image
        return image


@dataclass(frozen=True)
class ExportOptions:
    panels: tuple[str, ...] = PANELS
    layout: str = "Side by side"
    size: tuple[int, int] = (1920, 1080)
    article1: str = "Final mask"
    article2: str = "Mask"
    heart: bool = False
    titles: bool = True


def comparison_image(results, options):
    width, height = options.size
    output = QImage(width, height, QImage.Format.Format_RGB32)
    output.fill(QColor("#ffffff"))
    if not options.panels:
        return output

    painter = QPainter(output)
    try:
        painter.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.TextAntialiasing)
        short = min(width, height)
        margin = short * .027
        heading = short * .071 if options.titles else 0
        label = short * .042 if options.titles else 0
        side_by_side = options.layout == "Side by side"
        count = len(options.panels)
        columns, rows = (count, 1) if side_by_side else (1, count)
        cell_width = (width - 2 * margin) / columns
        cell_height = (height - 2 * margin - heading) / rows
        painter.setPen(QColor("#15191e"))
        title_height = max(1, round(short * .036))
        if options.titles:
            font = QFont()
            font.setBold(True)
            font.setPixelSize(title_height)
            painter.setFont(font)
            painter.drawText(QRectF(margin, margin / 2, width - 2 * margin, heading),
                             Qt.AlignmentFlag.AlignCenter, "Chest X-ray segmentation")
            font.setPixelSize(max(1, round(short * .022)))
            painter.setFont(font)
        for index, name in enumerate(options.panels):
            layer = options.article1 if name == "Article 1" else options.article2 if name == "Article 2" else ""
            image = results.image(name, layer, options.heart and name == "Article 2")
            x = margin + index % columns * cell_width
            y = margin + heading + index // columns * cell_height
            bounds = QRectF(x + margin / 3, y + label, cell_width - 2 * margin / 3, cell_height - label - margin / 3)
            target = fit_rect(image.width(), image.height(), bounds)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, layer != BINARY_MASK)
            painter.drawImage(target, image)
            if options.titles:
                painter.setPen(QColor("#15191e"))
                painter.drawText(QRectF(target.x(), y, target.width(), label),
                                 Qt.AlignmentFlag.AlignCenter, name)
            if index < count-1 and side_by_side:
                painter.setPen(QPen(QColor("#e2e4e6"), 1))
                edge = x + cell_width
                painter.drawLine(QRectF(edge, y, 0, cell_height).topLeft(),
                                 QRectF(edge, y, 0, cell_height).bottomLeft())
    finally:
        painter.end()
    return output

"""External Article 1 preprocessing in original pixel and 256-pixel geometry."""
from dataclasses import dataclass

import cv2
import numpy as np


SIZE = 256


@dataclass(frozen=True)
class Preprocessing:
    gamma: float = 0.8
    clip_limit: float = 2.0
    tiles: int = 8


def read_native(path):
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError(f"Expected PNG or JPEG: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError(f"Image file is empty: {path}")
    try:
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ValueError(f"Could not decode image: {path}") from error
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Unsupported image: {path}")
    return image


def write_png(path, value):
    ok, encoded = cv2.imencode(".png", value, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    encoded.tofile(path)


def grayscale(image):
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize(image):
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def resized_normalized(image, size=SIZE):
    gray = grayscale(image)
    interpolation = cv2.INTER_AREA if min(gray.shape) >= size else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (size, size), interpolation=interpolation)
    return resized, normalize(resized)


def prepare(image, settings=Preprocessing()):
    if not np.isfinite([settings.gamma, settings.clip_limit]).all() or min(
        settings.gamma, settings.clip_limit, settings.tiles
    ) <= 0:
        raise ValueError("Gamma, clip limit and tile grid must be positive")
    resized, normalized = resized_normalized(image)
    clahe = cv2.createCLAHE(settings.clip_limit, (settings.tiles, settings.tiles)).apply(normalized)
    gamma_lut = np.rint(255 * (np.arange(256) / 255) ** settings.gamma).astype(np.uint8)
    gamma = cv2.LUT(normalized, gamma_lut)
    return resized, normalized, clahe, gamma, np.stack((normalized, clahe, gamma), axis=-1)

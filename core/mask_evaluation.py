"""Binary morphology and original-pixel segmentation metrics."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


KERNEL = np.ones((3, 3), dtype=np.uint8)


def resize_mask(mask, width, height):
    return cv2.resize(mask.astype(np.uint8), (width, height),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def postprocess(mask, min_component_area=64):
    mask = mask.astype(np.uint8)
    if min_component_area < 0:
        raise ValueError("Component area cannot be negative")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = stats[:, cv2.CC_STAT_AREA] >= min_component_area
    kept[0] = False
    opened = cv2.morphologyEx(kept[labels].astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, KERNEL).astype(bool)
    return closed, {
        "removed_components": int(count - 1 - kept.sum()),
        "area_before": int(mask.sum()), "area_after": int(closed.sum()),
        "min_component_area": min_component_area, "kernel": [3, 3],
    }


def boundary(mask):
    eroded = cv2.erode(mask.astype(np.uint8), KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return np.argwhere(mask & ~eroded.astype(bool))


def hausdorff_pixels(prediction, reference):
    a, b = boundary(prediction), boundary(reference)
    if not len(a) or not len(b):
        return 0. if not len(a) and not len(b) else None
    return float(max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()))


def mask_scores(prediction, reference):
    if prediction.shape != reference.shape:
        raise ValueError("Prediction and reference dimensions differ")
    prediction, reference = prediction.astype(bool), reference.astype(bool)
    intersection = int(np.count_nonzero(prediction & reference))
    p, r = int(np.count_nonzero(prediction)), int(np.count_nonzero(reference))
    total = p + r
    return {
        "dice": 2 * intersection / total if total else 1.,
        "iou": intersection / (total - intersection) if total else 1.,
        "precision": intersection / p if p else float(not r),
        "recall": intersection / r if r else float(not p),
        "pixel_accuracy": 1. - (total - 2 * intersection) / prediction.size,
        "hausdorff_pixels": hausdorff_pixels(prediction, reference),
        "empty_prediction": p == 0,
    }

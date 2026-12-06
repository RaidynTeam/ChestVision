"""Rectangular occlusion in original pixel coordinates."""
import math


def occlude(image, x, y, width, height):
    values = (x, y, width, height)
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in values):
        raise ValueError("Occlusion controls must be percentages between 0 and 100.")
    if not width or not height or x == 100 or y == 100:
        raise ValueError("The occlusion rectangle must cover at least one pixel.")
    h, w = image.shape[:2]
    x1, y1 = math.floor(w*x/100), math.floor(h*y/100)
    x2, y2 = min(w, math.ceil(w*(x+width)/100)), min(h, math.ceil(h*(y+height)/100))
    modified = image.copy()
    region = modified[y1:y2, x1:x2]
    if modified.ndim == 3 and modified.shape[2] == 4:
        region[:, :, :3] = 0
    else:
        region[:] = 0
    return modified, {"xyxy": [x1, y1, x2, y2], "requested_percent": list(values),
                      "fill": "black", "area_px": (x2-x1)*(y2-y1)}

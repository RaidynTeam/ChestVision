import cv2
import numpy as np

from core.contracts import Box, Detection


def detection_overlay(
    gray: np.ndarray,
    selected: dict[str, Detection],
    references: dict[str, Box],
    bilateral: list[Detection],
) -> np.ndarray:
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    scale = max(gray.shape) / 950

    def draw(box, label, color):
        x1, y1, x2, y2 = map(round, box)
        thickness = max(1, round(2 * scale))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(canvas, label, (x1, max(round(20 * scale), y1 - thickness)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58 * scale, color, thickness, cv2.LINE_AA)

    for side, box in references.items():
        draw(box, f"Reference {side[0].upper()}", (250, 200, 30))
    for side, detection in selected.items():
        draw(detection.box, f"YOLO {side[0].upper()} {detection.confidence:.2f}", (45, 205, 255))
    for detection in bilateral[:1]:
        draw(detection.box, f"YOLO bilateral span {detection.confidence:.2f}", (45, 205, 255))
    return canvas

"""Fine-tuned YOLOv5 prediction on the same square pixels used for training."""
from pathlib import Path

import numpy as np
import torch

from core.contracts import Detection, SIDES
from core.detection_settings import ADAPTIVE, recover_lungs
from core.figure5 import SIZE, resized_normalized
from core.lung_boxes import clip_box, scale_box
from core.runtime import activate_upstream, verify_checkpoint


class LungFieldDetector:
    def __init__(self, checkpoint, checksum, device, confidence=.70, nms_iou=.60):
        self.checkpoint = Path(checkpoint)
        self.checksum = checksum
        self.device = device
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.model = None

    def load(self):
        if self.model is not None:
            return
        verify_checkpoint(self.checkpoint, self.checksum)
        activate_upstream("yolov5")
        from models.yolo import Detect
        from utils.general import non_max_suppression

        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        model = checkpoint.get("ema") or checkpoint["model"]
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        if not isinstance(model.model[-1], Detect) or names != dict(enumerate(SIDES)):
            raise ValueError(f"Unexpected detector class map: {names}")
        self.model = model.float().to(self.device).fuse().eval()
        self.nms = non_max_suppression

    @torch.no_grad()
    def forward(self, square):
        self.load()
        if (square.ndim != 2 or square.shape[0] != square.shape[1]
                or square.shape[0] not in (256, 384, 512, 640) or square.dtype != np.uint8):
            raise ValueError("Detector expects square normalized uint8 pixels at 256, 384, 512 or 640")
        chw = np.repeat(square[None, ...], 3, axis=0)
        batch = torch.from_numpy(chw)[None].to(self.device, dtype=torch.float32) / 255
        return self.model(batch)[0]

    @staticmethod
    def decode(rows, width, height, size):
        detections, invalid = [], []
        for x1, y1, x2, y2, confidence, cid in rows.tolist():
            box = scale_box((x1, y1, x2, y2), size, size, width, height)
            try:
                box = clip_box(box, width, height)
            except ValueError as error:
                invalid.append({"xyxy": box, "confidence": confidence, "class_id": int(cid),
                                "reason": str(error)})
                continue
            detections.append(Detection(box, confidence, SIDES[int(cid)], int(cid)))
        return detections, invalid

    def predict(self, square, width, height):
        output = self.forward(square)
        rows = self.nms(output, self.confidence, self.nms_iou)[0].cpu()
        detections, _ = self.decode(rows, width, height, square.shape[0])
        return detections


    def predict_configured(self, image, article_square, settings):
        h, w = image.shape[:2]
        size = settings.resolution
        square = article_square if size == SIZE else resized_normalized(image, size)[1]
        output = self.forward(square)
        invalid = []

        def at(threshold):
            rows = self.nms(output, threshold, settings.nms_iou)[0].cpu()
            detections, rejected = self.decode(rows, w, h, size)
            invalid.extend({**entry, "threshold": threshold} for entry in rejected)
            return detections

        standard = at(settings.confidence)
        recovery = None
        if settings.profile == ADAPTIVE:
            standard, recovery = recover_lungs(standard, at, w)
        return standard, {"settings": settings.record(), "recovery": recovery,
                          "invalid_after_clipping": invalid, "network_passes": 1}

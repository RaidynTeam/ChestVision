"""Fine-tuned YOLOv5 prediction on the same square pixels used for training."""
from pathlib import Path

import numpy as np
import torch

from core.contracts import Detection, SIDES
from core.figure5 import SIZE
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
    def predict(self, square, width, height):
        self.load()
        if square.shape != (SIZE, SIZE) or square.dtype != np.uint8:
            raise ValueError("Detector expects the normalized 256x256 uint8 channel")
        chw = np.repeat(square[None, ...], 3, axis=0)
        batch = torch.from_numpy(chw)[None].to(self.device, dtype=torch.float32) / 255
        raw = self.nms(self.model(batch)[0], self.confidence, self.nms_iou)[0].cpu().tolist()
        detections = []
        for x1, y1, x2, y2, confidence, cid in raw:
            box = scale_box((x1, y1, x2, y2), SIZE, SIZE, width, height)
            try:
                box = clip_box(box, width, height)
            except ValueError:
                continue
            detections.append(Detection(box, confidence, SIDES[int(cid)], int(cid)))
        return detections

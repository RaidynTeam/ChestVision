import cv2
import numpy as np
import torch

from core.contracts import Detection, ROOT, YOLO_HASH
from core.runtime import activate_upstream, verify_checkpoint


class YoloDetector:
    def __init__(self, device, confidence=0.70, nms_iou=0.60, size=640, resize="letterbox"):
        self.device = device
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.size = size
        self.resize = resize
        self.model = None

    def load(self):
        if self.model is not None:
            return
        checkpoint = ROOT / "models" / "yolo" / "lung_detection.pt"
        verify_checkpoint(checkpoint, YOLO_HASH)
        activate_upstream("yolov5")
        from models.yolo import Detect
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes

        # The release serializes the model object. The loader accepts only the pinned file.
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = bundle.get("ema") or bundle["model"]
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        if names != {0: "lung"} or not isinstance(model.model[-1], Detect):
            raise ValueError(f"Unexpected detector classes or head: {names}")
        self.stride = int(model.stride.max())
        if self.size % self.stride:
            raise ValueError(f"Input size must be divisible by stride {self.stride}")
        self.model = model.to(self.device).float().fuse().eval()
        self.letterbox = letterbox
        self.nms = non_max_suppression
        self.scale_boxes = scale_boxes
        options = bundle.get("opt") or {}
        self.metadata = {
            "architecture": model.yaml.get("yaml_file", options.get("cfg")),
            "depth_multiple": model.yaml["depth_multiple"],
            "width_multiple": model.yaml["width_multiple"],
            "parameters_after_fusion": sum(p.numel() for p in model.parameters()),
            "input_channels": model.yaml.get("ch"),
            "max_stride": self.stride,
            "classes": names,
            "checkpoint_epoch": bundle.get("epoch"),
            "training_options": {
                key: options[key]
                for key in ("weights", "cfg", "data", "epochs", "batch_size", "imgsz", "optimizer", "hyp")
                if key in options
            },
            "training_hyperparameters": bundle.get("hyp"),
        }

    @torch.inference_mode()
    def predict(self, gray: np.ndarray) -> list[Detection]:
        self.load()
        h, w = gray.shape
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        if self.resize == "stretch":
            image = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        else:
            image, ratio, pad = self.letterbox(rgb, self.size, stride=self.stride, auto=True)
        chw = np.ascontiguousarray(image.transpose(2, 0, 1))
        batch = torch.from_numpy(chw)[None].to(device=self.device, dtype=torch.float32) / 255.0
        rows = self.nms(self.model(batch)[0], self.confidence, self.nms_iou)[0]
        if self.resize == "stretch":
            rows[:, :4] *= rows.new_tensor([w / self.size, h / self.size] * 2)
        else:
            self.scale_boxes(batch.shape[2:], rows[:, :4], gray.shape, ratio_pad=(ratio, pad))

        detections = []
        for x1, y1, x2, y2, confidence, class_id in rows.cpu().tolist():
            if x2 <= x1 or y2 <= y1:
                continue
            # Standard presentation for the Montgomery PA images.
            if x2 - x1 >= .50 * w and x1 <= .40 * w and x2 >= .60 * w:
                side = "bilateral_span"
            else:
                side = "right_lung" if (x1 + x2) / 2 < w / 2 else "left_lung"
            detections.append(Detection((x1, y1, x2, y2), confidence, side, int(class_id)))
        return sorted(detections, key=lambda detection: detection.confidence, reverse=True)

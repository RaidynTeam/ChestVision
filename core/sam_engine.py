"""Original Meta SAM ViT-B with one cached full-image embedding."""
import hashlib
import sys

import numpy as np
import torch

from core.figure5 import SIZE
from core.runtime import verify_checkpoint
from scripts.setup_sam import CHECKPOINT, SAM_SHA256, SAM_SOURCE, verify_source


class SamEngine:
    def __init__(self, device):
        self.device = device
        self.predictor = None
        self.embedding_key = None
        self.embeddings_computed = 0

    def load(self):
        if self.predictor is not None:
            return
        verify_source()
        verify_checkpoint(CHECKPOINT, SAM_SHA256)
        sys.path.insert(0, str(SAM_SOURCE))
        from segment_anything import SamPredictor, sam_model_registry

        model = sam_model_registry["vit_b"]()
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
        self.predictor = SamPredictor(model.eval().to(self.device))

    @torch.inference_mode()
    def prepare(self, stack):
        if stack.shape != (SIZE, SIZE, 3) or stack.dtype != np.uint8:
            raise ValueError("SAM expects a 256x256x3 uint8 preprocessing stack")
        self.load()
        key = hashlib.sha256(stack.tobytes()).digest()
        if key != self.embedding_key:
            self.predictor.set_image(stack, image_format="RGB")
            self.embedding_key = key
            self.embeddings_computed += 1

    @torch.inference_mode()
    def predict(self, boxes):
        if self.embedding_key is None:
            raise RuntimeError("Prepare SAM's image embedding first")
        if not boxes:
            return {}
        coordinates = torch.tensor(list(boxes.values()), dtype=torch.float32, device=self.device)
        prompts = self.predictor.transform.apply_boxes_torch(coordinates, self.predictor.original_size)
        masks, scores, _ = self.predictor.predict_torch(
            point_coords=None, point_labels=None, boxes=prompts, multimask_output=True
        )
        best = scores.argmax(dim=1)
        batch = torch.arange(len(boxes), device=self.device)
        choices = masks[batch, best].cpu().numpy()
        selected_scores = scores[batch, best].cpu().tolist()
        all_scores = scores.cpu().tolist()
        prompts = prompts.cpu().tolist()
        return {
            key: (mask, {"predicted_mask_quality": score, "candidate_scores": candidates,
                        "internal_prompt_xyxy": prompt})
            for key, mask, score, candidates, prompt in zip(
                boxes, choices, selected_scores, all_scores, prompts, strict=True
            )
        }

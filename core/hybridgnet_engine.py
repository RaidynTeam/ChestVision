import ast
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sparse
import torch

from core.contracts import HYBRID_HASH, ORGANS, ROOT, Segmentation
from core.runtime import activate_upstream, verify_checkpoint


class HybridGNetEngine:
    def __init__(self, device: torch.device):
        self.device = device
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        checkpoint = ROOT / "models" / "hybridgnet" / "weights.pt"
        verify_checkpoint(checkpoint, HYBRID_HASH)
        source = activate_upstream("hybridgnet")
        spec = importlib.util.spec_from_file_location("hybridgnet_official_demo", source / "app.py")
        demo = importlib.util.module_from_spec(spec)
        # Only the upstream web entry point uses Gradio. Reuse its inference
        # helpers without importing the web interface in either worker.
        tree = ast.parse((source / "app.py").read_text(encoding="utf-8"), filename=spec.origin)
        tree.body = [
            statement for statement in tree.body
            if not (isinstance(statement, ast.Import)
                    and len(statement.names) == 1 and statement.names[0].name == "gradio")
        ]
        exec(compile(tree, spec.origin, "exec"), demo.__dict__)

        # The demo's loadModel uses a working-directory-relative weight path.
        # Keep its architecture and graph construction with an explicit project path.
        full, reduced, down, up = demo.genMatrixesLungsHeart()
        graphs = [full] * 3 + [reduced] * 3
        adjacency, downsample, upsample = [
            [demo.scipy_to_torch_sparse(sparse.coo_matrix(matrix)).to(self.device) for matrix in group]
            for group in (graphs, [down], [up])
        ]
        config = {
            "n_nodes": [matrix.shape[0] for matrix in graphs],
            "latents": 64,
            "inputsize": 1024,
            "filters": [2, 32, 32, 32, 16, 16, 16],
            "skip_features": 32,
        }
        model = demo.Hybrid(config, downsample, upsample, adjacency).to(self.device)
        model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.demo = demo
        self.model = model.eval()

    # Match the demo; Torch Geometric 2.3 sparse pooling needs version counters.
    @torch.no_grad()
    def predict(self, gray: np.ndarray) -> Segmentation:
        self.load()
        normalized = gray / 255.0
        image, info = self.demo.preprocess(normalized)
        batch = torch.from_numpy(image)[None, None].to(device=self.device, dtype=torch.float32)
        output = self.model(batch)[0].cpu().numpy().reshape(-1, 2)
        if output.shape != (120, 2) or not np.isfinite(output).all():
            raise ValueError(f"Expected 120 finite HybridGNet landmarks, got {output.shape}")
        points = self.demo.removePreprocess(output, info).astype(np.int32)
        h, w = gray.shape
        masks = self.demo.getMasks(points, h, w)
        overlay = (self.demo.drawOnTop(normalized, points, gray.shape) * 255).astype(np.uint8)
        return Segmentation(
            dict(zip(ORGANS, np.split(points, (44, 94)), strict=True)),
            dict(zip(ORGANS, masks, strict=True)),
            overlay,
        )

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.metrics import box_iou, mask_box
from scripts.validate_models import reference_masks, save_png


class ReferenceTests(unittest.TestCase):
    def test_mask_box_uses_exclusive_maxima(self):
        mask = np.zeros((5, 6), dtype=np.uint8)
        mask[2:4, 1:5] = 255
        self.assertEqual(mask_box(mask), (1, 2, 5, 4))
        self.assertEqual(box_iou(mask_box(mask), (1, 2, 5, 4)), 1.0)
        self.assertEqual(box_iou(mask_box(mask), (0, 0, 1, 1)), 0.0)

    def test_montgomery_viewer_laterality(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "tests") as temp:
            path = Path(temp)
            left = np.zeros((3, 5), dtype=np.uint8)
            right = np.zeros_like(left)
            left[1, 0] = 255
            right[1, 4] = 255
            for side, mask in (("leftMask", left), ("rightMask", right)):
                (path / side).mkdir()
                save_png(path / side / "sample.png", mask)
            viewer = reference_masks(path, Path("sample.png"), left.shape, "viewer")
            anatomical = reference_masks(path, Path("sample.png"), left.shape, "anatomical")
            np.testing.assert_array_equal(viewer["right_lung"], anatomical["left_lung"])
            np.testing.assert_array_equal(viewer["left_lung"], anatomical["right_lung"])

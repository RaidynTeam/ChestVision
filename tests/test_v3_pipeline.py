from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.contracts import Detection, ROOT, SIDES
from core.figure5 import prepare, read_native
from core.lung_boxes import clip_box, enclosing_box, export_boxes, flipped_label, roi, scale_box, yolo_label
from core.mask_evaluation import hausdorff_pixels, mask_scores, postprocess, resize_mask
from core.metrics import mask_box
from core.sam_engine import SamEngine
from scripts.prepare_lung_fields import case_list, ensure_unique
from scripts.segment_lungs import record_mask_results
from scripts.setup_models import CASES
from scripts.validate_lung_fields import operating_point


class DatasetTests(unittest.TestCase):
    def test_mask_and_yolo_label(self):
        mask = np.zeros((10, 20), dtype=bool)
        mask[2:6, 4:12] = True
        self.assertEqual(mask_box(mask), (4, 2, 12, 6))
        np.testing.assert_allclose(yolo_label(mask_box(mask), 20, 10), (.4, .4, .4, .4))
        with self.assertRaises(ValueError):
            mask_box(np.zeros_like(mask))

    def test_flip_swaps_anatomical_classes(self):
        self.assertEqual(flipped_label(0, (.25, .5, .2, .4)), (1, (.75, .5, .2, .4)))
        self.assertEqual(flipped_label(1, (.75, .5, .2, .4)), (0, (.25, .5, .2, .4)))
        with self.assertRaises(ValueError):
            flipped_label(2, (.75, .5, .2, .4))

    def test_benchmark_partition_isolation_and_duplicate_patients(self):
        benchmark = [f"MCUCXR_{case}" for case in CASES]
        others = [f"MCUCXR_{index}_{index % 2}" for index in range(900, 932)]
        splits = case_list(benchmark + others, 425)
        self.assertEqual(splits, case_list(others + benchmark, 425))
        self.assertEqual({key for key, value in splits.items() if value == "benchmark"}, set(benchmark))
        self.assertEqual(set(splits.values()), {"train", "val", "test", "benchmark"})
        with self.assertRaises(ValueError):
            case_list(["MCUCXR_0901_0", "MCUCXR_0901_1"], 425)

    def test_duplicate_image_detection(self):
        keys = ("image_sha256", "decoded_sha256", "training_pixels_sha256")
        first = dict.fromkeys(keys, "same")
        second = dict.fromkeys(keys, "different")
        ensure_unique([first, second])
        second["decoded_sha256"] = "same"
        with self.assertRaises(ValueError):
            ensure_unique([first, second])


class BoxTests(unittest.TestCase):
    def test_clipping_and_coordinate_round_trip(self):
        self.assertEqual(clip_box((-1, 2, 15, 11), 10, 10), (0, 2, 10, 10))
        with self.assertRaises(ValueError):
            clip_box((3, 5, 2, 6), 10, 10)
        with self.assertRaises(ValueError):
            clip_box((3, 5, float("nan"), 6), 10, 10)
        source = (102, 122, 224, 260)
        np.testing.assert_allclose(scale_box(scale_box(source, 593, 731, 256, 256),
                                            256, 256, 593, 731), source)

    def test_envelope_and_native_pixels(self):
        image = np.arange(50, dtype=np.uint16).reshape(5, 10) + 1000
        self.assertEqual(enclosing_box((1, 1, 4, 4), (5, 0, 8, 4)), (1, 0, 8, 4))
        self.assertIsNone(enclosing_box(None, (1, 0, 3, 4)))
        edges, pixels = roi(image, (1.1, 2.2, 4.1, 3.9))
        self.assertEqual(edges, (1, 2, 5, 4))
        np.testing.assert_array_equal(pixels, image[2:4, 1:5])
        self.assertEqual(pixels.dtype, np.uint16)

    def test_export_partial_and_combined_confidence(self):
        image = np.arange(1200, dtype=np.uint16).reshape(30, 40)
        right = Detection((2, 3, 16, 25), .9, "right_lung", 0)
        left = Detection((20, 4, 38, 27), .8, "left_lung", 1)
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            output = Path(directory)
            partial = export_boxes(image, [right], output / "partial", "example")
            self.assertEqual(partial["status"], "partial")
            self.assertIsNone(partial["boxes"]["both"])
            self.assertFalse((output / "partial/crops/crop_left.png").exists())
            complete = export_boxes(image, [right, left], output / "complete", "example")
            self.assertNotIn("confidence", complete["boxes"]["both"])
            self.assertEqual(complete["boxes"]["right"]["confidence"], .9)
            np.testing.assert_array_equal(read_native(output / "complete/crops/crop_both.png"),
                                          image[3:27, 2:38])

    def test_missing_is_scored_zero(self):
        case = {"id": "test", "width": 10, "height": 10,
                "boxes_xyxy": {"right_lung": (1, 1, 4, 4), "left_lung": (6, 1, 9, 4)}}
        result = operating_point([(case, [Detection((1, 1, 4, 4), .99, SIDES[0], 0)], 5)], .70)
        self.assertEqual((result["one_correct"], result["left_box_iou"], result["mean_box_iou"]), (1, 0, .5))


class SamTests(unittest.TestCase):
    def test_channels_preserve_native_resized_and_order(self):
        source = np.arange(100, dtype=np.uint16).reshape(10, 10) * 50
        resized, normalized, clahe, gamma, stack = prepare(source)
        self.assertEqual((resized.shape, resized.dtype), ((256, 256), np.uint16))
        self.assertEqual((stack.shape, stack.dtype), ((256, 256, 3), np.uint8))
        for index, value in enumerate((normalized, clahe, gamma)):
            np.testing.assert_array_equal(stack[:, :, index], value)

    def test_embedding_cache_and_independent_prompt_masks(self):
        class Predictor:
            original_size = (256, 256)
            calls = 0

            def set_image(self, image, image_format):
                self.calls += 1
                self.image_format = image_format

            def predict_torch(self, **kwargs):
                boxes = kwargs["boxes"]
                mask = torch.zeros((len(boxes), 3, 256, 256), dtype=torch.bool)
                mask[0, 1, :100, :100] = True
                mask[1, 2, 120:, 120:] = True
                return mask, torch.tensor([[.1, .9, .4], [.2, .1, .8]]), None

        from scripts.setup_sam import SAM_SOURCE

        import sys
        sys.path.insert(0, str(SAM_SOURCE))
        from segment_anything.utils.transforms import ResizeLongestSide
        engine = SamEngine(torch.device("cpu"))
        engine.predictor = Predictor()
        engine.predictor.transform = ResizeLongestSide(1024)
        stack = np.zeros((256, 256, 3), dtype=np.uint8)
        engine.prepare(stack)
        engine.prepare(stack.copy())
        self.assertEqual(engine.predictor.calls, 1)
        box = (1, 2, 30, 40)
        predictions = engine.predict({SIDES[0]: box, SIDES[1]: (120, 120, 245, 245)})
        self.assertEqual(predictions[SIDES[0]][1]["internal_prompt_xyxy"], [4, 8, 120, 160])
        self.assertFalse((predictions[SIDES[0]][0] & predictions[SIDES[1]][0]).any())
        raw, post, details, _ = record_mask_results(predictions, (32, 32), None, SIDES, 1)
        np.testing.assert_array_equal(raw["combined"], raw[SIDES[0]] | raw[SIDES[1]])
        np.testing.assert_array_equal(post["combined"], post[SIDES[0]] | post[SIDES[1]])
        _, _, details, _ = record_mask_results({}, (32, 32), None, SIDES, 1)
        self.assertEqual(details[SIDES[0]]["status"], "missing_prompt")
        stack[0, 0, 0] = 1
        engine.prepare(stack)
        self.assertEqual(engine.embeddings_computed, 2)


class EvaluationTests(unittest.TestCase):
    def test_dice_iou_hausdorff_and_empty_masks(self):
        a = np.zeros((8, 8), dtype=bool)
        b = a.copy()
        a[2:4, 2:4] = True
        b[2:4, 3:5] = True
        result = mask_scores(a, b)
        self.assertEqual((result["dice"], result["iou"]), (.5, 1/3))
        self.assertEqual(hausdorff_pixels(a, b), 1)
        self.assertIsNone(hausdorff_pixels(a, np.zeros_like(b)))
        self.assertEqual(mask_scores(np.zeros_like(a), b)["dice"], 0)

    def test_component_removal_opening_closing_and_nearest(self):
        a = np.zeros((20, 20), dtype=bool)
        a[3:13, 3:13] = True
        a[8, 8] = False
        a[7, 13:15] = True
        a[16, 16] = True
        clean, counts = postprocess(a, 10)
        self.assertEqual(counts["removed_components"], 1)
        self.assertFalse(clean[7, 14])
        self.assertTrue(clean[8, 8])
        self.assertFalse(clean[16, 16])
        enlarged = resize_mask(clean, 40, 40)
        self.assertEqual((enlarged.dtype, enlarged.sum()), (bool, clean.sum() * 4))

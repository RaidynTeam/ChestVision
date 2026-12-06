import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.contracts import Detection, ROOT, SIDES
from core.detection_settings import ADAPTIVE, DetectionSettings, parse_manual, recover_lungs
from core.figure5 import write_png, read_native
from core.lung_boxes import export_boxes
from core.lung_detector import LungFieldDetector
from scripts.segment_lungs import write_sam_variant
from ui.controller import default_heart, partial_messages
from ui.results import paint, visible_organs


def detection(side, score, box):
    return Detection(box, score, side, SIDES.index(side))


class DetectionV5Tests(unittest.TestCase):
    def test_confidence_and_resolution_propagation(self):
        detector = LungFieldDetector("unused", "unused", torch.device("cpu"))
        fed = []
        detector.forward = lambda x: fed.append(x.shape) or torch.zeros(1,1,7)
        detector.nms = lambda x,c,n: fed.append((c,n)) or [
            torch.tensor([[38.4, 76.8, 153.6, 307.2, .8, 0]])]
        image = np.zeros((300, 600), dtype=np.uint8)
        out, meta = detector.predict_configured(image, np.zeros((256,256),dtype=np.uint8),
                                                DetectionSettings(.60, .55, 384))
        self.assertEqual(fed, [(384,384), (.60,.55)])
        np.testing.assert_allclose(out[0].box, [60,60,240,240], atol=.001)
        self.assertEqual(meta["settings"]["resolution"], 384)
        self.assertTrue(meta["settings"]["experimental"])

    def test_recovery_keeps_standard_and_records_stage(self):
        right = detection("right_lung", .93, (10, 10, 47, 84))
        wrong = detection("left_lung", .66, (15, 20, 45, 80))
        correct = detection("left_lung", .45, (57, 27, 73, 63))
        selected, audit = recover_lungs([right], lambda t: [wrong] + ([correct] if t < .45 else []), 100)
        self.assertEqual(selected, [right, correct])
        self.assertEqual(audit["standard"]["right_lung"]["confidence"], .93)
        self.assertEqual(audit["recovered"]["left_lung"]["threshold"], .30)
        self.assertEqual(audit["recovered"]["left_lung"]["confidence"], .45)
        self.assertTrue(audit["rejected"])

    def test_complete_failure_and_no_reprocessing_for_complete_pair(self):
        out, detail = recover_lungs([], lambda _: [], 100)
        self.assertEqual(out, [])
        self.assertEqual(detail["missing"], list(SIDES))
        self.assertEqual(detail["examined_thresholds"], [.50,.30,.15])
        pair = [detection(SIDES[0],.9,(1,1,45,91)), detection(SIDES[1],.8,(55,1,92,91))]
        out, detail = recover_lungs(pair, lambda _: self.fail("unexpected recovery pass"), 100)
        self.assertEqual(out, pair)
        self.assertEqual(detail["recovered"], {})

    def test_no_experimental_override_of_adaptive_starting_point(self):
        with self.assertRaises(ValueError):
            DetectionSettings(.60,.60,256,ADAPTIVE)

    def test_partial_warning_names_side_and_unavailable_artifact(self):
        result = {"mask_details": {"right_lung": {"status":"ok"},
                                   "left_lung": {"status":"missing_prompt"}}}
        boxes, crops, masks, evaluation = partial_messages(result)
        self.assertIn("Combined bounding box unavailable", boxes)
        self.assertIn("Left lung ROI unavailable", crops)
        self.assertIn("SAM left lung prompt missing", masks)
        self.assertIn("Left lung not detected", evaluation)

    def test_manual_prompt_is_separate_and_has_no_yolo_confidence(self):
        manual = parse_manual(SIDES[1], "60,20,90,65", 100, 100)
        self.assertEqual(manual["source"], "operator_supplied")
        self.assertNotIn("confidence", manual)
        with self.assertRaises(ValueError):
            parse_manual(SIDES[1], "60,20,150,65", 100, 100)
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            output = Path(directory) / "manual_prompt"
            prompt = (153.6,51.2,230.4,166.4)
            m = np.zeros((256,256), dtype=bool)
            m[70:100,160:190] = True
            result = write_sam_variant(np.zeros((100,100),dtype=np.uint8), output,
                                       "manual_prompt", {"combined": prompt}, manual,
                                       {"combined":(m, {"quality": .8})}, None, 1)
            meta = json.loads((output / "metadata.json").read_text())
            self.assertEqual(meta["prompt_provenance"]["source"], "operator_supplied")
            self.assertEqual(result["detection_status"], "manual_prompt_only")
            self.assertEqual(result["metrics"], {})
            self.assertTrue((output / "manual_overlay.png").exists())

    def test_lung_only_comparison_and_heart_toggle_paint_pixels(self):
        self.assertFalse(default_heart("Compare All"))
        self.assertTrue(default_heart("HybridGNet"))
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            root = Path(directory)
            image = root/"image.png"
            write_png(image,np.zeros((24,24),dtype=np.uint8))
            heart = root/"heart.png"
            m=np.zeros((24,24),dtype=np.uint8)
            m[6:16,6:16]=255
            write_png(heart,m)
            self.assertEqual(visible_organs({"heart":heart},heart=False),{})
            hidden=paint(image,{"heart":heart},root/"hidden.png",heart=False)
            shown=paint(image,{"heart":heart},root/"shown.png",heart=True)
            self.assertEqual(int(read_native(Path(hidden)).sum()),0)
            self.assertGreater(int(read_native(Path(shown)).sum()),0)
            np.testing.assert_array_equal(read_native(heart),m)

    def test_recovered_box_provenance_in_export_excludes_derived_confidence(self):
        w,h=100,100
        detections=[detection("right_lung",.939,(12,10,47,83)),detection("left_lung",.698,(55,9,80,61))]
        provenance={"source":"adaptive_yolo_candidate","confidence":.698,"threshold":.50}
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as directory:
            data=export_boxes(np.zeros((h,w),dtype=np.uint8),detections,Path(directory),"detector",
                              {"settings":DetectionSettings(profile=ADAPTIVE).record(),
                               "recovery":{"recovered":{SIDES[1]:provenance}}})
        self.assertEqual(data["boxes"]["left"]["provenance"],provenance)
        self.assertNotIn("confidence",data["boxes"]["both"])

"""Regression coverage for V6 presentation outputs and run scope."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from core import demo_runner
from core.demo_assets import COMPARE, DUAL_MODE, HYBRID, SINGLE, Input
from core.detection_settings import ADAPTIVE, DetectionSettings
from core.figure5 import read_native, write_png
from core.lung_boxes import export_boxes
from core.presentation_export import export_hybrid_views
from core.contracts import Detection
from scripts.segment_lungs import write_json
from ui.controller import png_download, sections, verified_reference, view


class PresentationTests(unittest.TestCase):
    def setUp(self):
        manager = tempfile.TemporaryDirectory()
        self.addCleanup(manager.cleanup)
        self.root = Path(manager.name)
        self.image = np.arange(600, dtype=np.uint16).reshape(20, 30) + 600
        self.source = self.root / "example.png"
        write_png(self.source, self.image)

    def test_sections_follow_executed_model(self):
        self.assertEqual(sections(HYBRID), ("masks","landmarks","evaluation"))
        self.assertEqual(sections(SINGLE), sections(DUAL_MODE))
        self.assertNotIn("landmarks", sections(DUAL_MODE))
        self.assertIn("landmarks", sections(COMPARE))

    def test_reference_requires_identical_image_bytes(self):
        raw = self.root / "reference"
        candidate = "MCUCXR_0019_0"
        for group in ("images", "viewer_left", "viewer_right"):
            (raw / group).mkdir(parents=True)
            write_png(raw / group / f"{candidate}.png", self.image)
        with patch("core.demo_assets.RAW", raw):
            self.assertEqual(verified_reference(Input(self.source, "renamed.png")).example, candidate)
            write_png(self.source, self.image + 1)
            self.assertIsNone(verified_reference(Input(self.source, f"{candidate}.png")).example)

    def test_native_dual_export_and_recovery_metadata(self):
        recovery = {"confidence": .68, "threshold": .5, "source": "adaptive_yolo_candidate",
                    "xyxy": (17.,2.,28.,18.)}

        def worker(root, engine, request):
            self.assertEqual(request["detection"]["profile"], ADAPTIVE)
            folder = root / "original"
            target = folder / "dual_box"
            target.mkdir()
            predictions = [Detection((2.,2.,14.,18.), .94, "right_lung", 0),
                           Detection(recovery["xyxy"], recovery["confidence"], "left_lung", 1)]
            export_boxes(self.image, predictions, folder, self.root / "private/model.pt",
                         {"recovery": {"recovered": {"left_lung": recovery}, "examined_thresholds": [.5]}})
            for side in ("left", "right", "combined"):
                for stage in ("raw", "post"):
                    write_png(target / f"sam_{stage}_{side}.png", (self.image > 800).astype(np.uint8)*255)
            write_png(target / "sam_overlay.png", self.image)
            return {"results": {"original": {"variants": {
                "dual_box": {"metrics": {}, "detection_status": "complete"}}, "timings": {}}}}

        with patch.object(demo_runner, "RUNS", self.root), patch("ui.controller.RUNS", self.root):
            run = demo_runner.run(Input(self.source, "example.png"), DUAL_MODE, False, "cpu", executor=worker,
                                  detection=DetectionSettings(profile=ADAPTIVE), presentation=True)
            state = view(run)
            self.assertEqual(state["png"], "original/dual_box/sam_overlay.png")
            self.assertIn("recovered using adaptive detection", state["status"])
            self.assertIn("no paired manual reference", state["evaluation_note"])
            self.assertEqual(read_native(Path(png_download(run.name,state["png"]))).shape,self.image.shape)
            self.assertIsNone(png_download(None,state["png"]))
            self.assertIsNone(png_download(run.name,"evaluation.json"))
            self.assertEqual((run / "original/input.png").read_bytes(), self.source.read_bytes())
            with ZipFile(state["zip"]) as archive:
                self.assertIsNone(archive.testzip())
                text = archive.read(f"{run.name}-summary.txt").decode()
                self.assertIn("Recovery thresholds: 0.50, 0.30, 0.15", text)
                self.assertIn("adaptive_yolo_candidate at 0.50",text)
                self.assertIn("Dice: N/A",text)
                self.assertNotIn(str(self.root),text)
                boxes = json.loads(archive.read("original/detection/bounding_boxes.json"))
                self.assertEqual(boxes["checkpoint"],"model.pt")
                self.assertEqual(boxes["boxes"]["left"]["confidence"],.68)
                self.assertEqual(boxes["boxes"]["both"]["derivation"],
                                 "smallest enclosing rectangle of both anatomical YOLO predictions")

    def test_hybrid_native_heart_and_lung_only_comparison(self):
        target = self.root / "hybridgnet"
        target.mkdir()
        heart = np.zeros(self.image.shape, dtype=np.uint8)
        heart[8:17, 11:20] = 255
        lung = np.zeros_like(heart)
        lung[2:9, 2:8] = 255
        write_png(target / "heart_mask.png", heart)
        write_png(target / "right_lung_mask.png", lung)
        (target / "heart_landmarks.csv").write_text("x,y\n15,12\n", encoding="utf-8")
        export_hybrid_views(self.root, self.image, comparison=False)
        export_hybrid_views(self.root, self.image, comparison=True)
        standalone = read_native(target / "segmentation_overlay.png")
        compare = read_native(target / "lung_overlay.png")
        landmark = read_native(target / "landmarks_overlay.png")
        np.testing.assert_array_equal(standalone[heart == 0], compare[heart == 0])
        self.assertFalse(np.array_equal(standalone[heart != 0], compare[heart != 0]))
        self.assertFalse(np.array_equal(landmark[12,15], standalone[12,15]))
        np.testing.assert_array_equal(read_native(target / "heart_mask.png"), heart)

    def test_joint_crop_uses_only_original_joint_geometry(self):
        def worker(root, engine, request):
            folder = root / "original/single_box"
            folder.mkdir()
            write_json(folder / "metadata.json", {"prompt_provenance": {
                "original_xyxy": [4.1,3.8,24.3,18.1], "source": "original YOLOv5m actual joint prediction",
                "confidence": .91}})
            write_png(folder / "single_box_postprocessed_mask.png", (self.image > 800).astype(np.uint8)*255)
            write_png(folder / "single_box_overlay.png", self.image)
            return {"results": {"original": {"variants": {
                "single_box": {"metrics": {}, "detection_status": "complete"}}, "timings": {}}}}

        with patch.object(demo_runner, "RUNS", self.root):
            run = demo_runner.run(Input(self.source, "example.png"), SINGLE, False, "cpu",
                                  executor=worker, presentation=True)
        crops = run / "original/crops"
        self.assertEqual([path.name for path in crops.iterdir()], ["crop_joint.png"])
        np.testing.assert_array_equal(read_native(crops / "crop_joint.png"), self.image[3:19,4:25])

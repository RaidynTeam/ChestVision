import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from core import demo_runner
from core.contracts import ROOT
from core.demo_assets import COMPARE, DUAL_MODE, HYBRID, SINGLE, Input, resolve_input, route
from core.demo_export import make_archive
from core.figure5 import read_native, write_png
from core.occlusion import occlude
from ui.controller import empty, file_download, safe_run
from ui.results import benchmark, current_chart


class DemoTests(unittest.TestCase):
    def setUp(self):
        manager = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(manager.cleanup)
        self.root = Path(manager.name)

    def test_routes(self):
        self.assertEqual(route(HYBRID), (("hybrid", False, False, False),))
        self.assertEqual(route(SINGLE), (("sam", True, False, False),))
        self.assertEqual(route(DUAL_MODE), (("sam", False, True, False),))
        self.assertEqual(route(COMPARE, True), (("hybrid", False, False, False), ("sam", True, True, True)))
        with self.assertRaises(ValueError):
            route("Anything else")

    def test_same_basename_as_example_is_unpaired(self):
        candidate = self.root / "MCUCXR_0019_0.png"
        candidate.touch()
        with patch("core.demo_assets.UPLOADS", self.root):
            self.assertFalse(resolve_input(str(candidate), "MCUCXR_0019_0").paired)
            with self.assertRaises(ValueError):
                resolve_input(str(ROOT / "README.md"), None)

    def test_reference_dimensions(self):
        masks = [np.ones((4, 6), dtype=np.uint8)] * 2
        demo_runner.valid_reference(masks, (4, 6))
        with self.assertRaises(ValueError):
            demo_runner.valid_reference([np.ones((3, 6))], (4, 6))
        with self.assertRaises(ValueError):
            demo_runner.valid_reference([np.zeros((4, 6))], (4, 6))

    def test_occlusion_preserves_depth_and_pixels_outside_clipped_bounds(self):
        image = np.full((40, 100), 2000, dtype=np.uint16)
        modified, metadata = occlude(image, 92, 75, 20, 30)
        self.assertEqual(metadata["xyxy"], [92, 30, 100, 40])
        self.assertEqual(modified.dtype, image.dtype)
        self.assertTrue(np.all(image == 2000))
        self.assertTrue(np.all(modified[30:, 92:] == 0))
        self.assertTrue(np.all(modified[:30] == 2000))
        with self.assertRaises(ValueError):
            occlude(image, 100, 0, 10, 10)

    def test_session_state_and_download_scope(self):
        candidate = "cv-" + "a" * 32
        directory = self.root / candidate
        directory.mkdir()
        (directory / "evaluation.json").write_text("{}")
        with patch("ui.controller.RUNS", self.root):
            self.assertEqual(safe_run(candidate), directory)
            self.assertEqual(file_download(candidate, "evaluation.json"), str(directory / "evaluation.json"))
            self.assertIsNone(safe_run("../models"))
            self.assertIsNone(file_download(candidate, "../README.md"))
        self.assertEqual(len(empty()), 36)
        self.assertIsNone(empty()[-1]["value"])
        self.assertFalse(empty()[-1]["visible"])

    def test_zip_contains_native_experiment_files_only(self):
        (self.root / "configuration.json").write_text("{}")
        (self.root / "model.pt").touch()
        (self.root / "private.pdf").touch()
        preview = self.root / "_preview"
        preview.mkdir()
        (preview / "only-for-screen.png").touch()
        with ZipFile(make_archive(self.root)) as archive:
            self.assertEqual(archive.namelist(), ["configuration.json"])
            self.assertIsNone(archive.testzip())

    def test_current_unpaired_metrics_are_separate_from_benchmark(self):
        result = {"original": {"dual_box": {"metrics": {}}}}
        self.assertIn("N/A", current_chart(result))
        self.assertNotIn("0.9369", current_chart(result))
        self.assertIn("Previously Evaluated Benchmark Results", benchmark())
        self.assertIn("0.9369", benchmark())

    def test_compare_run_preserves_results_after_independent_failure(self):
        source_file = self.root / "native.png"
        xray = np.arange(400, dtype=np.uint16).reshape(20, 20) + 600
        write_png(source_file, xray)
        invoked = []

        def worker(root, engine, request):
            invoked.append((engine, request))
            if engine == "hybrid":
                return {"error": "CUDA out of memory"}
            results = {}
            for arm, path in request["inputs"].items():
                directory = Path(path).parent / "single_box"
                directory.mkdir()
                image = read_native(Path(path))
                write_png(directory / "single_box_postprocessed_mask.png",
                          np.where(image == 0, 0, 255).astype(np.uint8))
                results[arm] = {"variants": {"single_box": {"metrics": {}, "detection_status": "complete"}},
                                "timings": {}}
            return {"results": results}

        with patch.object(demo_runner, "RUNS", self.root):
            target = demo_runner.run(Input(source_file, "native.png"), COMPARE, True, "cuda",
                                     rectangle=(0, 0, 50, 50), executor=worker)
        self.assertEqual([item[0] for item in invoked], ["hybrid", "sam"])
        self.assertEqual(invoked[0][1]["inputs"], invoked[1][1]["inputs"])
        self.assertTrue(all(invoked[1][1][key] for key in ("single", "dual", "derived")))
        self.assertEqual((target / "original/input.png").read_bytes(), source_file.read_bytes())
        report = json.loads((target / "evaluation.json").read_text())
        self.assertIn("CPU retry", report["errors"][0]["error"])
        self.assertIn("single_box", report["results"]["original"])
        self.assertEqual(report["robustness"][0]["area_change_px"], -100)
        self.assertIsNone(report["reference"])

"""Verify the ZIPs and exact native crop pixels from the latest browser smoke run."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from core.contracts import ROOT
from core.demo_assets import RUNS
from core.lung_boxes import enclosing_box


def from_bytes(blob):
    return cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def verify():
    evidence = ROOT / "outputs/browser-verification.json"
    browser = json.loads(evidence.read_text(encoding="utf-8"))
    assert browser["completed"], "Complete the browser script first."
    assert browser["externalAttempts"] == [] and browser["javascriptErrors"] == []
    crop_checks = 0
    archives = 0
    for entry in browser["modes"]:
        run = Path(entry["directory"]).resolve()
        assert run.is_relative_to(RUNS)
        with ZipFile(run / "ChestVision-experiment.zip") as archive:
            names = archive.namelist()
            assert archive.testzip() is None
            assert not any(name.startswith(("_preview/", "worker-")) or
                           Path(name).suffix in {".pt", ".pth", ".pdf"} for name in names)
            assert "configuration.json" in names and "evaluation.json" in names
            evaluation = json.loads(archive.read("evaluation.json"))
            for arm in evaluation["results"]:
                native = next(name for name in names if name.startswith(f"{arm}/input."))
                assert archive.read(native) == (run / native).read_bytes()
                if "dual_box" not in evaluation["results"][arm]:
                    continue
                metadata = json.loads(archive.read(f"{arm}/detection/bounding_boxes.json"))
                box = metadata["boxes"]
                if not all(box.values()):
                    continue
                assert tuple(box["both"]["xyxy"]) == enclosing_box(
                    box["right"]["xyxy"], box["left"]["xyxy"])
                assert "confidence" not in box["both"]
                source = from_bytes(archive.read(native))
                for label in ("both", "left", "right"):
                    x1, y1, x2, y2 = box[label]["crop_xyxy"]
                    crop = from_bytes(archive.read(f"{arm}/crops/crop_{label}.png"))
                    np.testing.assert_array_equal(crop, source[y1:y2, x1:x2])
                    crop_checks += 1
        archives += 1
    assert crop_checks >= 9 and archives >= 5
    output = {"archives_crc_checked": archives, "native_roi_crops_verified": crop_checks,
              "browser_external_requests": len(browser["externalAttempts"]),
              "browser_zip_http": browser["zip_served"],
              "checkpoint_access_http": browser["protected_asset_http"]}
    print(json.dumps(output, indent=2))
    (ROOT / "outputs/gui-release-verification.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    verify()

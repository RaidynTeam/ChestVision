"""Verify V3 artifact geometry, native ROI data, and prior baseline parity."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from core.figure5 import read_native
from core.lung_boxes import enclosing_box


ROOT = Path("outputs")
SAM = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "s03-sam-final"
HYBRID = ROOT / "s03-hybrid-test"
OLD_CPU = ROOT / "s01-hybrid-cpu" / "MCUCXR_0001_0"
NEW_CPU = ROOT / "v3-offline-hybrid-cpu" / "MCUCXR_0001_0" / "hybridgnet"
case = SAM / "results.json"
sam = json.loads(case.read_text())
hybrid = json.loads((HYBRID / "results.json").read_text())
assert sam["execution_errors"] == hybrid["execution_errors"] == 0
assert [row["id"] for row in sam["images"]] == [row["id"] for row in hybrid["images"]]
for organ in ("right_lung", "left_lung", "heart"):
    np.testing.assert_array_equal(read_native(OLD_CPU / f"{organ}_mask.png"),
                                  read_native(NEW_CPU / f"{organ}_mask.png"))
    np.testing.assert_array_equal(
        np.loadtxt(OLD_CPU / f"{organ}_landmarks.csv", delimiter=",", skiprows=1),
        np.loadtxt(NEW_CPU / f"{organ}_landmarks.csv", delimiter=",", skiprows=1),
    )
np.testing.assert_array_equal(read_native(OLD_CPU / "overlay.png"), read_native(NEW_CPU / "overlay.png"))

previous = json.loads((ROOT / "s02-yolo-cpu" / "results.json").read_text())
old_joint = previous["images"][0]["detections_after_nms"][0]
new_joint = json.loads((ROOT / "v3-offline-sam-cpu" / "MCUCXR_0001_0" /
                        "single_box" / "metadata.json").read_text())["prompt_provenance"]
np.testing.assert_allclose(old_joint["box"], new_joint["original_xyxy"], atol=1e-4, rtol=0)
assert abs(old_joint["confidence"] - new_joint["confidence"]) < 1e-6

for row in sam["images"]:
    folder = SAM / row["id"]
    image = read_native(folder / "original.png")
    h, w = image.shape[:2]
    assert row["embeddings_computed"] == 1, row["id"]
    native = read_native(Path("assets/montgomery/images") / (row["id"] + ".png"))
    np.testing.assert_array_equal(image, native)
    if "dual_box" not in row["variants"]:
        continue
    metadata = json.loads((folder / "detection/bounding_boxes.json").read_text())
    boxes = metadata["boxes"]
    assert enclosing_box(boxes["right"]["xyxy"], boxes["left"]["xyxy"]) == tuple(boxes["both"]["xyxy"])
    assert "confidence" not in boxes["both"]
    for key in ("both", "right", "left"):
        x1, y1, x2, y2 = boxes[key]["crop_xyxy"]
        np.testing.assert_array_equal(read_native(folder / "crops" / f"crop_{key}.png"), image[y1:y2, x1:x2])
        preview = read_native(folder / "detection" / f"bbox_{key}.png")
        assert preview.shape[:2] == (h, w)
    sides = folder / "dual_box"
    for stage in ("raw", "post"):
        right = read_native(sides / f"sam_{stage}_right.png") != 0
        left = read_native(sides / f"sam_{stage}_left.png") != 0
        combined = read_native(sides / f"sam_{stage}_combined.png") != 0
        np.testing.assert_array_equal(combined, right | left)

record = {
    "verified_original_and_roi_cases": len(sam["images"]),
    "native_roi_pixels_unchanged": "dual_box" in sam["summary"],
    "one_image_embedding_per_case": True, "old_hybridgnet_cpu_outputs_equal": True,
    "old_yolo_cpu_joint_box_equal": True,
    "cpu_offline_modes": ["hybrid", "sam"],
    "cuda_evaluation_modes": ["hybrid", "sam"],
}
(ROOT / "v3-artifact-verification.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))

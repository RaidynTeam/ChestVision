"""Fetch the pinned local inference assets."""
import argparse
import concurrent.futures
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.contracts import HYBRID_HASH, ROOT, YOLO_HASH
from core.runtime import verify_checkpoint


YOLO_REPO = "https://github.com/ultralytics/yolov5.git"
YOLO_REF = "915bbf294bb74c859f0b41f1c23bc395014ea679"
YOLO_WEIGHTS = (
    "https://github.com/JiseokSeo/yolov5-lung-detection/releases/download/v1.0.0/lung_detection.pt"
)
HYBRID_REF = "d7d81fd9f63040b1ce55c1d9b01773b245b80ac3"
HYBRID_BASE = (
    "https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation/resolve/"
    + HYBRID_REF
)
MONTGOMERY = (
    "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
    "Montgomery-County-CXR-Set/MontgomerySet"
)
CASES = (
    "0001_0", "0002_0", "0003_0", "0004_0", "0005_0", "0006_0",
    "0104_1", "0108_1", "0113_1", "0117_1", "0311_1", "0399_1",
)


def fetch(url, relative, checksum=None):
    target = ROOT / relative
    if target.is_file() and target.stat().st_size:
        if checksum:
            verify_checkpoint(target, checksum)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "ChestVision-425 educational research"})
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
            temp = Path(file.name)
            with urlopen(request, timeout=90) as response:
                shutil.copyfileobj(response, file)
        if not temp.stat().st_size:
            raise OSError(f"Empty download from {url}")
        if checksum:
            verify_checkpoint(temp, checksum)
        temp.replace(target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(relative)


def setup(include_examples):
    yolov5 = ROOT / "third_party" / "yolov5"
    yolov5.parent.mkdir(exist_ok=True)
    if not yolov5.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", "v7.0", YOLO_REPO, str(yolov5)],
                       check=True)
    commit = subprocess.check_output(["git", "-C", str(yolov5), "rev-parse", "HEAD"], text=True).strip()
    if commit != YOLO_REF:
        raise ValueError(f"Expected YOLOv5 {YOLO_REF}, found {commit}")

    tasks = [
        (YOLO_WEIGHTS, "models/yolo/lung_detection.pt", YOLO_HASH),
        (f"{HYBRID_BASE}/weights/weights.pt", "models/hybridgnet/weights.pt", HYBRID_HASH),
    ]
    for name in ("app.py", "README.md", "requirements.txt", "models/HybridGNet2IGSC.py",
                 "models/modelUtils.py", "utils/utils.py"):
        tasks.append((f"{HYBRID_BASE}/{name}", f"third_party/hybridgnet/{name}"))
    if include_examples:
        for case in CASES:
            name = f"MCUCXR_{case}.png"
            tasks.append((f"{MONTGOMERY}/CXR_png/{name}", f"assets/examples/montgomery/CXR_png/{name}"))
            for folder in ("leftMask", "rightMask"):
                tasks.append((f"{MONTGOMERY}/ManualMask/{folder}/{name}",
                              f"assets/ground_truth/montgomery/{folder}/{name}"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda task: fetch(*task), tasks))
    print("Both model checkpoint hashes verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true", help="Download the 12 NIH radiographs and masks.")
    setup(parser.parse_args().examples)

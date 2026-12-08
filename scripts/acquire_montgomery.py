"""Acquire the NIH Montgomery radiographs and paired manual masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.setup_models import CASES, MONTGOMERY

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {"images": "CXR_png", "viewer_left": "ManualMask/leftMask",
          "viewer_right": "ManualMask/rightMask"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def valid_png(path):
    if not path.is_file() or path.stat().st_size < 32:
        return False
    with path.open("rb") as stream:
        return stream.read(8) == PNG_SIGNATURE


def download(item):
    key, name, destination = item
    target = destination / key / name
    if valid_png(target):
        return
    local = (ROOT / "assets/examples/montgomery/CXR_png" / name if key == "images" else
             ROOT / "assets/ground_truth/montgomery" /
             {"viewer_left": "leftMask", "viewer_right": "rightMask"}[key] / name)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        if valid_png(local):
            shutil.copyfile(local, temporary)
        else:
            subprocess.run(
                [("curl.exe" if sys.platform == "win32" else "curl"), "-fsSL", "--connect-timeout", "18", "--max-time", "180",
                 "--retry", "3", f"{MONTGOMERY}/{LAYOUT[key]}/{name}", "-o", str(temporary)],
                check=True,
            )
        if not valid_png(temporary):
            raise ValueError(f"Invalid received PNG for {key}/{name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def acquire_examples(destination, cases, workers=6):
    for key in LAYOUT:
        (destination / key).mkdir(parents=True, exist_ok=True)
    tasks = [(key, f"{case}.png", destination) for case in cases for key in LAYOUT]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(download, tasks))


def acquire(destination, workers):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "nih-readme.pdf").write_bytes(
        urlopen(f"{MONTGOMERY}/NLM-MontgomeryCXRSet-ReadMe.pdf", timeout=60).read()
    )
    indexes = {}
    for key, prefix in LAYOUT.items():
        with urlopen(f"{MONTGOMERY}/{prefix}/index.html", timeout=60) as response:
            indexes[key] = sorted(set(re.findall(r"MCUCXR_\d{4}_[01]\.png",
                                                   response.read().decode())))
        (destination / key).mkdir(exist_ok=True)
    shared = set.intersection(*(set(names) for names in indexes.values()))
    if len(shared) != 138 or any(set(names) != shared for names in indexes.values()):
        raise ValueError(f"NIH image/mask indexes disagree or changed: {[(k, len(v)) for k,v in indexes.items()]}")
    if not {f"MCUCXR_{case}.png" for case in CASES} <= shared:
        raise ValueError("An existing benchmark image is missing from NIH")
    items = [(key, name, destination) for name in sorted(shared) for key in LAYOUT]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(download, items), start=1):
            if index % 24 == 0 or index == len(items):
                print(f"{index}/{len(items)} assets ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "assets/montgomery")
    parser.add_argument("--workers", type=int, default=14)
    options = parser.parse_args()
    acquire(options.destination.resolve(), options.workers)

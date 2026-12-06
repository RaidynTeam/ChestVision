import hashlib
import os
import sys
from pathlib import Path

from core.contracts import ROOT


def verify_checkpoint(path: Path, expected: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint {path}. Run scripts/setup_models.py.")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checkpoint hash mismatch for {path.name}: {actual}")
    return actual


def activate_upstream(name: str) -> Path:
    source = ROOT / "third_party" / name
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source {source}. Run scripts/setup_models.py.")
    for module_name in ("models", "utils"):
        loaded = sys.modules.get(module_name)
        if loaded is not None and not any(
            Path(path).resolve().is_relative_to(source) for path in getattr(loaded, "__path__", ())
        ):
            raise RuntimeError("Run each upstream model in its own Python process.")
    sys.path.insert(0, str(source))
    os.environ.setdefault("YOLOV5_CONFIG_DIR", str(ROOT / ".cache" / "yolov5"))
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    return source

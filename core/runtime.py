import hashlib
import json
import os
import subprocess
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


def verify_source_revision(source: Path, expected: str) -> None:
    if getattr(sys, "frozen", False):
        manifest = json.loads((ROOT / "desktop-source-manifest.json").read_text(encoding="utf-8"))
        record = manifest[source.name]
        if record["revision"] != expected or not record["files"]:
            raise ValueError(f"Unexpected packaged source revision for {source.name}.")
        for relative, digest in record["files"].items():
            verify_checkpoint(source / relative, digest)
        return
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != expected:
        raise ValueError(f"Expected {source.name} revision {expected}, found {revision}.")


def activate_upstream(name: str) -> Path:
    source = (ROOT / "third_party" / name).resolve()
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

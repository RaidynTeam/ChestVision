"""Desktop bridge to the existing isolated inference processes."""
import hashlib
import logging
import os
from pathlib import Path
import sys
from threading import Event
import time

from PySide6.QtCore import QObject, QThread, Signal

from core.demo_assets import COMPARE, EXAMPLES, RAW, Input, reference_paths, readiness
from core.demo_runner import InferenceCancelled, execute, run
from core.detection_settings import ADAPTIVE, DetectionSettings

LOGGER = logging.getLogger(__name__)

class ProgressRelay(QObject):
    stage = Signal(str, float)


def verified_input(path):
    if all(candidate.is_file() for candidate in reference_paths(path.stem)):
        match = RAW / "images" / f"{path.stem}.png"
        candidates = [match] if path.stem in EXAMPLES else []
    else:
        candidates = []
    # Match the example by bytes even if an exported copy was renamed.
    candidates.extend(RAW / "images" / f"{key}.png" for key in EXAMPLES
                      if key != path.stem and all(p.is_file() for p in reference_paths(key)))
    digest = None
    size = path.stat().st_size
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size == size:
            if digest is None:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").digest()
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").digest() == digest:
                    return Input(path, path.name, candidate.stem)
    return Input(path, path.name)


class InferenceJob(QThread):
    finished_run = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, path: Path, destination: Path, parent=None):
        super().__init__(parent)
        self.path = path
        self.destination = destination
        self.cancel = Event()
        self.progress_events = ProgressRelay()

    def progress(self, stage):
        if self.cancel.is_set():
            raise InferenceCancelled()
        self.progress_events.stage.emit(stage, time.monotonic())

    def invoke(self, root, engine, request):
        started = time.monotonic()
        self.progress(engine)
        command = [sys.executable, "--inference-worker"] if getattr(sys, "frozen", False) else None
        environment = dict(os.environ, CHESTVISION_OFFLINE="1", YOLOv5_AUTOINSTALL="false")
        environment.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
        (root / "_preview").mkdir(exist_ok=True)
        environment["MPLCONFIGDIR"] = str(root / "_preview" / "matplotlib")
        environment["YOLOV5_CONFIG_DIR"] = str(root / "_preview" / "yolov5")
        result = execute(root, engine, request, command=command, cancel=self.cancel, env=environment)
        failed = result.get("error") or result.get("results", {}).get("original", {}).get("error")
        self.progress_events.stage.emit(engine + ("_failed" if failed else "_done"), time.monotonic())
        result["desktop_elapsed_seconds"] = time.monotonic() - started
        return result

    def run(self):
        try:
            assets = readiness()["models"]
            missing = next((f"{name}: {status}" for name, status in assets.items() if status != "Verified"), None)
            if missing is not None:
                raise ValueError(missing)
            if self.cancel.is_set():
                raise InferenceCancelled()
            started = time.monotonic()
            root = run(verified_input(self.path), COMPARE, False, "cpu",
                       detection=DetectionSettings(profile=ADAPTIVE), presentation=True,
                       executor=self.invoke, runs_dir=self.destination, stage=self.progress)
            self.progress_events.stage.emit("complete", time.monotonic())
            import json
            report_path = root / "evaluation.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["desktop_elapsed_seconds"] = time.monotonic() - started
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if self.cancel.is_set():
                raise InferenceCancelled()
        except InferenceCancelled:
            self.cancelled.emit()
        except Exception as error:
            LOGGER.exception("Desktop segmentation failed")
            self.failed.emit(str(error))
        else:
            self.finished_run.emit(root)

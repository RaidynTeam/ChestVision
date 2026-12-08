# PyInstaller packages a single Windows executable or a macOS application bundle.
import hashlib
import json
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

root = Path(SPECPATH).parent.resolve()
sys.path.insert(0, str(root))
from core.demo_assets import EXAMPLES, RAW, readiness, reference_paths
from scripts.setup_models import YOLO_REF
from scripts.setup_sam import REVISION

status = readiness()
missing = [f"{name}: {result}" for name, result in status["models"].items() if result != "Verified"]
missing += [f"{name}: example or reference missing" for name, present in status["examples"].items() if not present]
if missing:
    raise SystemExit("\n".join(missing))

data = []
def include(path):
    data.append((str(path), path.parent.relative_to(root).as_posix()))

for relative in ("desktop/style.qss", "desktop/chestvision-icon.png", "LICENSES.md", "docs/sources.md"):
    include(root / relative)
for path in sorted((root / "assets/frozen").iterdir()):
    if path.is_file():
        include(path)
for name in EXAMPLES:
    for path in [RAW / "images" / f"{name}.png", *reference_paths(name)]:
        include(path)
for path in sorted((root / "models").rglob("*")):
    if path.is_file() and path.suffix in (".pt", ".pth"):
        include(path)

manifest = {}
for name, revision in (("yolov5", YOLO_REF), ("segment-anything", REVISION), ("hybridgnet", None)):
    source = root / "third_party" / name
    files = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if (path.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in relative.parts)
                and (path.suffix in (".py", ".md", ".yaml", ".yml", ".txt") or path.name == "LICENSE")):
            include(path)
            if revision:
                with path.open("rb") as stream:
                    files[relative.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    if revision:
        manifest[name] = {"revision": revision, "files": files}
manifest_path = Path(workpath) / "desktop-source-manifest.json"
manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
data.append((str(manifest_path), "."))

for package in ("torch", "torchvision", "opencv-python", "numpy", "scipy", "torch-geometric", "PySide6-Fluent-Widgets"):
    data.extend(copy_metadata(package))
data.extend(collect_data_files("torch_geometric", includes=["**/*.jinja"]))

application = Analysis(
    [str(root / "desktop_app.py")], pathex=[str(root)],
    datas=data,
    hiddenimports=[
        "scripts.demo_worker", "torch_geometric.nn", "torchvision.ops", "torchvision.transforms",
        "scipy.cluster", "IPython.display", "git", "pandas", "seaborn", "thop", "PIL.ImageOps",
    ],
    excludes=["tkinter", "notebook", "jupyterlab", "pytest"],
)
archive = PYZ(application.pure)
icon = str(root / "desktop/chestvision-icon.png")
if sys.platform == "win32":
    executable = EXE(
        archive, application.scripts, application.binaries, application.datas,
        name="ChestVision", console=False, upx=False, icon=icon,
    )
else:
    executable = EXE(
        archive, application.scripts, [], exclude_binaries=True, name="ChestVision",
        console=False, upx=False,
    )
    folder = COLLECT(executable, application.binaries, application.datas, name="ChestVision", upx=False)
    if sys.platform == "darwin":
        app = BUNDLE(folder, name="ChestVision.app", bundle_identifier="edu.chestvision.desktop", icon=icon)

# ChestVision-425

Educational research prototype for Group 1, Topic 14, AING/CMPE/CMSE 425. For course experiments only. Do not use for medical diagnosis.

This checkout covers S00–S02. It provides independent local validation commands for the official HybridGNet demo and a pretrained YOLOv5 lung-field detector. See [experiment results](docs/experiments.md), [model sources](docs/sources.md), and [licenses](LICENSES.md).

## Windows setup

Prerequisites are Git and uv. Open PowerShell in this checkout. The commands keep the Python runtime and package cache inside the project.

```powershell
$env:UV_CACHE_DIR = "$PWD/.cache/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.python"
uv venv --managed-python --python 3.11.15 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
.venv/Scripts/python.exe scripts/setup_models.py --examples
```

On a CPU-only machine, use `https://download.pytorch.org/whl/cpu` as the PyTorch index. The CUDA build can also run on CPU with `--device cpu` or automatically when CUDA is unavailable.

## Run locally

```powershell
.venv/Scripts/python.exe app.py hybrid --device auto --output outputs/hybrid-local
.venv/Scripts/python.exe app.py yolo --device auto --output outputs/yolo-local
.venv/Scripts/python.exe app.py yolo --device auto --image-size 256 --resize stretch --output outputs/yolo-256-local
.venv/Scripts/python.exe app.py yolo --device auto --confidence 0.25 --output outputs/yolo-low-conf-local
```

Each command runs one engine and accepts a PNG or JPEG file or directory via `--input`. Use a new output directory per run. Ground truth is loaded automatically for the bundled Montgomery input. For another batch, pass `--ground-truth` with a directory containing matching filenames under `leftMask/` and `rightMask/`. Custom folders use anatomical side labels by default. Pass `--reference-sides viewer` for folders labeled from the viewer's perspective. Predictions execute offline after setup. Standard PA display orientation is required for interpreting the detector's side labels.

The validation JSON records settings, checkpoint checksum, runtime versions, per-image timings, and metrics. HybridGNet writes three masks, three landmark CSV files, and an overlay per image. YOLOv5 writes all retained boxes, the best candidate per side, and visual overlays of selected and reference boxes.

See [the roadmap](docs/plan.md) for SAM and Gradio integration.

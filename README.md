# ChestVision-425

## Download ChestVision Desktop

| Platform | Download |
| --- | --- |
| Windows x64 | [ChestVision.exe](https://github.com/RaidynTeam/ChestVision/releases/latest/download/ChestVision.exe) |
| macOS Apple Silicon | [ChestVision.app ZIP](https://github.com/RaidynTeam/ChestVision/releases/latest/download/ChestVision-macOS-arm64.zip) |

Open the EXE directly on Windows. On macOS, extract the ZIP and open
`ChestVision.app`. Choose a PNG or JPEG chest X-ray to compare YOLOv5 + SAM ViT-B
with HybridGNet alongside the original. The packaged demo includes the model
weights and runs locally on CPU.

[Desktop source and setup](https://github.com/RaidynTeam/ChestVision/tree/desktop-executable) ·
[All releases](https://github.com/RaidynTeam/ChestVision/releases)

Educational research prototype for Group 1, Topic 14, AING/CMPE/CMSE 425. For course experiments only. Do not use for medical diagnosis.

The CLI supports independent HybridGNet and YOLOv5/SAM processes. With validated detector reports, the SAM process exports original Single Box, derived Single Box, and Dual Box results on the same image. The report and presentation scripts compare those outputs with HybridGNet and manual lung masks. See [experiments](docs/experiments.md), [architecture](docs/architecture.md), and [licenses](LICENSES.md).

**Start here for installation, launch commands and the classroom walkthrough. [LIVE_DEMO.md](LIVE_DEMO.md)**

ChestVision Desktop is a PySide6 app that compares YOLOv5 + SAM ViT-B and HybridGNet on a PNG or JPEG chest X-ray. The comparison includes model masks and the original image, with PNG, TXT and ZIP export. Installed example images have paired manual references. See [desktop setup and packaging](docs/desktop.md).

The application draws on Khalili et al. (IEEE Access 2024) and Gaggion et al. (IEEE TMI 2023). The weights and training differ from the original papers. [Article 1](https://doi.org/10.1109/ACCESS.2024.3454188) · [Article 2](https://doi.org/10.1109/TMI.2022.3224660) · [Model provenance](docs/sources.md) · [Licensing and attribution](LICENSES.md).

## Launch the desktop app

After [first-time setup](LIVE_DEMO.md), run `python desktop_app.py` from the project environment. See the [presentation checklist](docs/presentation_checklist.md) for a classroom rehearsal.

## Full research dataset setup

For the classroom app, follow [LIVE_DEMO.md](LIVE_DEMO.md). The commands here acquire the full research dataset and prepare the original training and evaluation partitions. Use PowerShell with Git, GitHub CLI, curl.exe and uv.

```powershell
$env:UV_CACHE_DIR = "$PWD/.cache/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.python"
uv venv --managed-python --python 3.11.15 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
uv pip check --python .venv/Scripts/python.exe
$py = ".venv/Scripts/python.exe"
& $py scripts/setup_release.py
& $py scripts/acquire_montgomery.py
& $py scripts/prepare_lung_fields.py --seed 425
```

For a CPU-only inference installation, use the PyTorch `https://download.pytorch.org/whl/cpu` index. GPU training uses the CUDA environment; the CLI defaults to the available CUDA device and supports `--device cpu` for inference. Provide new output paths for repeat runs. Dataset preparation writes a new fixed partition directory. Use `--destination` when generating a separate dataset.

## Reproduce training and validation

```powershell
$py = ".venv/Scripts/python.exe"
& $py scripts/train_lung_fields.py --epochs 2 --batch 16 --output outputs/repro-feasibility
& $py scripts/train_lung_fields.py --epochs 70 --patience 18 --batch 16 --output outputs/repro-yolov5m
$trained = "outputs/repro-yolov5m"
$ckpt = "$trained/weights/best.pt"
$training = "$trained/summary.json"
$val = "$trained/validation.json"
$test = "$trained/test.json"
& $py scripts/validate_lung_fields.py --partition val --checkpoint $ckpt --training-summary $training --output $val
& $py scripts/validate_lung_fields.py --partition test --checkpoint $ckpt --training-summary $training --operating-point $val --output $test
& $py scripts/validate_lung_fields.py --partition benchmark --checkpoint $ckpt --training-summary $training --operating-point $val --output "$trained/benchmark.json"
```

The `summary.json` hash authenticates locally generated weights against that specific run. The two detector reports lock the operating point for dual-prompt use. The original weights remain available for the independent single-prompt experiment. Use the same frozen reports for comparison figures.

## Segmentation and comparison

```powershell
$py = ".venv/Scripts/python.exe"
$val = "assets/frozen/detector-validation.json"
$test = "assets/frozen/detector-test.json"
& $py scripts/segment_lungs.py sam --partition test --validation-report $val --heldout-detector-report $test --output outputs/sam-local
& $py scripts/segment_lungs.py hybrid --partition test --output outputs/hybrid-local
& $py scripts/present_lung_results.py --sam outputs/sam-local --hybrid outputs/hybrid-local --output outputs/presentation-local
& $py -m unittest discover -s tests -v
```

For the independent original Single Box experiment, omit both detector report arguments. For a single standard frontal PNG or JPEG, use `--input path/to/image.png` in place of the dataset partition. External images have no reference metrics unless processed as part of a paired dataset. Provide standard frontal orientation with the patient's right on the viewer's left. The CLI interprets rather than detects orientation. The original S00–S02 validation entry points remain available through `app.py`.

## Remaining academic tasks

- Prepare the presentation.
- Rehearse the live demonstration.
- Write the final academic report.

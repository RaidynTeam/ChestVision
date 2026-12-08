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

ChestVision combines HybridGNet lung and heart segmentation with YOLOv5m single- and dual-box prompts for Meta SAM ViT-B. The light-themed Gradio app uses one workflow: upload a PNG or JPEG, select a model, run segmentation, view the result, and export PNG, TXT or ZIP. Result tabs show Figure 5 preprocessing, native ROI crops, masks and landmarks where applicable. Dual Box and Compare All use adaptive recovery only for missing classes. The research implementation retains manual SAM prompts, occlusion and the derived single-box experiment. See the [architecture](docs/architecture.md), [frozen V3 results](docs/v3-results.md), and [V5 experiments](docs/v5-detection.md).

The Windows setup guide installs pinned Python 3.11 dependencies, acquires the upstream models, verifies the private release's custom detector and downloads paired example images from NIH. Both CPU and compatible NVIDIA CUDA systems can run the demo offline after setup. The benchmark covers 19 held-out images from one site. Uploads that exactly match an installed NIH example use its paired manual masks. Other uploads show N/A for reference-dependent metrics.

The application draws on Khalili et al. (IEEE Access 2024) and Gaggion et al. (IEEE TMI 2023). The weights and training differ from the original papers. [Article 1](https://doi.org/10.1109/ACCESS.2024.3454188) · [Article 2](https://doi.org/10.1109/TMI.2022.3224660) · [Model provenance](docs/sources.md) · [Licensing and attribution](LICENSES.md).

## Launch the dashboard

```powershell
.venv/Scripts/python.exe gui.py
```

Open [the local application](http://127.0.0.1:7860). On Windows, `launch_demo.bat` opens the browser and enables the external-network guard. Run `launch_demo.bat preflight` for asset checks or add `--device cpu` to launch on CPU. The dashboard runs HybridGNet, original YOLO/SAM Single Box, Dual Box, and Compare All. The original CLI commands below remain available.

[User guide](docs/user_guide.md) · [Classroom demo script](docs/demo_script.md) · [Presentation checklist](docs/presentation_checklist.md) · [Release and tests](docs/release.md) · [V5 detection and validation](docs/v5-detection.md)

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

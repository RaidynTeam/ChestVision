# ChestVision desktop on macOS

Open `ChestVision.app`, choose a PNG or JPEG chest X-ray, and wait for both models to finish. The left panel shows YOLOv5 + SAM ViT-B, the center shows the input, and the right panel shows HybridGNet. Use the controls beneath each model to inspect its masks, boxes or landmarks.

Choose **Export…** to compose a PNG from the panels you select. The panel list supports drag reordering and Move up / Move down. Results ZIP and Summary TXT export the existing experiment artifacts. The app uses the CPU and runs the inference workers locally.

## Build locally

With the Python 3.11 environment and the verified assets from [LIVE_DEMO.md](../LIVE_DEMO.md) installed, run these commands on the Mac that will produce the bundle.

```sh
.venv/bin/python -m pip install -r requirements-packaging.txt
mkdir -p "$HOME/Applications"
.venv/bin/python -m PyInstaller --noconfirm --distpath "$HOME/Applications" desktop/ChestVision.spec
open "$HOME/Applications/ChestVision.app"
```

The build uses the current Mac architecture and bundles the pinned model weights and upstream source. See [LICENSES.md](../LICENSES.md) for attribution and dataset terms. It is an educational research demo. Public packages omit Montgomery images and masks. Source builds can use local reference masks when an input matches an installed example.

## Windows packaging

Use Windows and the [desktop setup](../LIVE_DEMO.md). Install `requirements-packaging.txt`
and run `python -m PyInstaller --noconfirm desktop/ChestVision.spec` from the
repository root. The spec creates the single file `dist/ChestVision.exe`.

## Manual GitHub Actions build

In GitHub, open **Actions → Build ChestVision Desktop → Run workflow** and leave
the workflow branch set to `main`. The workflow builds both packages from the
selected branch's dispatch commit. Once Windows x64 and macOS Apple Silicon both
succeed, it publishes `ChestVision.exe` and `ChestVision-macOS-arm64.zip` in one
[GitHub Release](https://github.com/RaidynTeam/ChestVision/releases/latest). The
Mac ZIP contains `ChestVision.app`. The files are also available as run artifacts.

The jobs package the verified model weights. Obtain Montgomery images and masks
directly from NLM for local research use. See [LICENSES.md](../LICENSES.md) for
redistribution terms.

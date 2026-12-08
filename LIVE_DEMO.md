# ChestVision-425 Desktop Demo

ChestVision compares lung segmentation on chest X-rays for the CMPE 425 term project. It runs locally on CPU after setup.

## First-time setup

Use Python 3.11 and Git. The model setup needs network access and a GitHub account that can read the team's private release. Run the following in a fresh virtual environment from the repository root on the desktop branch.

1. Install PyTorch and Torchvision for your OS. On Windows, use the CPU wheels:

   `python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu`

   On macOS, use `python -m pip install torch==2.7.1 torchvision==0.22.1`.

2. Install the project requirements with `python -m pip install -r requirements.txt -r requirements-desktop.txt`.
3. Authenticate GitHub CLI with `gh auth login`, then run `python scripts/setup_release.py`. This retrieves and verifies the four model checkpoints and Montgomery examples. The fine-tuned detector is provided by the team's private release. An authorized local copy can be passed with `--checkpoint-file`.

## Run the demo

Run `python desktop_app.py`, or open the packaged application on its target platform. Use **Choose image…** to import `assets/montgomery/images/MCUCXR_0019_0.png`. Compare the model results on either side of the original X-ray. Try **Boxes**, **Landmarks**, and **Binary Mask**, then export the comparison. Saved runs can be reopened from **Recents**.

See [packaging instructions](docs/desktop.md), [presentation notes](docs/demo_script.md), and [license and dataset terms](LICENSES.md).

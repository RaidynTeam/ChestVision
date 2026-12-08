# ChestVision desktop setup

ChestVision compares lung segmentation on chest X-rays for research and education. It runs locally on CPU after setup.

## First-time setup

Use Python 3.11 and Git. The model setup needs network access and access to the team's GitHub release. Run the following in a fresh virtual environment from the repository root on the desktop branch.

1. Install PyTorch and Torchvision for your OS. On Windows, use the CPU wheels:

   `python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu`

   On macOS, use `python -m pip install torch==2.7.1 torchvision==0.22.1`.

2. Install the project requirements with `python -m pip install -r requirements.txt -r requirements-desktop.txt`.
3. Authenticate GitHub CLI with `gh auth login`, then run `python scripts/setup_release.py --models-only`. This retrieves and verifies the four model checkpoints. The fine-tuned detector is provided by the team's GitHub release. An authorized local copy can be passed with `--checkpoint-file`.

## Run the demo

Run `python desktop_app.py`, or open the packaged application on its target platform. Use **Choose image…** to import a frontal chest X-ray you are authorized to use. To obtain the four Montgomery examples and paired manual masks for a local research checkout, run `python scripts/setup_release.py` without `--models-only` and follow the [NLM dataset terms](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf). Public packages omit those examples. Compare the model results on either side of the original X-ray. Try **Boxes**, **Landmarks**, and **Binary Mask**, then export the comparison. Saved runs can be reopened from **Recents**.

See [packaging instructions](docs/desktop.md), [presentation notes](docs/demo_script.md), and [license and dataset terms](LICENSES.md).

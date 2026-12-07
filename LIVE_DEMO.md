# ChestVision-425 Live Demo

ChestVision compares lung segmentation on frontal chest X-rays for Group 1, Topic 14 of the CMPE 425 Computer Vision term project. HybridGNet also predicts the heart and anatomical landmarks.

## First-time setup

Use Windows PowerShell with Git, GitHub CLI, uv and Windows curl installed. Sign in to GitHub with an account that can read the private RaidynTeam repository. First-time setup needs internet access.

```powershell
gh auth status
gh repo clone RaidynTeam/ChestVision-425
Set-Location ChestVision-425
git switch main
$env:UV_CACHE_DIR = "$PWD/.cache/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/.python"
uv venv --managed-python --python 3.11.15 .venv
$py = ".venv/Scripts/python.exe"
# Use the CPU build on any machine. Use cu126 in place of cpu for a compatible NVIDIA GPU.
uv pip install --python $py torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $py -r requirements.txt
uv pip check --python $py
& $py scripts/setup_release.py
.\launch_demo.bat preflight
```

Setup downloads and verifies the four checkpoints, pinned upstream implementations, and four Montgomery examples with paired manual lung masks. The fine-tuned detector comes from the authenticated private GitHub Release. Example files come directly from NIH/NLM for research use. [Release assets](https://github.com/RaidynTeam/ChestVision-425/releases/tag/v1.0.0) · [Data terms and attribution](LICENSES.md).

## Launch

```powershell
.\launch_demo.bat preflight
.\launch_demo.bat
# CPU fallback
.\launch_demo.bat --device cpu
```

Open [the local app](http://127.0.0.1:7860). The address is available only while your local server is running. Once setup is complete, the launcher and inference work offline.

## Recommended live demonstration

1. Upload `assets/montgomery/images/MCUCXR_0019_0.png`, select **YOLOv5 + SAM ViT-B — Dual Box** and click **Run Segmentation**.
2. Open **Preprocessing**, then **Bounding Boxes** and **ROI Crops** to show the two anatomical boxes, their derived enclosure and the three crops. Use **Masks** to show raw and postprocessed outputs.
3. Switch to **HybridGNet**, rerun and open **Landmarks** to see all 120 points. Its standalone overlay includes the heart.
4. Switch to **Compare All**, rerun and open **Evaluation**. Exact copies of the four installed example PNGs match their verified paired manual masks. Other uploads show N/A for reference-dependent metrics.
5. Beneath the results, export the current overlay as **PNG**, a readable experiment summary as **TXT**, or all applicable artifacts as **ZIP**. Use **Reset** to start a new comparison.

For a second case, upload `assets/montgomery/images/MCUCXR_0251_1.png`. The two other installed examples are `assets/montgomery/images/MCUCXR_0068_0.png` and `assets/montgomery/images/MCUCXR_0001_0.png`.

## Model explanation

- **HybridGNet** estimates anatomical landmarks and masks for the right lung, left lung and heart.
- **Single Box** uses the upstream YOLOv5m's joint lung prediction as one SAM ViT-B prompt. **Dual Box** uses the fine-tuned YOLOv5m to prompt SAM separately for each lung. YOLO/SAM targets lungs.
- **Compare All** runs the three primary methods side by side. The separate Derived Single Box experiment remains available through the research CLI.
- **Adaptive Detection** uses the standard 0.70 starting threshold and checks 0.50, 0.30 and 0.15 only for missing classes. A recovered box is flagged. The frozen **Article Standard** configuration remains available through the CLI.

## Troubleshooting

| Issue | What to do |
| --- | --- |
| Missing checkpoint | Check private release access with `gh auth status`, then rerun `& $py scripts/setup_release.py`. For an authorized local copy, pass `--checkpoint-file "path/to/yolov5_lung_fields_best.pt"`. |
| Missing example or mask | Reconnect to the internet and rerun setup to retrieve the missing NIH files. |
| CUDA error | Restart with `.\launch_demo.bat --device cpu`. |
| Port in use | Run `.\launch_demo.bat --port 7861` and open [port 7861](http://127.0.0.1:7861). |
| Partial lung detection | Read the missing-side warning. The UI has already attempted adaptive recovery. Inspect the available result and review the TXT or ZIP provenance. |
| Offline rehearsal | Run preflight after setup, then launch using the commands above. |

## Important limitations

This educational research prototype is unsuitable for clinical diagnosis. Accuracy metrics require paired, valid ground-truth masks. The implementation is inspired by the two reference papers and uses different trained checkpoints or training procedures. [Papers and model provenance](docs/sources.md).

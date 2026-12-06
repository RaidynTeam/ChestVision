# ChestVision-425 Live Demo

ChestVision compares lung segmentation on frontal chest X-rays for Group 1, Topic 14 of the CMPE 425 Computer Vision term project. HybridGNet also predicts the heart and anatomical landmarks.

## First-time setup

Use Windows PowerShell with Git, GitHub CLI, uv and Windows curl installed. Sign in to GitHub with an account that can read the private RaidynTeam repository. First-time setup needs internet access.

```powershell
gh auth status
gh repo clone RaidynTeam/ChestVision-425
Set-Location ChestVision-425
git switch --detach v1.0.0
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

1. Select the local example `MCUCXR_0019_0`. Choose **YOLOv5 + SAM ViT-B — Dual Box** and click **Run segmentation**.
2. Open **Preprocessing** for the Article 1 Figure 5 workflow. Open **Bounding Boxes** to show the derived both-lung enclosure and two anatomical boxes. Open **ROI Crops** for all three native crops and **Masks** for raw and postprocessed outputs.
3. Switch to **HybridGNet**, rerun and show the lung and heart overlays. Open **Landmarks**.
4. Switch to **Compare All**, rerun and open **Evaluation**. Explain that this example has paired manual masks and that the current scores measure lungs. The heart layer is available under **Overlay controls**.
5. If time permits, enable artificial occlusion in **Robustness**, or choose **Adaptive Detection** in **Advanced settings**. Adaptive recovery may make no change on a complete detection.
6. Open **Downloads** and export the experiment ZIP.

## Model explanation

- **HybridGNet** estimates anatomical landmarks and masks for the right lung, left lung and heart.
- **Single Box** uses the upstream YOLOv5m's joint lung prediction as one SAM ViT-B prompt. **Dual Box** uses the fine-tuned YOLOv5m to prompt SAM separately for each lung. YOLO/SAM targets lungs.
- **Compare All** runs the three primary methods side by side. The optional Derived Single Box uses the enclosure of both independent predictions.
- **Article Standard** uses the frozen Dual Box operating point. **Adaptive Detection** experimentally checks lower scores for a missing lung class and flags any recovered prediction.

## Troubleshooting

| Issue | What to do |
| --- | --- |
| Missing checkpoint | Check private release access with `gh auth status`, then rerun `& $py scripts/setup_release.py`. For an authorized local copy, pass `--checkpoint-file "path/to/yolov5_lung_fields_best.pt"`. |
| Missing example or mask | Reconnect to the internet and rerun setup to retrieve the missing NIH files. |
| CUDA error | Use **CPU retry** or restart with `.\launch_demo.bat --device cpu`. |
| Port in use | Run `.\launch_demo.bat --port 7861` and open [port 7861](http://127.0.0.1:7861). |
| Partial lung detection | Read the missing-side warning. Enable **Adaptive Detection** or supply an explicitly labeled manual SAM prompt. |
| Offline rehearsal | Run preflight after setup, then launch using the commands above. |

## Important limitations

This educational research prototype is unsuitable for clinical diagnosis. Accuracy metrics require paired, valid ground-truth masks. The implementation is inspired by the two reference papers and uses different trained checkpoints or training procedures. [Papers and model provenance](docs/sources.md).

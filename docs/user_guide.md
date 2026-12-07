# ChestVision user guide

1. Install the local model assets and Python environment. Run `.\launch_demo.bat preflight` from the repository root, then `.\launch_demo.bat`. [Setup and troubleshooting](../LIVE_DEMO.md).
2. Upload a frontal PNG or JPEG with the patient's anatomical right on the viewer's left. The upload retains its original bytes and bit depth.
3. Select a model and click **Run Segmentation**. The result area shows the tabs supported by the completed run. Changing the image or model clears the old results and links.
4. Select an artifact under **PNG image** or keep the default final overlay. **Export TXT** describes the current experiment and **Export ZIP** includes the original input, native artifacts and metadata. **Reset** clears the screen and returns to Dual Box. Saved runs persist under `outputs/gui_runs/`.

| Workflow | Image to upload |
| --- | --- |
| First presentation example | `assets/montgomery/images/MCUCXR_0019_0.png` |
| Challenging comparison | `assets/montgomery/images/MCUCXR_0251_1.png` |
| Joint-box limitations | `assets/montgomery/images/MCUCXR_0068_0.png` |
| Prior benchmark example | `assets/montgomery/images/MCUCXR_0001_0.png` |

Evaluation uses the paired masks only when the upload exactly matches the bytes of an installed example. Other uploads show N/A for accuracy metrics and retain available inference timing. Compare All uses a lung-only HybridGNet overlay in Results. The heart remains visible in Masks and Landmarks and is included in the ZIP.

Dual Box and Compare All use the existing V5 Adaptive Detection policy. The detector first evaluates 0.70 confidence with NMS IoU 0.60 and retains its accepted boxes. It checks 0.50, 0.30 and 0.15 only for missing classes, reusing one neural forward pass. If a valid candidate is absent, ChestVision reports the affected side and preserves any available mask. The research CLI retains the frozen Article Standard configuration. [Algorithm and historical experiment results](v5-detection.md).

The GUI runs locally on [port 7860](http://127.0.0.1:7860). Restart with `.\launch_demo.bat --device cpu` for CPU inference. Manual prompts, experimental detector settings, derived Single Box and occlusion remain in the research implementation and evidence. [Architecture](architecture.md).

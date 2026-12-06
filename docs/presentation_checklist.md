# Presentation checklist

- [ ] Open PowerShell in ChestVision-425 and run `cmd /c launch_demo.bat preflight`. Confirm that all four models and all four examples pass.
- [ ] Run `cmd /c launch_demo.bat` and open [the local dashboard](http://127.0.0.1:7860).
- [ ] Check the device badge. If CUDA fails, use **CPU retry** or start the launcher with `--device cpu`.
- [ ] Run Dual Box on `MCUCXR_0019_0`. Verify that both independent boxes, the three native crops and the two masks render.
- [ ] Check that the generated ZIP downloads and contains `configuration.json`, `evaluation.json` and the selected output files.
- [ ] Select Presentation view and check the browser at 100% zoom on the projector. Use the same window for the presentation.
- [ ] Keep the [saved S03 presentation evidence](../outputs/s03-presentation-release) available for an offline fallback.

The primary demonstration runs locally after setup. [Official hosted HybridGNet demo](https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation) is an optional backup when internet access is available.

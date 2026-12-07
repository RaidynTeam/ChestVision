# Presentation checklist

- [ ] Open PowerShell in ChestVision-425 and run `cmd /c launch_demo.bat preflight`. Confirm that all four models and all four examples pass.
- [ ] Run `cmd /c launch_demo.bat` and open [the local dashboard](http://127.0.0.1:7860).
- [ ] If GPU inference fails, restart using `.\launch_demo.bat --device cpu`.
- [ ] Upload `assets/montgomery/images/MCUCXR_0019_0.png` and run Dual Box. Verify that both independent boxes, the three native crops and the two masks render.
- [ ] Check Export PNG, Export TXT and Export ZIP. The ZIP includes `configuration.json`, `evaluation.json` and the experiment artifacts.
- [ ] Check the browser at 100% zoom on the projector. Use the same window for the presentation.
- [ ] Keep the [saved S03 presentation evidence](../outputs/s03-presentation-release) available for an offline fallback.

The primary demonstration runs locally after setup. [Official hosted HybridGNet demo](https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation) is an optional backup when internet access is available.

# Classroom demonstration

Use `assets/montgomery/images/MCUCXR_0019_0.png` from the installed examples. Open [ChestVision](http://127.0.0.1:7860) after launch. [First-time setup](../LIVE_DEMO.md).

1. Upload the example, select **Dual Box** and run segmentation. Point out the two colored anatomical lung masks.
2. Open **Preprocessing**. Describe the 256 × 256 resize and the normalized, CLAHE-enhanced and gamma-corrected channels. In **Bounding Boxes**, distinguish each anatomical detection from their derived enclosure. Show the three native **ROI Crops** and the raw and postprocessed **Masks**.
3. Switch to **HybridGNet** and rerun. Show the heart mask and the 44 right-lung, 50 left-lung and 26 heart landmarks.
4. Switch to **Compare All** and rerun on the same upload. Explain the joint prompt used by the original Single Box and the individual prompts used by Dual Box. Open **Evaluation** and describe the paired lung reference for this example. The comparison overlay uses lungs for all three predictors.
5. Export the comparison **PNG**, readable **TXT** and full experiment **ZIP**. Explain that adaptive recovery, when needed, is reported in the run summary and export.

If the GPU is unavailable, restart with `.\launch_demo.bat --device cpu`. The app and inference run offline after setup.

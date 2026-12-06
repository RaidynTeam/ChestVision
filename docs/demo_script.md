# Classroom demo

1. Launch ChestVision and confirm the device and local readiness at the top. Select **MCUCXR_0019_0**, leave **Dual Box** selected, then run segmentation.
2. Open **Preprocessing**. Follow the raw image through resizing, normalization, CLAHE, gamma correction and the three-channel stack. Explain that YOLO uses the normalized image and sends independent boxes to SAM on the full image.
3. Open **Bounding Boxes**. Show the real left and right predictions and the derived amber envelope. Then open **ROI Crops** and inspect the three native crops.
4. Choose **HybridGNet** and run the same image. Open **Landmarks** to show the lung and heart contours and the 120 points. Toggle the heart or the landmark points.
5. Choose **Compare All**. For the controlled prompt-count comparison, enable **Include Derived Single Box** in Advanced Settings. Run the same image and open **Evaluation**. Point out the difference between the current paired reference scores and the separate frozen 19-case table.
6. Open **Robustness**, enable the default occlusion rectangle, and inspect its preview. Use HybridGNet for a shorter live run or Compare All to compare every method. Explain that agreement with the original prediction measures stability. With a paired case, scores in both arms use the same manual anatomy reference.
7. Save a ZIP from **Downloads**. If the browser or GPU is slow, use the saved [S03 comparison](../outputs/s03-presentation-release/MCUCXR_0251_1-comparison.png) and [Figure 5 diagram](../outputs/s03-presentation-release/MCUCXR_0019_0-pipeline.png), which are actual model outputs.

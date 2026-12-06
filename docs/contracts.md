# Engine and evidence contracts

- Image input is decoded as an original-size 8-bit grayscale array. Native 16-bit Montgomery PNGs follow OpenCV's standard grayscale decode. Measurements use each image's native width and height.
- HybridGNet returns original-image integer `(x,y)` points in official contour order. The right lung has 44 points, left lung 50, and heart 26. The PNG masks use 0 for background and 255 for foreground. Each organ has its own mask, including where organs overlap.
- YOLOv5 returns floating-point original-pixel `[x1,y1,x2,y2]` boxes, scores, and the detector's class ID. The validation convention assumes a frontal image displayed with the patient's right on the viewer's left. A center at exactly the image midpoint is assigned to the left anatomical side. A box spanning at least half the image width and reaching x <= 0.40 width and x >= 0.60 width is labeled a bilateral span before assigning laterality. Use the highest confidence per side for the remaining boxes and save every retained candidate in JSON. The bilateral span is scored separately against one rectangle enclosing both manual masks. A side with no prediction keeps its reference and receives a null IoU.
- Manual mask boxes use occupied pixel minima and exclusive maxima. Side-specific IoU compares each selected prediction with the corresponding manual mask box. Both model output geometry and reference geometry are saved for inspection.
- Inference timing includes input transformation and output generation in memory including HybridGNet rasterization. It excludes input file decoding, model load, reference evaluation and artifact writes. The first call can include device initialization. These are end-to-end engine timings, not raw network latency.

For the downloaded Montgomery sample, all 12 `leftMask` foreground centroids lie on the viewer's left (normalized x 0.235–0.348), and all 12 `rightMask` centroids lie on the viewer's right (0.616–0.763). The validator maps these viewer-side directory names to the opposite anatomical side. Custom references default to anatomical folder labels and can opt into the viewer-side convention.


## V3 engine and UI contract

- `segment_lungs.py hybrid` runs the original contour model in its own process. `segment_lungs.py sam` provides Single Box, and adds Derived Single Box and Dual Box when supplied with matched validation and untouched-test detector reports that passed acceptance. A future Compare All action can run both processes for the same image.
- Each original YOLO joint prediction carries its actual detector confidence. Each fine-tuned side has its actual anatomical class and confidence. The enclosure derives from both sides with no confidence field. A missing side has an explicit null and the envelope is unavailable. Raw and postprocessed masks have separate files. Clinical orientation beyond the stated standard frontal display is outside the contract.
- Coordinates are original-image XYXY, normalized XYXY and external 256-pixel XYXY. The crop uses floor for top left, ceiling for bottom right, and exclusive maxima. No annotations are drawn in crops. The lossless original PNG and crops preserve decoded pixel values and bit depth.
- The evaluation uses native image pixels, all defined organ comparisons and independent references. Missing masks score as empty for accuracy metrics. Hausdorff is symmetric maximum boundary distance in pixels and undefined for a missing prediction against a nonempty target. Means exclude undefined values and report the number of cases included.
- Future tabs can read the original image, preprocessing, detection artifact and crop directories, raw masks, postprocessed masks, overlays, comparison panels, and metric JSON. Per-case directories can be bundled for export. Preserve the mask PNGs, box JSON, and landmark CSVs as standalone downloads.

## V4 dashboard contracts

Only explicitly selected local examples attach paired manual masks. Arbitrary uploads are validated inside Gradio's project-local upload cache and copied byte-for-byte before inference. Occlusion coordinates are stored as exclusive original-image XYXY, along with the requested percentages. For a paired example both runs use the same manual masks. Agreement in the robustness table compares the original and occluded predictions.

`configuration.json` records the input, device, model mode, geometry and preprocessing. `evaluation.json` adds actual per-arm outputs, timing, statuses, metrics and provenance. Exports include only result files under the current run. Benchmark JSON is opened separately for the historical table. A failed worker cannot substitute another method's result.

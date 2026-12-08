# Architecture

## Current execution

Each CLI process loads one model on first use. Both upstream projects use top-level Python packages named `models` and `utils`. Separate processes let each engine use the original imports and dependencies in one virtual environment. The engines take an original-size 8-bit grayscale array and map all geometry back to that image.

HybridGNet uses the official demo's two image-to-graph skip connections and a 64-dimensional latent representation. The wrapper instantiates the demo's graph configuration and loads the original state dictionary from an explicit path. It calls the demo's square-padding, cubic 1024-pixel resize, inverse coordinate transform, contour rasterization and overlay routines. The journal evaluated several graph variants and trained on JSRT for its cross-dataset experiments. The demo credits the subsequent ISBI multi-center, heterogeneous-label training procedure. No exact equivalence to the journal's evaluation checkpoint or test split is asserted.

The YOLO release contains a YOLOv5m detector with an actual convolutional backbone, multi-scale feature fusion neck and three-scale detection head. The candidate uses one lung class. Original grayscale is repeated into three channels, converted to floating point and divided by 255. The primary run uses the upstream detect entry point's 640-pixel, stride-aware letterbox convention and the article's 0.70 confidence and 0.60 NMS IoU settings. The separate 256-pixel stretch run probes the article's resize. Ultralytics v7.0 NMS suppresses boxes using standard box IoU. Article 1 discusses GIoU in its detection section. The candidate's pretrained variant and training are specific to its release.

## S03 plan

Figure 5 and Sections III–IV of Article 1 describe a normalized 256×256 detector input and a stacked normalized, CLAHE-enhanced and gamma-corrected SAM input. Later integration will keep CLAHE, gamma and small-component thresholds explicit and configurable. Inspect SAM's official preprocessing and prompt-coordinate transformations before mapping predicted boxes and masks between coordinate systems. Use separate raw and cleaned lung masks, small-component removal, 3×3 opening followed by 3×3 closing and original-size overlays.

The article trained YOLO for 200 epochs, with image size 256 and batch size 32. Its fine-tuned SAM ViT-B used Adam at an initial learning rate of 0.0001 and an unweighted sum of Soft Jaccard Focal (gamma 2) and Tversky (alpha 0.7, beta 0.3). The planned generic original Meta checkpoint and externally trained YOLO checkpoint support an article-inspired architectural reproduction. Published experimental scores refer to the paper's training and evaluation.

## V3 training and inference

S02B uses the pinned Ultralytics YOLOv5 v7.0 transfer-learning path and the original chest-trained YOLOv5m initialization. Ultralytics rebuilds the two-class head and transfers compatible weights. Native grayscale is resized and min-max normalized in the same 256-pixel geometry used by the detector at inference. The single detector input repeats the normalized grayscale plane three times for the pretrained backbone. Horizontal flipping is disabled in stock training because classes encode anatomical laterality. The separate `flipped_label` helper and tests specify the required remapping for any future implementation.

The three SAM experiments share an embedding for a given input and configuration. Image-space prompts scale first to 256×256 and then through the official SAM transform to internal encoder coordinates. The original joint-box baseline uses the original detector's established 640-pixel letterbox path. The dual detector uses one 256-pixel pass for its independent boxes and their derived envelope. All SAM prompts use the full preprocessed image. ROI crops are exports.

Figure 5 preprocessing uses native-depth grayscale, area resampling when downsampling both axes, min-max normalization to 0–255, CLAHE (clip 2.0, grid 8×8), and gamma 0.8. The stack order is normalized, CLAHE, gamma. Defaults belong to this implementation. Meta SAM selects the candidate with the highest predicted mask quality per prompt. Postprocessing removes 8-connected components smaller than 64 pixels in the external 256×256 space, opens and closes with a 3×3 square, then restores binary masks with nearest-neighbor interpolation. Dual unions retain overlaps and log them. HybridGNet reads the same original radiograph through the established native demo path in an independent process.

Article 1 used purpose-trained SAM and its own datasets and detector training. This implementation uses the published generic Meta checkpoint unchanged. Article 2 reported research experiments using other HybridGNet checkpoints and data splits. The deployed official demo weights retain their later multi-center training provenance.

## V4 local dashboard

The PySide6 application sends local image inputs and model settings to the per-engine worker. HybridGNet and YOLO/SAM remain in separate processes, and Compare All executes them sequentially. The SAM worker executes only requested detector branches and reuses an embedding per image across compatible prompts. Robustness sends two immutable input paths to each worker so it can reuse the loaded models. Desktop reviews are saved under the user’s ChestVision application data folder. Research workflows can keep original and occluded arms separately.

## V6 presentation interface

The UI holds one active experiment ID per browser session and invalidates results on upload, model changes and reset. The selected model determines routing. A completed run determines which result sections appear. Worker processes remain serialized and retain the original segmentation implementations.

The GUI uses V5 adaptive recovery for both Dual Box modes. CLI Article Standard remains frozen. An upload is paired only if its bytes are identical to one of the installed NIH examples and both reference masks are present. Display previews are separate from native artifacts. The exporter adds original-geometry joint crops, labeled native comparisons, and a UTF-8 summary before the existing ZIP writer collects the current run. Raw worker logs and internal previews remain outside the ZIP.

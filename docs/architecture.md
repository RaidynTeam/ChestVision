# Architecture

## Current execution

Each CLI process loads one model on first use. Both upstream projects use top-level Python packages named `models` and `utils`. Separate processes let each engine use the original imports and dependencies in one virtual environment. The engines take an original-size 8-bit grayscale array and map all geometry back to that image.

HybridGNet uses the official demo's two image-to-graph skip connections and a 64-dimensional latent representation. The wrapper instantiates the demo's graph configuration and loads the original state dictionary from an explicit path. It calls the demo's square-padding, cubic 1024-pixel resize, inverse coordinate transform, contour rasterization and overlay routines. The journal evaluated several graph variants and trained on JSRT for its cross-dataset experiments. The demo credits the subsequent ISBI multi-center, heterogeneous-label training procedure. No exact equivalence to the journal's evaluation checkpoint or test split is asserted.

The YOLO release contains a YOLOv5m detector with an actual convolutional backbone, multi-scale feature fusion neck and three-scale detection head. The candidate uses one lung class. Original grayscale is repeated into three channels, converted to floating point and divided by 255. The primary run uses the upstream detect entry point's 640-pixel, stride-aware letterbox convention and the article's 0.70 confidence and 0.60 NMS IoU settings. The separate 256-pixel stretch run probes the article's resize. Ultralytics v7.0 NMS suppresses boxes using standard box IoU. Article 1 discusses GIoU in its detection section. The candidate's pretrained variant and training are specific to its release.

## S03 plan

Figure 5 and Sections III–IV of Article 1 describe a normalized 256×256 detector input and a stacked normalized, CLAHE-enhanced and gamma-corrected SAM input. Later integration will keep CLAHE, gamma and small-component thresholds explicit and configurable. Inspect SAM's official preprocessing and prompt-coordinate transformations before mapping predicted boxes and masks between coordinate systems. Use separate raw and cleaned lung masks, small-component removal, 3×3 opening followed by 3×3 closing and original-size overlays.

The article trained YOLO for 200 epochs, with image size 256 and batch size 32. Its fine-tuned SAM ViT-B used Adam at an initial learning rate of 0.0001 and an unweighted sum of Soft Jaccard Focal (gamma 2) and Tversky (alpha 0.7, beta 0.3). The planned generic original Meta checkpoint and externally trained YOLO checkpoint support an article-inspired architectural reproduction. Published experimental scores refer to the paper's training and evaluation.

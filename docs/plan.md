# Development plan

| Stage | Status and deliverable |
| --- | --- |
| S00–S02 | Independent workspace, original HybridGNet and original joint-box YOLOv5m evidence preserved. |
| S02B | Verified Montgomery split and fine-tuned class-specific YOLOv5m with acceptance on the untouched test set. |
| S03A | Three original-coordinate box views, a combined view, and three lossless ROI crops when available. |
| S03B | Native input preservation and the 256-pixel Figure 5 preprocessing stack. |
| S03C | Original Meta SAM ViT-B with the original YOLOv5m joint prediction. |
| S03D | Independent dual prompts and the controlled derived joint prompt using the same SAM embedding. |
| S03E | Component filtering, 3×3 opening and closing, nearest-neighbor restoration, and retained raw masks. |
| S03F | Paired four-method evaluations with verified visual evidence. |
| S04 | Loopback Gradio dashboard, native uploads, mode routing and sequential workers. |
| S05 | Current-image metrics, separate benchmark, box and crop inspection, and exports. |
| S06 | Original-versus-occluded inference and robustness report. |
| S07 | Offline browser verification, launcher, guides and presentation screenshots. |

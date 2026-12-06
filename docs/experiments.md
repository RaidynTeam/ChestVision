# S01–S02 experiment results

## Cases and scoring

The validation set contains 12 de-identified frontal PA radiographs from the NIH Montgomery County set. Six are source-labeled normal and six have TB findings. The fixed sample contains 0001, 0002, 0003, 0004, 0005 and 0006 from the normal group and 0104, 0108, 0113, 0117, 0311 and 0399 from the findings group. The last two include examples discussed in Article 1. This is a small, deliberately mixed convenience sample. The HybridGNet demo checkpoint's training overlap with these cases could not be established. These measurements describe this run.

Each mask was kept at source resolution. The 24 manual lung masks were mapped to anatomical side using the dataset's observed viewer-side directory convention. YOLO IoU compares rectangles derived from the manual masks. HybridGNet Dice compares dense masks. There is no manual heart mask in the study subset. [NIH Montgomery dataset](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html), [asset hashes](../outputs/montgomery-sha256.txt).

## HybridGNet

The official demo state dictionary loaded and ran on 12 of 12 scans. Each predicted contour has 44 anatomical right-lung, 50 anatomical left-lung and 26 heart points. Each organ produced a nonempty binary mask at the original image size. Mean Dice across 24 lung masks was **0.9428** and median engine time was **1,391.4 ms** on the RTX 4050. The weakest result was the anatomical left lung on MCUCXR_0311_1 at **0.6474**. Its anatomical right lung scored **0.8607**. The overlays show the predicted point contours on the source images, warranting particular attention to this case.

[Per-image timings and mask areas](../outputs/s01-hybrid-cuda/results.json) · [Full visual contact sheet](../outputs/s01-hybrid-cuda/contact-sheet.png) · [Run log](../outputs/s01-hybrid-cuda.log).

## YOLOv5 candidate

The released artifact is YOLOv5m. The checkpoint stores 100 configured epochs, batch size 16, training image size 640 and SGD. The model uses a three-channel input, one `lung` class and a maximum stride of 32. The saved epoch marker is `-1`. Its checkpoint options do not establish the epoch at which the exported weights were selected.

| Configuration | Cases | Both individual lungs | One individual lung | Zero individual lungs | Joint boxes | Mean joint box IoU | Median engine ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 letterbox, confidence 0.70, NMS IoU 0.60 | 12 | 0 | 0 | 12 | 12 | 0.9584 | 27.9 |
| 256 stretch, confidence 0.70, NMS IoU 0.60 | 12 | 0 | 0 | 12 | 12 | 0.9259 | 25.5 |
| 640 letterbox, confidence 0.25, NMS IoU 0.60 | 12 | 0 | 0 | 12 | 12 | 0.9584 | 41.6 |

All calls executed successfully. Each run returned exactly one raw box per image. Visual inspection of all three contact sheets showed a joint box surrounding the two manual lung boxes. In the 640-pixel baseline the confidence range was 0.936–0.981 and joint-box IoU ranged from 0.907 to 0.988. The amber prediction on MCUCXR_0001_0 was `[827.25, 449.15, 4380.96, 2999.79]` in source pixels, with confidence **0.9643** and joint-box IoU **0.9355**. The two cyan reference boxes remain separate.

Across each run, 0 of 24 anatomical targets had an individual prediction. Detected-only per-lung IoU is undefined. Mean per-lung IoU is 0.000 when missing predictions receive zero. High joint-box IoU describes localization of the region enclosing both lungs. The separation required by Article 1 remains unresolved.

- [640 results and box coordinates](../outputs/s02-yolo-640/results.json) · [Contact sheet](../outputs/s02-yolo-640/contact-sheet.png) · [Log](../outputs/s02-yolo-640.log)
- [256 results and box coordinates](../outputs/s02-yolo-256/results.json) · [Contact sheet](../outputs/s02-yolo-256/contact-sheet.png) · [Log](../outputs/s02-yolo-256.log)
- [Lower-confidence results and box coordinates](../outputs/s02-yolo-640-low-conf/results.json) · [Contact sheet](../outputs/s02-yolo-640-low-conf/contact-sheet.png) · [Log](../outputs/s02-yolo-640-low-conf.log)

## Alternate checkpoints

- The pTB Lung Region Extractor publishes a frontal AP YOLOv5s checkpoint. Its official inference reads the first detected box to crop the entire pulmonary region. Its papers describe a pediatric ROI extraction stage. It does not establish a detector of two separate lung fields. [Official pipeline](https://github.com/dani-capellan/pTB_LungRegionExtractor/blob/main/process.py), [paper](https://arxiv.org/abs/2301.13786).
- The public Lung-Xray-Detection-YoloV5 project targets 14 VinBigData abnormalities. [Project README](https://github.com/mnquang02122001/Lung-Xray-Detection-YoloV5).
- The published multiorgan CXR work evaluates YOLOv8/v9, and the published PLUTO detector targets lateral radiographs. [Multiorgan detection study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11996225/), [PLUTO study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13429648/).

No verified downloadable frontal YOLOv5 checkpoint with distinct lung-field targets was identified in the sources reviewed. The current candidate remains part of S02 evidence. Before S03, obtain and validate a suitable pretrained checkpoint or seek explicit authorization for detector fine-tuning with left and right mask-derived labels. Any new detector should be evaluated on held-out images with per-lung box IoU and failure counts.

## Environment and verification

Windows 11, AMD Ryzen 7 7735HS, RTX 4050 Laptop GPU with 6,141 MiB VRAM, NVIDIA driver 566.26, Python 3.11.15, PyTorch 2.7.1+cu126, Torchvision 0.22.1+cu126, PyG 2.3.0, OpenCV 4.11.0.86, NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0, Matplotlib 3.9.4 and Gradio 5.42.0. [Complete environment listing](../outputs/environment.txt).

Both engines also executed on CPU on MCUCXR_0001_0. HybridGNet matched the official demo pixel for pixel on all three masks and the overlay, and exactly on all landmark coordinates. The demo parity run blocked Python socket connections. [Official demo parity results](../outputs/official-cpu-parity/parity.json). HybridGNet took 1,368.9 ms and the mean of its two lung Dice scores was 0.9703. YOLOv5m took 233.6 ms and returned one joint box with IoU 0.9355. [HybridGNet CPU report](../outputs/s01-hybrid-cpu/results.json) · [YOLOv5 CPU report](../outputs/s02-yolo-cpu/results.json). The YOLO CPU smoke also completed with Python socket connections blocked. [Offline YOLO run](../outputs/s02-yolo-offline/results.json).

Torch Geometric 2.3 sparse pooling requires tensor version counters. The HybridGNet adapter uses the official demo's `torch.no_grad()`. The official sparse constructor and instance normalization emitted compatibility warnings during inference. YOLOv5 v7.0 imports `pkg_resources`, so the verified environment pins Setuptools 75.8.2. The artifact check verified original-size overlays, binary masks, landmark counts and box bounds across all final runs. [Artifact verification](../outputs/validation-artifact-check.json). Timing includes pre- and postprocessing in memory and may include first-use CUDA overhead. Model initialization time is recorded as a separate field in each JSON. [Timing and coordinate definitions](contracts.md).

## V3 continuation

See [V3 results](v3-results.md) for detector fine-tuning, the untouched-test and benchmark reports, and the new SAM comparisons. The historical S01–S02 outputs and numbers above are preserved.

## V4 dashboard experiments

Gradio has separate current and historical metric panels. For current paired cases the workers evaluate the selected algorithms with the existing V3 definitions. For unpaired uploads, ground-truth accuracy is unavailable. Robustness runs repeat the same model on the original and occluded inputs with the rectangle stored in run metadata. See [release verification](release.md); these runs do not update the frozen V3 held-out results.

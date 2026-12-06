# ChestVision-425 V3 results

## Dataset and provenance

The original S00–S02 development milestone is preserved in the project history. The four reference PDFs in `references/` were checked against their recorded hashes. Article 1 Sections III-A–E, III-G–H and IV-A informed the detector, preprocessing, prompt choices, postprocessing and evaluation. Figures 5 and 6 motivate the full-image pipeline and prompt-count comparison.

All 138 local Montgomery images and paired manual masks come from NIH/NLM for research use. Attribute the original dataset and annotations as requested by the publisher. The source page does not specify a separate Creative Commons license for the dataset. The source files and presentation evidence remain local. [NIH source and citation terms](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html), [paired PNG directory](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html).

| Partition | Normal | TB findings | Total |
| --- | ---: | ---: | ---: |
| Training | 52 | 36 | 88 |
| Validation | 11 | 8 | 19 |
| Untouched test | 11 | 8 | 19 |
| Previously examined benchmark | 6 | 6 | 12 |

Seed 425 stratifies by the source image label and reserves the previous 12 before splitting. The source case number is used as the available patient grouping key. The released PNGs do not include separate longitudinal identifiers. Checks reject repeated case keys and exact duplicate source, decoded and normalized image hashes. Only training data is augmented. The two foreground bounds are converted to normalized YOLO center and size labels, with Montgomery's viewer-left mask assigned to anatomical right, class 0, and the viewer-right mask to anatomical left, class 1. All masks were nonempty and aligned to their original image. Reviewable records include [the split and hashes](../assets/derived/montgomery-425/manifest.json), [dataset YAML](../assets/derived/montgomery-425/montgomery.yaml) and [label audit](../assets/derived/montgomery-425/label-audit.png).

## Detector training

Ultralytics YOLOv5m v7.0 initialized from the existing JiseokSeo chest-trained `lung_detection.pt`. The two-class detector head was rebuilt through official transfer learning. The initial weights were verified and preserved. The two-epoch feasibility run confirmed CUDA and mixed precision, using 1,250.9 MiB peak allocated. Its validation mAP@0.50 was approximately 0.17, as expected from the short new-head warm-up. A Pillow adapter resolved the feasibility run's upstream plotting error before the main run.

The full run used 256×256 inputs, batch size 16, 70 epochs, AdamW at an initial learning rate of 0.002, cosine decay, patience 18 and mixed precision. All 70 epochs ran. The run took **187.6 s** wall time, with **1,751.3 MiB allocated** and **1,908.0 MiB reserved** as PyTorch CUDA peaks. Augmentation used rotation ±10°, translation ±8%, scale ±15%, and HSV value gain 0.18. Horizontal/vertical flips, mosaic and mixup were disabled. This run used 70 epochs and batch 16 compared with the paper's 200 and 32. The paper's exact YOLOv5 variant is unspecified.

- [Run configuration](../outputs/s02b-yolov5m/opt.yaml) and [hyperparameters](../outputs/s02b-yolov5m/hyp.yaml)
- [Loss curves and mAP](../outputs/s02b-yolov5m/results.png), [epoch CSV](../outputs/s02b-yolov5m/results.csv), [precision/recall](../outputs/s02b-yolov5m/PR_curve.png), [confusion matrix](../outputs/s02b-yolov5m/confusion_matrix.png), [validation predictions](../outputs/s02b-yolov5m/val_batch0_pred.jpg)
- [Feasibility log](../outputs/s02b-feasibility.log), [full training log](../outputs/s02b-yolov5m.log), [timing and memory](../outputs/s02b-yolov5m/summary.json)
- [Best](../models/yolo/yolov5_lung_fields_best.pt) and [last](../outputs/s02b-yolov5m/weights/last.pt) checkpoint. The best file is 42,050,907 bytes. SHA-256 `828a3600f123a5778709a955ea4ed2036dac052f9f93ac6765fece762fbdd3a3`.

## Detector acceptance

Confidence 0.70 and NMS IoU 0.60 were retained after validation and used unchanged on the test and benchmark. A field counts as correctly detected only if its top class-matched box has IoU ≥ 0.50. Missing fields are scored as zero. AP uses all scores down to 0.001 with class-aware matching.

| Partition | Both | Only one | Neither | Right IoU | Left IoU | Mean IoU | mAP50 | mAP50–95 | Mean confidence | Median / mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 19/19 | 0 | 0 | .8838 | .9127 | .8983 | .9950 | .8256 | .9331 | 22.4 / 32.6 |
| Untouched test | 19/19 | 0 | 0 | .8920 | .9273 | .9096 | .9950 | .8426 | .9412 | 22.0 / 36.2 |
| Previous benchmark | 12/12 | 0 | 0 | .9125 | .8974 | .9049 | .9950 | .8408 | .9348 | 21.8 / 44.0 |

There were zero false positives and zero duplicates at the operating point in all three partitions, with precision and recall both 1.0 at box IoU 0.50. The 90% two-field and 0.80 mean per-lung IoU gates passed. The sample is from one site. [Validation](../assets/frozen/detector-validation.json) · [Untouched test](../assets/frozen/detector-test.json) · [Benchmark](../assets/frozen/detector-benchmark.json).

## Segmentation protocol

The same untouched test cases are used for HybridGNet, the original detector's joint prompt, the new detector's derived envelope prompt and the new detector's two independent prompts. SAM ViT-B uses the original Meta weights, SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`, pinned source `6fdee8f2727f4506cfbbe553e23b895e27956588`, and the candidate with maximum predicted mask quality per prompt. The external 256×256 image stack is separate from the official internal 1024-pixel encoder. Raw and cleaned masks are scored independently, with 64 pixels as the minimum connected component area in preprocessing space. A good detector box establishes localization. SAM still needs to predict the corresponding contour correctly.

Article 1 used SAM fine-tuning with Adam at 0.0001 and a Soft Jaccard Focal plus Tversky loss (gamma 2, alpha 0.7, beta 0.3). This project uses frozen generic SAM and a differently trained YOLOv5m. HybridGNet runs the verified official demo, whose checkpoint follows its later training procedure and does not constitute a reproduction of Article 2's experiments.

The initial Single Box comparison retained an S02 geometry filter that classified a wide box as bilateral only if it covered at least half the image width. On MCUCXR_0080_0 it discarded the original detector's 0.973-confidence box, although that narrow box enclosed both fields. The final protocol passes the original detector's highest-scoring valid box to SAM. The prompt audit verified that the other 18 prompts were unchanged; only the affected Single Box mask was replayed. The detector thresholds, all dual and derived-single masks, and HybridGNet outputs were preserved. The initial result and the corrected audit both remain local. [Initial run](../outputs/s03-sam-test/results.json) · [Final prompt audit](../outputs/s03-sam-final/original_prompt_audit.json) · [Diagnostic](../outputs/s03-original-yolo-failure-diagnostic/results.json).

## Segmentation results on the 19 held-out images

| Method | Output | Dice | IoU | Precision | Recall | Pixel accuracy | Mean HD (px) | Empty masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HybridGNet | raw | 0.9474 | 0.9100 | 0.9427 | 0.9622 | 0.9781 | 146.8 (19/19) | 0 |
| Original Single Box | raw | 0.8500 | 0.7472 | 0.8001 | 0.9366 | 0.9058 | 688.5 (19/19) | 0 |
| Original Single Box | postprocessed | 0.8530 | 0.7513 | 0.8065 | 0.9342 | 0.9088 | 699.2 (19/19) | 0 |
| Derived Single Box | raw | 0.8597 | 0.7605 | 0.8183 | 0.9320 | 0.9153 | 652.9 (19/19) | 0 |
| Derived Single Box | postprocessed | 0.8623 | 0.7641 | 0.8246 | 0.9294 | 0.9177 | 659.9 (19/19) | 0 |
| Dual Box | raw | 0.9363 | 0.8811 | 0.9638 | 0.9127 | 0.9683 | 314.2 (19/19) | 0 |
| Dual Box | postprocessed | 0.9369 | 0.8821 | 0.9666 | 0.9112 | 0.9688 | 321.9 (19/19) | 0 |

Combined lung masks use only lung pixels. Hausdorff is symmetric maximum boundary distance at the original image resolution. Parentheses show how many cases have a defined Hausdorff distance. Patient MCUCXR_0251 appears in Article 1 Figure 6 and was held out from all local detector fitting and threshold selection.

### Anatomical masks and quality review

- HybridGNet raw mean anatomical Dice was 0.9436 right and 0.9510 left.
- Dual Box raw mean anatomical Dice was 0.9364 right and 0.9360 left.
- Dual Box postprocessed mean anatomical Dice was 0.9361 right and 0.9375 left.
- Original Single Box had 0 complete and 0 partial detection failures. The lowest postprocessed Dice was 0.7201 on MCUCXR_0251_1. 1 of 19 masks scored below 0.75 Dice.
- Derived Single Box had 0 complete and 0 partial detection failures. The lowest postprocessed Dice was 0.7126 on MCUCXR_0251_1. 1 of 19 masks scored below 0.75 Dice.
- Dual Box had 0 complete and 0 partial detection failures. The lowest postprocessed Dice was 0.8568 on MCUCXR_0251_1. 0 of 19 masks scored below 0.75 Dice.
- Dual masks overlapped on 0 raw and 0 postprocessed cases. The greatest postprocessed overlap was 0 original pixels. The combined mask is the union, with literal overlaps retained for inspection.

### Inference timing and checks

| Method | Median CUDA ms | Mean CUDA ms |
| --- | ---: | ---: |
| HybridGNet | 1682.7 | 1853.1 |
| Original Single Box | 984.3 | 1069.8 |
| Derived Single Box | 908.2 | 918.7 |
| Dual Box | 1007.6 | 1021.1 |

SAM timings sum the measured preprocessing, detector, shared embedding and decoder phases per case. The embedding is counted once per method in the table for standalone comparison. Disk writes, metric computation and mask morphology are excluded. HybridGNet engine timing includes its standard contour rasterization and overlay.

All 14 automated tests passed. CPU smoke tests with Python socket connections blocked ran both processes. Prior HybridGNet CPU landmarks, masks and overlay matched after decoding, and the original YOLO box coordinates and confidence reproduced the baseline. CUDA segmentation completed for both processes. The artifact verifier compared original PNG pixels, all 57 ROI crops and all dual mask unions, and confirmed exactly one new embedding per case.

[SAM reports and original-resolution exports](../outputs/s03-sam-final/results.json) · [HybridGNet report](../outputs/s03-hybrid-test/results.json) · [Presentation evidence](../outputs/s03-presentation-release) · [Artifact verification](../outputs/v3-artifact-verification.json) · [Unit tests](../outputs/v3-tests.log) · [Environment](../outputs/v3-environment.txt)

Presentation cases were chosen after inference to include strong and weak results and both source groups. Case IDs are MCUCXR_0251_1, MCUCXR_0019_0, MCUCXR_0068_0.

### Visual interpretation

In MCUCXR_0251_1 both single prompts included substantial central non-lung area. Dual Box separated the lung fields but missed some margins, with Dice 0.857 versus HybridGNet 0.911 on that case. MCUCXR_0068_0 shows a similar central false-positive region from both single prompts. On MCUCXR_0019_0 the two masks follow the manual contours more closely. The figures preserve the lower-performing cases as well as a strong case. Dual Box improved combined Dice relative to the controlled derived Single Box on this sample, while HybridGNet had the highest mean Dice. Morphology gave a small mean Dice increase for Dual Box and increased mean maximum boundary distance, so the raw masks remain available.

[Comparison for MCUCXR_0251_1](../outputs/s03-presentation-release/MCUCXR_0251_1-comparison.png) · [Figure 5 example](../outputs/s03-presentation-release/MCUCXR_0019_0-pipeline.png) · [Three box views](../outputs/s03-presentation-release/MCUCXR_0019_0-bbox.png) · [Three native ROI previews](../outputs/s03-presentation-release/MCUCXR_0019_0-crop.png) · [Per-box coordinates and crop geometry](../outputs/s03-sam-final/MCUCXR_0019_0/detection/bounding_boxes.json).

S04 can proceed with the four execution choices and an explicit display for partial detections, empty masks and anatomical overlap. Keep the original joint box and derived envelope labeled with their provenance. The cohort is single-site, and frontal orientation is a required input convention.

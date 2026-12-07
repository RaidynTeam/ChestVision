# V5 detection robustness

## 1104.png investigation

Image-bearing evidence and the original upload remain in the local research archive. Relative output and screenshot links in this record refer to that archive.

The original 2,996 × 2,941, 8-bit PNG was recovered intact from a prior partial GUI run. Its SHA-256 is `e18393b6eda24d6bc151e30eb60d5b720531db5c92ea3b368ffa56aafd8ef374`. The original run was preserved. This examined challenge case has no verified reference masks, so its boxes and segmentation are assessed visually. [Original radiograph](../outputs/v5-1104-diagnostics/original.png) · [Normalized detector input](../outputs/v5-1104-diagnostics/256/normalized.png).

The best left-class prediction scored 0.697894 (objectness multiplied by class probability), which excluded it before NMS at 0.70. At 0.60 it survived NMS and coordinate validation with the correct anatomical class. The same 256-pixel detector input yielded a visually plausible box for the smaller lung field. This establishes confidence filtering as the immediate cause. The reason for the lower score is uncertain. [Pre-NMS candidates](../outputs/v5-1104-diagnostics/256/pre_nms.csv) · [Filter audit at 0.70](../outputs/v5-1104-diagnostics/256/confidence-0.70/filter_audit.csv) · [Post-NMS rows at 0.60](../outputs/v5-1104-diagnostics/256/confidence-0.60/filter_audit.json).

| Confidence | Valid boxes after NMS | Right score | Left score | Overlay |
| --- | ---: | ---: | ---: | --- |
| 0.70 | 1 | 0.938851 | — | [0.70](../outputs/v5-1104-diagnostics/256/confidence-0.70/detection/bbox_all.png) |
| 0.60 | 2 | 0.938851 | 0.697894 | [0.60](../outputs/v5-1104-diagnostics/256/confidence-0.60/detection/bbox_all.png) |
| 0.50 | 2 | 0.938851 | 0.697894 | [0.50](../outputs/v5-1104-diagnostics/256/confidence-0.50/detection/bbox_all.png) |
| 0.40 | 2 | 0.938851 | 0.697894 | [0.40](../outputs/v5-1104-diagnostics/256/confidence-0.40/detection/bbox_all.png) |
| 0.30 | 2 | 0.938851 | 0.697894 | [0.30](../outputs/v5-1104-diagnostics/256/confidence-0.30/detection/bbox_all.png) |
| 0.20 | 2 | 0.938851 | 0.697894 | [0.20](../outputs/v5-1104-diagnostics/256/confidence-0.20/detection/bbox_all.png) |
| 0.15 | 2 | 0.938851 | 0.697894 | [0.15](../outputs/v5-1104-diagnostics/256/confidence-0.15/detection/bbox_all.png) |
| 0.10 | 2 | 0.938851 | 0.697894 | [0.10](../outputs/v5-1104-diagnostics/256/confidence-0.10/detection/bbox_all.png) |

All operating points used the same CUDA prediction tensor and 0.60 NMS IoU. Right native XYXY was (555.06, 353.00, 1420.38, 2171.61). Left native XYXY was (1590.35, 305.11, 2382.92, 1752.83) wherever selected. No extra boxes survived NMS as confidence decreased below 0.60, and none failed coordinate validation. The 256 × 256 forward pass took 60.2 ms with 185.1 MiB peak PyTorch CUDA allocation for this diagnostic. Recovery at 256 made the conditional alternative-resolution sweep unnecessary. [Sweep summary](../outputs/v5-1104-diagnostics/summary.json).

## Historical V5 application behavior

The current V6 interface uses adaptive recovery internally and removes the controls described in this section. [Current workflow](user_guide.md).

- **Article Standard** starts at confidence 0.70, NMS IoU 0.60 and 256 × 256. Under **Advanced settings**, change thresholds or choose a 384, 512 or 640 detector input for an experimental Dual Box run. The detector boxes map through native XYXY to the 256 × 256 SAM prompt space. **Restore validated settings** restores those operating values and the default profile.
- **Adaptive Detection** first evaluates the validated settings. It checks successively at 0.50, 0.30 and 0.15 only while an anatomical class is missing, reusing one forward pass. It preserves the original selected boxes and tests candidate coordinates, frontal laterality by horizontal center, and IoU ≤ 0.25 against the already selected opposite lung. There is no bilateral size or symmetry requirement. On 1104.png it retained the original right score 0.938851 and admitted the left at the 0.50 stage with score 0.697894 and provenance `adaptive_yolo_candidate`.
- **Manual SAM Prompt — Experimental** accepts an anatomical side and four comma-separated native pixel coordinates. It adds a separate SAM result for a side missing from automatic Dual Box and records `operator_supplied` as its source. Its label is **Manual SAM Prompt — Not Automatic YOLO Detection**. The automatic status and available right-lung result remain intact, and manual masks do not enter accuracy or agreement calculations.
- **Overlay controls** switch each lung, HybridGNet heart, landmarks and contours independently and adjust opacity. HybridGNet alone starts with all three organ overlays enabled. Compare All starts with the heart hidden and can display it on demand. Original heart masks and landmarks remain in exports. Comparative metrics use lung masks.
- **Results**, **Bounding Boxes**, **ROI Crops**, **Masks** and **Evaluation** explain each detected or missing lung and unavailable artifacts. The available lung remains accessible. Experiment JSON and the ZIP carry the actual detector configuration and the provenance of any adaptive or manual prompts.

## Validation and limitations

Adaptive recovery was evaluated separately on the fixed 19-image validation partition. A stress arm blacked out a rectangle at 50% x, 18% y, 20% width and 24% height. Both-correct counts require IoU ≥ 0.50 for each anatomical box. A missing box contributes zero to mean IoU.

| Validation input | Article Standard both correct | Adaptive both correct | Standard mean box IoU | Adaptive mean box IoU |
| --- | ---: | ---: | ---: | ---: |
| Original | 19/19 | 19/19 | 0.8983 | 0.8983 |
| Artificial occlusion | 18/19 | 19/19 | 0.8514 | 0.8762 |

Adaptive added zero boxes to the clean images and recovered one left box in the occluded arm, on MCUCXR_0077_0, with confidence 0.665247 and box IoU 0.9440. No recovered box fell below IoU 0.50 in these validation runs. This small, single-site experiment and one unpaired challenge image cannot establish false-positive rates or segmentation accuracy on broader asymmetric cases. The laterality and overlap checks assume a standard frontal orientation and can reject plausible unusual anatomy. Keep Article Standard as the default. Additional fine-tuning is not justified by this case alone. A separate study with more manually annotated asymmetric cases would clarify whether repeated misses warrant retraining. The frozen V3 held-out results, model checksums and data partitions were preserved. [Validation record](../outputs/v5-adaptive-validation.json) · [V3 integrity check](../outputs/v5-frozen-v3-verification.log).

## Browser and export verification

Microsoft Edge used the offline local GUI and the original 1104.png upload. CUDA reproduced the partial Article Standard result and produced both lung masks using Adaptive Detection. The right-lung bounding box and the right raw and postprocessed SAM mask files were identical across those two runs. The recovered left mask covers the smaller visible field, with irregular medial and basal edges whose accuracy cannot be verified without a reference. CPU retry with custom confidence 0.60 produced both boxes, with a left score of 0.697873.

Compare All on CUDA retained the partial automatic Dual Box result and separately produced a manual left mask from operator XYXY (1650, 450, 2225, 1510). The manual mask shared the SAM image embedding, had no YOLO score or evaluation metrics, and appeared under its manual result label. Compare All began with the HybridGNet heart hidden and showed it on demand. Switching to standalone HybridGNet restored its heart-on default. V5 verified the warnings across Results, Bounding Boxes, ROI Crops, Masks and Evaluation.

All 30 automated tests passed (22 existing and 8 new). Four experiment ZIPs passed CRC checks and their JSON matched the run files. The archive for Compare All includes the original HybridGNet heart mask, its 26 heart landmarks and separate manual prompt artifacts. [Automated tests](../outputs/v5-tests.log) · [Browser runs](../outputs/v5-browser-verification.json) · [ZIP verification](../outputs/v5-export-verification.json).

[Before and after box and SAM overlays](../outputs/v5-1104-before-after.png) · [Standard result](screenshots/v5/01-standard-partial.png) · [Partial boxes](screenshots/v5/02-boxes-partial.png) · [Adaptive CUDA result](screenshots/v5/03-adaptive-cuda.png) · [Recovered boxes](screenshots/v5/04-boxes-recovered.png) · [CPU retry](screenshots/v5/05-custom-cpu.png) · [Compare All and manual prompt](screenshots/v5/06-compare-manual.png) · [Heart enabled in Compare All](screenshots/v5/07-compare-heart-enabled.png).

## Reproduce

Run from the repository root with the local model assets and browser QA dependency described in the [release notes](release.md). Use new diagnostic and validation output paths when repeating the experiments.

```powershell
$py = ".venv/Scripts/python.exe"
$image = "outputs/gui_runs/cv-27cff55e7ac548ac9985d54c948fc5ed/original/input.png"
& $py scripts/diagnose_lung_fields.py $image outputs/repro-v5-sweep --device cuda
& $py scripts/evaluate_adaptive.py outputs/repro-v5-validation.json --device cuda
& $py -m unittest discover -s tests -v
& $py gui.py --offline --port 7861
# Run in a second terminal and pass the same original PNG.
node scripts/test_v5_browser.cjs $image
```

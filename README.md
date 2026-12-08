# ChestVision

ChestVision is a research prototype for comparing lung segmentation methods on frontal chest radiographs. It runs locally and shows the original image beside predictions from YOLOv5 + SAM and HybridGNet. The comparison exposes the detector boxes, anatomical landmarks, and binary masks so that differences can be inspected visually.

## Get started

- **Desktop:** Follow the [desktop setup guide](https://github.com/RaidynTeam/ChestVision/blob/desktop-executable/LIVE_DEMO.md). Import a PNG or JPEG with **Choose image…**, compare the two outputs, and export a PNG, TXT summary, or ZIP of the run. Completed comparisons can be reopened from **Recents**.
- **Packaged builds:** The [desktop workflow](https://github.com/RaidynTeam/ChestVision/actions/workflows/build-desktop.yml) builds a single Windows x64 EXE and an Apple Silicon Mac app. See [desktop packaging](https://github.com/RaidynTeam/ChestVision/blob/desktop-executable/docs/desktop.md) for the public packaging policy and build instructions.
- **Research CLI:** See [reproducing the benchmark](docs/reproduce.md) for model setup, data preparation, and evaluation commands.
- **Web interface:** The Gradio interface is maintained on [`main`](https://github.com/RaidynTeam/ChestVision/tree/main). See the [web quick start](https://github.com/RaidynTeam/ChestVision/blob/main/LIVE_DEMO.md).

## Methods

| Pipeline | What ChestVision runs |
| --- | --- |
| YOLOv5 + SAM ViT-B | A YOLOv5m v7.0 detector fine-tuned to produce one box per lung. The boxes prompt the original, frozen Meta SAM ViT-B checkpoint. The two predicted masks are postprocessed and combined. |
| HybridGNet | The authors’ [pinned demo checkpoint](https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation/tree/d7d81fd9f63040b1ce55c1d9b01773b245b80ac3) predicts anatomical landmarks. Lung contours are rasterized as masks. |

The pipelines are based on the studies by [Khalili et al.](https://doi.org/10.1109/ACCESS.2024.3454188) and [Gaggion et al.](https://doi.org/10.1109/TMI.2022.3224660). The detector was trained locally and SAM weights were kept frozen. HybridGNet uses the authors’ later demo checkpoint. The study below measures these ChestVision implementations. [Model sources and hashes](docs/sources.md) · [Architecture](docs/architecture.md)

## Data and results

The experiment uses the [NIH/NLM Montgomery County CXR Set](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html), which provides 138 de-identified frontal radiographs and paired manual lung masks. The local protocol reserved 88 images for detector training, 19 for validation, 19 for held-out testing, and 12 previously examined cases for a separate benchmark. Obtain the images and masks directly from NLM under the [dataset terms](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf). The source repository and current public build recipe exclude these files.

Mean scores for the combined left and right lung masks on the **19 held-out images**:

| Method | Mask | Dice ↑ | IoU ↑ | Hausdorff ↓ (px) |
| --- | --- | ---: | ---: | ---: |
| HybridGNet | Raw | 0.9474 | 0.9100 | 146.8 |
| YOLOv5 + SAM, dual box | Postprocessed | 0.9369 | 0.8821 | 321.9 |
| YOLOv5 + SAM, derived single box | Postprocessed | 0.8623 | 0.7641 | 659.9 |
| YOLOv5 + SAM, original single box | Postprocessed | 0.8530 | 0.7513 | 699.2 |

Dice and IoU measure overlap with the manual mask. Hausdorff is the symmetric maximum boundary distance at native image resolution. The dual-box method improved mean overlap over both single-box variants on this split. HybridGNet had the highest mean overlap and the lowest mean Hausdorff distance on the same images.

These are frozen experimental results from one site and a small cohort. Upstream training overlap could not be verified for every checkpoint, and external generalization was not evaluated in this benchmark. The app is for research and education. It is not intended for clinical diagnosis. [Full evaluation and protocol](docs/v3-results.md) · [SAM measurements](assets/frozen/sam-benchmark.json) · [HybridGNet measurements](assets/frozen/hybridgnet-benchmark.json)

## Cite

Use [`CITATION.cff`](CITATION.cff) to cite ChestVision as software. Record the release tag or commit used in an experiment. The [BibTeX bibliography](references.bib) includes the papers for the methods and data:

1. Khalili, E., Priego-Torres, B., León-Jiménez, A., and Sanchez-Morillo, D. *Automatic Lung Segmentation in Chest X-Ray Images Using SAM With Prompts From YOLO*. IEEE Access 12, 122805–122819 (2024). [DOI](https://doi.org/10.1109/ACCESS.2024.3454188)
2. Gaggion, N., Mansilla, L., Mosquera, C., Milone, D. H., and Ferrante, E. *Improving Anatomical Plausibility in Medical Image Segmentation via Hybrid Graph Neural Networks: Applications to Chest X-Ray Analysis*. IEEE Transactions on Medical Imaging 42(2), 546–556 (2023). [DOI](https://doi.org/10.1109/TMI.2022.3224660)
3. Kirillov, A., et al. *Segment Anything*. ICCV, 4015–4026 (2023). [Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html)
4. Jaeger, S., et al. *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases*. Quantitative Imaging in Medicine and Surgery 4(6), 475–477 (2014). [DOI](https://doi.org/10.3978/j.issn.2223-4292.2014.11.20)

Credit the U.S. National Library of Medicine, NIH, and the Montgomery County Department of Health and Human Services when using the Montgomery data. Its [dataset readme](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf) lists additional references for data use.

## License

ChestVision’s original source code is licensed under the [GNU General Public License, version 3](LICENSE). Third-party code, weights, images, and masks have their own terms. See [licenses and attribution](LICENSES.md) and [model provenance](docs/sources.md).

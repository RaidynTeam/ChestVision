# Licenses and attribution

The [repository license](LICENSE) is **GPL-3.0-only** for ChestVision’s original
source code. The terms below cover separate upstream components and data.
Model checkpoint hashes and source revisions are recorded in [model provenance](docs/sources.md).

| Component | Source and applicable terms |
| --- | --- |
| YOLOv5 v7.0 | [Ultralytics’ license at the pinned release](https://github.com/ultralytics/yolov5/blob/v7.0/LICENSE), GPL-3.0. |
| HybridGNet | [Journal implementation](https://github.com/ngaggion/HybridGNet) and [pinned demo](https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation/tree/d7d81fd9f63040b1ce55c1d9b01773b245b80ac3). Upstream declares GPL-3.0 for the projects. The demo checkpoint comes from the author’s Space. |
| Segment Anything | [Pinned Meta source license](https://github.com/facebookresearch/segment-anything/blob/6fdee8f2727f4506cfbbe553e23b895e27956588/LICENSE), Apache-2.0. The official SAM ViT-B checkpoint is verified by hash. |
| PySide6-Fluent-Widgets | [QFluentWidgets upstream terms](https://qfluentwidgets.github.io/pages/about/), GPLv3 option used by ChestVision. |
| YOLOv5 initialization and fine-tune | The [JiseokSeo release](https://github.com/JiseokSeo/yolov5-lung-detection/releases/tag/v1.0.0) provides the original detector initialization. Its project declares GPL-3.0 and credits NIH and RSNA Pneumonia Detection Challenge images. ChestVision’s fine-tuned checkpoint and checksum are in the [model release](https://github.com/RaidynTeam/ChestVision/releases/tag/v1.0.0). The weight release has its own distribution terms. |
| Montgomery County radiographs and manual masks | Obtain directly from [NIH/NLM](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html) under the [dataset readme](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf). NLM asks that outside dataset requests be directed to its team. Public build recipes exclude the radiographs and manual masks. |

## Dataset credit

Credit the U.S. National Library of Medicine, National Institutes of Health, and
the Department of Health and Human Services of Montgomery County, Maryland.
Cite the dataset paper by [Jaeger et al.](https://doi.org/10.3978/j.issn.2223-4292.2014.11.20)
and the studies named in the official dataset readme:
[Candemir et al.](https://doi.org/10.1109/TMI.2013.2290491) and
[Jaeger et al.](https://doi.org/10.1109/TMI.2013.2284099).
The [bibliography](references.bib) has BibTeX entries for these papers.

The upstream detector publisher attributes its initialization data to the NIH
Clinical Center and the [RSNA Pneumonia Detection Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pneumonia-Detection-Challenge-2018).
The dataset and annotation provenance is described by
[Wang et al.](https://doi.org/10.1109/CVPR.2017.369) and
[Shih et al.](https://doi.org/10.1148/ryai.2019180041).

## Source and build provenance

The [training code](scripts/train_lung_fields.py), [preparation code](scripts/prepare_lung_fields.py),
and [recorded training configuration](assets/frozen/detector-training.json)
describe how the fine-tuned detector was produced. Desktop release notes
identify the source commit used by the build. See the [desktop packaging guide](https://github.com/RaidynTeam/ChestVision/blob/desktop-executable/docs/desktop.md)
for dependency setup and the build recipe.

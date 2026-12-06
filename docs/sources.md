# References and model sources

All course PDFs are in `references/`. The course brief covers Topic 14 and evidence for the presentation and final report. The Group 1 proposal identifies the two selected articles.

| Local reference | SHA-256 |
| --- | --- |
| 425termproject.pdf | `6bf15666e8958c4259419e578c5ae80dbe11f71701bb4b52f8cd89d1096236ff` |
| Group1_Article1.pdf | `7c0387d3920ef297ed04f84a8bbecddb8cc231c8729313963fbd3c342fd085a6` |
| Group1_Article2.pdf | `c728785e77ee3c563db4184599b68339ec43fe15a39b152440a390636dedde90` |
| Group1_Proposal.pdf | `14aa7f4a6c59feab1671027cfe35e2733cc8d79a3944e2c6b28a269a43121548` |

- Khalili et al., IEEE Access 2024. [Article 1](https://doi.org/10.1109/ACCESS.2024.3454188).
- Gaggion et al., IEEE TMI 2023. [Article 2](https://doi.org/10.1109/TMI.2022.3224660), [journal implementation](https://github.com/ngaggion/HybridGNet), [landmark dataset](https://github.com/ngaggion/Chest-xray-landmark-dataset).
- Gaggion et al., IEEE ISBI 2023. [Demo training procedure](https://doi.org/10.1109/ISBI53787.2023.10230691).
- `models/hybridgnet/weights.pt` is the [official demo state dictionary](https://huggingface.co/spaces/ngaggion/Chest-x-ray-HybridGNet-Segmentation/tree/d7d81fd9f63040b1ce55c1d9b01773b245b80ac3). SHA-256 `b76bbb8c8ad9774cdf3ac81c9edf04bcc800b3c7f7eacf24ce7249038f3c640f` matches the published LFS object identifier.
- `models/yolo/lung_detection.pt` is the [JiseokSeo v1.0.0 release asset](https://github.com/JiseokSeo/yolov5-lung-detection/releases/tag/v1.0.0). SHA-256 `1124c262741bbadced89ce7517bf6c8527f9fdb8d38d953fb37403012502dd65` was measured locally from the downloaded release. The upstream training notes describe 600 selected RSNA challenge studies with self-annotated lung boxes and DICOM conversion to 1024×1024 PNGs. The serialized checkpoint records the training run options separately. [Candidate model card](https://github.com/JiseokSeo/yolov5-lung-detection).
- [Ultralytics YOLOv5 v7.0](https://github.com/ultralytics/yolov5/tree/915bbf294bb74c859f0b41f1c23bc395014ea679).
- [NIH Montgomery County CXR Set and manual masks](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html).
- S03 target is `sam_vit_b_01ec64.pth`, registry `vit_b`. [Original Meta SAM](https://github.com/facebookresearch/segment-anything), [official checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth).

## V3 sources

- All 138 Montgomery PA cases and the original paired manual masks were acquired from the [NIH directory](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html). The source is available to the research community with citation requested. The filenames, raw SHA-256 values, normalized-image duplicate checks, and source URLs are in [the local manifest](../assets/derived/montgomery-425/manifest.json). Derived labels are produced only from manual masks. JSRT and Shenzhen were unnecessary for this run. Individual overlap with upstream SAM and HybridGNet training could not be verified. The YOLO candidate publisher reports an RSNA-derived training source.
- SAM ViT-B uses source revision `6fdee8f2727f4506cfbbe553e23b895e27956588` and `sam_vit_b_01ec64.pth` SHA-256 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`. The match was obtained using the hash-pinned mirror after the first Meta transfer timed out. [Meta source and official checkpoint link](https://github.com/facebookresearch/segment-anything), [matching checkpoint mirror](https://huggingface.co/ybelkada/segment-anything/blob/78a4e09693626d9d18d61db7f7f747c63611f033/checkpoints/sam_vit_b_01ec64.pth).
- Fine-tuned YOLOv5m initialized from `lung_detection.pt`. The best run checkpoint SHA-256 is `828a3600f123a5778709a955ea4ed2036dac052f9f93ac6765fece762fbdd3a3`. The exact best checkpoint is the private release asset. The last checkpoint and original training outputs remain local. [Release training record](../assets/frozen/detector-training.json).

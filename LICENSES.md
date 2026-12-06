# Upstream licensing and provenance

- **HybridGNet demo.** The author's Hugging Face Space declares GPL-3.0. Its source and weights are obtained locally from the pinned revision in [sources](docs/sources.md). The journal repository also declares GPL-3.0.
- **YOLOv5 v7.0.** The pinned tag includes GNU GPL version 3. JiseokSeo's project declares GPL-3.0 and publishes a separate release asset. Use the original release and review its weight and training-data terms before redistribution. The author attributes the training data to NIH and the RSNA Pneumonia Detection Challenge.
- **Montgomery radiographs and masks.** NIH/NLM publishes the de-identified paired examples for research. Credit the U.S. National Library of Medicine and Montgomery County Department of Health and Human Services and cite Jaeger et al., *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases*. [NIH source and dataset terms](https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html).
- **Local references.** The course brief, proposal, and journal PDF copies stay in the local references directory. Use the DOI links for public citations.
- **SAM ViT-B.** Meta identifies Apache-2.0 for the original SAM model. The official weight bytes are pinned by SHA-256; the local setup may retrieve the matching Hugging Face mirror. [Segment Anything repository](https://github.com/facebookresearch/segment-anything).

Upstream source, weights, dataset files, local PDFs and generated outputs are Git-ignored. This repository's scripts acquire dependencies for local use.

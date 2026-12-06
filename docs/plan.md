# Development plan

| Stage | Deliverable |
| --- | --- |
| S00 | Preserve the CMPE405 checkout, establish the independent repository and environment, review the four references. |
| S01 | Run the official HybridGNet demo architecture and checkpoint on real frontal radiographs. Save anatomical landmarks, masks and overlays. |
| S02 | Evaluate the independently executable YOLOv5 lung-field detector on twelve radiographs with manual lung references. |
| S03 | Integrate the official Meta SAM ViT-B, implement configurable Article 1 preprocessing and mask postprocessing, and validate prompt alignment. |
| S04 | Add the Gradio upload, example selection, reset and independent inference modes. |
| S05 | Add side-by-side previews and lung-only metrics, with ground-truth accuracy reported separately from agreement. |
| S06 | Run configurable occlusion experiments and expose model failures. |
| S07 | Verify offline use and package the presentation evidence. |

The current authorization ends at S02. No training was performed.

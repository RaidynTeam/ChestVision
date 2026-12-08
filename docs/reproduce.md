# Reproduce the ChestVision benchmark

Use the [desktop source branch](https://github.com/RaidynTeam/ChestVision/tree/desktop-executable)
and follow its [setup guide](https://github.com/RaidynTeam/ChestVision/blob/desktop-executable/LIVE_DEMO.md).
Run the following from the repository root in the project’s Python environment.
The setup scripts verify model hashes and upstream revisions. Obtain the Montgomery images
and manual masks directly from NLM under its [use terms](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf).

## Prepare the recorded split

```sh
python scripts/setup_release.py --models-only
python scripts/acquire_montgomery.py
python scripts/prepare_lung_fields.py --seed 425
```

The numeric seed is part of the experimental protocol. The preparation script
reserves the 12 prior benchmark cases and creates separate 88/19/19 training,
validation, and test partitions. Run evaluations into new output directories.

## Evaluate the held-out cases

```sh
python scripts/segment_lungs.py sam --device cpu --partition test --validation-report assets/frozen/detector-validation.json --heldout-detector-report assets/frozen/detector-test.json --output outputs/sam-local
python scripts/segment_lungs.py hybrid --device cpu --partition test --output outputs/hybrid-local
python scripts/present_lung_results.py --sam outputs/sam-local --hybrid outputs/hybrid-local --output outputs/presentation-local
```

Use `--device cuda` with a compatible PyTorch installation if evaluating on a GPU.
The reports include predictions, metrics and timing. Mask scores are computed
against the manual lung masks in native image coordinates. The published results
are the archived run, and runtime measurements depend on device and software
versions. [Protocol and limitations](v3-results.md) · [Frozen benchmark files](../assets/frozen/README.md)

## Reproduce detector training

The [training record](../assets/frozen/detector-training.json) documents the
training configuration and the selected checkpoint hash. The code is in
[`scripts/train_lung_fields.py`](../scripts/train_lung_fields.py), with operating
point selection and held-out verification in
[`scripts/validate_lung_fields.py`](../scripts/validate_lung_fields.py).
The [V3 protocol](v3-results.md) records the settings and separate partitions.
Record your commit, hardware, dependencies, and output checkpoint hash when
reporting a new run.

For a training run using the recorded default hyperparameters:

```sh
python scripts/train_lung_fields.py --epochs 70 --patience 18 --batch 16 --output outputs/repro-yolov5m
python scripts/validate_lung_fields.py --partition val --checkpoint outputs/repro-yolov5m/weights/best.pt --training-summary outputs/repro-yolov5m/summary.json --output outputs/repro-yolov5m/validation.json
python scripts/validate_lung_fields.py --partition test --checkpoint outputs/repro-yolov5m/weights/best.pt --training-summary outputs/repro-yolov5m/summary.json --operating-point outputs/repro-yolov5m/validation.json --output outputs/repro-yolov5m/test.json
```

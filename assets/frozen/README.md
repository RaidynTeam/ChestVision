# Frozen deployment and benchmark records

These files contain measurements from the existing V3 evaluation. The detector JSON files retain the checkpoint hash, measured operating point, acceptance criteria and aggregate scores. The checkpoint path points to the exact deployed copy in this repository. Case-level predictions and image data remain in the original local experiment outputs.

The SAM and HybridGNet files retain the original 19-image summary tables used in the GUI. No models were retrained and no benchmark results were recalculated for this release. The training record preserves the actual run options, hyperparameters, upstream revision, seed and measured run summary using repository-relative paths.

- [Detector validation](detector-validation.json), [held-out test](detector-test.json), and [prior benchmark](detector-benchmark.json).
- [SAM benchmark](sam-benchmark.json), [HybridGNet benchmark](hybridgnet-benchmark.json), and [full V3 analysis](../../docs/v3-results.md).
- [Fine-tuned detector training record](detector-training.json), [training source](../../scripts/train_lung_fields.py), and [dataset preparation](../../scripts/prepare_lung_fields.py).

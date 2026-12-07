# S00–S02 progress

## S00 workspace recovery

ChestVision was moved to a dedicated Git root. Existing references, models, and evaluation evidence were preserved locally. The independent Python environment, third-party checkouts, datasets, and generated outputs remain outside Git tracking.

## S01 and S02

See [experiments](experiments.md) for per-engine validation and [architecture](architecture.md) for implementation choices and deferred work.

## V3 continuation

Created the baseline commit from the existing S00–S02 source and documentation. Working data, environment, third-party checkouts, model assets and all generated evidence remain ignored. The training and inference changes are inside the verified ChestVision-425 Git root. The prior HybridGNet and YOLO baseline evidence and weights remain available.

The two-epoch GPU feasibility run confirmed head transfer and memory fit. Its asynchronous visualizations exposed an old Pillow API; the training adapter now supplies equivalent font bounds without changing the environment or upstream checkout. The final 70-epoch run completed. The custom validation initially encountered the v7.0 AP helper's requirement for a class-name dictionary. After passing the explicit class map, validation and held-out evaluation completed using the already trained checkpoint. See [V3 experiment results](v3-results.md).

## V4 release

Commit `452abd7` checkpoints the validated S02B–S03F implementation and documentation after the original 14 tests and 19-case artifact verification passed. S04–S07 added the local GUI, isolated jobs, interactive comparison, native exports and occlusion. Results remain below the local output root and original benchmarks are preserved.

## V6 presentation polish

The minimal light interface introduces one upload and one model selection, removes visible research controls, and exposes result tabs based on the completed run. Adaptive recovery for missing Dual Box classes is a GUI policy using the V5 implementation. PNG, TXT and ZIP downloads are bound to the current run. The model weights, validated preprocessing, and frozen bench records remain unchanged. [Current guide](user_guide.md).

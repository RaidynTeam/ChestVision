# S00–S02 progress

## S00 workspace recovery

ChestVision was moved to a dedicated Git root. Existing references, models, and evaluation evidence were preserved locally. The independent Python environment, third-party checkouts, datasets, and generated outputs remain outside Git tracking.

## S01 and S02

See [experiments](experiments.md) for per-engine validation and [architecture](architecture.md) for implementation choices and deferred work.

## V3 continuation

Created the baseline commit from the existing S00–S02 source and documentation. Working data, environment, third-party checkouts, model assets and all generated evidence remain ignored. The training and inference changes are inside the verified ChestVision-425 Git root. The prior HybridGNet and YOLO baseline evidence and weights remain available.

The two-epoch GPU feasibility run confirmed head transfer and memory fit. Its asynchronous visualizations exposed an old Pillow API; the training adapter now supplies equivalent font bounds without changing the environment or upstream checkout. The final 70-epoch run completed. The custom validation initially encountered the v7.0 AP helper's requirement for a class-name dictionary. After passing the explicit class map, validation and held-out evaluation completed using the already trained checkpoint. See [V3 experiment results](v3-results.md).

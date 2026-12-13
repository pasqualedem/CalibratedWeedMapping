"""Calibrated weed mapping: weed maps whose probabilities can be thresholded at the cost ratio.

    data/          datasets (WeedMap, PhenoBench, WeedsGalore), one item format for all
    models/        segmentation networks and training losses
    calibration/   post-hoc calibrators: fit, apply, load
    spraying/      regions a sprayer treats, the treat-iff-p>=t rule, net benefit and regret
    metrics/       calibration error, segmentation accuracy, bootstrap intervals
    evaluation.py  one image (or a cached split) under one calibrator -> everything recorded
    analysis/      finished runs read back for the reports
    pipelines/     the functions main.py runs from YAML

The `run_*` entry points used by main.py are exported lazily, so that importing the package
(e.g. for `main.py --help` or `grid --only_create`) does not import torch.
"""

_ENTRY_POINTS = {
    "run_fit_calibrators": "calweed.pipelines.fit_calibrators",
    "run_superpixel_benchmark": "calweed.pipelines.benchmark",
    "run_train_segmenter": "calweed.pipelines.train",
    "run_few_shot_recalibration": "calweed.pipelines.few_shot",
    "run_label_budget": "calweed.pipelines.label_budget",
}


def __getattr__(name):
    if name in _ENTRY_POINTS:
        import importlib
        return getattr(importlib.import_module(_ENTRY_POINTS[name]), name)
    raise AttributeError(f"module 'calweed' has no attribute {name!r}")

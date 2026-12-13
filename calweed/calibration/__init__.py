"""Post-hoc calibration: fit a map on cached logits, apply it, and load fitted ones from disk.

A calibrator is a plain dict {"method": <name>, "params": {...}} (see `calibrators.py`), so it can
be saved with torch.save and passed around without classes. Importing this package registers the
calibrator *sources* the YAML configs name (`none`, `fitted`, `legacy`; see `sources.py`).
"""
from calweed.calibration.calibrators import (ALL_METHODS, METHODS, FitReport, apply_calibrator, describe,
                                             fit_calibrator)
from calweed.calibration.sources import fitted, from_legacy_pickle, legacy_file, no_calibration

__all__ = ["ALL_METHODS", "METHODS", "FitReport", "apply_calibrator", "describe", "fit_calibrator",
           "fitted", "from_legacy_pickle", "legacy_file", "no_calibration"]

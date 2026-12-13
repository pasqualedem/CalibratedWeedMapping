"""Importing this module registers every built-in component (datasets, models, calibrator sources),
so YAML configs can name them. Every pipeline imports it before calling `build`; registration must
not depend on which other modules a pipeline happens to import."""
from calweed import calibration, data, models  # noqa: F401

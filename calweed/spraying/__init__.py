"""The spraying decision: cut an image into the units a sprayer acts on (`regions.py`), treat a unit
iff its mean weed probability reaches a threshold, and account for what that rule treats, misses
and wastes (`decision.py`)."""
from calweed.spraying import decision, regions

__all__ = ["decision", "regions"]

"""PhenoBench (Weyler et al. 2024), sugar beet at 1 mm/px.

Semantics are 0 soil, 1 crop, 2 weed, 3 partial crop, 4 partial weed; the partial classes mark plants
with less than half of their pixels visible and are merged into crop and weed, giving WeedMap's three
classes. Test labels are withheld by the benchmark, so `val` serves as the test split.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from calweed.data.common import ItemDataset, holdout_split, resample
from calweed.paths import PHENOBENCH, resolve
from calweed.registry import register

# PhaseOne iXM-100 at ~21 m, "a GSD of 1 mm/px".
PHENOBENCH_GSD_M = 0.001


@register("dataset", "phenobench")
class PhenoBench(ItemDataset):
    """split: train or val. dates: optional subset of '05-15', '05-26', '06-05'. holdout: optional
    {fraction, seed, keep: train|holdout}, a deterministic per-date split (used to carve a
    calibration set out of train). scale: resampling factor (0.1 = WeedMap's ~1 cm/px)."""

    def __init__(self, split, dates=None, root=None, max_items=None, holdout=None, scale=1.0):
        self.scale = float(scale)
        self.root = os.path.join(resolve(root) if root else str(PHENOBENCH), split)
        names = sorted(n for n in os.listdir(os.path.join(self.root, "semantics")) if n.endswith(".png"))
        if dates:
            names = [n for n in names if n[:5] in set(dates)]
        if holdout:
            names = holdout_split(names, float(holdout["fraction"]), int(holdout.get("seed", 0)),
                                  holdout["keep"], key=lambda n: n[:5])
        self.index = names[:max_items] if max_items else names

    def __getitem__(self, i):
        name = self.index[i]
        sem = np.array(Image.open(os.path.join(self.root, "semantics", name))).astype(np.int64)
        target = np.where(sem == 3, 1, np.where(sem == 4, 2, sem))
        rgb = np.array(Image.open(os.path.join(self.root, "images", name)).convert("RGB"))
        return resample({"id": name[:-4], "group": name[:5], "rgb": rgb, "target": target,
                         "gsd_m": PHENOBENCH_GSD_M / self.scale}, self.scale)

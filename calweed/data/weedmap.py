"""WeedMap (Sa et al. 2018), RedEdge orthomosaics cut into 512x512 patches by RoWeeder.

Ground-truth PNGs are colour-coded; the class is the argmax over the (B, G, R) channels reversed,
exactly as the workshop training code decoded them (tests check it against the grayscale values).
"""
from __future__ import annotations

import os

import numpy as np
import torchvision

from calweed.data.common import ItemDataset, resample
from calweed.paths import WEEDMAP, resolve
from calweed.registry import register

# Ground sampling distance at acquisition, metres per pixel: Sa et al. 2018, Table 1 (RedEdge-M
# flown at 10 m). The patches are cut from the orthomosaics without resampling.
WEEDMAP_GSD_M = {"000": 0.0104, "001": 0.0094, "002": 0.0096, "003": 0.0099, "004": 0.0107}


@register("dataset", "weedmap")
class WeedMap(ItemDataset):
    """fields: list of field ids ('000'..'004'). scale: resampling factor (1.0 = native)."""

    def __init__(self, fields, root=None, max_items=None, scale=1.0):
        self.scale = float(scale)
        self.root = resolve(root) if root else str(WEEDMAP)
        self.fields = [str(f) for f in fields]
        self.index = []
        for field in self.fields:
            names = sorted(os.listdir(os.path.join(self.root, field, "groundtruth")), key=lambda n: (len(n), n))
            self.index += [(field, n) for n in names if n.endswith(".png")]
        if max_items:
            self.index = self.index[:max_items]

    def __getitem__(self, i):
        field, name = self.index[i]
        gt = torchvision.io.read_image(os.path.join(self.root, field, "groundtruth", name))
        target = gt[[2, 1, 0]].argmax(0).numpy().astype(np.int64)
        rgb = torchvision.io.read_image(os.path.join(self.root, field, "RGB", name)).permute(1, 2, 0).numpy()
        return resample({"id": f"{field}/{name[:-4]}", "group": field, "rgb": rgb, "target": target,
                         "gsd_m": WEEDMAP_GSD_M[field] / self.scale}, self.scale)

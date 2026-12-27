"""WeedMap (Sa et al. 2018), RedEdge orthomosaics cut into 512x512 patches by RoWeeder.

Ground-truth PNGs are colour-coded; the class is the argmax over the (B, G, R) channels reversed,
exactly as the workshop training code decoded them (tests check it against the grayscale values).

Patch `i.png` of a field lies in row i // n_cols and column i % n_cols of the field's tile grid:
RoWeeder (`divide_ortho_into_patches`) pads the orthomosaic and cuts it with `torch.nn.functional.unfold`,
which numbers the patches row by row. `columns: [start, stop]` keeps the patches whose grid column is in
[start, stop), so one field can be split into two spatially disjoint parts (e.g. calibrate on one, test
on the other).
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
# Tile-grid width per field: RoWeeder pads the rotated orthomosaic (W x H) to W + 512 - H % 512 columns of
# pixels (sic: its padding swaps the axes) and cuts 512-pixel tiles. Rows x columns equals the number of
# patches of every field (78, 52, 98, 65, 60), and the empty (black) tiles form the rotated field's shape.
WEEDMAP_GRID_COLS = {"000": 13, "001": 13, "002": 14, "003": 13, "004": 10}


@register("dataset", "weedmap")
class WeedMap(ItemDataset):
    """fields: list of field ids ('000'..'004'). scale: resampling factor (1.0 = native).
    columns: optional [start, stop) range of tile-grid columns to keep, in every field."""

    def __init__(self, fields, root=None, max_items=None, scale=1.0, columns=None):
        self.scale = float(scale)
        self.root = resolve(root) if root else str(WEEDMAP)
        self.fields = [str(f) for f in fields]
        self.index = []
        for field in self.fields:
            names = sorted(os.listdir(os.path.join(self.root, field, "groundtruth")), key=lambda n: (len(n), n))
            names = [n for n in names if n.endswith(".png")]
            if columns is not None:
                start, stop = (int(c) for c in columns)
                names = [n for n in names if start <= int(n[:-4]) % WEEDMAP_GRID_COLS[field] < stop]
            self.index += [(field, n) for n in names]
        if max_items:
            self.index = self.index[:max_items]

    def __getitem__(self, i):
        field, name = self.index[i]
        gt = torchvision.io.read_image(os.path.join(self.root, field, "groundtruth", name))
        target = gt[[2, 1, 0]].argmax(0).numpy().astype(np.int64)
        rgb = torchvision.io.read_image(os.path.join(self.root, field, "RGB", name)).permute(1, 2, 0).numpy()
        return resample({"id": f"{field}/{name[:-4]}", "group": field, "rgb": rgb, "target": target,
                         "gsd_m": WEEDMAP_GSD_M[field] / self.scale}, self.scale)

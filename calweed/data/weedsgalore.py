"""WeedsGalore (Celikkan et al. 2025), maize at 2.5 mm/px, multispectral.

Semantics are 0 background, 1 maize, 2-5 four weed species (amaranth, barnyard grass, quickweed,
other); 2-5 are merged into weed, as the dataset's own 3-class setting does. Images are separate
16-bit bands; RGB is composed from the R, G, B bands scaled by 1/65535 as in the authors' loader,
then quantised to 8 bits. The NIR and red-edge bands are next to them, unused so far.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from calweed.data.common import ItemDataset, resample
from calweed.paths import WEEDSGALORE, resolve
from calweed.registry import register

# DJI P4 Multispectral at 5 m, "GSD of 2.5 mm".
WEEDSGALORE_GSD_M = 0.0025


@register("dataset", "weedsgalore")
class WeedsGalore(ItemDataset):
    """split: train, val or test (the dataset's spatial 104/26/26 split by field patch).
    scale: resampling factor (1.0 = native 2.5 mm/px)."""

    def __init__(self, split, root=None, max_items=None, scale=1.0):
        self.scale = float(scale)
        self.root = resolve(root) if root else str(WEEDSGALORE)
        with open(os.path.join(self.root, "splits", f"{split}.txt")) as f:
            names = [line.strip() for line in f if line.strip()]
        self.index = names[:max_items] if max_items else names

    def __getitem__(self, i):
        name = self.index[i]
        folder = os.path.join(self.root, name[:10])
        bands = [np.array(Image.open(os.path.join(folder, "images", f"{name}_{b}.png"))) for b in ("R", "G", "B")]
        rgb = np.round(np.stack(bands, -1).astype(np.float64) / 65535.0 * 255.0).astype(np.uint8)
        sem = np.array(Image.open(os.path.join(folder, "semantics", f"{name}.png"))).astype(np.int64)
        target = np.where(sem > 1, 2, sem)
        return resample({"id": name, "group": name[:10], "rgb": rgb, "target": target,
                         "gsd_m": WEEDSGALORE_GSD_M / self.scale}, self.scale)

"""
The item contract shared by every dataset, and the helpers they use.

An item is a dict:
    id        str     unique image id within the dataset
    group     str     the unit a shift or a few-shot draw is defined over (WeedMap: field;
                      PhenoBench: acquisition date; WeedsGalore: acquisition date)
    gsd_m     float   ground sampling distance of the returned image, metres per pixel
    rgb       uint8   [H, W, 3]
    target    int64   [H, W], 0 background / 1 crop / 2 weed
    weed_frac float   [H, W], only when the image is resampled (`scale` != 1): the fraction of each
                      output pixel's ground area that is weed. Area-averaging the one-hot labels keeps
                      the weed area exact, which the region-level calibration target needs; `target`
                      is then the per-pixel argmax of the class fractions.

A new dataset subclasses `ItemDataset`, fills `self.index` in `__init__`, returns items of this shape
from `__getitem__`, and registers itself with `@register("dataset", "<name>")`.
"""
from __future__ import annotations

import numpy as np
import torch

CLASSES = ("background", "crop", "weed")
WEED_ID = 2


class ItemDataset:
    """Minimal dataset: `index` holds one entry per image; subclasses implement `__getitem__`."""

    index: list

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def resample(item: dict, scale: float) -> dict:
    """Area-average an item by `scale`: RGB with INTER_AREA, labels as class fractions."""
    if scale == 1:
        return item
    import cv2
    h, w = item["target"].shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = cv2.resize(item["rgb"], size, interpolation=cv2.INTER_AREA)
    onehot = np.stack([(item["target"] == k).astype(np.float32) for k in range(len(CLASSES))], -1)
    frac = cv2.resize(onehot, size, interpolation=cv2.INTER_AREA)
    frac /= frac.sum(-1, keepdims=True)
    return {**item, "rgb": rgb, "target": frac.argmax(-1).astype(np.int64), "weed_frac": frac[..., WEED_ID]}


def holdout_split(names, fraction, seed, keep, key=lambda n: n):
    """Deterministic split of `names`, stratified by `key`: keep='train' or 'holdout'."""
    rng = np.random.default_rng(seed)
    held = set()
    for g in sorted({key(n) for n in names}):
        members = sorted(n for n in names if key(n) == g)
        k = int(round(fraction * len(members)))
        held.update(rng.choice(members, size=k, replace=False).tolist())
    return [n for n in names if (n in held) == (keep == "holdout")]


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """uint8 [H, W, 3] -> float [1, 3, H, W] in [0, 1], the input scaling used in training."""
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)

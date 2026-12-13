"""A synthetic dataset and a tiny network, registered under test-only names, so the pipelines can be
run end to end in seconds without data or downloads."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from calweed.data.common import ItemDataset
from calweed.registry import register


@register("dataset", "synthetic")
class Synthetic(ItemDataset):
    """Images of green 'plants' on soil; weed where a plant sits off the crop rows."""

    def __init__(self, n=4, size=48, seed=0, groups=2):
        self.index = list(range(n))
        self.size, self.seed, self.groups = size, seed, groups

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1000 + i)
        s = self.size
        target = np.zeros((s, s), np.int64)
        target[s // 4:s // 4 + 3, :] = 1
        target[3 * s // 4:3 * s // 4 + 3, :] = 1
        for _ in range(6):
            y, x = rng.integers(0, s - 4, 2)
            target[y:y + 4, x:x + 4] = 2
        rgb = np.where(target[..., None] > 0, [40, 160, 50], [120, 90, 60]).astype(np.float64)
        rgb[target == 2] += [30, -20, 0]
        rgb += rng.normal(0, 12, rgb.shape)
        return {"id": f"im{i}", "group": f"g{i % self.groups}", "gsd_m": 0.01,
                "rgb": np.clip(rgb, 0, 255).astype(np.uint8), "target": target}


class TinySegmenter(nn.Module):
    """A 1x1 conv on the input at 1/4 resolution, with the SegFormer output interface."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)

    def forward(self, pixel_values):
        return SimpleNamespace(logits=self.conv(F.avg_pool2d(pixel_values, 4)))


@register("model", "tiny")
def tiny(checkpoint=None, device="cpu"):
    torch.manual_seed(0)
    model = TinySegmenter()
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model.eval()
    return model.to(device)

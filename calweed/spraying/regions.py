"""
The spraying unit: an image is cut into regions (SLIC superpixels) that the sprayer treats or skips
as a whole, and each region is summarised by its area, summed weed probability and weed area.

Region size is set in the `superpixels` block of a config, in one of two ways:
    {region_m2: 0.12847, compactness: 10.0, sigma: 1.0}   regions of a fixed GROUND area: SLIC is
        asked for (image ground area / region_m2) superpixels, so a region covers the same patch of
        field on every dataset whatever its resolution (0.12847 m2 is a ~36 cm square)
    {n_segments: 200, compactness: 10.0, sigma: 1.0}      a fixed number of superpixels per image

A different spraying unit (a grid of nozzle footprints, boom sections, strips along the rows) only
has to return an integer label map with labels 1..K, like `superpixels`: everything downstream works
on any label map.
"""
from __future__ import annotations

import numpy as np
from skimage.segmentation import slic


def n_segments(shape, gsd_m: float, cfg: dict) -> int:
    """Number of superpixels SLIC is asked for, for an image of `shape` (H, W, ...) at `gsd_m`."""
    if cfg.get("region_m2"):
        return max(1, int(round(shape[0] * shape[1] * gsd_m ** 2 / float(cfg["region_m2"]))))
    return int(cfg.get("n_segments", 200))


def superpixels(rgb: np.ndarray, gsd_m: float, cfg: dict) -> np.ndarray:
    """SLIC label map [H, W] with labels starting at 1."""
    return slic(rgb, n_segments=n_segments(rgb.shape, gsd_m, cfg), compactness=float(cfg.get("compactness", 10.0)),
                sigma=float(cfg.get("sigma", 1.0)), start_label=1)


def describe(cfg: dict) -> str:
    return f"region {cfg['region_m2']} m2" if cfg.get("region_m2") else f"n_segments={cfg.get('n_segments', 200)}"


def region_stats(labels: np.ndarray, p_weed: np.ndarray, target: np.ndarray, weed_id: int = 2,
                 weed_frac: np.ndarray | None = None) -> dict:
    """Per-region area (pixels), summed weed probability and weed area, for labels in 1..K (0 unused).
    With `weed_frac` (resampled images) the weed area is the sum of the per-pixel weed fractions, which
    keeps it exact; otherwise it counts pixels labelled weed. Labels that do not occur are dropped."""
    lab = labels.ravel().astype(np.int64)
    K = int(lab.max()) + 1
    area = np.bincount(lab, minlength=K).astype(np.float64)
    sum_p = np.bincount(lab, weights=p_weed.ravel().astype(np.float64), minlength=K)
    is_weed = weed_frac if weed_frac is not None else (target == weed_id)
    weed = np.bincount(lab, weights=np.asarray(is_weed, np.float64).ravel(), minlength=K)
    valid = area > 0
    return {"area": area[valid], "sum_p": sum_p[valid], "weed": weed[valid]}

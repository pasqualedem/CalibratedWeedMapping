"""
Bootstrap confidence intervals over images.

Every headline number is pooled over the images of a test set (pixel counts and regions are
summed before dividing). Its uncertainty is estimated by resampling IMAGES with replacement and
recomputing the pooled statistic; differences between two arms are bootstrapped PAIRED, i.e.
with the same resampled images for both arms, which is what makes a small difference between
two calibrators on the same field interpretable.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap(stat: Callable[[np.ndarray], float], n_items: int, n_boot: int = 2000,
              seed: int = 0, alpha: float = 0.05):
    """stat(idx) computes the statistic on the items `idx` (an index array, repeats allowed).
    Returns (estimate on all items, lower, upper) with a percentile interval."""
    rng = np.random.default_rng(seed)
    est = float(stat(np.arange(n_items)))
    reps = np.array([stat(rng.integers(0, n_items, n_items)) for _ in range(n_boot)], dtype=float)
    reps = reps[np.isfinite(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


def bootstrap_paired_difference(stat_a: Callable, stat_b: Callable, n_items: int,
                                n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """CI of stat_b - stat_a with the same resampled items for both."""
    return bootstrap(lambda idx: stat_b(idx) - stat_a(idx), n_items, n_boot, seed, alpha)

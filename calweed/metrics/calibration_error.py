"""
Calibration error of weed probabilities, at the pixel and at the region level.

One data point and its target:
  * pixel level  - a pixel i: confidence p_i (predicted weed probability), target y_i = 1[pixel is weed]
  * region level - a superpixel r: confidence p_r (mean predicted weed probability over r),
                   target f_r = W_r / A_r (true weed fraction of r)

Expected calibration error with B bins, pooled over every data point of a set:
    ECE = sum_b (n_b / n) * | mean_{j in b} conf_j - mean_{j in b} target_j |
Bins are equal-mass by default (each holds ~n/B points); equal-width bins are available for
comparison with the thesis-era numbers. Region-level ECE weighs each region equally (as in the
thesis); `weight=area` gives the area-weighted variant.

Pixel-level ECE over millions of pixels is computed from a fine histogram accumulated image by
image (`PixelHistogram`), so that it can be pooled and bootstrapped over images without keeping
every pixel. Equal-mass bins are then formed from whole fine bins; the fine grid is geometric
near 0, where almost all pixels lie.
"""
from __future__ import annotations

import numpy as np


def _cuts(cum_weight, n_bins):
    """Bin boundaries for equal-mass bins over items sorted by confidence: bin k ends after the
    first item whose cumulative weight reaches k/n_bins of the total (items are never split)."""
    targets = np.linspace(0, cum_weight[-1], n_bins + 1)[1:-1]
    return np.searchsorted(cum_weight, targets, side="left") + 1


def _ece_from_sorted(conf, target, weight, edges_idx):
    ece, start = 0.0, 0
    for stop in list(edges_idx) + [len(conf)]:
        if stop > start:
            w = weight[start:stop]
            if w.sum() > 0:
                ece += abs(np.average(conf[start:stop], weights=w) - np.average(target[start:stop], weights=w)) * w.sum()
        start = stop
    return float(ece / weight.sum())


def ece_equal_mass(conf, target, weight=None, n_bins: int = 10) -> float:
    conf, target = np.asarray(conf, float), np.asarray(target, float)
    weight = np.ones_like(conf) if weight is None else np.asarray(weight, float)
    order = np.argsort(conf, kind="stable")
    c, t, w = conf[order], target[order], weight[order]
    cw = np.cumsum(w)
    edges = _cuts(cw, n_bins)
    return _ece_from_sorted(c, t, w, np.unique(edges))


def ece_uniform(conf, target, weight=None, n_bins: int = 10) -> float:
    conf, target = np.asarray(conf, float), np.asarray(target, float)
    weight = np.ones_like(conf) if weight is None else np.asarray(weight, float)
    b = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += abs(np.average(conf[m], weights=weight[m]) - np.average(target[m], weights=weight[m])) * weight[m].sum()
    return float(ece / weight.sum())


def reliability_curve(conf, target, weight=None, n_bins: int = 10):
    """Per equal-mass bin: (mean confidence, mean target, total weight), for reliability diagrams."""
    conf, target = np.asarray(conf, float), np.asarray(target, float)
    weight = np.ones_like(conf) if weight is None else np.asarray(weight, float)
    order = np.argsort(conf, kind="stable")
    c, t, w = conf[order], target[order], weight[order]
    cw = np.cumsum(w)
    edges = list(np.unique(_cuts(cw, n_bins))) + [len(c)]
    out, start = [], 0
    for stop in edges:
        if stop > start:
            ww = w[start:stop]
            out.append((np.average(c[start:stop], weights=ww), np.average(t[start:stop], weights=ww), ww.sum()))
        start = stop
    return np.array(out)


class PixelHistogram:
    """Fine histogram of pixel confidences: per fine bin, count, sum of confidence, sum of target."""

    def __init__(self, n_fine: int = 2000, floor: float = 1e-7):
        inner = np.geomspace(floor, 1.0, n_fine)
        self.edges = np.concatenate([[0.0], inner[:-1], [1.0 + 1e-12]])

    def accumulate(self, conf, target) -> np.ndarray:
        """Histogram of one image, shape [3, n_fine]: count, sum conf, sum target."""
        conf = np.asarray(conf, float).ravel()
        target = np.asarray(target, float).ravel()
        idx = np.clip(np.searchsorted(self.edges, conf, side="right") - 1, 0, len(self.edges) - 2)
        n = len(self.edges) - 1
        return np.stack([np.bincount(idx, minlength=n),
                         np.bincount(idx, weights=conf, minlength=n),
                         np.bincount(idx, weights=target, minlength=n)]).astype(np.float64)


def ece_from_histogram(hist: np.ndarray, n_bins: int = 10) -> float:
    """Equal-mass ECE from a pooled fine histogram [3, n_fine] (bins are unions of fine bins)."""
    cnt, sc, st = hist
    keep = cnt > 0
    cnt, sc, st = cnt[keep], sc[keep], st[keep]
    cum = np.cumsum(cnt)
    cuts = np.unique(_cuts(cum, n_bins))
    ece, start = 0.0, 0
    for stop in list(cuts) + [len(cnt)]:
        if stop > start:
            n = cnt[start:stop].sum()
            ece += abs(sc[start:stop].sum() / n - st[start:stop].sum() / n) * n
        start = stop
    return float(ece / cnt.sum())

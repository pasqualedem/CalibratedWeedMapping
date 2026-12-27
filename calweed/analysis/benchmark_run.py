"""
A finished `superpixel_benchmark` run, read back from disk, with every statistic the reports cite.

Every method takes `idx`, an array of image indices (repeats allowed), and returns the statistic
pooled over those images: pixel counts and regions are summed over images before dividing. Passing
all indices gives the headline number; passing bootstrap resamples gives its interval
(calweed.metrics.bootstrap). The paper's report scripts only call these methods.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yaml

from calweed.data.common import WEED_ID
from calweed.metrics import calibration_error as CE
from calweed.metrics.segmentation import iou_per_class
from calweed.spraying import decision as D


class BenchmarkRun:
    """Load a run directory (its params.yaml and the files listed in pipelines/benchmark.py).
    Arms are addressed by name, images by index into `images`."""

    def __init__(self, path: str):
        self.path = path
        self.params = yaml.safe_load(open(os.path.join(path, "params.yaml")))
        sp = self.params["superpixels"]
        self.region_m2 = sp.get("region_m2")
        self.n_segments = sp.get("n_segments")
        self.arms = [a["name"] for a in self.params["arms"]]
        reg = np.load(os.path.join(path, "regions.npz"))
        self.images = list(reg["images"])
        self.n = len(self.images)
        pos = {im: i for i, im in enumerate(self.images)}
        self.reg = {a: {k: reg[f"{a}/{k}"] for k in ("image", "mean_p", "true_frac", "area")} for a in self.arms}
        self.reg_idx = {a: [np.flatnonzero(self.reg[a]["image"] == i) for i in range(self.n)] for a in self.arms}
        hist = np.load(os.path.join(path, "pixel_hist.npz"))
        self.hist = {a: hist[a].astype(np.float64) for a in self.arms}
        cpath = os.path.join(path, "confusion.npz")
        self.conf = None
        if os.path.exists(cpath):
            c = np.load(cpath)
            self.conf = {a: c[a].astype(np.int64) for a in self.arms}
        self.taus = sorted(float(t) for t in self.params["taus"])
        self.counts = {a: self._counts(a) for a in self.arms}
        nll = pd.read_csv(os.path.join(path, "nll.csv"))
        nll["i"] = nll["image"].map(pos)
        self.nll_arr = {}
        for a in self.arms:
            d = nll[nll.arm == a].sort_values("i")
            self.nll_arr[a] = (d["nll_sum"].to_numpy(), d["n_pixels"].to_numpy())

    def _counts(self, a):
        """Decision counts per image and threshold [n_images, n_taus, 5] (order: decision.COUNTS), from the
        regions. They are areas in pixels and need not be whole numbers (PhenoBench labels are class
        fractions), which is why they are not read from decisions.csv: runs made before 18/12/2026
        stored them truncated to integers there."""
        r = self.reg[a]
        weed = r["true_frac"] * r["area"]
        return np.stack([D.count_array(D.decisions_from_means(r["mean_p"][sel], r["area"][sel], weed[sel], self.taus))
                         for sel in self.reg_idx[a]])

    @classmethod
    def concat(cls, runs):
        """Several runs over disjoint images, with the same arms and thresholds (e.g. the two halves of a
        field, each calibrated on the other), pooled into one: images are numbered in run order and
        every statistic is then pooled over all of them, as for a single run."""
        first = runs[0]
        assert all(r.arms == first.arms and r.taus == first.taus for r in runs), "runs differ in arms or taus"
        images = [im for r in runs for im in r.images]
        assert len(set(images)) == len(images), "runs share images"
        out = cls.__new__(cls)
        out.path = [r.path for r in runs]
        out.params, out.region_m2, out.n_segments = first.params, first.region_m2, first.n_segments
        out.arms, out.taus, out.images, out.n = first.arms, first.taus, images, len(images)
        starts = np.cumsum([0] + [r.n for r in runs[:-1]])
        out.reg = {a: {k: np.concatenate([r.reg[a][k] + (s if k == "image" else 0) for r, s in zip(runs, starts)])
                       for k in ("image", "mean_p", "true_frac", "area")} for a in out.arms}
        out.reg_idx = {a: [np.flatnonzero(out.reg[a]["image"] == i) for i in range(out.n)] for a in out.arms}
        out.hist = {a: np.concatenate([r.hist[a] for r in runs]) for a in out.arms}
        out.conf = None if any(r.conf is None for r in runs) else \
            {a: np.concatenate([r.conf[a] for r in runs]) for a in out.arms}
        out.counts = {a: np.concatenate([r.counts[a] for r in runs]) for a in out.arms}
        out.nll_arr = {a: tuple(np.concatenate([r.nll_arr[a][j] for r in runs]) for j in (0, 1)) for a in out.arms}
        return out

    @property
    def all(self):
        return np.arange(self.n)

    def _sel(self, a, idx):
        return np.concatenate([self.reg_idx[a][i] for i in idx])

    # ---- calibration ------------------------------------------------------------------------
    def region_ece(self, a, idx, weighted=False, uniform=False, n_bins=10):
        r, sel = self.reg[a], self._sel(a, idx)
        f = CE.ece_uniform if uniform else CE.ece_equal_mass
        return f(r["mean_p"][sel], r["true_frac"][sel], r["area"][sel] if weighted else None, n_bins=n_bins)

    def pixel_ece(self, a, idx, n_bins=10):
        return CE.ece_from_histogram(self.hist[a][idx].sum(0), n_bins=n_bins)

    def offset(self, a, idx):
        r, sel = self.reg[a], self._sel(a, idx)
        w = r["area"][sel]
        return float((np.sum(r["mean_p"][sel] * w) - np.sum(r["true_frac"][sel] * w)) / w.sum())

    def mean_p(self, a, idx):
        r, sel = self.reg[a], self._sel(a, idx)
        w = r["area"][sel]
        return float(np.sum(r["mean_p"][sel] * w) / w.sum())

    def nll_mean(self, a, idx):
        s, n = self.nll_arr[a]
        return float(s[idx].sum() / n[idx].sum())

    # ---- decisions ----------------------------------------------------------------------------
    def pooled(self, a, idx):
        c = self.counts[a][idx].sum(0)
        return c[:, 0], c[:, 1], c[:, 2], c[:, 3], c[:, 4]

    def prevalence(self, idx=None):
        idx = self.all if idx is None else idx
        _, _, _, weed, clean = self.pooled(self.arms[0], idx)
        return float(weed[0] / (weed[0] + clean[0]))

    def nb(self, a, idx, tau):
        k = self.taus.index(tau)
        tp, fp, fn, weed, clean = self.pooled(a, idx)
        return float(D.net_benefit(tp[k], fp[k], weed[k] + clean[k], tau))

    def regret(self, a, idx, cost):
        """NB lost by thresholding at the cost ratio instead of the best grid threshold."""
        tp, fp, fn, weed, clean = self.pooled(a, idx)
        return D.threshold_regret(tp, fp, weed[0] + clean[0], self.taus, cost)[0]

    def best_threshold(self, a, idx, cost):
        tp, fp, fn, weed, clean = self.pooled(a, idx)
        return D.threshold_regret(tp, fp, weed[0] + clean[0], self.taus, cost)[1]

    def rate(self, a, idx, tau, which):
        k = self.taus.index(tau)
        over, under = D.rates(*self.pooled(a, idx))
        return float((over if which == "over" else under)[k])

    # ---- segmentation accuracy ----------------------------------------------------------------
    def iou(self, a, idx):
        if self.conf is None:
            raise ValueError(f"{self.path} has no confusion.npz (run predates accuracy recording)")
        return iou_per_class(self.conf[a][idx].sum(0))

    def miou(self, a, idx):
        return float(np.nanmean(self.iou(a, idx)))

    def iou_weed(self, a, idx):
        return float(self.iou(a, idx)[WEED_ID])

"""
Scoring a weed map: logits, a calibrator, the image's labels and its regions in; what every
pipeline records out. This is the only place where a calibrator is applied for evaluation, so all
pipelines turn logits into probabilities, decisions and errors the same way.

    measure(...)   one image under one calibrator
    SplitCache     a whole split's logits, labels and regions computed once, so that many
                   calibrators can be fitted on it and scored on it cheaply (few-shot
                   recalibration and the label budget fit hundreds)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from calweed.calibration import apply_calibrator, fit_calibrator
from calweed.data.common import CLASSES, WEED_ID
from calweed.metrics import calibration_error as CE
from calweed.metrics.segmentation import confusion
from calweed.models import predict_logits
from calweed.spraying import decision as D
from calweed.spraying.regions import region_stats, superpixels


def calibrated_log_probs(logits: torch.Tensor, cal: dict | None) -> torch.Tensor:
    """Log-probabilities [C, H, W] of logits [C, H, W] under calibrator `cal` (None: raw)."""
    z = apply_calibrator(logits.unsqueeze(0), cal)[0] if cal is not None else logits
    return F.log_softmax(z, dim=0)


def measure(logits: torch.Tensor, cal: dict | None, target: np.ndarray, labels: np.ndarray, taus,
            weed_frac: np.ndarray | None = None, hist: CE.PixelHistogram | None = None,
            with_nll: bool = True, with_confusion: bool = False) -> dict:
    """One image under one calibrator. Returns
        regions    region statistics (area, sum_p, weed) of `labels`
        decisions  the treat-iff-p_r>=tau counts at every tau (calweed.spraying.decision.decisions)
        nll_sum, n_pixels   summed 3-class pixel NLL (with_nll)
        hist       fine histogram of pixel weed probabilities [3, n_fine] (when `hist` is given)
        confusion  [3, 3] confusion matrix of the argmax prediction (with_confusion)"""
    logp = calibrated_log_probs(logits, cal)
    p_weed = logp[WEED_ID].exp().numpy()
    st = region_stats(labels, p_weed, target, WEED_ID, weed_frac=weed_frac)
    out = {"regions": st, "decisions": D.decisions(st, taus)}
    if with_nll:
        y = torch.from_numpy(target).long()
        out["nll_sum"] = float(-logp.gather(0, y.unsqueeze(0)).sum())
        out["n_pixels"] = int(y.numel())
    if hist is not None:
        out["hist"] = hist.accumulate(p_weed, weed_frac if weed_frac is not None else target == WEED_ID)
    if with_confusion:
        out["confusion"] = confusion(logp.argmax(0).numpy(), target, len(CLASSES))
    return out


class SplitCache:
    """Logits, labels and (with `regions_cfg`) superpixels of every image of a split, computed once."""

    def __init__(self, model, data, device: str, regions_cfg: dict | None = None):
        self.ids, self.logits, self.targets, self.weed_frac, self.labels = [], [], [], [], []
        for item in data:
            self.ids.append(item["id"])
            self.logits.append(predict_logits(model, item["rgb"], device))
            self.targets.append(item["target"])
            self.weed_frac.append(item.get("weed_frac"))
            if regions_cfg is not None:
                self.labels.append(superpixels(item["rgb"], item["gsd_m"], regions_cfg))
        self.n = len(self.logits)

    def flat(self, idx):
        """Pixel logits [N, C], labels [N] and image index [N] of images `idx`, for fitting."""
        z = torch.cat([self.logits[i].reshape(self.logits[i].shape[0], -1).T for i in idx])
        y = torch.cat([torch.from_numpy(self.targets[i].reshape(-1)).long() for i in idx])
        pid = np.concatenate([np.full(self.targets[i].size, j, dtype=np.int32) for j, i in enumerate(idx)])
        return z.contiguous(), y, pid

    def fit(self, idx, method: str, seed: int = 0) -> dict:
        """A calibrator fitted on images `idx`; Dirichlet's ODIR cross-validation uses min(5, k) folds."""
        z, y, pid = self.flat(idx)
        rep = fit_calibrator(z, y, pid, method, n_folds=min(5, len(idx)), seed=seed)
        return {"method": method, "params": rep.params}

    def _measure(self, i, cal, taus, **kw):
        return measure(self.logits[i], cal, self.targets[i], self.labels[i], taus, weed_frac=self.weed_frac[i], **kw)

    def counts(self, cal: dict | None, taus) -> np.ndarray:
        """Decision counts per image and threshold [n_images, n_taus, 5] (order: decision.COUNTS)."""
        return np.stack([D.count_array(self._measure(i, cal, taus, with_nll=False)["decisions"])
                         for i in range(self.n)])

    def score(self, cal: dict | None, taus, n_bins: int = 10) -> dict:
        """Pooled scores of the split under `cal`: NLL, offset (mean p minus prevalence, area-weighted
        over regions), pixel and region ECE, and net benefit and over/under-spraying at every tau."""
        hist = CE.PixelHistogram()
        h = np.zeros((3, len(hist.edges) - 1))
        mean_p, frac, area = [], [], []
        counts = np.zeros((len(taus), 5))
        nll, npx = 0.0, 0
        for i in range(self.n):
            m = self._measure(i, cal, taus, hist=hist)
            st = m["regions"]
            nll += m["nll_sum"]
            npx += m["n_pixels"]
            mean_p.append(st["sum_p"] / st["area"])
            frac.append(st["weed"] / st["area"])
            area.append(st["area"])
            h += m["hist"]
            counts += D.count_array(m["decisions"])
        mean_p, frac, area = np.concatenate(mean_p), np.concatenate(frac), np.concatenate(area)
        tp, fp, fn, weed, clean = counts.T
        N = weed[0] + clean[0]
        over, under = D.rates(tp, fp, fn, weed, clean)
        row = {"nll": nll / npx,
               "offset": float(np.sum(mean_p * area) / area.sum() - np.sum(frac * area) / area.sum()),
               "ece_pixel": CE.ece_from_histogram(h, n_bins=n_bins),
               "ece_region": CE.ece_equal_mass(mean_p, frac, n_bins=n_bins)}
        for k, tau in enumerate(taus):
            row[f"nb@{tau:.2f}"] = float(D.net_benefit(tp[k], fp[k], N, tau))
            row[f"over@{tau:.2f}"] = float(over[k])
            row[f"under@{tau:.2f}"] = float(under[k])
        return row

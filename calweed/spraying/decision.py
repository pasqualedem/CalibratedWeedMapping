"""
Spraying decisions on regions and their net benefit.

Setting. An image is partitioned into regions r (SLIC superpixels). Region r has area A_r
(pixels), true weed area W_r (pixels labelled weed) and mean predicted weed probability
p_r = (1/A_r) * sum_{i in r} p_i. The sprayer treats r iff p_r >= tau.

Pixel accounting, pooled over every region of every image in a set:
    TP = sum_{treated r} W_r                 weed area that is treated
    FP = sum_{treated r} (A_r - W_r)         weed-free area that is treated (over-spraying)
    FN = sum_{untreated r} W_r               weed area left untreated (under-spraying)
    N  = sum_r A_r,  pi = sum_r W_r / N      prevalence of weed area

    over-spraying rate  = FP / (N - sum_r W_r)
    under-spraying rate = FN / sum_r W_r
    net benefit         NB(tau) = TP/N - FP/N * tau/(1-tau)

Threshold regret: for a cost ratio c, the best NB over decision thresholds t minus the NB at
t = c. A calibrated map makes t = c the expected-utility decision, so its regret should be ~0; an
uncalibrated map needs a different threshold, found only with labelled field data.

NB is in units of "weed area correctly treated, per unit of field area" (derivation in the
method report). Treat-all has NB = pi - (1-pi) * tau/(1-tau); treat-none has NB = 0.

Merging adjacent same-decision regions into spray zones (the workshop code did, see
experiments/archive) never changes these quantities: a union of regions that each have p_r >= tau
has an area-weighted mean >= tau, and likewise below tau. It is therefore not part of the
evaluation; tests/test_archive.py checks the invariance against the workshop implementation.

Region statistics (A_r, sum of p, W_r) come from `calweed.spraying.regions.region_stats`.
"""
from __future__ import annotations

import numpy as np

#: The pooled pixel counts of a decision, in the order every [..., 5] count array uses.
COUNTS = ("tp", "fp", "fn", "weed", "clean")


def decisions(stats: dict, taus) -> dict:
    """Pixel counts of the treat-iff-mean-probability->=tau rule, one entry per tau."""
    return decisions_from_means(stats["sum_p"] / stats["area"], stats["area"], stats["weed"], taus)


def decisions_from_means(mean_p, area, weed, taus) -> dict:
    """`decisions` for regions given by their map value p_r, area A_r and weed area W_r (which need
    not be whole pixels: PhenoBench labels are class fractions)."""
    taus = np.asarray(taus, dtype=np.float64)
    treated = mean_p[None, :] >= taus[:, None]                      # [T, R]
    tp = (treated * weed[None, :]).sum(1)
    fp = (treated * (area - weed)[None, :]).sum(1)
    fn = ((~treated) * weed[None, :]).sum(1)
    return {"tau": taus, "tp": tp, "fp": fp, "fn": fn,
            "weed": np.full_like(taus, weed.sum()), "clean": np.full_like(taus, (area - weed).sum()),
            "n_treated_regions": treated.sum(1), "n_regions": np.full_like(taus, len(area))}


def count_array(d: dict) -> np.ndarray:
    """The counts of `decisions(...)` as an array [n_taus, 5], in the order of COUNTS."""
    return np.stack([d[k] for k in COUNTS], 1)


def net_benefit(tp, fp, n, tau):
    """NB = TP/N - FP/N * tau/(1-tau), with pooled pixel counts."""
    tau = np.asarray(tau, dtype=np.float64)
    return np.asarray(tp) / n - np.asarray(fp) / n * tau / (1.0 - tau)


def net_benefit_treat_all(pi, tau):
    tau = np.asarray(tau, dtype=np.float64)
    return pi - (1.0 - pi) * tau / (1.0 - tau)


def rates(tp, fp, fn, weed, clean):
    """Over- and under-spraying rates from pooled counts (under is undefined, NaN, without weed)."""
    over = np.asarray(fp) / np.asarray(clean)
    with np.errstate(invalid="ignore", divide="ignore"):
        under = np.where(np.asarray(weed) > 0, np.asarray(fn) / np.asarray(weed), np.nan)
    return over, under


def net_benefit_matrix(tp, fp, n, thresholds, costs):
    """NB of the rule 'treat iff p_r >= t' (rows: decision thresholds t, from counts tp, fp at
    each t) evaluated at cost ratios c (columns): TP/N - FP/N * c/(1-c)."""
    tp, fp = np.asarray(tp, float)[:, None], np.asarray(fp, float)[:, None]
    c = np.asarray(costs, float)[None, :]
    return tp / n - fp / n * c / (1.0 - c)


def threshold_regret(tp, fp, n, thresholds, cost):
    """Net benefit lost by thresholding at the cost ratio itself (t = c, the decision a calibrated
    map licenses) instead of at the best threshold in `thresholds` for that cost. Requires
    `cost` to be one of `thresholds`. Zero when the economic threshold is already optimal."""
    thresholds = list(np.asarray(thresholds, float))
    nb = net_benefit_matrix(tp, fp, n, thresholds, [cost])[:, 0]
    return float(nb.max() - nb[thresholds.index(float(cost))]), float(thresholds[int(nb.argmax())])


#: How `tune_threshold` chooses among grid thresholds with the same net benefit; the first is the default.
TIE_RULES = ("nearest", "lowest", "middle", "highest")


def tune_threshold(tp, fp, n, thresholds, cost, tie: str = "nearest"):
    """The grid threshold that maximises NB at cost ratio `cost` on the data the counts come from
    (labelled images): what an operator does with an uncalibrated map and k labelled images.

    Neighbouring thresholds tie whenever no region of those images has a map value between them (they
    treat the same regions), which is the rule rather than the exception with a few images. `tie`
    chooses among the tied thresholds, and the choice matters on other images:
        nearest   the one closest to the cost ratio, the threshold used without labels: tuning moves
                  away from t = c only as far as the labelled images ask (the lower of two equally near)
        lowest    treats the most area
        highest   treats the least area
        middle    the central one (the upper of two)
    """
    thresholds = np.asarray(thresholds, float)
    nb = net_benefit_matrix(tp, fp, n, thresholds, [cost])[:, 0]
    tied = np.flatnonzero(nb == nb.max())
    if tie == "nearest":
        k = tied[np.abs(thresholds[tied] - cost).argmin()]
    elif tie == "lowest":
        k = tied[0]
    elif tie == "highest":
        k = tied[-1]
    elif tie == "middle":
        k = tied[len(tied) // 2]
    else:
        raise ValueError(f"unknown tie rule {tie!r}; expected one of {TIE_RULES}")
    return float(thresholds[k])

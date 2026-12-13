import numpy as np

from calweed.metrics import calibration_error as CE
from calweed.metrics.bootstrap import bootstrap, bootstrap_paired_difference
from calweed.metrics.segmentation import confusion, f1_per_class, iou_per_class


def test_ece_zero_when_calibrated_and_equal_to_bias_when_shifted():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.85, 400_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(float)
    assert CE.ece_equal_mass(p, y) < 0.005
    assert abs(CE.ece_equal_mass(p + 0.1, y) - 0.1) < 0.005
    assert abs(CE.ece_uniform(p + 0.1, y) - 0.1) < 0.01


def test_area_weighting_equals_repeating_items():
    conf = np.array([0.1, 0.2, 0.6, 0.9])
    tgt = np.array([0.0, 0.5, 0.5, 1.0])
    w = np.array([1, 3, 2, 1])
    a = CE.ece_equal_mass(conf, tgt, w.astype(float), n_bins=2)
    b = CE.ece_equal_mass(np.repeat(conf, w), np.repeat(tgt, w), n_bins=2)
    assert np.isclose(a, b)


def test_histogram_ece_matches_exact_ece():
    rng = np.random.default_rng(1)
    p = rng.beta(0.3, 8, 300_000)                  # mass piled up near 0, like weed probabilities
    y = (rng.uniform(0, 1, p.size) < np.clip(p * 1.3, 0, 1)).astype(float)
    h = CE.PixelHistogram()
    hist = h.accumulate(p[:150_000], y[:150_000]) + h.accumulate(p[150_000:], y[150_000:])
    assert abs(CE.ece_from_histogram(hist) - CE.ece_equal_mass(p, y)) < 2e-3


def test_bootstrap_covers_the_mean_and_paired_difference_of_identical_arms_is_zero():
    rng = np.random.default_rng(2)
    x = rng.normal(1.0, 1.0, 200)
    est, lo, hi = bootstrap(lambda idx: x[idx].mean(), len(x), n_boot=500)
    assert lo < 1.0 < hi and lo < est < hi
    _, lo, hi = bootstrap_paired_difference(lambda i: x[i].mean(), lambda i: x[i].mean(), len(x), n_boot=200)
    assert lo == hi == 0.0


def test_iou_and_f1_by_hand():
    target = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([0, 1, 1, 1, 2, 0])
    cm = confusion(pred, target)
    # class 0: TP 1, FP 1, FN 1 -> IoU 1/3; class 1: TP 2, FP 1, FN 0 -> 2/3; class 2: TP 1, FN 1 -> 1/2
    np.testing.assert_allclose(iou_per_class(cm), [1 / 3, 2 / 3, 1 / 2])
    np.testing.assert_allclose(f1_per_class(cm), [0.5, 0.8, 2 / 3])

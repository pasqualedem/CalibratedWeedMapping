import numpy as np

from calweed.spraying import decision as D
from calweed.spraying.regions import n_segments, region_stats, superpixels


def _toy():
    labels = np.array([[1, 1, 2, 2],
                       [1, 1, 2, 2],
                       [3, 3, 4, 4],
                       [3, 3, 4, 4]])
    p = np.array([[0.9, 0.7, 0.1, 0.1],
                  [0.8, 0.6, 0.1, 0.1],
                  [0.3, 0.3, 0.0, 0.0],
                  [0.3, 0.3, 0.0, 0.2]])
    y = np.array([[2, 2, 0, 0],
                  [2, 0, 0, 0],
                  [0, 0, 0, 0],
                  [2, 0, 0, 0]])
    return labels, p, y


def test_counts_by_hand():
    labels, p, y = _toy()
    st = region_stats(labels, p, y)
    np.testing.assert_allclose(st["area"], [4, 4, 4, 4])
    np.testing.assert_allclose(st["sum_p"] / st["area"], [0.75, 0.1, 0.3, 0.05])
    np.testing.assert_allclose(st["weed"], [3, 0, 1, 0])
    d = D.decisions(st, [0.2])           # treats regions 1 (mean .75) and 3 (mean .3)
    assert d["tp"][0] == 4 and d["fp"][0] == 4 and d["fn"][0] == 0
    d = D.decisions(st, [0.5])           # treats region 1 only
    assert d["tp"][0] == 3 and d["fp"][0] == 1 and d["fn"][0] == 1


def test_net_benefit_formula_and_treat_all():
    # treat everything: TP = weed area, FP = clean area -> equals the treat-all baseline
    n, weed = 1000.0, 20.0
    for tau in (0.01, 0.1, 0.4):
        assert np.isclose(D.net_benefit(weed, n - weed, n, tau), D.net_benefit_treat_all(weed / n, tau))
    assert D.net_benefit(0, 0, n, 0.3) == 0.0     # treat nothing


def test_region_size_is_a_ground_area():
    """region_m2 fixes the ground area of a region: a 1 cm/px 500x400 image is 20 m2, so 0.5 m2
    regions mean 40 superpixels, and halving the resolution does not change that."""
    assert n_segments((400, 500, 3), 0.01, {"region_m2": 0.5}) == 40
    assert n_segments((200, 250, 3), 0.02, {"region_m2": 0.5}) == 40
    assert n_segments((400, 500, 3), 0.01, {"n_segments": 7}) == 7
    assert n_segments((10, 10), 0.01, {"region_m2": 5.0}) == 1          # never zero regions
    rgb = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    labels = superpixels(rgb, 0.01, {"n_segments": 16})
    assert labels.min() == 1 and labels.shape == (64, 64)


def test_rates_undefined_without_weed():
    over, under = D.rates([0], [5], [0], [0], [100])
    assert over[0] == 0.05 and np.isnan(under[0])


def test_regret_is_zero_for_a_calibrated_map_and_positive_for_a_shifted_one():
    """Regions with true weed fraction f and calibrated p = f: thresholding at the cost ratio is
    optimal. Doubling every probability (an over-estimating map) moves the optimum away from it."""
    rng = np.random.default_rng(0)
    f = rng.beta(0.3, 6, 5000)
    area = np.full(f.size, 100.0)
    stats = lambda p: {"area": area, "sum_p": p * area, "weed": f * area}   # noqa: E731
    taus = np.round(np.arange(0.01, 0.51, 0.01), 2)
    for p, expect_zero in ((f, True), (np.clip(2 * f, 0, 1), False)):
        d = D.decisions(stats(p), taus)
        r, t_best = D.threshold_regret(d["tp"], d["fp"], area.sum(), taus, 0.05)
        if expect_zero:
            assert r < 1e-4 and abs(t_best - 0.05) <= 0.01
        else:
            assert r > 1e-4 and t_best > 0.05


def test_tune_threshold_picks_the_argmax_and_matches_regret():
    rng = np.random.default_rng(1)
    f = rng.beta(0.3, 6, 3000)
    area = np.full(f.size, 100.0)
    p = np.clip(2 * f, 0, 1)
    taus = np.round(np.arange(0.01, 0.51, 0.01), 2)
    d = D.decisions({"area": area, "sum_p": p * area, "weed": f * area}, taus)
    t = D.tune_threshold(d["tp"], d["fp"], area.sum(), taus, 0.05)
    assert t == D.threshold_regret(d["tp"], d["fp"], area.sum(), taus, 0.05)[1]
    nb = D.net_benefit(d["tp"], d["fp"], area.sum(), 0.05)
    assert nb[list(taus).index(t)] == nb.max()
    # 3000 regions leave no two thresholds tied, so every tie rule agrees
    assert {D.tune_threshold(d["tp"], d["fp"], area.sum(), taus, 0.05, tie) for tie in D.TIE_RULES} == {t}


def test_tie_rules_choose_among_thresholds_that_treat_the_same_regions():
    """One labelled image with two regions, map values 0.07 and 0.33, the second all weed: every
    threshold in (0.07, 0.33] treats the weedy region only and has the same, maximal, net benefit."""
    area, weed, mean_p = np.array([100.0, 100.0]), np.array([0.0, 100.0]), np.array([0.07, 0.33])
    taus = [0.02, 0.05, 0.10, 0.20, 0.30, 0.40]
    d = D.decisions({"area": area, "sum_p": mean_p * area, "weed": weed}, taus)
    tune = lambda c, tie: D.tune_threshold(d["tp"], d["fp"], area.sum(), taus, c, tie)   # noqa: E731
    assert tune(0.05, "lowest") == 0.10 and tune(0.05, "highest") == 0.30 and tune(0.05, "middle") == 0.20
    assert tune(0.05, "nearest") == 0.10                 # c = 0.05 is not among the tied: the closest above it
    assert tune(0.20, "nearest") == 0.20                 # c is among the tied: tuning keeps t = c
    assert tune(0.20, "lowest") == 0.10
    assert tune(0.05, "nearest") == tune(0.05, D.TIE_RULES[0]) == D.tune_threshold(
        d["tp"], d["fp"], area.sum(), taus, 0.05)        # the default rule
    with np.testing.assert_raises(ValueError):
        tune(0.05, "random")


def test_decisions_keep_fractional_areas():
    """Weed areas that are not whole pixels (PhenoBench labels are class fractions) are summed as they are."""
    area, weed, mean_p = np.array([10.0, 10.0]), np.array([0.6, 2.7]), np.array([0.1, 0.4])
    d = D.decisions_from_means(mean_p, area, weed, [0.05, 0.2])
    assert d["tp"].tolist() == [0.6 + 2.7, 2.7] and d["fn"].tolist() == [0.0, 0.6]
    assert d["fp"].tolist() == [(10 - 0.6) + (10 - 2.7), 10 - 2.7] and d["weed"][0] == 0.6 + 2.7

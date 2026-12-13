import numpy as np
import pytest
import torch

import toy_data
from calweed.evaluation import SplitCache, measure
from calweed.spraying import decision as D

TAUS = [0.05, 0.2, 0.5]


@pytest.fixture(scope="module")
def cache():
    return SplitCache(toy_data.tiny(), toy_data.Synthetic(n=3), "cpu", {"n_segments": 10})


def test_counts_and_score_agree_with_per_image_measurements(cache):
    cal = {"method": "temperature", "params": {"T": torch.tensor([0.7])}}
    per_image = [measure(cache.logits[i], cal, cache.targets[i], cache.labels[i], TAUS) for i in range(cache.n)]
    counts = cache.counts(cal, TAUS)
    assert counts.shape == (cache.n, len(TAUS), 5)
    np.testing.assert_allclose(counts, [D.count_array(m["decisions"]) for m in per_image])
    tp, fp, _, weed, clean = counts.sum(0).T
    score = cache.score(cal, TAUS)
    for k, tau in enumerate(TAUS):
        assert score[f"nb@{tau:.2f}"] == pytest.approx(float(D.net_benefit(tp[k], fp[k], weed[0] + clean[0], tau)))
    assert score["nll"] == pytest.approx(sum(m["nll_sum"] for m in per_image) / sum(m["n_pixels"] for m in per_image))


def test_a_calibrator_fitted_on_the_split_lowers_its_nll(cache):
    cal = cache.fit(list(range(cache.n)), "temperature")
    assert cache.score(cal, TAUS)["nll"] <= cache.score(None, TAUS)["nll"] + 1e-6


def test_weed_area_comes_from_fractions_when_given():
    logits = torch.zeros(3, 4, 4)
    target = np.zeros((4, 4), np.int64)
    labels = np.ones((4, 4), np.int64)
    frac = np.full((4, 4), 0.25)
    m = measure(logits, None, target, labels, [0.1], weed_frac=frac)
    assert m["regions"]["weed"][0] == pytest.approx(4.0)          # 16 pixels x 0.25, though no pixel is labelled weed
    assert m["regions"]["sum_p"][0] == pytest.approx(16 / 3)      # uniform logits: p = 1/3 everywhere

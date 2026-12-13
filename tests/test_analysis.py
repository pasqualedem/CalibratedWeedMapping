import numpy as np
import pandas as pd
import pytest
import yaml

from calweed.analysis import BenchmarkRun
from calweed.metrics.calibration_error import PixelHistogram
from calweed.spraying import decision as D


@pytest.fixture
def fake_run(tmp_path):
    """Two images, one arm, two thresholds, written in the benchmark's on-disk format."""
    taus = [0.1, 0.5]
    rows = [("im0", "g", "a", 0.1, 30, 10, 0, 30, 70, 1, 2), ("im0", "g", "a", 0.5, 0, 0, 30, 30, 70, 0, 2),
            ("im1", "g", "a", 0.1, 10, 40, 10, 20, 80, 1, 2), ("im1", "g", "a", 0.5, 10, 0, 10, 20, 80, 1, 2)]
    pd.DataFrame(rows, columns=["image", "group", "arm", "tau", "tp", "fp", "fn", "weed", "clean",
                                "n_treated_regions", "n_regions"]).to_csv(tmp_path / "decisions.csv", index=False)
    pd.DataFrame([("im0", "a", 20.0, 100), ("im1", "a", 40.0, 100)],
                 columns=["image", "arm", "nll_sum", "n_pixels"]).to_csv(tmp_path / "nll.csv", index=False)
    np.savez(tmp_path / "regions.npz", images=np.array(["im0", "im1"]), groups=np.array(["g", "g"]),
             **{"a/image": np.array([0, 0, 1, 1]), "a/mean_p": np.array([0.4, 0.05, 0.2, 0.6]),
                "a/true_frac": np.array([0.75, 0.0, 0.2, 0.2]), "a/area": np.array([40.0, 60.0, 50.0, 50.0])})
    h = PixelHistogram()
    np.savez(tmp_path / "pixel_hist.npz", edges=h.edges,
             a=np.stack([h.accumulate(np.full(100, 0.3), np.r_[np.ones(30), np.zeros(70)]),
                         h.accumulate(np.full(100, 0.2), np.r_[np.ones(20), np.zeros(80)])]))
    cm0 = np.array([[60, 5, 5], [0, 0, 0], [5, 0, 25]])
    cm1 = np.array([[70, 0, 10], [0, 0, 0], [10, 0, 10]])
    np.savez(tmp_path / "confusion.npz", a=np.stack([cm0, cm1]))
    yaml.safe_dump({"superpixels": {"n_segments": 2}, "arms": [{"name": "a"}], "taus": taus},
                   open(tmp_path / "params.yaml", "w"))
    return BenchmarkRun(str(tmp_path))


def test_pooled_quantities_match_hand_computation(fake_run):
    R = fake_run
    assert R.prevalence() == pytest.approx(50 / 200)
    assert R.nb("a", R.all, 0.1) == pytest.approx(float(D.net_benefit(40, 50, 200, 0.1)))
    assert R.rate("a", R.all, 0.5, "under") == pytest.approx(40 / 50)
    assert R.nll_mean("a", R.all) == pytest.approx(60 / 200)
    # area-weighted mean probability minus weed fraction over both images' regions
    mp = (0.4 * 40 + 0.05 * 60 + 0.2 * 50 + 0.6 * 50) / 200
    assert R.offset("a", R.all) == pytest.approx(mp - 50 / 200)
    # IoU from the summed confusion matrices. Class 1 never occurs in the truth but is predicted on
    # 5 pixels: its IoU is 0 (predicted, never right), not undefined
    iou = R.iou("a", R.all)
    assert iou[1] == 0.0 and iou[2] == pytest.approx(35 / (35 + 15 + 15))
    assert R.miou("a", R.all) == pytest.approx(np.nanmean(iou))


def test_resampling_repeats_images(fake_run):
    R = fake_run
    assert R.prevalence(np.array([1, 1])) == pytest.approx(0.2)
    assert R.nb("a", np.array([0, 0]), 0.1) == pytest.approx(float(D.net_benefit(60, 20, 200, 0.1)))

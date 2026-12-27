import numpy as np
import pandas as pd
import pytest
import yaml

from calweed.analysis import BenchmarkRun
from calweed.metrics.calibration_error import PixelHistogram
from calweed.spraying import decision as D


@pytest.fixture
def fake_run(tmp_path):
    """Two images of two regions each, one arm, two thresholds, written in the benchmark's on-disk
    format. At t = 0.1 the regions with map value 0.4, 0.2 and 0.6 are treated; at t = 0.5 the last."""
    taus = [0.1, 0.5]
    # decisions.csv as runs before 18/12/2026 wrote it for fractional labels, truncated to integers
    # (the weed area of im1 is 2 x 10.4): BenchmarkRun must not read the counts from it
    rows = [("im0", "g", "a", 0.1, 30, 10, 0, 30, 70, 1, 2), ("im0", "g", "a", 0.5, 0, 0, 30, 30, 70, 0, 2),
            ("im1", "g", "a", 0.1, 20, 79, 0, 20, 79, 2, 2), ("im1", "g", "a", 0.5, 10, 39, 10, 20, 79, 1, 2)]
    pd.DataFrame(rows, columns=["image", "group", "arm", "tau", "tp", "fp", "fn", "weed", "clean",
                                "n_treated_regions", "n_regions"]).to_csv(tmp_path / "decisions.csv", index=False)
    pd.DataFrame([("im0", "a", 20.0, 100), ("im1", "a", 40.0, 100)],
                 columns=["image", "arm", "nll_sum", "n_pixels"]).to_csv(tmp_path / "nll.csv", index=False)
    np.savez(tmp_path / "regions.npz", images=np.array(["im0", "im1"]), groups=np.array(["g", "g"]),
             **{"a/image": np.array([0, 0, 1, 1]), "a/mean_p": np.array([0.4, 0.05, 0.2, 0.6]),
                "a/true_frac": np.array([0.75, 0.0, 0.208, 0.208]), "a/area": np.array([40.0, 60.0, 50.0, 50.0])})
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
    weed = 30 + 2 * 10.4                                  # exact, not the truncated 50 of decisions.csv
    assert R.prevalence() == pytest.approx(weed / 200)
    assert R.nb("a", R.all, 0.1) == pytest.approx(float(D.net_benefit(weed, 10 + 2 * 39.6, 200, 0.1)))
    assert R.nb("a", R.all, 0.5) == pytest.approx(float(D.net_benefit(10.4, 39.6, 200, 0.5)))
    assert R.rate("a", R.all, 0.5, "under") == pytest.approx((30 + 10.4) / weed)
    assert R.nll_mean("a", R.all) == pytest.approx(60 / 200)
    # area-weighted mean probability minus weed fraction over both images' regions
    mp = (0.4 * 40 + 0.05 * 60 + 0.2 * 50 + 0.6 * 50) / 200
    assert R.offset("a", R.all) == pytest.approx(mp - weed / 200)
    # IoU from the summed confusion matrices. Class 1 never occurs in the truth but is predicted on
    # 5 pixels: its IoU is 0 (predicted, never right), not undefined
    iou = R.iou("a", R.all)
    assert iou[1] == 0.0 and iou[2] == pytest.approx(35 / (35 + 15 + 15))
    assert R.miou("a", R.all) == pytest.approx(np.nanmean(iou))


def test_resampling_repeats_images(fake_run):
    R = fake_run
    assert R.prevalence(np.array([1, 1])) == pytest.approx(0.208)
    assert R.nb("a", np.array([0, 0]), 0.1) == pytest.approx(float(D.net_benefit(60, 20, 200, 0.1)))


def test_concat_pools_runs_over_disjoint_images(fake_run, tmp_path_factory):
    """Two copies of the fake run with renamed images pool like one run with every image twice."""
    import shutil
    R = fake_run
    d = tmp_path_factory.mktemp("copy")
    for f in ("decisions.csv", "nll.csv", "pixel_hist.npz", "confusion.npz", "params.yaml"):
        shutil.copy(f"{R.path}/{f}", d / f)
    for f in ("decisions.csv", "nll.csv"):
        t = pd.read_csv(d / f)
        t["image"] = t["image"].str.replace("im", "jm")
        t.to_csv(d / f, index=False)
    reg = dict(np.load(f"{R.path}/regions.npz"))
    reg["images"] = np.array(["jm0", "jm1"])
    np.savez(d / "regions.npz", **reg)
    C = BenchmarkRun.concat([R, BenchmarkRun(str(d))])
    twice = np.array([0, 1, 0, 1])
    assert C.n == 4 and C.images[2:] == ["jm0", "jm1"]
    assert C.prevalence() == pytest.approx(R.prevalence(twice))
    assert C.offset("a", C.all) == pytest.approx(R.offset("a", twice))
    assert C.regret("a", C.all, 0.1) == pytest.approx(R.regret("a", twice, 0.1))
    assert C.iou_weed("a", C.all) == pytest.approx(R.iou_weed("a", twice))
    assert C.offset("a", np.array([2, 3])) == pytest.approx(R.offset("a", R.all))
    with pytest.raises(AssertionError):
        BenchmarkRun.concat([R, R])


def test_label_budget_loader_keeps_one_tie_rule(tmp_path):
    """The tuned threshold has one row per tie rule; the loader keeps one rule, so that tuning has one
    row per draw like the other strategies. A run without the column predates the rules and is refused."""
    from calweed.analysis import load_label_budget, load_tie_rules
    cols = ["kind", "k", "repeat", "method", "tie", "cost", "threshold", "net_benefit", "net_benefit_rel"]
    rows = [("uncalibrated", 0, 0, "none", "", 0.05, 0.05, 0.001, 0.1),
            ("calibrate", 1, 0, "temperature", "", 0.05, 0.05, 0.004, 0.4)]
    rows += [("tune", 1, 0, "none", tie, 0.05, t, nb, 100 * nb)
             for tie, t, nb in zip(D.TIE_RULES, (0.06, 0.02, 0.10, 0.20), (0.003, -0.002, 0.002, 0.001))]
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "results.csv", index=False)
    df = load_label_budget(str(tmp_path))
    assert "tie" not in df.columns and len(df) == 3
    assert df[df.kind == "tune"].threshold.tolist() == [0.06]              # the default rule, nearest
    assert load_label_budget(str(tmp_path), "lowest").query("kind == 'tune'").net_benefit.tolist() == [-0.002]
    assert sorted(load_tie_rules(str(tmp_path)).tie) == sorted(D.TIE_RULES)
    pd.DataFrame(rows, columns=cols).drop(columns="tie").to_csv(tmp_path / "results.csv", index=False)
    with pytest.raises(ValueError, match="predates"):
        load_label_budget(str(tmp_path))

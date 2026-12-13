"""Every pipeline end to end on synthetic data: train -> fit calibrators -> benchmark -> read back,
plus few-shot recalibration and the label budget. Checks that runs finish and are self-consistent,
not their numbers."""
import pytest
import yaml

import toy_data  # noqa: F401  (registers the synthetic dataset and the tiny model)
from calweed.analysis import BenchmarkRun
from calweed.pipelines.benchmark import run_superpixel_benchmark
from calweed.pipelines.few_shot import run_few_shot_recalibration
from calweed.pipelines.fit_calibrators import run_fit_calibrators
from calweed.pipelines.label_budget import run_label_budget
from calweed.pipelines.train import run_train_segmenter

TAUS = [0.05, 0.1, 0.3]
REGIONS = {"n_segments": 12}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    run_train_segmenter({"device": "cpu", "model": {"name": "tiny"}, "dataset": {"name": "synthetic"},
                         "monitor": {"name": "synthetic", "params": {"seed": 1}},
                         "train": {"epochs": 2, "batch_size": 2, "num_workers": 0, "lr": 0.05},
                         "loss": {"name": "focal", "gamma": 2.0}}, run_name=str(out / "train"))
    return out


def model(out):
    return {"name": "tiny", "params": {"checkpoint": str(out / "train" / "checkpoint.pth")}}


def test_train_then_fit_then_benchmark(trained):
    out = trained
    assert yaml.safe_load(open(out / "train" / "summary.yaml"))["epochs"] == 2
    fits = run_fit_calibrators({"model": model(out), "dataset": {"name": "synthetic", "params": {"seed": 2}},
                                "calibration": {"methods": ["temperature", "matrix", "dirichlet"], "cv_folds": 2}},
                               run_name=str(out / "fit"))
    assert all(f["nll_after"] <= f["nll_before"] + 1e-6 for f in fits.values())
    arms = [{"name": "raw", "model": model(out)},
            {"name": "ts", "model": model(out),
             "calibrator": {"name": "fitted", "params": {"run": str(out / "fit"), "method": "temperature"}}}]
    summary = run_superpixel_benchmark({"dataset": {"name": "synthetic", "params": {"seed": 3}},
                                        "superpixels": REGIONS, "taus": TAUS, "arms": arms},
                                       run_name=str(out / "bench"))
    R = BenchmarkRun(str(out / "bench"))
    assert R.arms == ["raw", "ts"] and R.n == 4 and R.taus == TAUS
    for arm in R.arms:       # the run's own pooled summary and the reader agree
        assert R.prevalence() == pytest.approx(summary["arms"][arm]["prevalence"])
        assert R.nb(arm, R.all, 0.1) == pytest.approx(summary["arms"][arm]["per_tau"]["0.10"]["net_benefit"])
        assert R.region_ece(arm, R.all) == pytest.approx(summary["arms"][arm]["ece_region_equal_mass"])
        assert R.miou(arm, R.all) == pytest.approx(summary["arms"][arm]["miou"])


def test_few_shot_and_label_budget(trained):
    out = trained
    base = {"model": model(out), "pool": {"name": "synthetic", "params": {"seed": 4}},
            "test": {"name": "synthetic", "params": {"seed": 5}}, "superpixels": REGIONS, "taus": TAUS}
    fs = run_few_shot_recalibration({**base, "few_shot": {"ks": [1, 2], "repeats": 2,
                                                          "methods": ["bias", "temperature", "dirichlet"]}},
                                    run_name=str(out / "few_shot"))
    assert {"uncalibrated/none", "oracle/temperature"} <= set(fs["references"])
    assert "k=1/dirichlet" not in fs["few_shot"] and "k=2/dirichlet" in fs["few_shot"]
    lb = run_label_budget({**base, "costs": [0.1], "budget": {"ks": [1, 2], "repeats": 2, "methods": ["temperature"]}},
                          run_name=str(out / "budget"))
    assert set(lb["median_rel_nb"]) == {f"{k}/k={n}/c=0.10" for k in ("tune/none", "calibrate/temperature") for n in (1, 2)}

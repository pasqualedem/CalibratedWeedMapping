"""
`main.py run --function superpixel_benchmark`: score model+calibrator arms on one test split.

Config:
    seed: 0
    device: cpu
    dataset:     {name: weedmap, params: {fields: ["003"]}}
    superpixels: {region_m2: 0.12847, compactness: 10.0, sigma: 1.0}    # see calweed/spraying/regions.py
    taus:        [0.01, 0.02, ...]                                      # decision thresholds
    ece:         {n_bins: 10}                                           # optional
    arms:                                                               # each: a model plus a calibrator
      - {name: base, model: {name: segformer, params: {checkpoint: ...}}, calibrator: {name: none}}

Superpixels are computed once per image and each distinct model runs once per image; arms that
share a model only differ by the calibrator applied to the same logits.

Writes into the run directory everything the reports need, per image, so they can pool and
bootstrap over images (calweed.analysis.BenchmarkRun reads it back):
    params.yaml, log.log
    decisions.csv     image, group, arm, tau, tp, fp, fn, weed, clean, n_treated_regions, n_regions
                      (a readable copy: BenchmarkRun derives the same counts from regions.npz)
    regions.npz       per arm: image index, mean weed probability, true weed fraction, area of every region
    pixel_hist.npz    per arm: [n_images, 3, n_fine] fine histograms (count, sum p, sum y) of pixel
                      weed probabilities, and the fine bin edges
    nll.csv           image, arm, summed 3-class pixel NLL, n_pixels
    confusion.npz     per arm: [n_images, 3, 3] confusion matrices of the argmax prediction
    summary.yaml      pooled headline numbers per arm (written last: marks a finished run)
"""
from __future__ import annotations

import time

import numpy as np
import yaml

import calweed.components  # noqa: F401  (registers datasets, models, calibrators)
from calweed.calibration import describe
from calweed.data.common import WEED_ID
from calweed.evaluation import measure
from calweed.metrics import calibration_error as CE
from calweed.metrics.segmentation import iou_per_class
from calweed.models import predict_logits
from calweed.pipelines.common import start_run
from calweed.registry import build
from calweed.spraying import decision as D
from calweed.spraying import regions as R
from calweed.utils import tracking

DECISION_COLUMNS = ["image", "group", "arm", "tau", "tp", "fp", "fn", "weed", "clean", "n_treated_regions", "n_regions"]
REGION_FIELDS = ("image", "mean_p", "true_frac", "area")


def run_superpixel_benchmark(params, run_name=None, log_params=True, log_on_file=True):
    run = start_run("superpixel_benchmark", params, run_name, log_params, log_on_file)
    log = run.log
    sp = params.get("superpixels", {}) or {}
    taus = [float(t) for t in params["taus"]]
    n_bins = int((params.get("ece") or {}).get("n_bins", 10))
    data = build("dataset", params["dataset"])
    arms, models = _build_arms(params["arms"], run.device, log)
    names = list(arms)
    log.info(f"{len(data)} images, {len(arms)} arms, {len(models)} distinct models, "
             f"SLIC {R.describe(sp)}, {len(taus)} thresholds")

    hist = CE.PixelHistogram()
    dec_rows, nll_rows, images, groups = [], [], [], []
    regions = {n: {k: [] for k in REGION_FIELDS} for n in names}
    hists = {n: [] for n in names}
    confs = {n: [] for n in names}
    t0 = time.time()
    for i, item in enumerate(data):
        images.append(item["id"])
        groups.append(item["group"])
        labels = R.superpixels(item["rgb"], item["gsd_m"], sp)
        logits = {key: predict_logits(m, item["rgb"], run.device) for key, m in models.items()}
        for n, (model_key, cal) in arms.items():
            m = measure(logits[model_key], cal, item["target"], labels, taus, weed_frac=item.get("weed_frac"),
                        hist=hist, with_confusion=True)
            st, d = m["regions"], m["decisions"]
            nll_rows.append((item["id"], n, m["nll_sum"], m["n_pixels"]))
            confs[n].append(m["confusion"])
            hists[n].append(m["hist"].astype(np.float32))
            r = regions[n]
            r["image"].append(np.full(len(st["area"]), i, dtype=np.int32))
            r["mean_p"].append(st["sum_p"] / st["area"])
            r["true_frac"].append(st["weed"] / st["area"])
            r["area"].append(st["area"])
            for k, tau in enumerate(taus):
                # areas stay floats: with fractional labels (PhenoBench) a weed area is not a whole number
                dec_rows.append((item["id"], item["group"], n, tau, *(float(d[c][k]) for c in D.COUNTS),
                                 int(d["n_treated_regions"][k]), int(d["n_regions"][k])))
        if (i + 1) % 10 == 0 or i + 1 == len(data):
            el = time.time() - t0
            log.info(f"[{i + 1}/{len(data)}] {el:.0f}s elapsed, ~{el / (i + 1) * (len(data) - i - 1):.0f}s left")

    run.write_csv("decisions.csv", DECISION_COLUMNS, dec_rows)
    run.write_csv("nll.csv", ["image", "arm", "nll_sum", "n_pixels"], nll_rows)
    regions = {n: {k: np.concatenate(v) for k, v in regions[n].items()} for n in names}
    np.savez_compressed(run.path("regions.npz"), images=np.array(images), groups=np.array(groups),
                        **{f"{n}/{k}": v for n in names for k, v in regions[n].items()})
    np.savez_compressed(run.path("confusion.npz"), **{n: np.stack(confs[n]) for n in names})
    np.savez_compressed(run.path("pixel_hist.npz"), edges=hist.edges, **{n: np.stack(hists[n]) for n in names})

    # pooled headline numbers (the reports recompute them, with bootstrap intervals)
    dec = np.array([r[4:9] for r in dec_rows], dtype=np.float64).reshape(len(data), len(names), len(taus), 5)
    summary = {"n_images": len(data), "dataset": params["dataset"], "superpixels": sp,
               "arms": {n: _arm_summary(arms[n][1], regions[n], hists[n], confs[n], dec[:, j].sum(0),
                                        [r for r in nll_rows if r[1] == n], taus, n_bins)
                        for j, n in enumerate(names)}}
    summary = run.write_summary(summary)
    tracking.log_benchmark_summary(run.wandb, summary)
    log.info(f"done in {time.time() - t0:.0f}s: {run.dir}")
    return summary


def _build_arms(arm_cfgs, device, log):
    """{arm name: (model key, calibrator)} and {model key: model}: each distinct model built once."""
    names = [a["name"] for a in arm_cfgs]
    assert len(set(names)) == len(names), f"arm names must be unique: {names}"
    models, arms = {}, {}
    for a in arm_cfgs:
        key = yaml.safe_dump(a["model"], sort_keys=True)
        if key not in models:
            models[key] = build("model", a["model"], device=device)
        cal = build("calibrator", a.get("calibrator", "none"))
        arms[a["name"]] = (key, cal)
        log.info(f"arm {a['name']}: {a['model']['params']} | {describe(cal) if cal else 'no calibration'}")
    return arms, models


def _arm_summary(cal, r, hists, confs, counts, nll, taus, n_bins):
    tp, fp, fn, weed, clean = counts.T
    N = weed[0] + clean[0]
    over, under = D.rates(tp, fp, fn, weed, clean)
    iou = iou_per_class(np.stack(confs).sum(0))
    return {
        "calibrator": describe(cal) if cal else "none",
        "prevalence": float(weed[0] / N),
        "n_regions": int(len(r["area"])),
        "nll": float(sum(x[2] for x in nll) / sum(x[3] for x in nll)),
        "ece_region_equal_mass": CE.ece_equal_mass(r["mean_p"], r["true_frac"], n_bins=n_bins),
        "ece_region_uniform": CE.ece_uniform(r["mean_p"], r["true_frac"], n_bins=n_bins),
        "ece_region_area_weighted": CE.ece_equal_mass(r["mean_p"], r["true_frac"], r["area"], n_bins=n_bins),
        "ece_pixel_equal_mass": CE.ece_from_histogram(np.stack(hists).sum(0), n_bins=n_bins),
        "miou": float(np.nanmean(iou)),
        "iou_weed": float(iou[WEED_ID]),
        "per_tau": {f"{t:.2f}": {"over": float(over[k]), "under": float(under[k]),
                                 "net_benefit": float(D.net_benefit(tp[k], fp[k], N, t))}
                    for k, t in enumerate(taus)},
    }

"""
`main.py run --function few_shot_recalibration`: how many target images buy calibration back.

A model is deployed on a target dataset. Its calibrator is refitted on k images drawn from the
target's calibration split, for k in `ks`, `repeats` times, and every refitted calibrator is scored
on the target's test split. Draws are nested within a repeat (the first k images of one random
permutation of the pool), so along k a repeat only ever adds data.

References, scored on the same test split, so the curve has both ends visible:
    k = 0      the model uncalibrated, and with each `deployed` calibrator (fitted on the source)
    k = all    every method fitted on the whole calibration pool (the oracle)

Dirichlet calibration chooses its ODIR strength by cross-validation over the k images, with
min(5, k) folds; it is skipped at k = 1, where no fold split exists.

Config:
    seed: 0
    device: cpu
    model:       {name: segformer, params: {checkpoint: ...}}
    deployed:    [{name: TS_source, calibrator: {name: fitted, params: {run: ..., method: temperature}}}, ...]
    pool:        {name: phenobench, params: {split: train, scale: 0.1, holdout: {..., keep: holdout}}}
    test:        {name: phenobench, params: {split: val, scale: 0.1}}
    superpixels: {region_m2: 0.12847, compactness: 10.0, sigma: 1.0}
    taus:        [...]
    few_shot:    {ks: [1, 5, 10, 25, 50], repeats: 10, methods: [bias, temperature, matrix, dirichlet]}

Writes: params.yaml, log.log, results.csv (one row per scored calibrator: kind, k, repeat, method,
NLL, offset, pixel and region ECE, net benefit and over/under-spraying at every tau), summary.yaml.
"""
from __future__ import annotations

import time

import numpy as np

import calweed.components  # noqa: F401  (registers datasets, models, calibrators)
from calweed.calibration import ALL_METHODS, describe
from calweed.evaluation import SplitCache
from calweed.pipelines.common import start_run
from calweed.registry import build
from calweed.utils import tracking


def run_few_shot_recalibration(params, run_name=None, log_params=True, log_on_file=True):
    run = start_run("few_shot_recalibration", params, run_name, log_params, log_on_file)
    log = run.log
    taus = [float(t) for t in params["taus"]]
    n_bins = int((params.get("ece") or {}).get("n_bins", 10))
    fs = params["few_shot"]
    ks, repeats = [int(k) for k in fs["ks"]], int(fs.get("repeats", 10))
    methods = list(fs.get("methods", ALL_METHODS))

    model = build("model", params["model"], device=run.device)
    t0 = time.time()
    test = SplitCache(model, build("dataset", params["test"]), run.device, params.get("superpixels", {}) or {})
    log.info(f"test split: {test.n} images cached in {time.time() - t0:.0f}s")
    pool = SplitCache(model, build("dataset", params["pool"]), run.device)
    log.info(f"calibration pool: {pool.n} images; ks={ks}, {repeats} repeats, methods {methods}")
    assert max(ks) <= pool.n, f"k={max(ks)} exceeds the pool of {pool.n} images"

    rows = []

    def record(kind, k, rep, method, cal):
        row = {"kind": kind, "k": k, "repeat": rep, "method": method,
               "calibrator": describe(cal) if cal is not None else "none", **test.score(cal, taus, n_bins)}
        rows.append(row)
        return row

    # references: uncalibrated, deployed source calibrators, oracle on the whole pool
    record("uncalibrated", 0, 0, "none", None)
    for dep in params.get("deployed", []) or []:
        record("deployed", 0, 0, dep["name"], build("calibrator", dep["calibrator"]))
    for m in methods:
        r = record("oracle", pool.n, 0, m, pool.fit(list(range(pool.n)), m, run.seed))
        log.info(f"oracle {m:11s} ECE_region {r['ece_region']:.4f} offset {r['offset']:+.4f}")

    rng = np.random.default_rng(run.seed)
    for rep in range(repeats):
        order = rng.permutation(pool.n)
        for k in ks:
            for m in methods:
                if m == "dirichlet" and k < 2:
                    continue
                record("few_shot", k, rep, m, pool.fit(order[:k].tolist(), m, run.seed))
        log.info(f"repeat {rep + 1}/{repeats} done ({time.time() - t0:.0f}s)")

    run.write_records("results.csv", rows)
    summary = run.write_summary({"n_test": test.n, "n_pool": pool.n, "ks": ks, "repeats": repeats,
                                 "methods": methods, **_summarise(rows, ks, methods)})
    cols = list(rows[0])
    tracking.table(run.wandb, "few_shot", cols, [[r[c] for c in cols] for r in rows])
    tracking.finish(run.wandb, {f"{k}/ece_region_mean": v["ece_region_mean"] for k, v in summary["few_shot"].items()})
    log.info(f"done in {time.time() - t0:.0f}s: {run.dir}")
    return summary


def _summarise(rows, ks, methods):
    references = {f"{r['kind']}/{r['method']}": {"ece_region": r["ece_region"], "offset": r["offset"], "nll": r["nll"]}
                  for r in rows if r["kind"] != "few_shot"}
    few_shot = {}
    for k in ks:
        for m in methods:
            e = np.array([r["ece_region"] for r in rows if r["kind"] == "few_shot" and r["k"] == k and r["method"] == m])
            if len(e):
                few_shot[f"k={k}/{m}"] = {"ece_region_mean": float(e.mean()),
                                          "ece_region_min": float(e.min()), "ece_region_max": float(e.max())}
    return {"references": references, "few_shot": few_shot}

"""
`main.py run --function label_budget`: k labelled images, spent two ways.

An operator has a weed map and k labelled images of the field. Either
  calibrate   fit a calibrator on the k images, then spray at the cost ratio (t = c) for every c;
  tune        keep the map uncalibrated and, for each cost ratio c separately, pick the grid
              threshold that maximises net benefit on the k images (generous to tuning: one
              threshold per cost, chosen with the same images). With few images several thresholds
              tie; every rule of `decision.TIE_RULES` is recorded, one row each (column `tie`).
Both are scored on the test split. Draws: `repeats` random permutations of the label pool; within a
repeat the k images are the first k of the permutation (nested). References on the same test split:
uncalibrated at t = c; uncalibrated with the threshold tuned on the test labels (oracle tuning);
each calibrator fitted on the whole pool.

Config:
    seed, device, model
    pool:        dataset block (the calibration split)
    test:        dataset block
    superpixels: {region_m2: ..., compactness, sigma}
    taus:        decision-threshold grid (also the candidate set for tuning)
    costs:       [0.02, 0.05, 0.10]       (each must be in taus)
    budget:      {ks: [1, 2, 5, 10, 25], repeats: 10, methods: [temperature, matrix]}

Writes: params.yaml, log.log, results.csv (kind, k, repeat, method, tie, cost, threshold, net_benefit,
net_benefit_rel = NB / test prevalence; `tie` is empty except for kind = tune), summary.yaml (medians
of the tuned threshold under the default tie rule). Read results.csv with
`calweed.analysis.load_label_budget`, which keeps the tuned rows of one tie rule.
"""
from __future__ import annotations

import time

import numpy as np

import calweed.components  # noqa: F401  (registers datasets, models, calibrators)
from calweed.evaluation import SplitCache
from calweed.pipelines.common import start_run
from calweed.registry import build
from calweed.spraying import decision as D
from calweed.utils import tracking


def run_label_budget(params, run_name=None, log_params=True, log_on_file=True):
    run = start_run("label_budget", params, run_name, log_params, log_on_file)
    log = run.log
    sp = params.get("superpixels", {}) or {}
    taus = [float(t) for t in params["taus"]]
    costs = [float(c) for c in params["costs"]]
    assert all(c in taus for c in costs), "every cost ratio must be on the threshold grid"
    cfg = params["budget"]
    ks, repeats = [int(k) for k in cfg["ks"]], int(cfg.get("repeats", 10))
    methods = list(cfg.get("methods", ["temperature", "matrix"]))

    model = build("model", params["model"], device=run.device)
    t0 = time.time()
    test = SplitCache(model, build("dataset", params["test"]), run.device, sp)
    pool = SplitCache(model, build("dataset", params["pool"]), run.device, sp)
    log.info(f"test {test.n} images, pool {pool.n} images cached in {time.time() - t0:.0f}s")
    ks = [k for k in ks if k <= pool.n]

    test_raw = test.counts(None, taus).sum(0)            # [T, 5]
    pool_raw = pool.counts(None, taus)                    # [n_pool, T, 5]
    N = test_raw[0, 3] + test_raw[0, 4]
    prev = test_raw[0, 3] / N

    def nb_test(counts, t, c):
        k = taus.index(t)
        return float(D.net_benefit(counts[k, 0], counts[k, 1], N, c))

    rows = []

    def record(kind, k, rep, method, c, t, nb, tie=""):
        rows.append({"kind": kind, "k": k, "repeat": rep, "method": method, "tie": tie, "cost": c,
                     "threshold": t, "net_benefit": nb, "net_benefit_rel": nb / prev})

    for c in costs:
        record("uncalibrated", 0, 0, "none", c, c, nb_test(test_raw, c, c))
        t_or = D.tune_threshold(test_raw[:, 0], test_raw[:, 1], N, taus, c)
        record("tuned_on_test", test.n, 0, "none", c, t_or, nb_test(test_raw, t_or, c))
    for m in methods:
        counts = test.counts(pool.fit(list(range(pool.n)), m, run.seed), taus).sum(0)
        for c in costs:
            record("calibrate_pool", pool.n, 0, m, c, c, nb_test(counts, c, c))

    rng = np.random.default_rng(run.seed)
    for rep in range(repeats):
        order = rng.permutation(pool.n)
        for k in ks:
            sel = order[:k]
            pc = pool_raw[sel].sum(0)
            for c in costs:
                for tie in D.TIE_RULES:
                    t = D.tune_threshold(pc[:, 0], pc[:, 1], pc[0, 3] + pc[0, 4], taus, c, tie)
                    record("tune", k, rep, "none", c, t, nb_test(test_raw, t, c), tie)
            for m in methods:
                counts = test.counts(pool.fit(sel.tolist(), m, run.seed), taus).sum(0)
                for c in costs:
                    record("calibrate", k, rep, m, c, c, nb_test(counts, c, c))
        log.info(f"repeat {rep + 1}/{repeats} done ({time.time() - t0:.0f}s)")

    run.write_records("results.csv", rows)
    median = {f"{kind}/{m}/k={k}/c={c:.2f}": float(np.median([r["net_benefit_rel"] for r in rows if
                                                              r["kind"] == kind and r["method"] == m and r["k"] == k and r["cost"] == c
                                                              and r["tie"] in ("", D.TIE_RULES[0])]))
              for kind, m in [("tune", "none")] + [("calibrate", m) for m in methods] for k in ks for c in costs}
    summary = run.write_summary({"n_test": test.n, "n_pool": pool.n, "prevalence": float(prev), "ks": ks,
                                 "repeats": repeats, "methods": methods, "costs": costs, "median_rel_nb": median})
    cols = list(rows[0])
    tracking.table(run.wandb, "label_budget", cols, [[r[c] for c in cols] for r in rows])
    tracking.finish(run.wandb, summary["median_rel_nb"])
    log.info(f"done in {time.time() - t0:.0f}s: {run.dir}")
    return summary

"""
`main.py run --function fit_calibrators`: fit post-hoc calibrators for one checkpoint.

Config:
    seed: 0
    device: cpu
    model:       {name: segformer, params: {checkpoint: weights/segformer.pth}}
    dataset:     {name: weedmap, params: {fields: ["001"]}}       # the calibration split
    calibration: {methods: [temperature, matrix, dirichlet], cv_folds: 5, cv_pixels_per_patch: 32768,
                  max_pixels_per_image: null}   # e.g. 65536: a uniform random subsample of each
                                                # image's pixels, to bound memory on 1024^2 images

Writes into the run directory:
    params.yaml, log.log
    calibrators/<method>.pt     {method, params, odir_lambda, provenance}; a config loads it with
                                calibrator: {name: fitted, params: {run: <this dir>, method: <method>}}
    summary.yaml                NLL on the calibration split before/after, parameters, ODIR CV
"""
from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import torch

import calweed.components  # noqa: F401  (registers datasets, models, calibrators)
from calweed.calibration import METHODS, describe, fit_calibrator
from calweed.data.common import WEED_ID
from calweed.models import predict_logits
from calweed.pipelines.common import start_run
from calweed.registry import build
from calweed.utils import tracking
from calweed.utils.io import code_version, ensure_dir, to_builtin


def run_fit_calibrators(params, run_name=None, log_params=True, log_on_file=True):
    run = start_run("fit_calibrators", params, run_name, log_params, log_on_file, job_type="calibrate")
    log = run.log
    cfg = params.get("calibration", {}) or {}
    methods = cfg.get("methods", list(METHODS))
    methods = [methods] if isinstance(methods, str) else list(methods)

    model = build("model", params["model"], device=run.device)
    data = build("dataset", params["dataset"])
    log.info(f"collecting eval-mode logits on {len(data)} images ({params['dataset']})")
    t0 = time.time()
    z, y, pid = _collect_pixels(model, data, run.device, cfg.get("max_pixels_per_image"), run.seed)
    counts = torch.bincount(y, minlength=3).tolist()
    log.info(f"{len(y):,} pixels in {time.time() - t0:.0f}s; class counts {counts} "
             f"(weed share {counts[WEED_ID] / len(y):.4%})")

    ensure_dir(run.path("calibrators"))
    provenance = {"model": params["model"], "dataset": params["dataset"], "n_images": len(data),
                  "n_pixels": int(len(y)), "code_version": code_version(), "seed": run.seed,
                  "date": datetime.now().isoformat(timespec="seconds")}
    fits = {}
    for method in methods:
        t0 = time.time()
        rep = fit_calibrator(z, y, pid, method, n_folds=int(cfg.get("cv_folds", 5)), seed=run.seed,
                             cv_pixels_per_patch=int(cfg.get("cv_pixels_per_patch", 32768)))
        cal = {"method": method, "params": rep.params}
        torch.save({**cal, "odir_lambda": rep.odir_lambda, "provenance": provenance},
                   run.path("calibrators", f"{method}.pt"))
        fits[method] = {"nll_before": rep.nll_before, "nll_after": rep.nll_after,
                        "params": to_builtin(rep.params), "odir_lambda": rep.odir_lambda,
                        "cv_nll": {str(k): v for k, v in rep.cv_nll.items()},
                        "seconds": round(time.time() - t0, 1)}
        log.info(f"{method:11s} NLL {rep.nll_before:.5f} -> {rep.nll_after:.5f}  {describe(cal)}"
                 + (f"  ODIR lambda={rep.odir_lambda}" if rep.odir_lambda is not None else "")
                 + f"  ({time.time() - t0:.0f}s)")

    summary = run.write_summary({**provenance, "class_counts": counts, "fits": fits})
    tracking.log_fit_summary(run.wandb, summary)
    log.info(f"done: {run.dir}")
    return fits


def _collect_pixels(model, data, device, cap, seed):
    """Eval-mode logits [N, C], labels [N] and image index [N] of every pixel of `data`; with `cap`,
    a uniform random subsample of at most `cap` pixels per image."""
    rng = np.random.default_rng(seed)
    zs, ys, pid = [], [], []
    for i, item in enumerate(data):
        z = predict_logits(model, item["rgb"], device)             # [C, H, W]
        z = z.reshape(z.shape[0], -1).T
        y = torch.from_numpy(item["target"].reshape(-1))
        if cap and len(y) > int(cap):
            keep = torch.from_numpy(np.sort(rng.choice(len(y), size=int(cap), replace=False)))
            z, y = z[keep], y[keep]
        zs.append(z.contiguous())
        ys.append(y)
        pid.append(np.full(len(y), i, dtype=np.int32))
    return torch.cat(zs), torch.cat(ys).long(), np.concatenate(pid)

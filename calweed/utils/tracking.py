"""
Weights & Biases logging for every run (training, calibration and evaluation alike).

A config enables it with a `wandb` block:
    wandb: {project: calibratedweedmapping, entity: pasqualedem, mode: online, tags: [...]}
Without the block (smoke tests, quick checks) nothing is logged. The run's directory stays the
record of truth: W&B gets the resolved config, the per-epoch history and the headline numbers,
and the W&B URL is written back into the run directory.
"""
from __future__ import annotations

import os


def start(params: dict, run_name: str, job_type: str):
    cfg = params.get("wandb")
    if not cfg or cfg.get("mode", "online") == "disabled":
        return None
    import wandb
    parts = os.path.normpath(run_name).split(os.sep)
    # grid runs live at out/<function>/<grid>_<timestamp>/run_N: group by grid
    group = parts[-2] if len(parts) >= 2 and parts[-1].startswith("run_") else None
    run = wandb.init(project=cfg.get("project", "calibratedweedmapping"), entity=cfg.get("entity"),
                     mode=cfg.get("mode", "online"), job_type=job_type, group=group,
                     name="/".join(parts[-2:]) if group else parts[-1],
                     tags=list(cfg.get("tags", []) or []), dir=run_name,
                     config={k: v for k, v in params.items() if k != "wandb"})
    with open(os.path.join(run_name, "wandb_url.txt"), "w") as f:
        f.write((run.url or "offline") + "\n")
    return run


def log(run, data: dict, step: int | None = None):
    if run is not None:
        run.log(data, step=step)


def table(run, key: str, columns, rows):
    if run is not None:
        import wandb
        run.log({key: wandb.Table(columns=list(columns), data=[list(r) for r in rows])})


def finish(run, summary: dict | None = None):
    if run is None:
        return
    if summary:
        for k, v in summary.items():
            run.summary[k] = v
    run.finish()


# ------------------------------------------------ summaries, shared by live runs and backfill ----
def log_fit_summary(run, summary: dict):
    """fit_calibrators: per method, calibration-split NLL before/after and ODIR strength."""
    rows = [(m, f["nll_before"], f["nll_after"], f.get("odir_lambda")) for m, f in summary["fits"].items()]
    table(run, "calibrators", ["method", "nll_before", "nll_after", "odir_lambda"], rows)
    finish(run, {f"{m}/nll_after": f["nll_after"] for m, f in summary["fits"].items()}
           | {"nll_before": rows[0][1], "n_pixels": summary.get("n_pixels")})


def log_benchmark_summary(run, summary: dict):
    """superpixel_benchmark: per arm, pooled calibration numbers, and per arm and tau the decisions."""
    metrics = ("nll", "ece_pixel_equal_mass", "ece_region_equal_mass", "ece_region_area_weighted",
               "ece_region_uniform", "miou", "iou_weed")
    arms = summary["arms"]
    table(run, "calibration", ["arm", "calibrator", *metrics],
          [(a, s["calibrator"], *(s.get(m) for m in metrics)) for a, s in arms.items()])
    table(run, "decisions", ["arm", "tau", "net_benefit", "over", "under"],
          [(a, float(t), d["net_benefit"], d["over"], d["under"])
           for a, s in arms.items() for t, d in s["per_tau"].items()])
    finish(run, {f"{a}/{m}": s[m] for a, s in arms.items() for m in metrics if m in s}
           | {"prevalence": next(iter(arms.values()))["prevalence"], "n_images": summary.get("n_images")})

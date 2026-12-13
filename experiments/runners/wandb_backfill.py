"""Log finished run directories to W&B after the fact (runs made before W&B was enabled).

    python experiments/runners/wandb_backfill.py out/fit_calibrators/<grid> out/superpixel_benchmark/<grid>

Reads each run_N/ (params.yaml, summary.yaml) and logs it exactly as a live run would, through
calweed.utils.tracking. No logic here.
"""
import argparse
import glob
import os

from calweed.utils import tracking
from calweed.utils.io import load_yaml

JOB = {"fit_calibrators": ("calibrate", tracking.log_fit_summary),
       "superpixel_benchmark": ("test", tracking.log_benchmark_summary)}

ap = argparse.ArgumentParser()
ap.add_argument("grids", nargs="+", help="grid directories under out/<function>/")
ap.add_argument("--project", default="calibratedweedmapping")
ap.add_argument("--entity", default="pasqualedem")
args = ap.parse_args()

for grid in args.grids:
    function = os.path.basename(os.path.dirname(os.path.normpath(grid)))
    job_type, log_summary = JOB[function]
    for run_dir in sorted(glob.glob(os.path.join(grid, "run_*/"))):
        if os.path.exists(os.path.join(run_dir, "wandb_url.txt")):
            print(f"skip (already logged): {run_dir}")
            continue
        params = load_yaml(os.path.join(run_dir, "params.yaml"))
        params["wandb"] = {"project": args.project, "entity": args.entity, "mode": "online", "tags": ["backfill"]}
        log_summary(tracking.start(params, os.path.normpath(run_dir), job_type),
                    load_yaml(os.path.join(run_dir, "summary.yaml")))
        print(f"logged: {run_dir}")

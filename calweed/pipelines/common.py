"""What every pipeline does around its own work: the run directory, logger, seed, device, W&B run,
and writing results."""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch

from calweed.device import select_device
from calweed.utils import tracking
from calweed.utils.io import code_version, ensure_dir, to_builtin, write_yaml
from calweed.utils.logger import get_logger


@dataclass
class Run:
    """A started run: its directory, logger, seed, device and W&B run (None unless configured)."""
    dir: str
    log: object
    seed: int
    device: str
    wandb: object = None

    def path(self, *parts) -> str:
        return os.path.join(self.dir, *parts)

    def write_csv(self, name: str, header, rows):
        """Rows as tuples under `header`."""
        with open(self.path(name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def write_records(self, name: str, records: list[dict]):
        """Rows as dicts; the columns are the keys of the first one."""
        with open(self.path(name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)

    def write_summary(self, summary: dict) -> dict:
        """summary.yaml, stamped with the code version and seed. Written last: marks a finished run."""
        summary = to_builtin({"code_version": code_version(), "seed": self.seed, **summary})
        write_yaml(summary, self.path("summary.yaml"))
        return summary


def start_run(function: str, params: dict, run_name: str | None, log_params: bool = True,
              log_on_file: bool = True, job_type: str = "test", default_device: str = "cpu") -> Run:
    """Create the run directory (default out/<function>/<timestamp>), save params.yaml, open the
    logger and the W&B run (only if the config has a `wandb` block), seed torch and numpy, and pick
    the device (calweed.device refuses denied GPUs)."""
    run_name = run_name or os.path.join("out", function, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    ensure_dir(run_name)
    log = get_logger(function, os.path.join(run_name, "log.log") if log_on_file else None)
    if log_params:
        write_yaml(params, os.path.join(run_name, "params.yaml"))
    seed = int(params.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = select_device(params.get("device", default_device), log)
    return Run(dir=run_name, log=log, seed=seed, device=device, wandb=tracking.start(params, run_name, job_type))

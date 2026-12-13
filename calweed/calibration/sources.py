"""Where a calibrator comes from, by name in the YAML configs. Each source returns the calibrator
dict consumed by `apply_calibrator`, or None for raw logits:

    calibrator: {name: none}
    calibrator: {name: fitted, params: {run: out/fit_calibrators/<grid>/run_0, method: temperature}}
    calibrator: {name: legacy, params: {file: weights/segformer_calibrated_n30_temperature_scaling.pkl}}
"""
from __future__ import annotations

import os
import pickle

import torch

from calweed.paths import resolve
from calweed.registry import register


@register("calibrator", "none")
def no_calibration():
    return None


@register("calibrator", "fitted")
def fitted(run, method):
    """A calibrator written by `main.py run --function fit_calibrators` into <run>/calibrators/."""
    obj = torch.load(os.path.join(resolve(run), "calibrators", f"{method}.pt"), map_location="cpu")
    return {"method": obj["method"], "params": obj["params"]}


@register("calibrator", "legacy")
def legacy_file(file):
    """A workshop-era pickle from weights/ (fitted by the archived `calibrate` command)."""
    with open(resolve(file), "rb") as f:
        return from_legacy_pickle(pickle.load(f))


def from_legacy_pickle(obj) -> dict:
    """Convert a workshop-era .pkl (a list of nn.Parameter) into the calibrator dict format."""
    if isinstance(obj, (list, tuple)) and len(obj) == 1:
        return {"method": "temperature", "params": {"T": torch.as_tensor(obj[0]).detach().float().reshape(1)}}
    if isinstance(obj, (list, tuple)) and len(obj) == 2:
        P, b = (torch.as_tensor(t).detach().float() for t in obj)
        # the workshop's matrix scaling computes P @ Z + b with b of shape [C, 1]
        return {"method": "matrix", "params": {"W": P, "b": b.reshape(-1)}}
    raise ValueError("unsupported legacy calibration format")

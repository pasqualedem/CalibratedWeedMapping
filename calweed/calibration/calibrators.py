"""
Post-hoc calibrators fitted on cached logits.

All calibrators share one fitting procedure, so that differences between them are
differences between the maps and not between the fits:

* logits are computed ONCE with the network in eval mode (the workshop code, `finetune_model` in experiments/archive,
  fitted under `model.train()`, i.e. with stochastic depth and classifier dropout active,
  so the calibrator was tuned to noisier logits than it is later applied to);
* logits are upsampled to label resolution before calibration, which is also where the
  calibrator is applied at inference (for temperature and matrix scaling the order does
  not matter, since bilinear interpolation commutes with affine maps; for Dirichlet
  calibration it does, because the map acts on log-probabilities);
* the objective is the mean pixel negative log-likelihood, minimised with L-BFGS from the
  identity map (temperature 1, identity matrix, zero bias).

Calibrators (a calibrator is the dict {"method": name, "params": {...}}):
  temperature  z -> z / T                                   1 parameter
  bias         z -> z + b                                   C parameters: the correction for a change
               in class frequencies (label shift), which moves every class's log-odds by a constant
  matrix       z -> W z + b                                 C^2 + C parameters
  dirichlet    z -> W log softmax(z) + b                    C^2 + C parameters, with the
               ODIR penalty of Kull et al. (NeurIPS 2019) on the off-diagonal entries of
               W and on b; its strength is chosen by K-fold cross-validation over patches.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("temperature", "matrix", "dirichlet")
ALL_METHODS = ("bias",) + METHODS
ODIR_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def apply_calibrator(logits: torch.Tensor, cal: dict) -> torch.Tensor:
    """Apply a fitted calibrator to logits of shape [B, C, H, W] (or [N, C])."""
    method, p = cal["method"], cal["params"]
    if method == "temperature":
        return logits / p["T"]
    if method == "bias":
        shape = (1, -1, 1, 1) if logits.dim() == 4 else (1, -1)
        return logits + p["b"].reshape(shape)
    channels_last = logits.movedim(1, -1) if logits.dim() == 4 else logits
    if method == "matrix":
        out = channels_last @ p["W"].T + p["b"]
    elif method == "dirichlet":
        out = F.log_softmax(channels_last, dim=-1) @ p["W"].T + p["b"]
    else:
        raise ValueError(f"unknown calibrator {method!r}")
    return out.movedim(-1, 1) if logits.dim() == 4 else out


def _odir(W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    C = W.shape[0]
    off = W - torch.diag(torch.diag(W))
    return (off.pow(2).sum() / (C * (C - 1))) + (b.pow(2).sum() / C)


def _fit_once(z: torch.Tensor, y: torch.Tensor, method: str, lam: float = 0.0,
              max_iter: int = 200) -> dict:
    """Minimise mean NLL (+ lam * ODIR for dirichlet) with L-BFGS. z: [N, C] float64."""
    C = z.shape[1]
    if method == "temperature":
        logT = torch.zeros(1, dtype=z.dtype, requires_grad=True)
        params = [logT]
        fwd = lambda: z / logT.exp()                                         # noqa: E731
    elif method == "bias":
        b = torch.zeros(C, dtype=z.dtype, requires_grad=True)
        params = [b]
        fwd = lambda: z + b                                                  # noqa: E731
    else:
        W = torch.eye(C, dtype=z.dtype, requires_grad=True)
        b = torch.zeros(C, dtype=z.dtype, requires_grad=True)
        params = [W, b]
        x = z if method == "matrix" else F.log_softmax(z, dim=1)
        fwd = lambda: x @ W.T + b                                            # noqa: E731

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(fwd(), y)
        if method == "dirichlet" and lam > 0:
            loss = loss + lam * _odir(W, b)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        if method == "temperature":
            return {"T": logT.exp().detach().float()}
        if method == "bias":
            return {"b": (b - b.mean()).detach().float()}     # softmax-invariant: centre it
        return {"W": W.detach().float(), "b": b.detach().float()}


def _nll(z: torch.Tensor, y: torch.Tensor, cal: dict) -> float:
    with torch.no_grad():
        return float(F.cross_entropy(apply_calibrator(z.float(), cal), y))


@dataclass
class FitReport:
    method: str
    params: dict
    nll_before: float
    nll_after: float
    n_pixels: int
    n_patches: int
    odir_lambda: float | None = None
    cv_nll: dict = field(default_factory=dict)


def fit_calibrator(z: torch.Tensor, y: torch.Tensor, patch_id: np.ndarray, method: str,
                   n_folds: int = 5, seed: int = 0, cv_pixels_per_patch: int = 32768) -> FitReport:
    """
    z: [N, C] logits (any float dtype), y: [N] labels, patch_id: [N] patch index of each pixel
    (used to build cross-validation folds, so pixels of one patch never sit on both sides).
    """
    if method not in ALL_METHODS:
        raise ValueError(f"unknown calibrator {method!r}; choose from {ALL_METHODS}")
    z64 = z.double()
    lam, cv = None, {}
    if method == "dirichlet":
        patches = np.unique(patch_id)
        rng = np.random.default_rng(seed)
        fold_of_patch = dict(zip(rng.permutation(patches), np.arange(len(patches)) % n_folds))
        fold = np.vectorize(fold_of_patch.get)(patch_id)
        # The lambda search runs on a fixed random subsample of each patch (cv_pixels_per_patch
        # pixels): 6 candidates x 5 folds on every pixel would cost 30 full fits for 12
        # parameters. The final fit uses every pixel.
        keep = np.zeros(len(patch_id), dtype=bool)
        for p in patches:
            idx = np.flatnonzero(patch_id == p)
            keep[rng.choice(idx, size=min(cv_pixels_per_patch, len(idx)), replace=False)] = True
        for cand in ODIR_GRID:
            losses = []
            for k in range(n_folds):
                tr = torch.from_numpy(keep & (fold != k))
                te = torch.from_numpy(keep & (fold == k))
                params = _fit_once(z64[tr], y[tr], method, cand)
                losses.append(_nll(z[te], y[te], {"method": method, "params": params}))
            cv[cand] = float(np.mean(losses))
        lam = min(cv, key=cv.get)
    params = _fit_once(z64, y, method, lam or 0.0)
    cal = {"method": method, "params": params}
    identity = {"method": "temperature", "params": {"T": torch.ones(1)}}
    return FitReport(method=method, params=params,
                     nll_before=_nll(z, y, identity), nll_after=_nll(z, y, cal),
                     n_pixels=int(len(y)), n_patches=int(len(np.unique(patch_id))),
                     odir_lambda=lam, cv_nll=cv)


def describe(cal: dict) -> str:
    p = cal["params"]
    if cal["method"] == "temperature":
        return f"T={float(p['T']):.4f}"
    if cal["method"] == "bias":
        return f"b={p['b'].numpy().round(3).tolist()}"
    W = p["W"].numpy().round(3).tolist()
    b = p["b"].numpy().round(3).tolist()
    return f"W={W} b={b}"

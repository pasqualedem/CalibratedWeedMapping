"""
`main.py run --function train_segmenter`: train a segmentation model with the workshop recipe.

The recipe is the one the WeedMap checkpoints were trained with: cross-entropy on logits upsampled
to label resolution, AdamW over all weights at lr 6e-5, batch 16, shuffled, a fixed number of epochs
(30), no augmentation, no schedule, no model selection. Keeping it identical makes a new model
comparable with the WeedMap ones. `accumulate` splits a batch over several steps when a shared GPU
lacks memory; it does not change the effective batch.

Config:
    seed: 0
    device: cuda
    model:   {name: segformer, params: {checkpoint: null}}            # pretrained encoder, fresh head;
             # or mobilenetv4 / dinov3: the recipe is the same for every model
    dataset: {name: phenobench, params: {split: train, holdout: {fraction: 0.15, seed: 0, keep: train}, scale: 1.0}}
    monitor: {name: phenobench, params: {split: train, holdout: {fraction: 0.15, seed: 0, keep: holdout}, scale: 1.0}}
    train:   {epochs: 30, batch_size: 16, accumulate: 1, lr: 6.0e-5, num_workers: 4}
    loss:    {name: cross_entropy}       # or {name: focal, gamma: 2.0}: the workshop focal loss
             # (calweed.models.FocalLoss) as the WeedMap focal checkpoints were trained: summed over
             # pixels, gamma an nn.Parameter optimised together with the network

The monitor split is only measured (mIoU and IoU per class, per epoch, for the record); nothing is
selected on it, so it stays usable as the calibration split.

Writes: params.yaml, log.log, history.csv (per epoch: train loss, monitor mIoU / IoU per class),
checkpoint.pth (final weights), summary.yaml.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import calweed.components  # noqa: F401  (registers datasets, models, calibrators)
from calweed.data.common import CLASSES
from calweed.metrics.segmentation import confusion, iou_per_class
from calweed.models import FocalLoss
from calweed.pipelines.common import start_run
from calweed.registry import build
from calweed.utils import tracking


class TorchDataset(Dataset):
    """A calweed dataset as (image tensor [3, H, W] in [0, 1], label tensor [H, W]) pairs."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        x = torch.from_numpy(np.ascontiguousarray(item["rgb"])).permute(2, 0, 1).float().div(255.0)
        return x, torch.from_numpy(item["target"]).long()


def _seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2 ** 32)


@torch.no_grad()
def evaluate(model, loader, device):
    """Confusion matrix [3, 3] of the argmax prediction over `loader`."""
    model.eval()
    cm = np.zeros((len(CLASSES), len(CLASSES)), np.int64)
    for x, y in loader:
        z = model(pixel_values=x.to(device)).logits
        z = F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=False)
        cm += confusion(z.argmax(1).cpu().numpy(), y.numpy(), len(CLASSES))
    model.train()
    return cm


def build_loss(cfg: dict, device):
    """(loss function, extra parameters to optimise): cross-entropy, or the learnable-gamma focal loss."""
    if cfg["name"] == "cross_entropy":
        return (lambda z, y: F.cross_entropy(z, y, ignore_index=255)), []
    if cfg["name"] == "focal":
        focal = FocalLoss(gamma=float(cfg["gamma"]), reduction="sum").to(device)
        return focal, list(focal.parameters())
    raise ValueError(f"unknown loss {cfg['name']!r}")


def run_train_segmenter(params, run_name=None, log_params=True, log_on_file=True):
    run = start_run("train_segmenter", params, run_name, log_params, log_on_file, job_type="train",
                    default_device="cuda")
    log, device = run.log, run.device
    cfg = params.get("train", {}) or {}
    epochs, bs = int(cfg.get("epochs", 30)), int(cfg.get("batch_size", 16))
    acc = int(cfg.get("accumulate", 1))
    assert bs % acc == 0, "batch_size must be divisible by accumulate"
    workers = int(cfg.get("num_workers", 4))

    train_ds = build("dataset", params["dataset"])
    train_dl = DataLoader(TorchDataset(train_ds), batch_size=bs // acc, shuffle=True, num_workers=workers,
                          worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(run.seed))
    mon_dl = None
    if params.get("monitor"):
        mon_ds = build("dataset", params["monitor"])
        mon_dl = DataLoader(TorchDataset(mon_ds), batch_size=bs // acc, shuffle=False, num_workers=workers)
        log.info(f"monitor split: {len(mon_ds)} images (measured only)")
    log.info(f"train split: {len(train_ds)} images; {epochs} epochs, batch {bs} ({acc} accumulation steps)")

    model = build("model", params.get("model", {"name": "segformer"}), device=device)
    model.train()
    loss_cfg = params.get("loss") or {"name": "cross_entropy"}
    loss_fn, loss_params = build_loss(loss_cfg, device)
    groups = [{"params": model.parameters()}] + ([{"params": loss_params}] if loss_params else [])
    opt = torch.optim.AdamW(groups if loss_params else model.parameters(), lr=float(cfg.get("lr", 6e-5)))
    log.info(f"loss {loss_cfg}")

    history, t0 = [], time.time()
    for epoch in range(epochs):
        losses, step = [], 0
        opt.zero_grad()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            z = model(pixel_values=x).logits
            z = F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss_fn(z, y)
            (loss / acc).backward()
            losses.append(float(loss))
            step += 1
            if step % acc == 0:
                opt.step()
                opt.zero_grad()
        if step % acc:
            opt.step()
            opt.zero_grad()
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0, 1)}
        if loss_params:
            row["gamma"] = float(loss_fn.gamma.detach().cpu())
        if mon_dl is not None:
            iou = iou_per_class(evaluate(model, mon_dl, device))
            row.update({"monitor_miou": float(np.nanmean(iou)), **{f"monitor_iou_{c}": float(v) for c, v in zip(CLASSES, iou)}})
        history.append(row)
        tracking.log(run.wandb, row, step=epoch + 1)
        log.info(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    torch.save(model.state_dict(), run.path("checkpoint.pth"))
    run.write_records("history.csv", history)
    run.write_summary({"device": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
                       "n_train": len(train_ds), "epochs": epochs, "final": history[-1],
                       "checkpoint": run.path("checkpoint.pth")})
    tracking.finish(run.wandb, {f"final/{k}": v for k, v in history[-1].items()})
    log.info(f"done in {time.time() - t0:.0f}s: {run.dir}")
    return history[-1]

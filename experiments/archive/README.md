# Archive

Superseded code, kept so that old results stay reproducible. Nothing in `calweed/` imports from here;
do not build on it.

## `workshop/`: the ECAI 2025 workshop paper and the first thesis on this topic

The code behind the workshop paper (training, calibration and evaluation of the WeedMap checkpoints
in `weights/`) and the follow-up thesis code (superpixel recommendations, decision-curve analysis).
It is self-contained: `legacy/` is the old `calweed` package, and the scripts import from it. Run
it from the repository root, where its relative paths (`weights/`, `RoWeeder/dataset/`) resolve:

```bash
uv sync --extra archive
uv run python experiments/archive/workshop/main.py --help      # train / calibrate / evaluate / ...
uv run python experiments/archive/workshop/main.py evaluate --checkpoint weights/segformer.pth
```

What replaced it:

| workshop | now |
|---|---|
| `legacy/train.py` (training loop, `FocalLoss`) | `calweed/pipelines/train.py`, `calweed/models/losses.py` (same recipe; `tests/test_archive.py` checks the loss) |
| `legacy/calibrate.py` (calibrators fitted by gradient descent in train mode) | `calweed/calibration/` (L-BFGS on eval-mode logits); old pickles load through the `legacy` calibrator source |
| `legacy/metrics.py`, `legacy/calibration_metrics.py` | `calweed/metrics/calibration_error.py` |
| `legacy/superpixel.py`, `legacy/recommendation.py`, `recCide.py` | `calweed/spraying/` (merging spray zones changes no decision: `tests/test_archive.py`) |
| `main.py`, `script.sh` | `main.py` at the root, with YAML configs |

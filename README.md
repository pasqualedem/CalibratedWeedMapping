# Calibrated Weed Mapping

A weed map from a drone tells a sprayer where to treat. If its probabilities are **calibrated**, the
sprayer can treat every patch whose weed probability exceeds the **cost ratio** (cost of spraying /
cost of a missed weed), with no labelled data to tune the threshold. This repository measures
whether that holds: how miscalibrated segmentation networks are, how much net benefit a sprayer
loses because of it, and how much post-hoc calibration gives back, at the scale of the patches a
sprayer actually treats.

The first version was published at the Green-Aware AI workshop at ECAI 2025 (citation below); the
journal extension is in preparation. `docs/method.md` explains what is measured.

## Setup

```bash
uv sync                          # + `--extra archive` to run the archived workshop code
uv run pytest                    # CPU, ~15 s; the dataset tests skip without data/
```

**Data** (under `data/`, gitignored; symlinks are fine):

| path | what |
|---|---|
| `data/WeedMap` | WeedMap RedEdge orthomosaics cut into 512×512 patches, `<field>/{RGB,groundtruth}/*.png` (`experiments/runners/download_weedmap.sh` downloads them) |
| `data/PhenoBench` | PhenoBench, with `train/` and `val/` |
| `data/WeedsGalore` | WeedsGalore extracted, with `2023-*/` and `splits/` |

**Weights and outputs** (gitignored; `calweed/paths.py` is the only place that knows these paths):

| path | what |
|---|---|
| `weights/` | the workshop's WeedMap checkpoints (`segformer.pth`, `segformer_focal_gamma{1.0,2.0}.pth`) and calibrator pickles; ask Pasquale |
| `out/` | every run; make it a symlink to a disk with space: `ln -s /path/with/space out` |

## Start here

| I want to | read | run |
|---|---|---|
| understand the measurements | `docs/method.md` | |
| reproduce a result | `docs/experiments.md` | `uv run python main.py grid --function <name> --config configs/...` |
| add a dataset, model, loss, calibrator or spraying unit | `docs/extending.md` | `uv run pytest` |
| analyse finished runs | `calweed/analysis/benchmark_run.py`, `label_budget.py` | `BenchmarkRun("out/superpixel_benchmark/<grid>/run_0")`, `load_label_budget("out/label_budget/<grid>/run_0")` |

## `main.py`

```bash
uv run python main.py run  --function <name> --config <yaml> [--run_name <dir>]   # one run
uv run python main.py grid --function <name> --config <yaml>                      # every combination
```

| function | does |
|---|---|
| `train_segmenter` | train a segmentation model (SegFormer-B0, MobileNetV4, DINOv3) with the workshop recipe (cross-entropy or focal loss) |
| `fit_calibrators` | fit temperature, bias, matrix and Dirichlet calibrators for one checkpoint |
| `superpixel_benchmark` | score model + calibrator arms on a test split: pixel and region calibration, decisions at every threshold, accuracy |
| `label_budget` | k labelled images spent on calibrating vs on tuning the threshold |
| `few_shot_recalibration` | how many target images a calibrator needs after a change of dataset |

A run writes `out/<function>/<timestamp>/` (or `<grid>_<timestamp>/run_N/`) with its `params.yaml`,
`log.log`, raw measurements, and `summary.yaml` written last. For `grid`, every list leaf of the
YAML is swept; wrap a list in another list to pass it whole (`taus: [[0.01, 0.02]]`).

## Components

Built by name from YAML through a registry; anything outside the repo can be named by import path.

| namespace | registered |
|---|---|
| `dataset` | `weedmap`, `phenobench`, `weedsgalore` |
| `model` | `segformer` (SegFormer-B0), `mobilenetv4` (MobileNetV4-Conv-S), `dinov3` (DINOv3 ViT-B/16); the last two share SegFormer's all-MLP head |
| `calibrator` | `none`, `fitted` (from a `fit_calibrators` run), `legacy` (a workshop pickle) |

## Repository layout

```
main.py            CLI: run / grid
calweed/           the library: everything that computes a number lives here, with a test
  data/            datasets, one item format for all
  models/          segmentation networks, training losses
  calibration/     calibrators: fit, apply, load
  spraying/        regions a sprayer treats; the decision rule, net benefit, regret
  metrics/         calibration error, segmentation accuracy, bootstrap
  evaluation.py    one image (or a cached split) under one calibrator -> everything recorded
  analysis/        finished runs read back for the reports
  pipelines/       the functions main.py runs
  utils/           grid expansion, logging, W&B, YAML
configs/           YAML for main.py, one folder per function
experiments/       scripts on top of the library: runners/, archive/ (the workshop code)
docs/              method, experiments, how to extend
tests/             pytest
```

**Two lanes, one rule.** Work that produces a reusable artifact (a trained model, fitted
calibrators, a benchmark run) goes through `main.py` with a YAML config, so it can be swept and
reproduced from the config saved beside its output. One-off analysis on top of those artifacts is a
plain script. **A script contains no reusable logic**: every function that computes a number lives in
`calweed/` and has a test.

## Things that bite

- **Pick GPUs by UUID**, not index: torch orders cards differently from `nvidia-smi` unless
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`. GPUs listed in `~/.config/calweed/denied_gpus` (or
  `CALWEED_DENY_GPUS`) are refused.
- **Set `OMP_NUM_THREADS`** (e.g. 4) on shared machines: CPU runs otherwise take every core.
- **Calibrate after upsampling.** Calibrators are fitted on logits upsampled to label resolution and
  must be applied there (it matters for Dirichlet calibration); `calweed.evaluation` does it.
- **PhenoBench is resampled** to ~1 cm/px (`scale: 0.1`) to match WeedMap; its items then carry
  `weed_frac`, the exact weed fraction of each pixel, which region statistics use.
- **The WeedMap checkpoints are the workshop's** (`weights/`); their calibrator pickles load through
  the `legacy` source. New calibrators are fitted with `fit_calibrators`.

## Citation

```bibtex
@inproceedings{demarinis2025calibrated,
  title={Calibrated Weed Mapping},
  author={De Marinis, Pasquale and Detomaso, Gabriele and Vessio, Gennaro and Castellano, Giovanna},
  booktitle={CEUR WORKSHOP PROCEEDINGS},
  volume={4165},
  pages={118--127},
  year={2025},
  organization={CEUR}
}
```

MIT License (see `LICENSE`).

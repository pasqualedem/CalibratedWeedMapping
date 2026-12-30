# Calibrated Weed Mapping

A weed map from a drone tells a sprayer where to treat. If its probabilities are **calibrated**, the
sprayer can treat every patch whose weed probability exceeds the **cost ratio** (cost of spraying /
cost of a missed weed), with no labelled data to tune the threshold. This repository measures
whether that holds: how miscalibrated segmentation networks are, how much net benefit a sprayer
loses because of it, and how much post-hoc calibration gives back, at the scale of the patches a
sprayer actually treats.

The repository holds two bodies of work: the [workshop paper](#workshop-paper) (Green-Aware AI at
ECAI 2025) and the [new experiments](#new-experiments) of its journal extension. `docs/method.md`
explains what is measured.

## Workshop paper

**Calibrated Weed Mapping.** P. De Marinis, G. Detomaso, G. Vessio, G. Castellano. 2nd Workshop on
Green-Aware Artificial Intelligence (Green-Aware AI@ECAI 2025), CEUR Workshop Proceedings 4165,
pp. 118-127. [PDF](https://ceur-ws.org/Vol-4165/paper1.pdf)

The paper trains SegFormer-B0 and MobileNetV4 on WeedMap, each with cross-entropy and with focal
loss, applies temperature scaling and matrix scaling after training, and measures the calibration of
the pixel probabilities (ECE, SCE, reliability diagrams) together with the F1 score.

Its code is frozen in `experiments/archive/workshop/` and runs from the repository root, with the
paper's checkpoints and calibrator pickles in `weights/`:

```bash
uv sync --extra archive
uv run python experiments/archive/workshop/main.py --help      # train / calibrate / evaluate / ...
uv run python experiments/archive/workshop/main.py evaluate --checkpoint weights/segformer.pth
```

Nothing in `calweed/` imports from the archive; `experiments/archive/README.md` lists what replaced
each of its files. To cite the paper:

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

## New experiments

The journal extension of the workshop paper moves from pixels to the regions a sprayer treats, and
from the calibration error to the spraying decision. A region is treated when its mean weed
probability reaches the cost ratio; the decisions are scored by their net benefit and by the
threshold regret, the net benefit lost by spraying at the cost ratio instead of at the best
threshold (`docs/method.md`). The experiments run through `main.py` on the library in `calweed/`:

| experiment | function | configs |
|---|---|---|
| 27 models: SegFormer-B0, MobileNetV4-Conv-S and DINOv3 ViT-B/16 on WeedMap, PhenoBench and WeedsGalore, each with cross-entropy and with focal loss γ = 1 and 2 | `train_segmenter` | `configs/train/phenobench_segformer{,_focal}.yaml`, `weedsgalore_segformer.yaml`, `weedmap_segformer.yaml` (the two focal models), `<dataset>_encoders.yaml`; the WeedMap SegFormer-B0 cross-entropy model is the workshop checkpoint `weights/segformer.pth` |
| temperature scaling, matrix scaling and Dirichlet calibration of every model, fitted on the calibration split | `fit_calibrators` | `configs/calibration/weedmap_segformer.yaml`, `phenobench_segformer{,_focal}_1cm.yaml`, `weedsgalore_segformer.yaml`, `<dataset>_encoders.yaml` |
| threshold regret, net benefit and calibration error (pixel and region) of every map, uncalibrated and calibrated | `superpixel_benchmark` | SegFormer-B0: `configs/benchmark/weedmap_field003.yaml`, `phenobench_val_1cm_regret.yaml`, `weedsgalore_test_regret.yaml`; MobileNetV4 and DINOv3: the 0.128 m² run of the sweeps below |
| the same over four region areas, from 0.01 to 0.5 m² | `superpixel_benchmark` | `configs/benchmark/<dataset>_region_sweep.yaml`, `<dataset>_encoders_region_sweep.yaml` |
| calibration across fields on WeedMap: calibrators fitted on field 001, or on one half of the test field 003 and tested on the other half | `fit_calibrators`, `superpixel_benchmark`, `label_budget` | `configs/{calibration,benchmark,label_budget}/weedmap_field003_halves.yaml` |
| label budget: 1 to 25 labelled images spent on calibrating the map or on tuning its threshold | `label_budget` | `configs/label_budget/<dataset>.yaml`, `<dataset>_encoders.yaml` |
| diagnostic: the WeedMap maps on field 001, the field their calibrators were fitted on (in-sample, not a test result) | `superpixel_benchmark` | `configs/benchmark/weedmap_{segformer,encoders}_field001_diag.yaml` |

The stages run in this order, training on a GPU and the rest on CPU:

```bash
uv run python main.py grid --function train_segmenter      --config configs/train/weedsgalore_encoders.yaml
uv run python main.py grid --function fit_calibrators      --config configs/calibration/weedsgalore_encoders.yaml
uv run python main.py grid --function superpixel_benchmark --config configs/benchmark/weedsgalore_encoders_region_sweep.yaml
uv run python main.py grid --function label_budget         --config configs/label_budget/weedsgalore_encoders.yaml
```

A stage reads the run directories of the stages before it by path
(`out/train_segmenter/<grid>_<timestamp>/run_N/checkpoint.pth`), and the header of each config names
the runs it was written for: after training again, point the calibration, benchmark and label-budget
configs at the new directories. The MobileNetV4 and DINOv3 grids ran on an HTCondor cluster with the
submit files of `experiments/runners/recas/`. Finished runs are read back with `calweed.analysis`
(`BenchmarkRun`, `load_label_budget`).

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
- **The WeedMap SegFormer-B0 cross-entropy checkpoint is the workshop's** (`weights/segformer.pth`); the workshop's
  calibrator pickles load through the `legacy` source. New calibrators are fitted with `fit_calibrators`.

## License

MIT (see `LICENSE`).

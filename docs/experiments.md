# Experiments

Every result comes from a YAML config run by `main.py`; its run directory under `out/` holds the
config it was run with (`params.yaml`), so a number can always be traced back. The paper's tables and
figures are then computed from the run directories by report scripts that use only
`calweed.analysis` and `calweed.metrics` (they live with the paper, outside this repo).

## Which config produced what

| result | function | config |
|---|---|---|
| segmentation models (the WeedMap SegFormer-B0 cross-entropy one is the workshop's `weights/segformer.pth`) | `train_segmenter` | `configs/train/*.yaml` |
| calibrators of every model | `fit_calibrators` | `configs/calibration/{weedmap,phenobench,weedsgalore}_segformer*.yaml` |
| threshold regret, WeedMap / PhenoBench / WeedsGalore | `superpixel_benchmark` | `configs/benchmark/weedmap_field003.yaml`, `phenobench_val_1cm_regret.yaml`, `weedsgalore_test_regret.yaml` |
| calibration at the spraying unit (region-size sweep) | `superpixel_benchmark` | `configs/benchmark/*_region_sweep.yaml` |
| equal label budget (calibrate vs tune) | `label_budget` | `configs/label_budget/*.yaml` |
| cross-dataset shift (parked: not a goal of the journal paper) | `superpixel_benchmark`, `fit_calibrators`, `few_shot_recalibration` | `configs/benchmark/cross_*.yaml`, `configs/calibration/cross_target_oracle*.yaml`, `configs/few_shot/*.yaml` |

Each config's header says why its non-obvious values are what they are.

## Running

```bash
OMP_NUM_THREADS=4 uv run python main.py grid --function superpixel_benchmark --config configs/benchmark/weedsgalore_test_regret.yaml
```

Everything except training runs on CPU in minutes to an hour. Training needs a GPU: launch with
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<id>` and `device: cuda` in the config
(`calweed/device.py` refuses any card on the deny list).

## Rules that keep results comparable

- Keep the protocol of `docs/method.md` (splits, region size, cost ratios, threshold grid) unless
  the experiment is about changing it, and say so in the config header.
- Nothing is tuned on a test split. Calibrators are fitted on the calibration split; models are
  trained without model selection.
- A new measurement goes into the library with a test, never into a script or a notebook.
- A run that changes a result is a new run directory; old ones are never overwritten.

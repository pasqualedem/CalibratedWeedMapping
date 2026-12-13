# Configs

YAML configs drive `main.py` (the MechSeg convention). Anything that produces a reusable
artifact (fitted calibrators, trained models, benchmark measurements) is a config here; analysis
on top of those outputs lives in `experiments/` as plain Python.

```
train/         train segmentation models            main.py ... --function train_segmenter
calibration/   fit post-hoc calibrators             main.py ... --function fit_calibrators
benchmark/     evaluate model+calibrator arms       main.py ... --function superpixel_benchmark
label_budget/  calibrate vs tune with k labels      main.py ... --function label_budget
few_shot/      recalibration after a shift          main.py ... --function few_shot_recalibration
```

Which config produced which result: `docs/experiments.md`. Arm names ending in `_thesis` use the
workshop-era calibrator pickles (the `legacy` source); keep the names, the reports look them up.

Run one configuration, or expand a grid (every list leaf is swept; wrap a list in another list
to pass it whole, e.g. `taus: [[0.01, 0.02]]`):

```bash
OMP_NUM_THREADS=4 python main.py run  --function fit_calibrators --config <run config>
OMP_NUM_THREADS=4 python main.py grid --function fit_calibrators --config configs/calibration/weedmap_segformer.yaml
```

Runs are written to `out/<function>/<grid>_<timestamp>/run_N/` with `params.yaml`, `log.log`,
the raw measurements, and `summary.yaml` (written last). Each config's header says why its
non-obvious values are what they are. GPU runs are launched with
`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<0|2> OMP_NUM_THREADS=4` and `device: cuda`;
calweed/device.py refuses any card on the deny list.

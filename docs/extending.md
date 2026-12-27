# Extending

Components are built by name through a registry (`calweed/registry.py`), so a new one is a
registered function or class plus a config that names it. Anything outside the repo can also be
named by import path (`name: my_pkg.module.MyThing`). Write a test for whatever computes a number;
`tests/toy_data.py` gives a synthetic dataset and a tiny model to run pipelines end to end.

## A dataset

Subclass `calweed.data.common.ItemDataset` and return items of the shape documented there (`id`,
`group`, `gsd_m`, `rgb`, `target` in 0/1/2, optional `weed_frac`). Register it and import its module
in `calweed/data/__init__.py`:

```python
@register("dataset", "mydata")
class MyData(ItemDataset):
    def __init__(self, split, max_items=None, scale=1.0): ...
    def __getitem__(self, i): ...
```

## A model

A function registered under `model` that takes `checkpoint=None, device="cpu"` and returns a module
whose `forward(pixel_values=x)` returns an object with `.logits` of shape [B, 3, h, w]
(`calweed/models/segformer.py` is the reference). A pretrained encoder that returns a feature
pyramid can reuse the shared head instead: `EncoderMLPHead` in `calweed/models/mlp_head.py`, as
`mobilenetv4.py` and `dinov3.py` do. `train_segmenter` trains it; every other pipeline loads it
with a checkpoint.

## A training loss

Add it to `build_loss` in `calweed/pipelines/train.py` (and the class to `calweed/models/losses.py`);
a config selects it with `loss: {name: ..., ...}`.

## A calibrator

Add the map to `apply_calibrator` and its fit to `_fit_once` in `calweed/calibration/calibrators.py`,
and its name to `METHODS`. Every pipeline that fits or applies calibrators then supports it. Test it
on synthetic logits whose true map is known (see `tests/test_calibration.py`).

## A spraying unit

Anything that returns an integer label map [H, W] with labels 1..K: grid cells of a nozzle footprint,
boom sections, strips along the rows. `calweed/spraying/regions.py:superpixels` is where the
pipelines get their regions; add the new unit there behind a config key, and every measurement
(region ECE, decisions, net benefit, regret) works on it unchanged.

## A pipeline

A module in `calweed/pipelines/` with a `run_<name>(params, run_name=None, log_params=True,
log_on_file=True)` function that starts with `start_run(...)` and ends with `run.write_summary(...)`;
one row in `FUNCTION_TABLE` (`main.py`) and one entry in `calweed/__init__.py`. Measurements go
through `calweed.evaluation`, so they are computed exactly as everywhere else.

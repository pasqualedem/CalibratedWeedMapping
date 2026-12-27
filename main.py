import copy
import os
from datetime import datetime

import click

#: Every runnable function, in one table (the MechSeg convention). Adding a function means
#: adding one row here; entry points are imported lazily so `--help` does not pay for torch.
#:
#: entry_point   name exported by the calweed package
#: out_folder    subdirectory of out/ the runs are written to
#: help          one line, shown by `main.py --help`
FUNCTION_TABLE = {
    "fit_calibrators": {
        "entry_point": "run_fit_calibrators",
        "out_folder": "fit_calibrators",
        "help": "Fit temperature / bias / matrix / Dirichlet calibrators for one checkpoint (eval-mode logits, NLL, L-BFGS).",
    },
    "train_segmenter": {
        "entry_point": "run_train_segmenter",
        "out_folder": "train_segmenter",
        "help": "Train a segmentation model (SegFormer-B0, MobileNetV4, DINOv3) with the workshop recipe (CE or focal, AdamW 6e-5, batch 16, fixed epochs, no augmentation).",
    },
    "few_shot_recalibration": {
        "entry_point": "run_few_shot_recalibration",
        "out_folder": "few_shot_recalibration",
        "help": "Refit calibrators on k target images (nested draws, repeated) and score them on the target test split.",
    },
    "label_budget": {
        "entry_point": "run_label_budget",
        "out_folder": "label_budget",
        "help": "k labelled images spent on calibrating (then t = cost ratio) vs tuning the threshold of the raw map.",
    },
    "superpixel_benchmark": {
        "entry_point": "run_superpixel_benchmark",
        "out_folder": "superpixel_benchmark",
        "help": "Evaluate model+calibrator arms: pixel/superpixel calibration error, spraying decisions, net benefit.",
    },
}

OUT_FOLDER = "out"


def _runner(entry_point):
    def run(params, run_name=None, log_params=True, log_on_file=True):
        import calweed
        return getattr(calweed, entry_point)(params, run_name=run_name, log_params=log_params,
                                             log_on_file=log_on_file)
    return run


FUNCTIONS = {name: _runner(spec["entry_point"]) for name, spec in FUNCTION_TABLE.items()}


def function_help():
    return "; ".join(f"{n}: {s['help']}" for n, s in FUNCTION_TABLE.items())


@click.group()
def cli():
    """Calibrated weed mapping: `run` one configuration or expand a `grid` of them (YAML)."""
    pass


@cli.command("run")
@click.option("--config", "--parameters", "config", required=True, help="YAML with the parameters of one run")
@click.option("--function", required=True, type=click.Choice(sorted(FUNCTION_TABLE)), help=function_help())
@click.option("--run_name", default=None, help="Run directory; default out/<function>/<timestamp>")
@click.option("--disable_log_params", is_flag=True, default=False)
@click.option("--disable_log_on_file", is_flag=True, default=False)
def run(config, function, run_name, disable_log_params, disable_log_on_file):
    """Run one function on one configuration."""
    from calweed.utils.io import load_yaml
    params = load_yaml(config)
    run_name = run_name or os.path.join(OUT_FOLDER, FUNCTION_TABLE[function]["out_folder"],
                                        datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    FUNCTIONS[function](params, run_name, not disable_log_params, not disable_log_on_file)


@cli.command("grid")
@click.option("--config", "--parameters", "config", required=True,
              help="YAML with `grid: <name>` and `parameters:` whose list leaves are swept")
@click.option("--function", required=True, type=click.Choice(sorted(FUNCTION_TABLE)), help=function_help())
@click.option("--only_create", is_flag=True, default=False, help="Expand and write the run configs, run nothing")
def grid(config, function, only_create):
    """Expand a grid (cartesian product of every list leaf, plus `other_grids`) and run it.

    Writes out/<function>/<grid>_<timestamp>/ with the grid yaml, grid.log, and per run
    run_N.yaml (its parameters) and run_N/ (its outputs). run_N.log is written when run N has
    finished; a later grid can skip finished runs by listing this directory in `exclude_paths`.
    """
    from calweed.utils.grid import create_experiment
    from calweed.utils.io import load_yaml, write_yaml
    from calweed.utils.logger import get_logger

    parameters = load_yaml(config)
    folder = os.path.join(OUT_FOLDER, FUNCTION_TABLE[function]["out_folder"],
                          f"{parameters['grid']}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
    runs = create_experiment(copy.deepcopy(parameters))
    os.makedirs(folder)
    write_yaml(parameters, os.path.join(folder, "grid.yaml"))
    log = get_logger("Grid", os.path.join(folder, "grid.log"))
    log.info(f"{len(runs)} runs -> {folder}")
    for i, params in enumerate(runs):
        write_yaml(params, os.path.join(folder, f"run_{i}.yaml"))
    if only_create:
        return
    for i, params in enumerate(runs):
        log.info(f"run {i + 1}/{len(runs)}")
        FUNCTIONS[function](params, run_name=os.path.join(folder, f"run_{i}"))
        with open(os.path.join(folder, f"run_{i}.log"), "w") as f:
            f.write(f"finished {datetime.now().isoformat(timespec='seconds')}\n")


if __name__ == "__main__":
    cli()

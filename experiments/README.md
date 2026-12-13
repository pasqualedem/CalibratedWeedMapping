# Experiments

Scripts on top of the library. Which lane a piece of work belongs in is decided by what it produces:

| lane | use for |
|---|---|
| `main.py <function> --config configs/*.yaml` | anything producing a reusable artifact: trained models, fitted calibrators, benchmark runs |
| `experiments/**/*.py` (plain Python + argparse) | one-off analysis or plumbing on top of those artifacts |

**An experiment script contains no reusable logic**: every function that computes a number lives in
`calweed/` and has a test. A script is argument parsing, calls and printing.

```
runners/    plumbing: dataset download, logging old runs to W&B
archive/    superseded code kept so old results stay reproducible (see archive/README.md)
```

| script | does |
|---|---|
| `runners/download_weedmap.sh` | downloads the WeedMap patches RoWeeder produced |
| `runners/wandb_backfill.py` | logs finished run directories to W&B after the fact |

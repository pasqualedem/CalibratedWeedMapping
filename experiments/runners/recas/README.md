# Running on ReCaS-Bari (HTCondor)

Jobs run the normal `main.py` on a copy of the repo in the ReCaS home; nothing here is specific to an
experiment except the submit files. Commands are run from gandalf with the `recas` CLI
(`~/extras/cluster-cli`), or over `ssh recas`.

## Staging (once, and after every code change)

The login node kills processes that import torch: check things inside a job (`smoke.sub`), not there.
Worker nodes reach the internet (smoke test, 16/12/2026), but pretrained weights are staged in a Hugging Face
cache and jobs run with `HF_HUB_OFFLINE=1`, so no run depends on the Hub. There is no W&B key on ReCaS:
runs log offline and are synced afterwards (below).

```bash
# code (excludes anchored to the repo root: a bare `data` would also drop calweed/data)
rsync -az --delete --exclude /.venv --exclude /data --exclude /out --exclude /weights --exclude /RoWeeder \
      --exclude /wandb --exclude /.git --exclude /.code_version --exclude /condor \
      --exclude __pycache__ --exclude .pytest_cache ./ recas:CalibratedWeedMapping/
# the code version the runs will record (there is no .git on ReCaS)
ssh recas "echo '$(git rev-parse --short HEAD)-dirty+staged:$(git diff --staged | sha256sum | cut -c1-12)' > ~/CalibratedWeedMapping/.code_version"

# data and pretrained weights, under ~/CalibratedWeedMapping_data on ReCaS, linked as data/
rsync -azL data/WeedMap/ recas:CalibratedWeedMapping_data/WeedMap/
rsync -azL data/WeedsGalore/ recas:CalibratedWeedMapping_data/WeedsGalore/
rsync -azL data/PhenoBench/{train,val} recas:CalibratedWeedMapping_data/PhenoBench/
rsync -az ~/.cache/huggingface/hub/models--timm--* recas:CalibratedWeedMapping_data/hf/hub/
ssh recas 'cd ~/CalibratedWeedMapping && mkdir -p data condor/logs && for d in WeedMap WeedsGalore PhenoBench; do ln -sfn ~/CalibratedWeedMapping_data/$d data/$d; done && UV_PYTHON=3.12 ~/.local/bin/uv sync'
```

## Jobs

| submit file | what | resources |
|---|---|---|
| `smoke.sub` | tests, internet check, one epoch per new model and dataset (`smoke.py`): epoch time and peak GPU memory | 1 GPU, < 1 h |
| `train_encoders.sub` | `configs/train/<dataset>_encoders.yaml`, one job per dataset | 1 GPU each |
| `fit_encoders.sub` | `configs/calibration/<dataset>_encoders.yaml`, after training | CPU, 8 cores |
| `evaluate_encoders.sub` | region-size sweeps and label budgets of the new models, after fitting | CPU, 8 cores |

```bash
recas run 'cd ~/CalibratedWeedMapping && condor_submit experiments/runners/recas/smoke.sub'
recas q
recas run 'tail -5 ~/CalibratedWeedMapping/condor/logs/smoke.out'
```

`job.sh <function> <config>...` runs any grid; a new submit file only names the configs. ReCaS admins
watch GPU efficiency: put short runs together in one job, and run CPU-only stages (calibration,
benchmarks) with `request_gpus = 0`.

## Results back

Runs land in `out/` of the ReCaS copy and log to W&B offline (configs say `mode: offline`). There is no
W&B key on ReCaS, so the offline runs are synced from gandalf. Checkpoints stay on ReCaS (2.1 GB per
training grid); the downstream configs point at them by their path in the ReCaS copy.

```bash
rsync -az --exclude checkpoint.pth recas:CalibratedWeedMapping/out/{train_segmenter,fit_calibrators,superpixel_benchmark,label_budget} out/
for d in out/*/*_encoders*/run_*/wandb/offline-run-*; do uv run wandb sync "$d"; done
```

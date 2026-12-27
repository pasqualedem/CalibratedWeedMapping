"""ReCaS smoke test before the real jobs: one epoch of each new model on each dataset, with the exact
training configs (only `epochs` cut to 1 and W&B set offline), timing the epoch and the peak GPU
memory. Writes out/smoke/<dataset>_<model>_<loss>/ and prints one line per run.

    .venv/bin/python experiments/runners/recas/smoke.py        (inside a GPU job: smoke.sub)
"""
import copy
import os
import time

import torch

from calweed.pipelines.train import run_train_segmenter
from calweed.utils.grid import create_experiment
from calweed.utils.io import load_yaml

PICK = {0: "mobilenetv4 CE", 1: "dinov3 CE", 5: "dinov3 focal2"}   # run indices of configs/train/*_encoders.yaml

for ds in ["weedsgalore", "weedmap", "phenobench"]:
    runs = create_experiment(copy.deepcopy(load_yaml(f"configs/train/{ds}_encoders.yaml")))
    for i, label in PICK.items():
        if ds != "weedsgalore" and i == 5:
            continue
        params = runs[i]
        params["train"]["epochs"] = 1
        params["wandb"]["mode"] = "offline"
        name = f"out/smoke/{ds}_{label.replace(' ', '_')}"
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        final = run_train_segmenter(params, run_name=name)
        print(f"SMOKE {ds:12s} {label:15s} epoch {time.time() - t:7.1f}s  peak GPU "
              f"{torch.cuda.max_memory_allocated() / 2**30:5.1f} GiB  loss {final['train_loss']:.4f}  "
              f"monitor mIoU {final.get('monitor_miou', float('nan')):.3f}", flush=True)
print("SMOKE wandb offline dirs:", sum(os.path.isdir(os.path.join(r, "wandb")) for r in
                                        [os.path.join("out/smoke", d) for d in os.listdir("out/smoke")]))

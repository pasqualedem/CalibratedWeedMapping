"""YAML helpers and code-version stamping (load_yaml / write_yaml / nested_dict_update follow MechSeg)."""
import collections.abc
import os
import subprocess

import yaml

from calweed.paths import ROOT


def load_yaml(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f.read())


def write_yaml(data: dict, file_path: str):
    with open(file_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def nested_dict_update(d, u):
    if u is not None:
        if isinstance(d, dict):
            for k, v in u.items():
                if isinstance(v, collections.abc.Mapping):
                    d[k] = nested_dict_update(d.get(k) or {}, v)
                else:
                    d[k] = v
        elif isinstance(d, list):
            d = [u]
    return d


def code_version() -> str:
    """Short git hash of the code that produced a result, '-dirty' if the tree has local
    changes. Falls back to a `.code_version` file for copies staged without .git."""
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD"],
                                stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        stamp = ROOT / ".code_version"
        return stamp.read_text().strip() if stamp.exists() else "unknown"


def to_builtin(x):
    """Recursively convert numpy / torch scalars and arrays to plain Python for YAML."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if hasattr(x, "detach"):
        return to_builtin(x.detach().cpu().numpy())
    return x


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

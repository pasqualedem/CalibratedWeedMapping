"""
Device selection by GPU UUID, never by index (logic follows MechSeg's select_device).

Torch orders CUDA devices FASTEST_FIRST unless CUDA_DEVICE_ORDER=PCI_BUS_ID is set, so on
gandalf plain `cuda` / `cuda:0` is the RTX 4090, which is not ours. Every CUDA device is checked
against a deny list read from ~/.config/calweed/denied_gpus and the CALWEED_DENY_GPUS
environment variable (comma separated); a denied card raises instead of running.
"""
from __future__ import annotations

import os
from pathlib import Path


def _denied_uuids() -> set[str]:
    denied = set()
    f = Path.home() / ".config" / "calweed" / "denied_gpus"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                denied.add(line.lower().replace("gpu-", ""))
    for u in os.environ.get("CALWEED_DENY_GPUS", "").split(","):
        if u.strip():
            denied.add(u.strip().lower().replace("gpu-", ""))
    return denied


def _uuid(props) -> str:
    return str(getattr(props, "uuid", "")).lower().replace("gpu-", "")


def select_device(requested: str = "cpu", log=None) -> str:
    """'cpu' stays 'cpu'. 'cuda' / 'cuda:i' is checked against the deny list; plain 'cuda'
    picks the first allowed visible device. Launch with
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<0|2> so only one allowed card is visible."""
    if not str(requested).startswith("cuda"):
        return "cpu"
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA device was requested but none is available")
    denied = _denied_uuids()
    candidates = [int(requested.split(":")[1])] if ":" in requested else range(torch.cuda.device_count())
    for i in candidates:
        props = torch.cuda.get_device_properties(i)
        if _uuid(props) in denied:
            if ":" in requested:
                raise RuntimeError(f"{requested} is {props.name} (UUID GPU-{_uuid(props)}), which is on the "
                                   "deny list. Torch orders devices fastest-first, not like nvidia-smi.")
            if log:
                log.info(f"skipping cuda:{i} ({props.name}): on the deny list")
            continue
        if log:
            log.info(f"using cuda:{i} ({props.name}, UUID GPU-{_uuid(props)})")
        return f"cuda:{i}"
    raise RuntimeError("every visible CUDA device is on the deny list")

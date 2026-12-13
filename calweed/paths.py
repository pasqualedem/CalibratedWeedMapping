"""Where data and outputs live: data/ and out/ at the repository root (both gitignored).

Repo code reaches the filesystem only through this module; no machine path is written
anywhere else. Each machine links the two directories to a disk with space:

    ln -s ../RoWeeder/dataset/patches/512      data/WeedMap
    ln -s /path/with/space/PhenoBench          data/PhenoBench   # contains train/ val/ test/
    ln -s /path/with/space/weedsgalore-dataset data/WeedsGalore  # contains 2023-*/ splits/
    ln -s /path/with/space/CalibratedWeedMapping/out  out

Config files give paths relative to the repository root (`weights/segformer.pth`,
`out/fit_calibrators/...`); `resolve` turns them into absolute paths.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "out"
WEIGHTS = ROOT / "weights"

WEEDMAP = DATA / "WeedMap"
PHENOBENCH = DATA / "PhenoBench"
WEEDSGALORE = DATA / "WeedsGalore"


def resolve(path) -> str:
    """Absolute path for a config entry: absolute paths pass through, relative ones are
    taken from the repository root."""
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)

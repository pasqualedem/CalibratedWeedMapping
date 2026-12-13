"""The library agrees with the archived workshop code where it replaces it. Skipped when the
archive's extra dependencies are not installed (`uv sync --extra archive`)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "archive" / "workshop"))
legacy = pytest.importorskip("legacy.calibrate", reason="archive dependencies not installed")

from calweed.calibration import apply_calibrator, from_legacy_pickle  # noqa: E402
from calweed.models import FocalLoss  # noqa: E402
from calweed.spraying import decision as D  # noqa: E402
from calweed.spraying.regions import region_stats  # noqa: E402


def test_legacy_conversion_matches_workshop_apply():
    z = torch.randn(2, 3, 8, 8)
    P, b = torch.randn(3, 3), torch.randn(3, 1)
    got = apply_calibrator(z, from_legacy_pickle([torch.nn.Parameter(P), torch.nn.Parameter(b)]))
    assert torch.allclose(got, legacy.apply_matrix_scaling(z, [P, b]), atol=1e-6)
    T = [torch.nn.Parameter(torch.tensor([0.5]))]
    assert torch.allclose(apply_calibrator(z, from_legacy_pickle(T)), legacy.apply_temperature_scaling(z, [torch.tensor([0.5])]))


def test_focal_loss_matches_workshop():
    from legacy.train import FocalLoss as WorkshopFocalLoss
    z, y = torch.randn(2, 3, 8, 8), torch.randint(0, 3, (2, 8, 8))
    for reduction in ("mean", "sum"):
        assert torch.allclose(FocalLoss(2.0, reduction)(z, y), WorkshopFocalLoss(2.0, reduction)(z, y))


def test_merging_spray_zones_never_changes_decisions():
    """Why decisions are evaluated per superpixel: the workshop merged adjacent same-decision
    superpixels into spray zones, which changes no count (see calweed/spraying/decision.py)."""
    from skimage.segmentation import slic
    from legacy.superpixel import get_superpixel_states, merge_adjacent_superpixels
    rng = np.random.default_rng(0)
    rgb = (rng.random((96, 96, 3)) * 255).astype(np.uint8)
    labels = slic(rgb, n_segments=60, compactness=10.0, sigma=1.0, start_label=1)
    p = rng.random((96, 96)) ** 3
    y = np.where(rng.random((96, 96)) < p, 2, 0)
    for tau in (0.05, 0.2, 0.5):
        merged = merge_adjacent_superpixels(labels, get_superpixel_states(labels, p, tau))
        a = D.decisions(region_stats(labels, p, y), [tau])
        b = D.decisions(region_stats(merged, p, y), [tau])
        for k in ("tp", "fp", "fn"):
            assert a[k][0] == b[k][0]

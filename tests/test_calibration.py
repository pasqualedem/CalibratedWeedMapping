import numpy as np
import pytest
import torch
import torch.nn.functional as F

from calweed.calibration import apply_calibrator, fit_calibrator, from_legacy_pickle


@pytest.fixture(scope="module")
def synthetic():
    torch.manual_seed(0)
    z = torch.randn(200_000, 3) * 3
    pid = np.repeat(np.arange(20), 10_000)
    return z, pid


def test_temperature_recovers_known_temperature(synthetic):
    z, pid = synthetic
    y = torch.multinomial(F.softmax(z / 2.5, 1), 1).squeeze(1)
    rep = fit_calibrator(z, y, pid, "temperature")
    assert abs(float(rep.params["T"]) - 2.5) < 0.05


def test_matrix_reaches_nll_of_true_map(synthetic):
    z, pid = synthetic
    W = torch.tensor([[1.5, 0.3, 0.0], [0.0, 0.8, 0.2], [0.1, 0.0, 1.2]])
    b = torch.tensor([0.5, -0.3, 0.1])
    y = torch.multinomial(F.softmax(z @ W.T + b, 1), 1).squeeze(1)
    rep = fit_calibrator(z, y, pid, "matrix")
    # W is identified only up to softmax invariance, so compare likelihoods, not entries
    assert rep.nll_after <= float(F.cross_entropy(z @ W.T + b, y)) + 1e-4


def test_dirichlet_never_worse_than_identity(synthetic):
    z, pid = synthetic
    y = torch.multinomial(F.softmax(z * 0.4 + torch.tensor([0.3, 0.0, -0.3]), 1), 1).squeeze(1)
    rep = fit_calibrator(z, y, pid, "dirichlet", cv_pixels_per_patch=2000)
    assert rep.nll_after <= rep.nll_before
    assert rep.odir_lambda is not None and set(rep.cv_nll)


def test_apply_shapes_agree_between_flat_and_image_layout():
    cal = {"method": "dirichlet", "params": {"W": torch.randn(3, 3), "b": torch.randn(3)}}
    z = torch.randn(2, 3, 4, 5)
    flat = apply_calibrator(z.permute(0, 2, 3, 1).reshape(-1, 3), cal)
    img = apply_calibrator(z, cal).permute(0, 2, 3, 1).reshape(-1, 3)
    assert torch.allclose(flat, img, atol=1e-6)


def test_legacy_pickles_convert_to_the_maps_they_stored():
    """A workshop pickle holds [T] (temperature) or [P, b] with b of shape [C, 1] (matrix: P z + b).
    tests/test_archive.py checks the same against the workshop code itself."""
    z = torch.randn(2, 3, 8, 8)
    P, b = torch.randn(3, 3), torch.randn(3, 1)
    got = apply_calibrator(z, from_legacy_pickle([torch.nn.Parameter(P), torch.nn.Parameter(b)]))
    assert torch.allclose(got, torch.einsum("ij,bjhw->bihw", P, z) + b.view(1, 3, 1, 1), atol=1e-5)
    got = apply_calibrator(z, from_legacy_pickle([torch.nn.Parameter(torch.tensor([0.5]))]))
    assert torch.allclose(got, z / 0.5)
    with pytest.raises(ValueError):
        from_legacy_pickle([1, 2, 3])


def test_affine_calibrators_commute_with_bilinear_upsampling():
    """Why calibrating before or after upsampling is the same for temperature and matrix scaling
    (the thesis applied them before, the fitting code after)."""
    z = torch.randn(1, 3, 16, 16)
    for cal in ({"method": "temperature", "params": {"T": torch.tensor([0.7])}},
                {"method": "matrix", "params": {"W": torch.randn(3, 3), "b": torch.randn(3)}}):
        up = lambda t: F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)  # noqa: E731
        assert torch.allclose(up(apply_calibrator(z, cal)), apply_calibrator(up(z), cal), atol=1e-5)


def test_bias_recovers_a_label_shift(synthetic):
    """Changing class frequencies by a factor r_k shifts the true log-odds by log r_k: a bias."""
    z, pid = synthetic
    shift = torch.log(torch.tensor([0.5, 1.0, 3.0]))
    y = torch.multinomial(F.softmax(z + shift, 1), 1).squeeze(1)
    rep = fit_calibrator(z, y, pid, "bias")
    b = rep.params["b"]
    assert torch.allclose(b - b.mean(), shift - shift.mean(), atol=0.03)
    assert rep.nll_after < rep.nll_before

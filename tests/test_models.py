"""The models of the architecture comparison: they honour the model contract at every image size the
datasets have, save and load exactly, and feed the head the feature maps they are meant to.
Built with random encoders (`pretrained=False`): no download."""
import numpy as np
import pytest
import torch

import calweed.components  # noqa: F401  (registers the models)
from calweed.models import predict_logits
from calweed.registry import build

NEW = ["mobilenetv4", "dinov3"]


def _model(name, **params):
    torch.manual_seed(0)
    return build("model", {"name": name, "params": {"pretrained": False, **params}}, device="cpu").eval()


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("size", [102, 512, 600])        # PhenoBench at 1 cm, WeedMap, WeedsGalore
def test_logits_cover_the_image(name, size):
    rgb = np.random.default_rng(0).integers(0, 256, (size, size, 3), dtype=np.uint8)
    z = predict_logits(_model(name), rgb)
    assert z.shape == (3, size, size) and torch.isfinite(z).all()


@pytest.mark.parametrize("name", NEW)
def test_checkpoint_round_trip(name, tmp_path):
    m = _model(name)
    torch.save(m.state_dict(), tmp_path / "ckpt.pth")
    loaded = build("model", {"name": name, "params": {"checkpoint": str(tmp_path / "ckpt.pth")}}, device="cpu")
    assert not loaded.training
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(m(pixel_values=x).logits, loaded(pixel_values=x).logits)


def test_head_takes_four_levels_down_to_stride_32():
    """The workshop MobileNetV4 head silently dropped the deepest (960-channel) map; these do not."""
    for name, channels in [("mobilenetv4", [32, 64, 96, 960]), ("dinov3", [192, 384, 768, 768])]:
        m = _model(name)
        assert [mlp.proj.in_features for mlp in m.head.linear_c] == channels
        with torch.no_grad():
            feats = m.encoder(torch.rand(1, 3, 128, 128))
        assert [f.shape[-1] for f in feats] == [32, 16, 8, 4]


def test_vit_input_is_resized_to_whole_patches():
    m = _model("dinov3")
    with torch.no_grad():
        z = m(pixel_values=torch.rand(1, 3, 600, 600)).logits
    assert z.shape[-1] == 608 // 4

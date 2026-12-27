"""What every segmentation network shares: loading trained weights, and logits at image resolution."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from calweed.data.common import to_tensor
from calweed.paths import resolve


def load_trained(model, checkpoint, device="cpu"):
    """`model` with the weights of `checkpoint` (a state_dict saved by train_segmenter), in eval mode."""
    model.load_state_dict(torch.load(resolve(checkpoint), map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict_logits(model, rgb, device="cpu") -> torch.Tensor:
    """Raw logits upsampled (bilinear) to the image resolution: float [C, H, W] on CPU.
    Calibration is applied after upsampling, as in fitting."""
    x = to_tensor(rgb).to(device)
    z = model(pixel_values=x).logits
    z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return z[0].float().cpu()

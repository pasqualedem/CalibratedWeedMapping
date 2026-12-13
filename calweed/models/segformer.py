"""SegFormer-B0 (nvidia/mit-b0) with a 3-class head, the network of every result so far."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from calweed.data.common import CLASSES, to_tensor
from calweed.paths import resolve
from calweed.registry import register

BACKBONE = "nvidia/mit-b0"


@register("model", "segformer")
def segformer(checkpoint=None, device="cpu"):
    """With `checkpoint`, its weights, in eval mode; without, the ImageNet-pretrained encoder and a
    fresh head, ready to train."""
    config = SegformerConfig.from_pretrained(BACKBONE)
    config.num_labels = len(CLASSES)
    config.id2label = dict(enumerate(CLASSES))
    config.label2id = {c: i for i, c in enumerate(CLASSES)}
    model = SegformerForSemanticSegmentation.from_pretrained(BACKBONE, config=config, ignore_mismatched_sizes=True)
    if checkpoint is None:
        return model.to(device)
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

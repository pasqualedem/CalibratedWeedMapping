"""Segmentation networks and their training losses. Importing this package registers the models.

| name          | encoder                                   | params |
|---------------|-------------------------------------------|--------|
| `segformer`   | MiT-B0 (SegFormer-B0, ImageNet)           | 3.7M   |
| `mobilenetv4` | MobileNetV4-Conv-S (timm, ImageNet)       | 1.8M   |
| `dinov3`      | DINOv3 ViT-B/16 (timm, LVD-1689M)         | 89M    |

All three share SegFormer's all-MLP decode head (`mlp_head.py`), so a comparison across them
changes only the encoder.

A new model is a function (or class) registered with `@register("model", "<name>")` that takes
`checkpoint=None, device="cpu"` and returns a module whose forward(pixel_values=x), x float RGB in
[0, 1], has `.logits` [B, 3, h, w] (any h, w: `predict_logits` upsamples to the image).
"""
from calweed.models.common import load_trained, predict_logits
from calweed.models.dinov3 import dinov3
from calweed.models.losses import FocalLoss
from calweed.models.mobilenetv4 import mobilenetv4
from calweed.models.segformer import segformer

__all__ = ["FocalLoss", "dinov3", "load_trained", "mobilenetv4", "predict_logits", "segformer"]

"""Segmentation networks and their training losses. Importing this package registers the models.

A new model is a function (or class) registered with `@register("model", "<name>")` that takes
`checkpoint=None, device="cpu"` and returns a module whose forward(pixel_values=x) has `.logits`
[B, 3, h, w] (any h, w: `predict_logits` upsamples to the image).
"""
from calweed.models.losses import FocalLoss
from calweed.models.segformer import predict_logits, segformer

__all__ = ["FocalLoss", "predict_logits", "segformer"]

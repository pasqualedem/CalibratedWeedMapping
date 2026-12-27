"""MobileNetV4-Conv-S (timm, ImageNet-1k) under the all-MLP head: the mobile CNN of the comparison,
the encoder of the workshop paper's second model.

The workshop model (experiments/archive/workshop/legacy/model.py) fed the head five feature maps
but built it for four (SegformerConfig's default `num_encoder_blocks`), so it used the stride 2-16
maps and silently dropped the deepest one (960 channels, stride 32). Here the head takes the four
maps at strides 4-32, the layout of SegFormer's own encoder.
"""
from __future__ import annotations

import timm

from calweed.models.common import load_trained
from calweed.models.mlp_head import EncoderMLPHead
from calweed.registry import register

ENCODER = "mobilenetv4_conv_small.e2400_r224_in1k"


@register("model", "mobilenetv4")
def mobilenetv4(checkpoint=None, device="cpu", pretrained=True):
    """With `checkpoint`, its weights, in eval mode; without, the ImageNet-pretrained encoder
    (`pretrained=False`: random, for tests) and a fresh head, ready to train."""
    encoder = timm.create_model(ENCODER, pretrained=pretrained and checkpoint is None, features_only=True,
                                out_indices=(1, 2, 3, 4))
    cfg = encoder.pretrained_cfg
    model = EncoderMLPHead(encoder, encoder.feature_info.channels(), cfg["mean"], cfg["std"])
    return load_trained(model, checkpoint, device) if checkpoint else model.to(device)

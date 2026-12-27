"""A pretrained encoder under SegFormer's all-MLP decode head: the template of every model except
SegFormer itself (whose own head is the same design).

The models compared in the paper differ only in the encoder: the head, the input scaling of the
data pipeline ([0, 1] RGB), the training recipe and the evaluation are shared. Each encoder gets
the input normalisation its pretrained weights expect, applied inside the model, so the data
pipeline stays the same for every model.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig
from transformers.modeling_outputs import SemanticSegmenterOutput
from transformers.models.segformer.modeling_segformer import SegformerDecodeHead

from calweed.data.common import CLASSES


class EncoderMLPHead(nn.Module):
    """`encoder(x)` returns feature maps [B, C_i, H_i, W_i], finest first (strides 4, 8, 16, 32);
    the head projects each to 256 channels, upsamples them to the finest map, fuses and
    classifies. forward(pixel_values) follows the model contract of `calweed.models`: `.logits`
    [B, 3, H/4, W/4], upsampled to the labels by whoever uses them.

    `size_divisor`: inputs whose sides are not a multiple of it (a ViT's patch size) are resized
    up to the next multiple first; the logits then cover the same field of view, so upsampling them
    to the label grid stays aligned."""

    def __init__(self, encoder: nn.Module, channels: Sequence[int], mean, std, size_divisor: int = 1,
                 decoder_dim: int = 256):
        super().__init__()
        self.encoder = encoder
        self.size_divisor = int(size_divisor)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        config = SegformerConfig(hidden_sizes=list(channels), num_encoder_blocks=len(channels),
                                 decoder_hidden_size=decoder_dim, num_labels=len(CLASSES))
        self.head = SegformerDecodeHead(config)

    def forward(self, pixel_values, labels=None):
        x = (pixel_values - self.mean) / self.std
        h, w = x.shape[-2:]
        d = self.size_divisor
        if h % d or w % d:
            x = F.interpolate(x, size=(math.ceil(h / d) * d, math.ceil(w / d) * d), mode="bilinear",
                              align_corners=False)
        return SemanticSegmenterOutput(logits=self.head(self.encoder(x)))

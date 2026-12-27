"""DINOv3 ViT-B/16 (distilled, LVD-1689M) under the all-MLP head: the foundation model of the
comparison, fine-tuned end to end.

Weights: timm's copy of Meta's release (`vit_base_patch16_dinov3.lvd1689m`), distributed under the
DINOv3 License. Loading it through timm avoids moving transformers, which computes every SegFormer
number, to the version that ships DINOv3.

A plain ViT has one resolution (stride 16), while the head expects a pyramid. As in BEiT's and
ViTDet's segmentation and detection heads, four blocks spread over the depth are turned into
strides 4, 8, 16, 32 by transposed convolutions (x4, x2), identity and max-pooling. The shallowest
block feeds the finest level.
"""
from __future__ import annotations

import timm
import torch.nn as nn

from calweed.models.common import load_trained
from calweed.models.mlp_head import EncoderMLPHead
from calweed.registry import register

ENCODER = "vit_base_patch16_dinov3.lvd1689m"
BLOCKS = (2, 5, 8, 11)        # every third of the 12 blocks, finest level first


class SimplePyramid(nn.Module):
    """ViT blocks -> feature maps at strides 4, 8, 16, 32 with dim/4, dim/2, dim, dim channels."""

    def __init__(self, vit, blocks=BLOCKS):
        super().__init__()
        self.vit, self.blocks = vit, list(blocks)
        d = vit.embed_dim
        self.up4 = nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, stride=2), nn.BatchNorm2d(d // 2), nn.GELU(),
                                 nn.ConvTranspose2d(d // 2, d // 4, 2, stride=2))
        self.up2 = nn.ConvTranspose2d(d, d // 2, 2, stride=2)
        self.down2 = nn.MaxPool2d(2)
        self.channels = (d // 4, d // 2, d, d)

    def forward(self, x):
        f = self.vit.forward_intermediates(x, indices=self.blocks, output_fmt="NCHW", intermediates_only=True)
        return [self.up4(f[0]), self.up2(f[1]), f[2], self.down2(f[3])]


@register("model", "dinov3")
def dinov3(checkpoint=None, device="cpu", pretrained=True):
    """With `checkpoint`, its weights, in eval mode; without, the DINOv3-pretrained encoder
    (`pretrained=False`: random, for tests) and a fresh pyramid and head, ready to train."""
    vit = timm.create_model(ENCODER, pretrained=pretrained and checkpoint is None, dynamic_img_size=True,
                            num_classes=0)
    encoder = SimplePyramid(vit)
    cfg = vit.pretrained_cfg
    model = EncoderMLPHead(encoder, encoder.channels, cfg["mean"], cfg["std"],
                           size_divisor=vit.patch_embed.patch_size[0])
    return load_trained(model, checkpoint, device) if checkpoint else model.to(device)

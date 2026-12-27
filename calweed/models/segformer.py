"""SegFormer-B0 (nvidia/mit-b0) with a 3-class head, the network of every result so far."""
from __future__ import annotations

from transformers import SegformerConfig, SegformerForSemanticSegmentation

from calweed.data.common import CLASSES
from calweed.models.common import load_trained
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
    return load_trained(model, checkpoint, device) if checkpoint else model.to(device)


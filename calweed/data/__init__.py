"""Datasets. Every dataset yields items of one shape (see `common.py`), so nothing downstream
branches on which dataset it reads. Importing this package registers the three datasets."""
from calweed.data.common import CLASSES, WEED_ID, ItemDataset, holdout_split, resample, to_tensor
from calweed.data.phenobench import PHENOBENCH_GSD_M, PhenoBench
from calweed.data.weedmap import WEEDMAP_GSD_M, WeedMap
from calweed.data.weedsgalore import WEEDSGALORE_GSD_M, WeedsGalore

__all__ = ["CLASSES", "WEED_ID", "ItemDataset", "holdout_split", "resample", "to_tensor",
           "WeedMap", "PhenoBench", "WeedsGalore", "WEEDMAP_GSD_M", "PHENOBENCH_GSD_M", "WEEDSGALORE_GSD_M"]

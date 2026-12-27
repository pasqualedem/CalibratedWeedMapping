import numpy as np
import pytest

from calweed.paths import PHENOBENCH, WEEDMAP, WEEDSGALORE


@pytest.mark.skipif(not (WEEDMAP / "003").exists(), reason="WeedMap not linked under data/")
def test_weedmap_decoding_matches_grayscale_values():
    """The RGB-argmax decoding used in training equals the grayscale 0/149/76 mapping the
    workshop benchmark used (checked on field 003 in September; kept as a regression test)."""
    import cv2
    from calweed.data import WeedMap
    ds = WeedMap(fields=["003"], max_items=5)
    for i in range(len(ds)):
        item = ds[i]
        field, name = ds.index[i]
        g = cv2.imread(str(WEEDMAP / field / "groundtruth" / name), cv2.IMREAD_GRAYSCALE)
        ref = np.zeros_like(g, dtype=np.int64)
        ref[g == 149] = 1
        ref[g == 76] = 2
        assert (item["target"] == ref).all()
        assert item["rgb"].shape == (*item["target"].shape, 3) and item["rgb"].dtype == np.uint8


@pytest.mark.skipif(not (WEEDMAP / "003").exists(), reason="WeedMap not linked under data/")
def test_weedmap_columns_split_a_field_into_disjoint_parts():
    from calweed.data import WeedMap
    from calweed.data.weedmap import WEEDMAP_GRID_COLS
    for field, n_cols in WEEDMAP_GRID_COLS.items():
        n = len(WeedMap(fields=[field]))
        assert n % n_cols == 0                               # the grid width divides the patch count
    full = WeedMap(fields=["003"])
    left, right = WeedMap(fields=["003"], columns=[0, 7]), WeedMap(fields=["003"], columns=[7, 13])
    assert (len(left), len(right)) == (5 * 7, 5 * 6)
    assert set(left.index).isdisjoint(right.index) and set(left.index) | set(right.index) == set(full.index)
    assert ("003", "13.png") in left.index and ("003", "12.png") in right.index   # row 1 col 0; row 0 col 12


@pytest.mark.skipif(not (PHENOBENCH / "train").exists(), reason="PhenoBench not linked under data/")
def test_phenobench_partial_classes_fold_into_crop_and_weed():
    from calweed.data import PhenoBench
    ds = PhenoBench(split="train", max_items=3)
    for item in ds:
        assert set(np.unique(item["target"])) <= {0, 1, 2}
        assert item["group"] in {"05-15", "05-26", "06-05"}


def test_resampling_preserves_weed_area_exactly():
    from calweed.data import resample
    rng = np.random.default_rng(0)
    target = np.zeros((100, 100), np.int64)
    for _ in range(40):                                   # small scattered weeds, 1-3 px wide
        y, x = rng.integers(0, 98, 2)
        target[y:y + rng.integers(1, 3), x:x + rng.integers(1, 3)] = 2
    target[40:60, 40:60] = 1
    item = resample({"rgb": np.zeros((100, 100, 3), np.uint8), "target": target}, 0.1)
    assert item["target"].shape == (10, 10)
    # 100 output pixels each stand for 100 input pixels
    assert np.isclose(item["weed_frac"].sum() * 100, (target == 2).sum())


def test_holdout_is_deterministic_disjoint_and_stratified():
    from calweed.data import holdout_split
    names = [f"{d}_{i:05d}.png" for d in ("05-15", "05-26", "06-05") for i in range(100)]
    a = holdout_split(names, 0.2, 0, "holdout", key=lambda n: n[:5])
    b = holdout_split(names, 0.2, 0, "train", key=lambda n: n[:5])
    assert a == holdout_split(names, 0.2, 0, "holdout", key=lambda n: n[:5])
    assert not set(a) & set(b) and len(a) + len(b) == len(names)
    assert all(sum(n.startswith(d) for n in a) == 20 for d in ("05-15", "05-26", "06-05"))


@pytest.mark.skipif(not (WEEDSGALORE / "splits").exists(), reason="WeedsGalore not linked under data/")
def test_weedsgalore_splits_labels_and_rgb():
    from calweed.data import WeedsGalore
    sizes = {s: len(WeedsGalore(split=s)) for s in ("train", "val", "test")}
    assert sizes == {"train": 104, "val": 26, "test": 26}
    assert not set(WeedsGalore(split="train").index) & set(WeedsGalore(split="test").index)
    item = WeedsGalore(split="test", max_items=1)[0]
    assert item["rgb"].shape == (600, 600, 3) and item["rgb"].dtype == np.uint8
    assert set(np.unique(item["target"])) <= {0, 1, 2} and item["gsd_m"] == 0.0025

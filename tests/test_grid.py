from calweed.utils.grid import create_experiment


def test_grid_expands_list_leaves_and_keeps_wrapped_lists_whole():
    runs = create_experiment({"parameters": {"seed": [0, 1],
                                             "superpixels": {"n_segments": [20, 200, 400]},
                                             "taus": [[0.1, 0.2]]}})
    assert len(runs) == 6
    assert all(r["taus"] == [0.1, 0.2] for r in runs)
    assert sorted({r["superpixels"]["n_segments"] for r in runs}) == [20, 200, 400]

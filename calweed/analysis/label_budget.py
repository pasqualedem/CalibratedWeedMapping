"""
A finished `label_budget` run, read back from disk.

results.csv holds one row per draw, cost ratio and strategy, and for the tuned threshold one row per
tie rule (`calweed.spraying.decision.TIE_RULES`). `load_label_budget` keeps the tuned rows of one
rule, so that every strategy has one row per draw and the reports can treat them alike;
`load_tie_rules` returns the tuned rows of every rule, for the sensitivity analysis.
"""
from __future__ import annotations

import os

import pandas as pd

from calweed.spraying.decision import TIE_RULES


def _read(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(run_dir, "results.csv"), keep_default_na=False)
    if "tie" not in df.columns:
        raise ValueError(f"{run_dir} predates the tie rules of threshold tuning (its tuned thresholds are "
                         f"the lowest of the tied ones): rerun it")
    return df


def load_label_budget(run_dir: str, tie: str = TIE_RULES[0]) -> pd.DataFrame:
    """results.csv with the tuned-threshold rows (kind = tune) of tie rule `tie` only."""
    assert tie in TIE_RULES, tie
    df = _read(run_dir)
    return df[(df.kind != "tune") | (df.tie == tie)].drop(columns="tie").reset_index(drop=True)


def load_tie_rules(run_dir: str) -> pd.DataFrame:
    """The tuned-threshold rows of every tie rule (column `tie`)."""
    df = _read(run_dir)
    return df[df.kind == "tune"].reset_index(drop=True)

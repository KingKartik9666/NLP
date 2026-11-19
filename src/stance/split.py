"""Step-6 helpers: a stratified, group-aware 50/50 halving and the one loader for split files.

`guard.split` stratifies on its `target` column only, and its frozen test frame is fingerprinted
over every column, so stratifying by label x source through guard would need a label-derived
column inside the frozen frame (it would then reach `predict_fn` at step 14). Hence this halving;
the holdout half is registered with guard's fingerprint by `scripts/make_splits.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_COLUMNS = ["id", "text", "label", "source", "group"]


def load_split_frame(path: str | Path) -> pd.DataFrame:
    """Read a split CSV exactly as step 14 must: every cell a str, no NA parsing, fixed columns.

    guard's fingerprint hashes values AND dtypes, so the frame registered at step 6 and the one
    handed to guard.final_test at step 14 must both come from this function.
    """
    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df[SPLIT_COLUMNS].reset_index(drop=True)


def stratified_group_halves(
    df: pd.DataFrame, *, strata: list[str], group_col: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `df` into two halves, stratified by `strata`, never splitting a group.

    Groups (not rows) are shuffled within each stratum with numpy's default_rng(seed), after
    sorting by group id so the result does not depend on row order. The first ceil/floor half of
    each stratum's rows goes to the first part; when a stratum has an odd number of groups the
    extra one alternates between the parts (stratum order is sorted), so the totals stay within
    one row of each other when groups are singletons. A group whose rows span two strata raises.
    Returns (first, second), each sorted by id with a fresh index.
    """
    key = df[strata].astype(str).agg("|".join, axis=1)
    per_group = key.groupby(df[group_col]).nunique()
    if (per_group > 1).any():
        bad = per_group[per_group > 1].index.tolist()
        raise ValueError(f"groups {bad[:5]} have rows in more than one stratum")
    group_stratum = key.groupby(df[group_col]).first()
    rng = np.random.default_rng(seed)
    first_groups: set = set()
    extra_to_first = True
    for stratum in sorted(group_stratum.unique()):
        groups = np.array(sorted(group_stratum.index[group_stratum == stratum]))
        groups = groups[rng.permutation(len(groups))]
        k = len(groups) // 2
        if len(groups) % 2:
            k += int(extra_to_first)
            extra_to_first = not extra_to_first
        first_groups.update(groups[:k].tolist())
    in_first = df[group_col].isin(first_groups)
    first = df.loc[in_first].sort_values("id").reset_index(drop=True)
    second = df.loc[~in_first].sort_values("id").reset_index(drop=True)
    return first, second

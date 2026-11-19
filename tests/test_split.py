"""Tests for the stratified, group-aware halving used at pipeline step 6. All data is SYNTHETIC."""

import pandas as pd
import pytest

from stance.split import SPLIT_COLUMNS, load_split_frame, stratified_group_halves


def _frame() -> pd.DataFrame:
    rows = []
    for source, counts in {"a": {"FAVOUR": 11, "AGAINST": 5, "NONE": 8}, "b": {"FAVOUR": 7, "AGAINST": 3, "NONE": 4}}.items():
        for label, n in counts.items():
            for i in range(n):
                rows.append({"id": f"{source}:{label}:{i}", "label": label, "source": source,
                             "group": f"g-{source}-{label}-{i}"})
    df = pd.DataFrame(rows)
    df.loc[df["id"].isin(["a:FAVOUR:0", "a:FAVOUR:1"]), "group"] = "shared"  # one 2-row group
    return df


def test_halves_are_disjoint_and_cover_everything():
    df = _frame()
    first, second = stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=42)
    assert set(first["id"]).isdisjoint(second["id"])
    assert len(first) + len(second) == len(df)


def test_halves_keep_groups_together():
    first, second = stratified_group_halves(_frame(), strata=["label", "source"], group_col="group", seed=42)
    assert set(first["group"]).isdisjoint(second["group"])


def test_halves_are_balanced_within_each_stratum():
    df = _frame().assign(group=lambda d: d["id"])  # singleton groups: exact halving is possible
    first, second = stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=42)
    a = first.groupby(["label", "source"]).size()
    b = second.groupby(["label", "source"]).size().reindex(a.index, fill_value=0)
    assert ((a - b).abs() <= 1).all()
    assert abs(len(first) - len(second)) <= 1  # odd strata alternate their extra row


def test_halves_are_deterministic_and_order_independent():
    df = _frame()
    first, _ = stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=42)
    shuffled = df.sample(frac=1, random_state=7)
    again, _ = stratified_group_halves(shuffled, strata=["label", "source"], group_col="group", seed=42)
    assert sorted(first["id"]) == sorted(again["id"])


def test_halves_depend_on_seed():
    df = _frame()
    a, _ = stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=42)
    b, _ = stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=43)
    assert sorted(a["id"]) != sorted(b["id"])


def test_group_spanning_two_strata_is_an_error():
    df = _frame()
    df.loc[df["id"] == "b:NONE:0", "group"] = "shared"
    with pytest.raises(ValueError, match="more than one stratum"):
        stratified_group_halves(df, strata=["label", "source"], group_col="group", seed=42)


def test_load_split_frame_round_trips_strings(tmp_path):
    df = pd.DataFrame({"id": ["x:007"], "text": ["None"], "label": ["NONE"], "source": ["gwsd"], "group": ["g00001"]})
    path = tmp_path / "f.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    back = load_split_frame(path)
    assert list(back.columns) == SPLIT_COLUMNS
    assert back.iloc[0].to_dict() == df.iloc[0].to_dict()  # "None" stays a string, "007" keeps zeros
    assert all(pd.api.types.is_string_dtype(back[c]) for c in back.columns)
    assert len({str(back[c].dtype) for c in back.columns}) == 1  # one string dtype everywhere


def test_load_split_frame_gives_a_stable_guard_fingerprint(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "guard", Path(__file__).resolve().parents[1] / "ml_pipeline" / "guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    df = pd.DataFrame({"id": ["a", "b"], "text": ["x", ""], "label": ["NONE", "FAVOUR"],
                       "source": ["gwsd", "semeval2016"], "group": ["g1", "g2"], "extra": ["1", "2"]})
    path = tmp_path / "f.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    first = load_split_frame(path)
    first.to_csv(tmp_path / "g.csv", index=False, encoding="utf-8")
    assert guard._fingerprint(first) == guard._fingerprint(load_split_frame(tmp_path / "g.csv"))

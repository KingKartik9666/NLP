"""Run log + results report. Runs are built from SYNTHETIC predictions and never reported."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from stance.metrics import evaluate
from stance.report import aggregate, latest_per_seed, render_markdown, usable_runs, write_report
from stance.runlog import append_run, config_id, make_record, read_runs

LABELS = ["FAVOUR", "AGAINST", "NONE"]


def _metrics(n_wrong: int, langs: list[str] | None = None) -> dict:
    """SYNTHETIC: 6 gold rows, the first n_wrong predictions flipped to NONE (or FAVOUR if NONE)."""
    gold = ["FAVOUR", "FAVOUR", "AGAINST", "AGAINST", "NONE", "NONE"]
    pred = list(gold)
    for i in range(n_wrong):
        pred[i] = "FAVOUR" if gold[i] == "NONE" else "NONE"
    return evaluate(gold, pred, LABELS, langs=langs)


def _record(name: str, seed: int, n_wrong: int, *, model: str = "tfidf", langs=None, extra=None) -> dict:
    config = {"variant": name, "params": {"C": 1.0}, "seed": seed, **(extra or {})}
    return make_record(
        model=model,
        name=name,
        config=config,
        train={"files": {"train.csv": "abc"}, "n_rows": 10},
        dev={"files": {"dev.csv": "def"}, "n_rows": 6},
        metrics=_metrics(n_wrong, langs),
    )


# ---------------------------------------------------------------- runlog


def test_config_id_ignores_seed_only() -> None:
    a = config_id({"x": 1, "seed": 1, "nested": {"b": 2, "a": 1}})
    b = config_id({"nested": {"a": 1, "b": 2}, "seed": 99, "x": 1})
    c = config_id({"x": 2, "seed": 1, "nested": {"b": 2, "a": 1}})
    assert a == b != c


def test_make_record_fields() -> None:
    rec = _record("tfidf_en", 42, 1)
    for key in ("run_id", "timestamp", "model", "name", "seed", "config_id", "config", "train", "dev"):
        assert key in rec
    assert rec["seed"] == 42 and rec["config"]["seed"] == 42
    assert rec["dev"]["metrics"]["macro_f1"] == pytest.approx(_metrics(1)["macro_f1"])
    assert rec["run_id"] != _record("tfidf_en", 42, 1)["run_id"]


def test_make_record_requires_seed_in_config() -> None:
    with pytest.raises(ValueError, match="seed"):
        make_record(model="m", name="n", config={}, train={}, dev={}, metrics=_metrics(0))


def test_append_and_read_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "runs.jsonl"
    assert read_runs(path) == []
    r1, r2 = _record("a", 1, 0), _record("a", 2, 1)
    append_run(path, r1)
    append_run(path, r2)
    assert [r["run_id"] for r in read_runs(path)] == [r1["run_id"], r2["run_id"]]


def test_read_skips_blank_and_malformed_lines(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "runs.jsonl"
    good = _record("a", 1, 0)
    path.write_text("\n" + json.dumps(good) + "\n{not json\n[1, 2]\n", encoding="utf-8")
    runs = read_runs(path)
    assert [r["run_id"] for r in runs] == [good["run_id"]]
    assert "malformed" in caplog.text


# ---------------------------------------------------------------- aggregate


def test_aggregate_zero_runs_is_empty() -> None:
    table = aggregate([])
    assert len(table) == 0


def test_aggregate_one_run_has_no_sd() -> None:
    table = aggregate([_record("a", 1, 1)])
    row = table.iloc[0]
    assert row["n_seeds"] == 1
    assert row["macro_f1_mean"] == pytest.approx(_metrics(1)["macro_f1"])
    assert math.isnan(row["macro_f1_sd"])


def test_aggregate_groups_by_config_and_uses_sample_sd() -> None:
    runs = [_record("a", s, w) for s, w in ((1, 0), (2, 1), (3, 2))] + [_record("b", 1, 0, model="majority")]
    table = aggregate(runs).set_index("name")
    scores = [_metrics(w)["macro_f1"] for w in (0, 1, 2)]
    mean = sum(scores) / 3
    sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / 2)
    assert table.loc["a", "n_seeds"] == 3
    assert table.loc["a", "seeds"] == "1,2,3"
    assert table.loc["a", "macro_f1_mean"] == pytest.approx(mean)
    assert table.loc["a", "macro_f1_sd"] == pytest.approx(sd)
    assert table.loc["b", "model"] == "majority"
    assert table.loc["a", "recall_AGAINST_mean"] == pytest.approx(
        sum(_metrics(w)["per_class"]["AGAINST"]["recall"] for w in (0, 1, 2)) / 3
    )
    assert "balanced_accuracy_mean" in table.columns


def test_aggregate_per_language_columns() -> None:
    langs = ["en", "hi", "bn", "en", "hi", "bn"]
    table = aggregate([_record("a", 1, 2, langs=langs), _record("a", 2, 2, langs=langs)])
    row = table.iloc[0]
    expected = _metrics(2, langs)["per_language"]
    for lang in ("en", "hi", "bn"):
        assert row[f"f1_{lang}_mean"] == pytest.approx(expected[lang]["macro_f1"])
        assert row[f"f1_{lang}_sd"] == pytest.approx(0.0)
    assert row["dev_langs"] == "en,hi,bn"


def test_same_name_different_config_are_separate_rows() -> None:
    runs = [_record("a", 1, 0), _record("a", 1, 1, extra={"data": "v2"})]
    assert len(aggregate(runs)) == 2


def test_rerun_of_same_config_and_seed_is_not_double_counted() -> None:
    old = _record("a", 1, 2)
    old["timestamp"] = "2026-01-01T00:00:00+00:00"
    new = _record("a", 1, 0)  # same config_id + seed, logged later
    other = _record("a", 2, 1)
    kept, dropped = latest_per_seed([new, old, other])
    assert dropped == 1 and [r["run_id"] for r in kept] == [new["run_id"], other["run_id"]]
    row = aggregate([old, new, other]).iloc[0]
    assert row["n_seeds"] == 2 and row["seeds"] == "1,2"
    scores = [_metrics(0)["macro_f1"], _metrics(1)["macro_f1"]]
    assert row["macro_f1_mean"] == pytest.approx(sum(scores) / 2)
    assert row["macro_f1_sd"] == pytest.approx(abs(scores[0] - scores[1]) / math.sqrt(2))


def test_write_report_counts_duplicates(tmp_path: Path) -> None:
    runs_path = tmp_path / "runs.jsonl"
    for _ in range(2):
        append_run(runs_path, _record("a", 1, 0))
    summary = write_report(runs_path, tmp_path / "r.md", tmp_path / "f.png")
    assert summary["n_runs"] == 1 and summary["n_duplicates"] == 1
    assert "1 older record(s)" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_usable_runs_skips_foreign_records() -> None:
    good = _record("a", 1, 0)
    runs, skipped = usable_runs([good, {"run_id": "x", "model": "encoder"}, {"dev": {"metrics": {}}}])
    assert [r["run_id"] for r in runs] == [good["run_id"]] and skipped == 2


# ---------------------------------------------------------------- render / write


def test_render_zero_runs_says_so() -> None:
    md = render_markdown(aggregate([]), n_skipped=0)
    assert "No runs logged" in md


def test_render_marks_single_seed_and_uses_ascii_plus_minus() -> None:
    md = render_markdown(aggregate([_record("a", 1, 1), _record("b", 1, 0), _record("b", 2, 1)]), n_skipped=1)
    assert "n=1, sd n/a" in md
    assert "+-" in md
    assert "1 record(s) skipped" in md
    md.encode("ascii")  # results.md stays ASCII


@pytest.mark.parametrize("n", [0, 1, 4])
def test_write_report_handles_0_1_many(tmp_path: Path, n: int) -> None:
    runs_path = tmp_path / "runs.jsonl"
    langs = ["en", "hi", "bn", "en", "hi", "bn"]
    for i in range(n):
        append_run(runs_path, _record("a" if i < 3 else "b", i, i % 3, langs=langs))
    md, fig = tmp_path / "out" / "results.md", tmp_path / "out" / "figures" / "12_dev_macro_f1.png"
    summary = write_report(runs_path, md, fig)
    assert md.exists()
    assert summary["n_runs"] == n
    if n == 0:
        assert not fig.exists() and summary["figure"] is None
        assert "no figure" in md.read_text(encoding="utf-8").lower()
    else:
        assert fig.exists() and fig.stat().st_size > 1000
        assert summary["n_configs"] == (1 if n < 4 else 2)

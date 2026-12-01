"""scripts/final_test_llm.py on SYNTHETIC frames and a SYNTHETIC guard state (tmp_path): the gate, the
translated-copy checks, the touch/override check and the --compare alignment. No model is loaded and the
real holdout files are never read. Numbers here are never results.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from stance.config import load_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "final_test_llm.py"
RUN = "synthetic_run_s42_x"


def _load():
    spec = importlib.util.spec_from_file_location("mod_final_test_llm", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load()


@pytest.fixture(scope="module")
def base():
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture()
def parent(mod, base):
    guard_frame = pd.DataFrame({"id": ["a1", "a2", "a3"], "text": ["x one", "x two", "x three"],
                                "label": ["FAVOUR", "AGAINST", "NONE"], "source": ["s"] * 3, "group": ["g1", "g2", "g3"]})
    return mod.english_frame(guard_frame, base)


def _copy(code: str, change: dict | None = None) -> pd.DataFrame:
    df = pd.DataFrame({"id": [f"a1#{code}", f"a2#{code}", f"a3#{code}"], "text": ["t1", "t2", "t3"],
                       "label": ["FAVOUR", "AGAINST", "NONE"], "lang": [code] * 3})
    for col, values in (change or {}).items():
        df[col] = values
    return df


def test_refuses_without_gate_flag(mod, capsys):
    assert mod.main(["--run-dir", "runs/does_not_matter"]) == 2
    assert "refusing" in capsys.readouterr().err


def test_english_frame_columns_and_lang(parent):
    assert list(parent.columns) == ["id", "text", "label", "lang"]
    assert set(parent["lang"]) == {"en"}
    assert parent["label"].tolist() == ["FAVOUR", "AGAINST", "NONE"]


def test_translated_frame_takes_parent_labels_and_order(mod, parent, base):
    raw = _copy("hi").iloc[[2, 0, 1]].drop(columns="label")
    out = mod.translated_frame(raw, parent, "hi", base)
    assert out["id"].tolist() == ["a3#hi", "a1#hi", "a2#hi"]
    assert out["label"].tolist() == ["NONE", "FAVOUR", "AGAINST"]
    assert set(out["lang"]) == {"hi"}


@pytest.mark.parametrize("change, message", [
    ({"id": ["a1#hi", "a2#hi", "a9#hi"]}, "not a complete copy"),
    ({"id": ["a1#hi", "a1#hi", "a3#hi"]}, "not a complete copy"),
    ({"id": ["a1#bn", "a2#hi", "a3#hi"]}, "must end with"),
    ({"text": ["t1", " ", "t3"]}, "empty translations"),
    ({"lang": ["hi", "bn", "hi"]}, "lang column"),
    ({"label": ["FAVOUR", "NONE", "NONE"]}, "labels differ"),
])
def test_translated_frame_refuses_bad_copies(mod, parent, base, change, message):
    with pytest.raises(ValueError, match=message):
        mod.translated_frame(_copy("hi", change), parent, "hi", base)


def test_translated_frame_refuses_missing_rows(mod, parent, base):
    with pytest.raises(ValueError, match="not a complete copy"):
        mod.translated_frame(_copy("bn").iloc[:2], parent, "bn", base)


def _state(tmp_path: Path, touches: int, pipeline: str) -> Path:
    (tmp_path / ".guard_state.json").write_text(json.dumps({"test_touches": touches, "test_fingerprint": "f"}))
    (tmp_path / "PIPELINE.md").write_text(pipeline)
    return tmp_path


def test_guard_status_first_touch_needs_no_override(mod, tmp_path):
    assert mod.guard_status(_state(tmp_path, 0, "# pipeline\n"), RUN) == 0


@pytest.mark.parametrize("line", [
    f"- Override: final test - holdout {RUN} pending user answer\n",       # negated
    f"- Override: final test - user approved the holdout once with other_run\n",  # another run
    f"- Override: final test - user approved the 1,000 test inputs with {RUN}\n",  # not the holdout
    f"- Override: final test - user approved the holdout but it does not count {RUN}\n",  # 'not'
])
def test_guard_status_refuses_second_touch_without_matching_approval(mod, tmp_path, line):
    with pytest.raises(SystemExit, match="already scored"):
        mod.guard_status(_state(tmp_path, 1, line), RUN)


def test_guard_status_allows_second_touch_with_holdout_approval(mod, tmp_path):
    line = f"- Override: final test - user approved re-scoring the English holdout once with {RUN}\n"
    assert mod.guard_status(_state(tmp_path, 1, line), RUN) == 1


def test_guard_status_refuses_missing_state(mod, tmp_path):
    with pytest.raises(SystemExit, match="no frozen holdout"):
        mod.guard_status(tmp_path, RUN)


LABELS = ["FAVOUR", "AGAINST", "NONE"]


def _table() -> pd.DataFrame:
    return pd.DataFrame({"id": ["a1", "a2", "a1#hi", "a2#hi"], "lang": ["en", "en", "hi", "hi"],
                         "label": ["FAVOUR", "NONE", "FAVOUR", "NONE"], "pred": ["FAVOUR", "NONE", "NONE", "NONE"]})


def test_load_compare_aligns_by_id_and_compare_with_scores(mod, tmp_path):
    from stance.metrics import evaluate
    from stance.stats import BootstrapSettings

    path = tmp_path / "other_holdout.csv"
    _table().iloc[::-1].assign(pred=["NONE", "NONE", "NONE", "FAVOUR"]).to_csv(path, index=False)
    theirs = mod.load_compare(path, _table(), LABELS)
    # aligned to our row order: a1 FAVOUR (right), a2 NONE (right), a1#hi NONE (wrong), a2#hi NONE (right)
    assert theirs == ["FAVOUR", "NONE", "NONE", "NONE"]
    boot = BootstrapSettings(n_boot=50, seed=1, ci_level=0.95, group_by_base_id=True, pooled=())
    out = mod.compare_with(path.name, theirs, _table(), LABELS, boot)
    slices = out["paired_bootstrap"]["slices"]
    assert out["paired_bootstrap"]["n_groups"] == 2  # a1 and a1#hi share a base id
    assert out["other_metrics"]["accuracy"] == pytest.approx(0.75)
    assert slices["all"]["a"] == pytest.approx(evaluate(_table()["label"], _table()["pred"], LABELS)["macro_f1"])
    assert slices["all"]["b"] == pytest.approx(evaluate(_table()["label"], theirs, LABELS)["macro_f1"])


@pytest.mark.parametrize("mutate, message", [
    (lambda df: df.iloc[:3], "ids differ"),
    (lambda df: pd.concat([df, df.iloc[:1]]), "ids differ"),
    (lambda df: df.assign(label=["NONE", "NONE", "FAVOUR", "NONE"]), "gold labels differ"),
    (lambda df: df.assign(pred=["FAVOUR", "maybe", "NONE", "NONE"]), "outside the labels"),
    (lambda df: df.drop(columns="pred"), "missing columns"),
])
def test_load_compare_refuses_mismatches(mod, tmp_path, mutate, message):
    path = tmp_path / "other_holdout.csv"
    mutate(_table()).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        mod.load_compare(path, _table(), LABELS)


def test_shown_path_outside_repo_does_not_raise(mod, tmp_path):
    assert mod._shown(tmp_path / "x.csv")  # relative or absolute, never ValueError

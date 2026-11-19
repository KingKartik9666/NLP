"""scripts/run_baselines.py end to end on a SYNTHETIC data dir (tmp_path); nothing here is reported."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from stance.runlog import read_runs

ROOT = Path(__file__).resolve().parents[1]
VOCAB = {
    "FAVOUR": "warming serious crisis act now urgent",
    "AGAINST": "warming hoax scam lie exaggerated nonsense",
    "NONE": "weather report rain tomorrow afternoon sunny",
}


def _script():
    spec = importlib.util.spec_from_file_location("run_baselines", ROOT / "scripts" / "run_baselines.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _rows(prefix: str, n: int) -> list[dict]:
    rows = []
    for lab, words in VOCAB.items():
        toks = words.split()
        for i in range(n):
            text = " ".join(toks[(i + k) % len(toks)] for k in range(4))
            rows.append({"id": f"{prefix}:{lab}{i}", "text": text, "label": lab, "source": "syn", "group": f"g{i}"})
    return rows


def _translate(rows: list[dict], lang: str, keep: int | None = None) -> pd.DataFrame:
    """SYNTHETIC 'translation': same text, suffixed id, lang column; `keep` truncates (half-written)."""
    out = [{"id": f"{r['id']}#{lang}", "text": f"{lang} {r['text']}", "label": r["label"], "lang": lang} for r in rows]
    return pd.DataFrame(out[:keep])


@pytest.fixture
def project(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    train, dev = _rows("tr", 9), _rows("dv", 3)
    pd.DataFrame(train).to_csv(data / "train.csv", index=False)
    pd.DataFrame(dev).to_csv(data / "dev.csv", index=False)
    (tmp_path / "settings.yaml").write_text(
        "data_dir: data\ntrain_file: train.csv\ndev_file: dev.csv\ntranslated_langs: [hi, bn]\n"
        "translated_pattern: '{split}_{lang}.csv'\nbacktranslated_dev_pattern: 'dev_{lang}_en.csv'\n"
        f"seeds: [1, 2, 3]\ntfidf_config: '{(ROOT / 'configs' / 'models' / 'tfidf.yaml').as_posix()}'\n"
        "runs_path: out/runs.jsonl\n",
        encoding="utf-8",
    )
    return tmp_path


def _run(project: Path) -> dict:
    return _script().main(
        ["--settings", str(project / "settings.yaml"), "--config", str(ROOT / "configs" / "default.yaml")],
        root=project,
    )


def test_english_only_runs_majority_and_tfidf_and_skips_the_rest(project: Path) -> None:
    result = _run(project)
    runs = read_runs(project / "out" / "runs.jsonl")
    assert sorted(r["name"] for r in runs) == ["majority (most_frequent)"] + ["tfidf train=en"] * 3
    assert {r["seed"] for r in runs if r["model"] == "tfidf"} == {1, 2, 3}
    assert all(set(r["dev"]["metrics"]["per_language"]) == {"en"} for r in runs)
    assert len({r["config_id"] for r in runs if r["model"] == "tfidf"}) == 1
    notes = " ".join(result["notes"])
    assert "variant 3" in notes and "variant 4" in notes and "missing" in notes
    assert len(result["lines"]) == 4


def test_unchanged_rerun_logs_nothing_new(project: Path) -> None:
    first = _run(project)
    second = _run(project)
    assert first["n_new"] == 4 and second["n_new"] == 0
    assert len(read_runs(project / "out" / "runs.jsonl")) == 4
    assert second["lines"] == first["lines"]


def test_translations_used_only_when_complete(project: Path) -> None:
    data = project / "data"
    train, dev = pd.read_csv(data / "train.csv").to_dict("records"), pd.read_csv(data / "dev.csv").to_dict("records")
    _translate(train, "hi").to_csv(data / "train_hi.csv", index=False)
    _translate(dev, "hi").to_csv(data / "dev_hi.csv", index=False)
    _translate(dev, "bn", keep=4).to_csv(data / "dev_bn.csv", index=False)  # still being written
    result = _run(project)
    runs = read_runs(project / "out" / "runs.jsonl")
    tt = [r for r in runs if r["config"]["variant"] == "tfidf_translate_train"]
    assert len(tt) == 3
    assert tt[0]["train"]["langs"] == {"en": 27, "hi": 27}
    assert set(tt[0]["dev"]["metrics"]["per_language"]) == {"en", "hi"}
    assert "dev_bn.csv" not in tt[0]["config"]["dev_files"]
    maj = [r for r in runs if r["model"] == "majority"][0]
    assert set(maj["dev"]["metrics"]["per_language"]) == {"en", "hi"}
    assert any("dev_bn.csv: incomplete" in n for n in result["notes"])


def test_back_translations_enable_translate_test(project: Path) -> None:
    data = project / "data"
    dev = pd.read_csv(data / "dev.csv").to_dict("records")
    bt = _translate(dev, "bn")
    bt["text"] = [r["text"] for r in dev]  # SYNTHETIC English back-translation
    bt.to_csv(data / "dev_bn_en.csv", index=False)
    _run(project)
    runs = read_runs(project / "out" / "runs.jsonl")
    tt = [r for r in runs if r["config"]["variant"] == "tfidf_translate_test"]
    assert len(tt) == 3
    assert set(tt[0]["dev"]["metrics"]["per_language"]) == {"bn"}
    assert tt[0]["dev"]["metrics"]["macro_f1"] > 0.9  # same text as dev, separable vocabulary


def test_holdout_cannot_be_configured_as_dev(project: Path) -> None:
    settings = project / "settings.yaml"
    settings.write_text(settings.read_text(encoding="utf-8").replace("dev.csv", "holdout.csv"), encoding="utf-8")
    (project / "data" / "holdout.csv").write_text("id,text,label\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        _run(project)

"""stance.prediction_inputs and scripts/predict_llm.py on arbitrary id,text CSVs.

Every input file here is SYNTHETIC (written to tmp_path); the AISoMe test data is never read.
predict_llm.py runs with a tiny RANDOM in-process Qwen3 on CPU; its labels are never results.
"""

from __future__ import annotations

import importlib.util
import json
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
from _tiny import synthetic_frame
from _tiny_llm import base_mapping, make_tiny_llm_dir, write_yaml

from stance.prediction_inputs import InputOptions, lang_from_script, load_prediction_inputs
from stance.runlog import read_runs

ROOT = Path(__file__).resolve().parents[1]
# NFC already, so clean_text leaves them unchanged (it NFC-normalises, e.g. Bengali nukta letters)
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन गंभीर है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _csv(path: Path, rows: list[dict]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


ID_TEXT = [  # SYNTHETIC comments: id, text, expected (lang, lang_source)
    ("a1", HI, ("hi", "detected")),
    ("a2", BN, ("bn", "detected")),
    ("a3", f"climate change {HI}", ("hi", "detected")),        # Hindi with English words
    ("a4", "climate change is a hoax", ("und", "undetected")),  # Latin: Romanized or English, no language
    ("a5", "", ("und", "undetected")),
    ("a6", f"{HI} and {BN}", ("und", "undetected")),            # two Indic scripts
    ("a7", "Sooooo true https://example.org/x", ("und", "undetected")),
]


def test_lang_from_script() -> None:
    assert lang_from_script(HI) == ("hi", "devanagari")
    assert lang_from_script(BN) == ("bn", "bengali")
    assert lang_from_script(f"so {BN}") == ("bn", "mixed")
    assert lang_from_script("pani bahut garam hai") == (None, "latin")
    assert lang_from_script("") == (None, "empty")
    assert lang_from_script("123 !!") == (None, "other")


def test_id_text_file_gets_detected_lang_raw_id_and_cleaning(tmp_path: Path) -> None:
    path = _csv(tmp_path / "gold.csv", [{"id": f" {i} ", "text": t} for i, t, _ in ID_TEXT])
    frame, info = load_prediction_inputs(path)
    assert list(frame.columns) == ["id", "raw_id", "lang", "lang_source", "text"]
    assert frame["id"].tolist() == [i for i, _, _ in ID_TEXT] == frame["raw_id"].tolist()  # stripped; raw_id = id
    assert list(zip(frame["lang"], frame["lang_source"])) == [e for _, _, e in ID_TEXT]
    assert frame["text"].iat[6] == "Soo true <url>"  # stance.normalize.clean_text, as for training text
    assert info["text_cleaned"] and info["n_text_changed_by_cleaning"] == 1 and info["n_empty_text"] == 1
    assert not info["lang_given"] and not info["raw_id_given"] and info["undetected_lang"] == "und"
    assert info["lang_counts"] == {"bn": 1, "hi": 2, "und": 4}
    assert info["lang_source_counts"] == {"detected": 3, "undetected": 4}
    assert info["scripts"] == {"bengali": 1, "devanagari": 1, "empty": 1, "latin": 2, "mixed": 2}
    custom, _ = load_prediction_inputs(path, InputOptions(undetected_lang="xx", clean_text=False))
    assert custom["lang"].iat[3] == "xx" and custom["text"].iat[6] == ID_TEXT[6][1]


def test_processed_table_is_used_as_is(tmp_path: Path) -> None:
    rows = [{"id": "hi-1", "raw_id": "1", "lang": "hi", "text": "Sooooo #true"},
            {"id": "bn-1", "raw_id": "1", "lang": "bn", "text": BN}]  # raw ids repeat across languages
    path = _csv(tmp_path / "processed.csv", rows)
    frame, info = load_prediction_inputs(path)
    assert frame["text"].tolist() == ["Sooooo #true", BN] and not info["text_cleaned"]
    assert frame["lang_source"].tolist() == ["given", "given"] and frame["raw_id"].tolist() == ["1", "1"]
    forced, info = load_prediction_inputs(path, InputOptions(clean_text=True))
    assert forced["text"].iat[0] == "Soo true" and info["n_text_changed_by_cleaning"] == 1


def test_custom_column_names(tmp_path: Path) -> None:
    path = _csv(tmp_path / "x.csv", [{"ID": "7", "Comment": HI}, {"ID": "8", "Comment": BN}])
    frame, info = load_prediction_inputs(path, InputOptions(id_column="ID", text_column="Comment"))
    assert frame["id"].tolist() == ["7", "8"] and frame["lang"].tolist() == ["hi", "bn"]
    assert info["id_column"] == "ID"


@pytest.mark.parametrize("rows,match", [
    ([{"id": "a", "text": "x"}, {"id": "a ", "text": "y"}], "duplicate ids"),
    ([{"id": "a", "text": "x"}, {"id": " ", "text": "y"}], "no id"),
    ([{"id": "a", "comment": "x"}], "missing columns"),
    ([{"id": "a", "raw_id": "1", "lang": " ", "text": "x"}], "blank lang"),
    ([{"id": "a", "raw_id": "1", "lang": "hi", "text": "x"}, {"id": "b", "raw_id": "1", "lang": "hi", "text": "y"}],
     "duplicate ids"),
    ([{"id": "a", "raw_id": "1", "text": HI}, {"id": "b", "raw_id": "1", "text": BN}], "duplicate ids"),
])
def test_bad_inputs_are_refused(tmp_path: Path, rows: list[dict], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        load_prediction_inputs(_csv(tmp_path / "bad.csv", rows))


def test_repeated_ids_only_with_allow_duplicate_ids(tmp_path: Path) -> None:
    """The hosted app's warn mode reads an upload whose ids repeat; predict_llm.py's default refuses it."""
    path = _csv(tmp_path / "rep.csv", [{"id": "1", "text": HI}, {"id": " 1", "text": BN}, {"id": "2", "text": BN}])
    with pytest.raises(ValueError, match="duplicate ids"):
        load_prediction_inputs(path)
    frame, info = load_prediction_inputs(path, InputOptions(allow_duplicate_ids=True))
    assert frame["id"].tolist() == ["1", "1", "2"] and frame["lang"].tolist() == ["hi", "bn", "bn"]
    assert info["n_rows"] == 3
    blank = _csv(tmp_path / "blank.csv", [{"id": "1", "text": HI}, {"id": " ", "text": BN}])
    with pytest.raises(ValueError, match="no id"):  # blank ids are refused either way
        load_prediction_inputs(blank, InputOptions(allow_duplicate_ids=True))


# ---- predict_llm.py on an id,text file (tiny RANDOM model on CPU) ---------------------------------

@pytest.fixture(scope="module")
def zeroshot_run(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("predict_id_text")
    model = make_tiny_llm_dir(tmp / "tiny_qwen3")
    data = tmp / "data"
    data.mkdir()
    dev = synthetic_frame(6, ["en"], "dv")
    dev.drop(columns="lang").to_csv(data / "dev.csv", index=False)
    for lang in ("hi", "bn"):
        dev.assign(id=dev["id"] + f"#{lang}", lang=lang).to_csv(data / f"dev_{lang}.csv", index=False)
    cfg = write_yaml(tmp / "zs.yaml", base_mapping(model, tmp, kind="llm-zeroshot"))
    assert _load(ROOT / "scripts" / "llm_eval.py").main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    inputs = _csv(tmp / "gold_id_text.csv", [{"id": i, "text": t} for i, t, _ in ID_TEXT])
    return {"tmp": tmp, "data": data, "run_dir": Path(read_runs(tmp / "runs.jsonl")[-1]["run_dir"]), "inputs": inputs}


def _predict(world: dict, *extra: str) -> int:
    return _load(ROOT / "scripts" / "predict_llm.py").main(
        ["--run-dir", str(world["run_dir"]), "--inputs", str(world["inputs"]), "--out-dir", str(world["tmp"] / "pred"),
         "--data-dir", str(world["data"]), "--i-have-gate-c", *extra])


def test_predict_llm_accepts_an_id_text_csv(zeroshot_run: dict) -> None:
    w, run_id = zeroshot_run, zeroshot_run["run_dir"].name
    assert _predict(w, "--out-name", "gold") == 0
    pred = w["tmp"] / "pred"
    assert sorted(p.name for p in pred.glob(f"{run_id}_gold*")) == [
        f"{run_id}_gold{s}" for s in (".csv", "_meta.json", "_submission_all.csv", "_submission_bn.csv",
                                      "_submission_hi.csv", "_submission_und.csv")]
    table = pd.read_csv(pred / f"{run_id}_gold.csv", dtype=str, keep_default_na=False)
    assert table["id"].tolist() == [i for i, _, _ in ID_TEXT] == table["raw_id"].tolist()
    assert list(zip(table["lang"], table["lang_source"])) == [e for _, _, e in ID_TEXT]
    combined = pd.read_csv(pred / f"{run_id}_gold_submission_all.csv", dtype=str)
    assert list(combined.columns) == ["ID", "Label"]  # configs/default.yaml submission_header
    assert combined["ID"].tolist() == table["id"].tolist() and combined["Label"].tolist() == table["label"].tolist()
    meta = json.loads((pred / f"{run_id}_gold_meta.json").read_text(encoding="utf-8"))
    assert meta["out_name"] == "gold" and meta["overrides"] == {} and meta["n_rows"] == len(ID_TEXT)
    assert meta["input"]["lang_given"] is False and meta["input"]["text_cleaned"] is True
    assert meta["input"]["lang_source_counts"] == {"detected": 3, "undetected": 4}
    assert not list(pred.glob(f"{run_id}_test*"))  # the default test file names are untouched


def test_predict_llm_overrides_keep_the_labels(zeroshot_run: dict) -> None:
    w, run_id = zeroshot_run, zeroshot_run["run_dir"].name
    assert _predict(w, "--out-name", "plain") == 0
    assert _predict(w, "--out-name", "rows", "--label-head", "label_rows", "--batch-size", "1") == 0
    pred = w["tmp"] / "pred"
    plain = pd.read_csv(pred / f"{run_id}_plain.csv")
    rows = pd.read_csv(pred / f"{run_id}_rows.csv")
    assert rows["label"].tolist() == plain["label"].tolist()
    probs = [c for c in plain.columns if c.startswith("p_")]
    assert (rows[probs] - plain[probs]).abs().max().max() < 1e-4
    assert rows["label_mass"].round(6).eq(1.0).all()
    meta = json.loads((pred / f"{run_id}_rows_meta.json").read_text(encoding="utf-8"))
    assert meta["overrides"] == {"label_head": {"run": "full", "local": "label_rows"},
                                 "eval_batch_size": {"run": 3, "local": 1}}
    assert meta["batch_size"] == 1 and meta["inference"]["label_head"] == "label_rows"


def test_predict_llm_refuses_bad_overrides_and_names_before_reading_inputs(zeroshot_run: dict) -> None:
    w, run_id = zeroshot_run, zeroshot_run["run_dir"].name
    with pytest.raises(SystemExit, match="refused"):
        _predict(w, "--out-name", "cpuembed", "--embed-on-cpu")
    with pytest.raises(SystemExit, match="out-name"):
        _predict(w, "--out-name", "../escape")
    assert not list((w["tmp"] / "pred").glob(f"{run_id}_cpuembed*"))

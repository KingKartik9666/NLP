"""stance.submission_check and scripts/validate_submission.py on SYNTHETIC files only.

Every input and output here is written to tmp_path; the AISoMe test data, the holdout and any gold
file are never read. predict_llm.py runs with a tiny RANDOM in-process Qwen3 on CPU (as in
tests/test_prediction_inputs.py); its labels are never results.
"""

from __future__ import annotations

import importlib.util
import json
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny_llm import base_mapping, make_tiny_llm_dir, write_yaml

from stance import submission_check as sc
from stance.config import load_config
from stance.prediction_inputs import load_prediction_inputs
from stance.runlog import read_runs
from stance.serve import details_csv, labels_csv, parse_upload
from stance.serve_config import load_deploy_settings
from stance.submission import write_submission

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs" / "submission.yaml"
DEPLOY = ROOT / "deploy" / "config.yaml"
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन गंभीर है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")
LOCAL_LABELS = {"hi": ["FAVOUR", "AGAINST", "NONE"], "bn": ["NONE", "NONE", "FAVOUR"]}
FRAME = ["id", "raw_id", "lang", "lang_source"]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VALIDATE = _load(ROOT / "scripts" / "validate_submission.py")


def _processed(path: Path) -> Path:
    """SYNTHETIC stand-in for the processed test table: raw ids 1..3 repeat across hi and bn, like the real one."""
    rows = [{"id": f"{lang}-{i}", "raw_id": str(i), "lang": lang, "text": text, "is_blank": "False"}
            for lang, text in (("hi", HI), ("bn", BN)) for i in (1, 2, 3)]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def _id_text(path: Path) -> Path:
    """SYNTHETIC id,text upload with an extra gold-like column that must never be read."""
    rows = [{"ID ": "a1", "Text": HI, "label": "FAVOUR"}, {"ID ": "a2", "Text": BN, "label": "AGAINST"},
            {"ID ": "a3", "Text": "climate change is a hoax", "label": "AGAINST"}]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def _upload_with_extra_columns(path: Path) -> Path:
    """SYNTHETIC id,text upload that ALSO has lang / raw_id / label columns the app ignores: a blank and a
    wrong lang, a raw_id that repeats, a gold-like label. predict_llm.py would use lang and raw_id."""
    rows = [{"id": "u1", "text": HI, "lang": "", "raw_id": "7", "label": "FAVOUR"},
            {"id": "u2", "text": BN, "lang": "hi", "raw_id": "7", "label": "AGAINST"},
            {"id": "u3", "text": "warming is a scam", "lang": "bn", "raw_id": "8", "label": "AGAINST"}]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def _local_files(inputs: Path, out_dir: Path) -> dict[str, Path]:
    """Per-language files exactly as predict_llm.py writes them (groupby lang, input order, raw_id)."""
    table = pd.read_csv(inputs, dtype=str, keep_default_na=False)
    base = load_config(ROOT / "configs" / "default.yaml")
    paths = {}
    for lang, part in table.groupby("lang", sort=True):
        paths[lang] = out_dir / f"run_submission_{lang}.csv"
        write_submission(part["raw_id"].tolist(), LOCAL_LABELS[lang], paths[lang], base)
    return paths


def _prediction_table(inputs: Path, path: Path) -> Path:
    """SYNTHETIC stand-in for predict_llm.py's <run_id>_test.csv with LOCAL_LABELS (p_ columns are placeholders)."""
    table = pd.read_csv(inputs, dtype=str, keep_default_na=False)[["id", "raw_id", "lang"]]
    table["label"] = [lab for lang in table["lang"].unique() for lab in LOCAL_LABELS[lang]]
    for lab in ("FAVOUR", "AGAINST", "NONE"):
        table[f"p_{lab}"] = 1 / 3
    table.to_csv(path, index=False, encoding="utf-8")
    return path


def _validate(capsys, *argv: str) -> tuple[int, str, str]:
    rc = VALIDATE.main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


def _spy_read_csv(monkeypatch) -> list[dict]:
    """Record the keyword arguments of every pd.read_csv call made by stance.submission_check."""
    calls: list[dict] = []
    real = pd.read_csv

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(sc.pd, "read_csv", spy)
    return calls


def _data_columns(calls: list[dict]) -> set[str]:
    """Columns loaded by the data reads (the header-only read has nrows=0)."""
    reads = [c for c in calls if c.get("nrows") != 0]
    assert reads, "no data read recorded"
    return {col for c in reads for col in c["usecols"]}


# ---- the spec agrees with the files it mirrors ---------------------------------------------------

def test_spec_matches_default_and_deploy_configs() -> None:
    spec = sc.load_spec(SPEC)
    base = load_config(ROOT / "configs" / "default.yaml")
    deploy = yaml.safe_load(DEPLOY.read_text(encoding="utf-8"))
    assert spec.labels == base.labels
    assert spec.profile("local").header == tuple(base.submission_header)
    assert spec.profile("app").header == tuple(deploy["output"]["header"])
    assert (spec.id_column, spec.text_column) == (deploy["input"]["id_column"], deploy["input"]["text_column"])
    assert spec.undetected_lang == deploy["input"]["undetected_lang"]
    assert spec.profile().name == "local" and spec.profile("local").id_from == "raw_id"
    assert spec.profile("local").optional_columns == ("lang", "raw_id")
    assert spec.profile("app").optional_columns == ()
    assert spec.profile("app").allow_repeated_ids == (deploy["input"]["on_duplicate_ids"] == "warn")
    assert spec.profile("local").allow_repeated_ids is False  # predict_llm.py refuses repeated ids


@pytest.mark.parametrize("change, error", [
    (lambda r: r.update(extra=1), KeyError),
    (lambda r: r["input"].pop("text_column"), KeyError),
    (lambda r: r["profiles"]["local"].pop("optional_columns"), KeyError),
    (lambda r: r["profiles"]["app"].update(order="sorted"), ValueError),
    (lambda r: r["profiles"]["app"].update(id_from="text"), ValueError),
    (lambda r: r["profiles"]["app"].update(header=["id"]), ValueError),
    (lambda r: r["profiles"]["app"].update(optional_columns=["label"]), ValueError),
    (lambda r: r["profiles"]["app"].update(optional_columns="lang"), ValueError),
    (lambda r: r["profiles"]["app"].pop("formula_escape"), KeyError),
    (lambda r: r["profiles"]["app"].update(formula_escape="yes"), ValueError),
    (lambda r: r["profiles"]["app"].pop("allow_repeated_ids"), KeyError),
    (lambda r: r["profiles"]["app"].update(allow_repeated_ids="yes"), ValueError),
    (lambda r: r["profiles"]["app"].update(order="any"), ValueError),  # repeated ids need order 'input'
    (lambda r: r.update(labels=["FAVOUR", "FAVOUR"]), ValueError),
    (lambda r: r.update(default_profile="kaggle"), ValueError),
])
def test_spec_refuses_bad_settings(change, error) -> None:
    raw = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    change(raw)
    with pytest.raises(error):
        sc.spec_from_mapping(raw)


# ---- the input is read the way each writer reads it ----------------------------------------------

def test_local_profile_reads_inputs_like_predict_llm(tmp_path: Path) -> None:
    spec = sc.load_spec(SPEC)
    for path in (_processed(tmp_path / "table.csv"), _upload_with_extra_columns(tmp_path / "plain.csv")):
        if path.name == "plain.csv":  # blank lang: predict_llm.py refuses it, and so does the validator
            with pytest.raises(ValueError, match="blank lang"):
                load_prediction_inputs(path)
            with pytest.raises(ValueError, match="blank lang"):
                sc.read_inputs(path, spec, spec.profile("local"))
            continue
        ours = sc.read_inputs(path, spec, spec.profile("local"))
        theirs, _ = load_prediction_inputs(path)
        pd.testing.assert_frame_equal(ours, theirs[FRAME])


def test_local_profile_with_capitalised_lang_detects_like_predict_llm(tmp_path: Path) -> None:
    path = tmp_path / "caps.csv"
    pd.DataFrame({"id": ["c1", "c2"], "text": [HI, BN], "Lang": ["bn", "hi"]}).to_csv(path, index=False)
    spec = sc.load_spec(SPEC)
    ours = sc.read_inputs(path, spec, spec.profile("local"))
    theirs, _ = load_prediction_inputs(path)  # 'Lang' is not 'lang': the language is detected
    pd.testing.assert_frame_equal(ours, theirs[FRAME])
    assert ours["lang"].tolist() == ["hi", "bn"] and set(ours["lang_source"]) == {"detected"}


def test_app_profile_reads_inputs_like_the_hosted_app(tmp_path: Path) -> None:
    spec = sc.load_spec(SPEC)
    path = _upload_with_extra_columns(tmp_path / "upload.csv")
    ours = sc.read_inputs(path, spec, spec.profile("app"))
    app = parse_upload(path.read_bytes(), load_deploy_settings(DEPLOY)).frame
    assert ours["id"].tolist() == app["id"].tolist() == ours["raw_id"].tolist()
    assert ours["lang"].tolist() == app["lang"].tolist() == ["hi", "bn", "und"]
    assert ours["lang_source"].tolist() == app["lang_source"].tolist()


def test_given_lang_means_the_text_column_is_never_loaded(tmp_path: Path, monkeypatch) -> None:
    calls = _spy_read_csv(monkeypatch)
    spec = sc.load_spec(SPEC)
    sc.read_inputs(_processed(tmp_path / "table.csv"), spec, spec.profile("local"))
    assert _data_columns(calls) == {"id", "lang", "raw_id"}


def test_app_profile_loads_only_id_and_text(tmp_path: Path, monkeypatch) -> None:
    calls = _spy_read_csv(monkeypatch)
    spec = sc.load_spec(SPEC)
    sc.read_inputs(_upload_with_extra_columns(tmp_path / "upload.csv"), spec, spec.profile("app"))
    assert _data_columns(calls) == {"id", "text"}


# ---- valid files pass ----------------------------------------------------------------------------

def test_local_per_language_files_pass(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    files = _local_files(inputs, tmp_path)
    for lang, path in files.items():
        rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(path), "--lang", lang,
                               "--expect-rows", f"{lang}=3", "--report", str(tmp_path / f"{lang}.json"))
        assert rc == 0, out
        assert out.startswith("OK") and f"rows per language: {lang} 3" in out
    report = json.loads((tmp_path / "bn.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["labels"] == {"FAVOUR": 1, "AGAINST": 0, "NONE": 2}
    assert report["warnings"] == ["labels never predicted: ['AGAINST']"]


def test_app_labels_file_passes_and_gold_column_is_never_loaded(tmp_path: Path, capsys, monkeypatch) -> None:
    inputs = _id_text(tmp_path / "upload.csv")
    base = load_config(ROOT / "configs" / "default.yaml")
    details = pd.DataFrame({"id": ["a1", "a2", "a3"], "label": ["FAVOUR", "NONE", "AGAINST"]})
    (tmp_path / "labels.csv").write_text(labels_csv(details, ["id", "label"], base, escape=True), encoding="utf-8")
    calls = _spy_read_csv(monkeypatch)
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "labels.csv"),
                           "--profile", "app")
    assert rc == 0, out
    assert "rows per language: bn 1 hi 1 und 1" in out
    assert "labels: FAVOUR 1 (33.3%) AGAINST 1 (33.3%) NONE 1 (33.3%)" in out
    assert "label" not in _data_columns(calls)


def test_app_labels_file_for_an_upload_with_extra_columns_passes(tmp_path: Path, capsys) -> None:
    inputs = _upload_with_extra_columns(tmp_path / "upload.csv")
    (tmp_path / "labels.csv").write_text("id,label\nu1,FAVOUR\nu2,NONE\nu3,AGAINST\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "labels.csv"),
                           "--profile", "app", "--expect-rows", "hi=1", "--expect-rows", "bn=1")
    assert rc == 0, out
    assert "rows per language: bn 1 hi 1 und 1" in out


# ---- invalid files fail with a named reason ------------------------------------------------------

GOOD_HI = "ID,Label\n1,FAVOUR\n2,AGAINST\n3,NONE\n"


@pytest.mark.parametrize("body, message", [
    ("ID,Label\n1,FAVOUR\n2,AGAINST\n", "missing from the output: '3'"),
    (GOOD_HI + "4,NONE\n", "not in the input: '4'"),
    ("ID,Label\n1,FAVOUR\n2,AGAINST\n2,AGAINST\n3,NONE\n", "duplicate ids: '2'"),
    ("ID,Label\n2,AGAINST\n1,FAVOUR\n3,NONE\n", "not in input order (first difference at data row 1"),
    ("ID,Label\n1,favour\n2,AGAINST\n3,NONE\n", "labels outside"),
    ("ID,Label\n1,NEUTRAL\n2,AGAINST\n3,NONE\n", "'NEUTRAL' x1"),
    ("ID,Label\n1,\n2,AGAINST\n3,NONE\n", "'' x1"),
    ("ID,Label\n1,FAVOUR \n2,AGAINST\n3,NONE\n", "'FAVOUR ' x1"),
    ("id,label\n1,FAVOUR\n2,AGAINST\n3,NONE\n", "differs only in case"),
    ("\ufeff" + GOOD_HI, "byte-order mark"),
    ("ID,Label\n1,FAVOUR,0.9\n2,AGAINST\n3,NONE\n", "exactly 2 fields (lines 2)"),
    ("ID,Label\n 1,FAVOUR\n2,AGAINST\n3,NONE\n", "surrounding spaces"),
    ("ID,Label\n,FAVOUR\n1,FAVOUR\n2,AGAINST\n3,NONE\n", "blank id"),
    ("", "empty file"),
])
def test_broken_outputs_fail(tmp_path: Path, capsys, body: str, message: str) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_bytes(body.encode("utf-8"))
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"), "--lang", "hi")
    assert rc == 1 and out.startswith("FAIL")
    assert message in out, out


def test_expected_rows_of_an_absent_language_fail(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    files = _local_files(inputs, tmp_path)
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(files["bn"]), "--lang", "bn",
                           "--expect-rows", "hi=3")
    assert rc == 1 and "lang hi: 0 rows, expected 3" in out


def test_app_profile_expects_the_apps_formula_escaped_ids(tmp_path: Path, capsys) -> None:
    """Ids a spreadsheet would run (= + - @, not plain numbers) come back as '<id> from the app's own writer."""
    inputs = tmp_path / "upload.csv"
    pd.DataFrame({"id": ["=1+1", "@a", "-5", "b"], "text": [HI, BN, HI, BN]}).to_csv(inputs, index=False)
    base = load_config(ROOT / "configs" / "default.yaml")
    details = pd.DataFrame({"id": ["=1+1", "@a", "-5", "b"], "label": ["NONE", "FAVOUR", "AGAINST", "NONE"]})
    (tmp_path / "labels.csv").write_text(labels_csv(details, ["id", "label"], base, escape=True), encoding="utf-8")
    assert (tmp_path / "labels.csv").read_text(encoding="utf-8").splitlines()[1:3] == ["'=1+1,NONE", "'@a,FAVOUR"]
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "labels.csv"), "--profile", "app")
    assert rc == 0, out
    assert "warning: 2 input ids start with a spreadsheet formula character" in out
    (tmp_path / "raw.csv").write_text("id,label\n=1+1,NONE\n@a,FAVOUR\n-5,AGAINST\nb,NONE\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "raw.csv"), "--profile", "app")
    assert rc == 1 and "2 input ids missing from the output: \"'=1+1\", \"'@a\"" in out
    raw = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    raw["profiles"]["app"]["formula_escape"] = False
    plain = sc.spec_from_mapping(raw)
    frame = sc.read_inputs(inputs, plain, plain.profile("app"))
    report = sc.check_submission(sc.expected_rows(frame, plain.profile("app")),
                                 sc.parse_output((tmp_path / "raw.csv").read_bytes()), plain.profile("app"), plain.labels)
    assert report.ok and not report.warnings


def test_app_profile_follows_the_deploy_formula_setting() -> None:
    deploy = yaml.safe_load(DEPLOY.read_text(encoding="utf-8"))
    assert sc.load_spec(SPEC).profile("app").formula_escape == bool(deploy["output"]["escape_formula_ids"])
    assert sc.load_spec(SPEC).profile("local").formula_escape is False


def test_predictions_table_tells_the_hi_and_bn_files_apart(tmp_path: Path, capsys) -> None:
    """Both per-language files use raw ids 1..3, so only the label cross-check catches a swapped file."""
    inputs = _processed(tmp_path / "inputs.csv")
    files = _local_files(inputs, tmp_path)
    table = _prediction_table(inputs, tmp_path / "run_test.csv")
    for lang in ("hi", "bn"):
        rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(files[lang]), "--lang", lang,
                               "--predictions", str(table))
        assert rc == 0, out
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(files["bn"]), "--lang", "hi")
    assert rc == 0  # without the table the swap is invisible: same ids, same order
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(files["bn"]), "--lang", "hi",
                           "--predictions", str(table))
    assert rc == 1 and "3 labels differ from the predictions table" in out and "'1: NONE vs FAVOUR'" in out


def test_predictions_table_must_cover_the_output(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    files = _local_files(inputs, tmp_path)
    table = pd.read_csv(_prediction_table(inputs, tmp_path / "t.csv"), dtype=str)
    table[table["raw_id"] != "3"].to_csv(tmp_path / "short.csv", index=False)
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(files["hi"]), "--lang", "hi",
                           "--predictions", str(tmp_path / "short.csv"))
    assert rc == 1 and "1 output ids are not in the predictions table: '3'" in out


@pytest.mark.parametrize("name, columns, message", [
    ("dev_like.csv", {"id": ["1"], "raw_id": ["1"], "lang": ["hi"], "label": ["FAVOUR"]}, "not a prediction table"),
    ("teacher_gold.csv", {"id": ["1"], "label": ["FAVOUR"]}, "refused"),
    ("run_test.csv", {"id": ["1"], "lang": ["hi"], "p_FAVOUR": [1.0], "p_AGAINST": [0.0], "p_NONE": [0.0]},
     "missing columns ['raw_id', 'label']"),
])
def test_bad_predictions_tables_cannot_be_used(tmp_path: Path, capsys, name: str, columns: dict, message: str) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    files = _local_files(inputs, tmp_path)
    pd.DataFrame(columns).to_csv(tmp_path / name, index=False)
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(files["hi"]), "--lang", "hi",
                           "--predictions", str(tmp_path / name))
    assert rc == 2 and message in err, err


def test_app_details_file_is_a_valid_predictions_table(tmp_path: Path, capsys) -> None:
    inputs = tmp_path / "upload.csv"
    pd.DataFrame({"id": ["=x", "b"], "text": [HI, BN]}).to_csv(inputs, index=False)
    base = load_config(ROOT / "configs" / "default.yaml")
    details = pd.DataFrame({"id": ["=x", "b"], "label": ["AGAINST", "NONE"], "lang": ["hi", "bn"],
                            "p_FAVOUR": [0.1, 0.2], "p_AGAINST": [0.8, 0.1], "p_NONE": [0.1, 0.7]})
    (tmp_path / "labels.csv").write_text(labels_csv(details, ["id", "label"], base, escape=True), encoding="utf-8")
    (tmp_path / "details.csv").write_text(details_csv(details, 6, escape=True), encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "labels.csv"), "--profile", "app",
                           "--predictions", str(tmp_path / "details.csv"))
    assert rc == 0, out


# ---- the app with repeated ids (hi and bn both numbered 1..n in ONE upload): matched by row order ---

HI_BN_PREDS = ["FAVOUR", "AGAINST", "NONE", "NONE", "NONE", "FAVOUR"]  # SYNTHETIC, never results


def _hi_bn_upload(path: Path, n: int = 3) -> Path:
    """SYNTHETIC teacher-like upload: n Hindi rows then n Bengali rows, both numbered 1..n, plus a gold-like column."""
    rows = [{"id": str(i), "text": f"{text} {i}", "label": "FAVOUR"} for text in (HI, BN) for i in range(1, n + 1)]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    return path


def _app_outputs(inputs: Path, preds: list[str], out_dir: Path) -> tuple[Path, Path]:
    """labels.csv and details.csv exactly as the app writes them (stance.serve), with SYNTHETIC scores."""
    from stance.serve import assemble_details, repeats_allowed

    settings = load_deploy_settings(DEPLOY)
    frame = parse_upload(inputs.read_bytes(), settings).frame
    scored = pd.DataFrame({"id": frame["id"], "lang": frame["lang"], "pred": preds, "p_FAVOUR": 0.5,
                           "p_AGAINST": 0.3, "p_NONE": 0.2, "label_mass": 0.99, "truncated": False})
    details = assemble_details(frame, scored, ["FAVOUR", "AGAINST", "NONE"], settings.input.empty_text_label)
    base = load_config(ROOT / "configs" / "default.yaml")
    labels_path, details_path = out_dir / "labels.csv", out_dir / "details.csv"
    labels_path.write_text(labels_csv(details, settings.output.header, base, escape=True,
                                      allow_repeated_ids=repeats_allowed(settings)), encoding="utf-8")
    details_path.write_text(details_csv(details, 6, escape=True), encoding="utf-8")
    return labels_path, details_path


NO_FALSE_ID_REPORTS = ("missing from the output", "not in the input", "duplicate ids")


def test_app_file_with_repeated_ids_validates_by_row_order(tmp_path: Path, capsys) -> None:
    inputs = _hi_bn_upload(tmp_path / "upload.csv")
    labels, details = _app_outputs(inputs, HI_BN_PREDS, tmp_path)
    assert labels.read_text(encoding="utf-8").splitlines()[1:] == ["1,FAVOUR", "2,AGAINST", "3,NONE", "1,NONE",
                                                                   "2,NONE", "3,FAVOUR"]
    rc, out, err = _validate(capsys, "--inputs", str(inputs), "--output", str(labels), "--profile", "app",
                             "--expect-rows", "hi=3", "--expect-rows", "bn=3", "--predictions", str(details),
                             "--report", str(tmp_path / "r.json"))
    assert rc == 0, out + err
    assert "rows matched by: row order" in out and "rows per language: bn 3 hi 3" in out
    assert "warning: 3 input ids repeat (6 rows share an id, e.g. '1')" in out
    assert "labels[hi]: FAVOUR 1 (33.3%) AGAINST 1 (33.3%) NONE 1 (33.3%)" in out  # per language by position
    assert not any(text in out for text in NO_FALSE_ID_REPORTS)
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["matched_by"] == "row order"


def test_swapped_hi_and_bn_halves_are_caught_only_by_the_predictions_check(tmp_path: Path, capsys) -> None:
    """Same ids in the same order (1..3, 1..3): only the row-by-row label check against details.csv sees a swap."""
    inputs = _hi_bn_upload(tmp_path / "upload.csv")
    labels, details = _app_outputs(inputs, HI_BN_PREDS, tmp_path)
    rows = labels.read_text(encoding="utf-8").splitlines()
    swapped = tmp_path / "swapped.csv"
    swapped.write_text("\n".join([rows[0], *rows[4:], *rows[1:4]]) + "\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(swapped), "--profile", "app")
    assert rc == 0, out  # ids alone cannot tell the halves apart
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(swapped), "--profile", "app",
                           "--predictions", str(details))
    assert rc == 1 and "6 labels differ from the predictions table at the same row" in out, out
    assert "'1: 1 NONE vs FAVOUR'" in out


def test_details_rows_resorted_in_a_spreadsheet_are_put_back_by_row(tmp_path: Path, capsys) -> None:
    inputs = _hi_bn_upload(tmp_path / "upload.csv")
    labels, details = _app_outputs(inputs, HI_BN_PREDS, tmp_path)
    table = pd.read_csv(details, dtype=str, keep_default_na=False)
    table.sort_values(["id", "lang"]).to_csv(tmp_path / "sorted.csv", index=False)  # rows moved, 'row' kept
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(labels), "--profile", "app",
                           "--predictions", str(tmp_path / "sorted.csv"))
    assert rc == 0, out
    table.assign(row="x").to_csv(tmp_path / "bad_row.csv", index=False)
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(labels), "--profile", "app",
                           "--predictions", str(tmp_path / "bad_row.csv"))
    assert rc == 2 and "whole row numbers" in err


@pytest.mark.parametrize("edit, message", [
    (lambda rows: rows[:-1], "the output has 5 rows but the input has 6"),  # a row dropped
    (lambda rows: rows + ["3,NONE"], "the output has 7 rows but the input has 6"),  # a row added
    (lambda rows: [rows[0], rows[4], *rows[1:4], *rows[5:]], "output rows have another id than the input row"),
    (lambda rows: [r.replace("2,", "9,", 1) if n == 1 else r for n, r in enumerate(rows)],
     "1 output rows have another id than the input row at the same position (data row: output vs input): '2: 9 vs 2'"),
])
def test_row_order_errors_are_positional_not_missing_or_extra(tmp_path: Path, capsys, edit, message) -> None:
    inputs = _hi_bn_upload(tmp_path / "upload.csv")
    labels, _ = _app_outputs(inputs, HI_BN_PREDS, tmp_path)
    header, *rows = labels.read_text(encoding="utf-8").splitlines()
    (tmp_path / "out.csv").write_text("\n".join([header, *edit(rows)]) + "\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"), "--profile", "app")
    assert rc == 1 and message in out, out
    assert not any(text in out for text in NO_FALSE_ID_REPORTS), out


def test_without_repeats_the_app_profile_still_matches_by_id(tmp_path: Path, capsys) -> None:
    inputs = _id_text(tmp_path / "upload.csv")
    (tmp_path / "labels.csv").write_text("id,label\na1,FAVOUR\na1,NONE\na3,AGAINST\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "labels.csv"),
                           "--profile", "app")
    assert rc == 1 and "rows matched by: id" in out
    assert "1 duplicate ids: 'a1'" in out and "1 input ids missing from the output: 'a2'" in out


def test_profiles_without_repeated_ids_refuse_them(tmp_path: Path) -> None:
    inputs = _hi_bn_upload(tmp_path / "upload.csv")
    raw = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    raw["profiles"]["app"]["allow_repeated_ids"] = False
    strict = sc.spec_from_mapping(raw)
    with pytest.raises(ValueError, match="duplicate ids"):
        sc.read_inputs(inputs, strict, strict.profile("app"))
    spec = sc.load_spec(SPEC)
    expected = sc.expected_rows(sc.read_inputs(inputs, spec, spec.profile("app")), spec.profile("app"))
    assert sc.keys_repeat(expected)
    with pytest.raises(ValueError, match="does not allow repeated ids"):
        sc.check_submission(expected, sc.parse_output(b"id,label\n"), strict.profile("app"), spec.labels)


def test_order_any_turns_the_order_error_into_a_warning(tmp_path: Path) -> None:
    raw = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    raw["profiles"]["local"]["order"] = "any"
    spec = sc.spec_from_mapping(raw)
    frame = sc.read_inputs(_processed(tmp_path / "inputs.csv"), spec, spec.profile("local"))
    expected = sc.expected_rows(frame, spec.profile("local"), "hi")
    parsed = sc.parse_output(b"ID,Label\n3,NONE\n1,FAVOUR\n2,AGAINST\n")
    report = sc.check_submission(expected, parsed, spec.profile("local"), spec.labels)
    assert report.ok and any("not in input order" in w for w in report.warnings)
    strict = sc.check_submission(expected, parsed, sc.load_spec(SPEC).profile("local"), spec.labels)
    assert not strict.ok


def test_expected_row_counts_and_single_label_warning(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_text("ID,Label\n1,NONE\n2,NONE\n3,NONE\n", encoding="utf-8")
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"),
                           "--lang", "hi", "--expect-rows", "hi=500")
    assert rc == 1 and "lang hi: 3 rows, expected 500" in out
    assert "warning: lang hi: all 3 rows are NONE" in out


def test_crlf_line_endings_are_accepted(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_bytes(GOOD_HI.replace("\n", "\r\n").encode("utf-8"))
    rc, out, _ = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"), "--lang", "hi")
    assert rc == 0, out


# ---- files that cannot be checked ----------------------------------------------------------------

def test_repeated_raw_ids_need_lang(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_text(GOOD_HI, encoding="utf-8")
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"))
    assert rc == 2 and "pass --lang" in err


def test_unknown_lang_cannot_be_checked(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_text(GOOD_HI, encoding="utf-8")
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"), "--lang", "en")
    assert rc == 2 and "no input rows with lang 'en'" in err


@pytest.mark.parametrize("name", ["holdout_hi.csv", "teacher_GOLD.csv", ".guard_state.json"])
def test_gold_like_inputs_are_refused_unopened(tmp_path: Path, capsys, name: str) -> None:
    (tmp_path / "out.csv").write_text(GOOD_HI, encoding="utf-8")
    rc, _, err = _validate(capsys, "--inputs", str(tmp_path / name), "--output", str(tmp_path / "out.csv"))
    assert rc == 2 and "refused" in err  # the file does not exist: refused before any open


def test_missing_output_or_columns_cannot_be_checked(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "absent.csv"), "--lang", "hi")
    assert rc == 2 and "cannot check" in err
    no_text = tmp_path / "no_text.csv"
    pd.DataFrame({"id": ["1"], "comment": [HI]}).to_csv(no_text, index=False)
    (tmp_path / "out.csv").write_text("ID,Label\n1,NONE\n", encoding="utf-8")
    rc, _, err = _validate(capsys, "--inputs", str(no_text), "--output", str(tmp_path / "out.csv"))
    assert rc == 2 and "missing columns ['text']" in err


def test_non_utf8_output_cannot_be_checked(tmp_path: Path, capsys) -> None:
    inputs = _processed(tmp_path / "inputs.csv")
    (tmp_path / "out.csv").write_bytes("ID,Label\n1,FAVOUR\n".encode("utf-16"))
    rc, _, err = _validate(capsys, "--inputs", str(inputs), "--output", str(tmp_path / "out.csv"), "--lang", "hi")
    assert rc == 2 and "not UTF-8" in err


def test_bad_expect_rows_argument_is_a_usage_error() -> None:
    with pytest.raises(SystemExit):
        VALIDATE.parse_args(["--inputs", "a", "--output", "b", "--expect-rows", "hi:500"])


# ---- the real writers: predict_llm.py (tiny RANDOM model) ----------------------------------------

@pytest.fixture(scope="module")
def zeroshot_run(tmp_path_factory) -> dict:
    from _tiny import synthetic_frame

    tmp = tmp_path_factory.mktemp("validate_predict")
    model = make_tiny_llm_dir(tmp / "tiny_qwen3")
    data = tmp / "data"
    data.mkdir()
    dev = synthetic_frame(6, ["en"], "dv")
    dev.drop(columns="lang").to_csv(data / "dev.csv", index=False)
    for lang in ("hi", "bn"):
        dev.assign(id=dev["id"] + f"#{lang}", lang=lang).to_csv(data / f"dev_{lang}.csv", index=False)
    cfg = write_yaml(tmp / "zs.yaml", base_mapping(model, tmp, kind="llm-zeroshot"))
    assert _load(ROOT / "scripts" / "llm_eval.py").main(["--config", str(cfg), "--data-dir", str(data)]) == 0
    return {"tmp": tmp, "data": data, "run_dir": Path(read_runs(tmp / "runs.jsonl")[-1]["run_dir"])}


def test_predict_llm_outputs_validate(zeroshot_run: dict, capsys) -> None:
    w, run_id = zeroshot_run, zeroshot_run["run_dir"].name
    predict = _load(ROOT / "scripts" / "predict_llm.py")
    pred = w["tmp"] / "pred"
    table = _processed(w["tmp"] / "inputs.csv")
    upload = _id_text(w["tmp"] / "upload.csv")
    common = ["--run-dir", str(w["run_dir"]), "--out-dir", str(pred), "--data-dir", str(w["data"]), "--i-have-gate-c"]
    assert predict.main([*common, "--inputs", str(table)]) == 0
    assert predict.main([*common, "--inputs", str(upload), "--out-name", "upload",
                         "--id-column", "ID ", "--text-column", "Text"]) == 0
    capsys.readouterr()
    for lang in ("hi", "bn"):
        rc, out, _ = _validate(capsys, "--inputs", str(table), "--output", str(pred / f"{run_id}_submission_{lang}.csv"),
                               "--lang", lang, "--expect-rows", f"{lang}=3", "--predictions", str(pred / f"{run_id}_test.csv"))
        assert rc == 0, out
    rc, out, _ = _validate(capsys, "--inputs", str(upload), "--output", str(pred / f"{run_id}_upload_submission_all.csv"))
    assert rc == 0, out
    assert "rows per language: bn 1 hi 1 und 1" in out
    meta = json.loads((pred / f"{run_id}_test_meta.json").read_text(encoding="utf-8"))
    assert meta["n_rows"] == 6 and sum(meta["label_counts"].values()) == 6

"""stance.serve and stance.serve_config: upload checks, outputs and job helpers of the hosted app.

Every CSV here is SYNTHETIC (built in the test); no test, gold or holdout data is read. CPU only, no model.
"""

from __future__ import annotations

import copy
import csv
import io
import math
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stance.config import load_config
from stance.serve import (
    DONE, FAILED, FRAME_COLUMNS, META, PROGRESS, QUEUED, RESULT, SCORING, SUBMISSIONS_KEY, InputError,
    ProgressThrottle, access_allowed, admit_job, assemble_details, check_declared_size, details_csv, empty_text_mask,
    escape_formula, estimate_job_cost, eval_tokens_per_s, find_column, is_expired, job_id_length, job_key,
    job_summary, labels_csv, new_job_id, open_endpoint_warning, parse_upload, read_table, refuse_mode_warning,
    repeated_ids, repeated_ids_warning, repeats_allowed, stale_keys, status_payload, usd_per_gpu_container_s, valid_job_id,
    worst_case_daily_cost,
)
from stance.serve_config import deploy_settings_from_mapping, load_deploy_settings

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "deploy" / "config.yaml"
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन गंभीर है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")
LABELS = ["FAVOUR", "AGAINST", "NONE"]
BASE = load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="module")
def raw_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def settings_with(raw: dict, **changes) -> object:
    """deploy/config.yaml with `section__key=value` changes applied."""
    raw = copy.deepcopy(raw)
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        raw[section][key] = value
    return deploy_settings_from_mapping(raw, "<test>")


@pytest.fixture(scope="module")
def settings(raw_config):
    return settings_with(raw_config)


@pytest.fixture(scope="module")
def refuse(raw_config):
    """deploy/config.yaml with input.on_duplicate_ids: refuse."""
    return settings_with(raw_config, input__on_duplicate_ids="refuse")


def csv_bytes(rows: list[dict], *, bom: bool = False, encoding: str = "utf-8") -> bytes:
    text = pd.DataFrame(rows).to_csv(index=False)
    return (("﻿" if bom else "") + text).encode(encoding)


# ---- config -------------------------------------------------------------------------------------

def test_deploy_config_loads_with_the_deployed_run() -> None:
    s = load_deploy_settings(CONFIG)
    assert s.run.run_id == "qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061"
    assert s.modal.gpu == "T4" and s.modal.max_gpu_containers == 1 and s.run.inference_overrides == {}
    assert s.modal.web_max_containers == 1
    assert s.output.header == ("id", "label") and s.input.empty_text_label == "NONE"
    assert s.output.escape_formula_ids is True
    assert s.input.on_duplicate_ids == "warn" and repeats_allowed(s)  # the teacher's hi+bn file is never refused
    assert s.run.adapter_file in s.run.files and "dev_predictions.csv" in s.run.files
    assert s.jobs.id_bytes >= 16 and 0 < s.jobs.retention_hours <= 168


@pytest.mark.parametrize("change,match", [
    ({"limits__max_rows": 0}, "max_rows"),
    ({"limits__max_jobs_per_day": 1}, "max_jobs_per_day"),
    ({"web__allowed_origins": ["https://site.onrender.com/"]}, "allowed_origins"),
    ({"web__allowed_origins": ["http://evil.example"]}, "allowed_origins"),
    ({"run__adapter_sha256": "abc"}, "adapter_sha256"),
    ({"run__adapter_file": "adapter/other.safetensors"}, "adapter_file"),
    ({"run__files": ["../secret.txt", "adapter/adapter_model.safetensors"]}, "relative"),
    ({"output__header": ["id", "ID"]}, "header"),
    ({"output__escape_formula_ids": "yes"}, "true or false"),
    ({"input__on_duplicate_ids": "ignore"}, "on_duplicate_ids"),
    ({"input__on_duplicate_ids": "WARN"}, "on_duplicate_ids"),
    ({"modal__access_key_secret": "Bad Name"}, "access_key_secret"),
    ({"modal__run_mount": "relative/path"}, "absolute"),
    ({"modal__job_timeout_s": "90"}, "integer"),
    ({"modal__web_max_containers": 2}, "web_max_containers"),
    ({"modal__scaledown_window_s": 1}, "scaledown_window_s"),
    ({"modal__scaledown_window_s": 1201}, "scaledown_window_s"),
    ({"modal__job_timeout_s": 86401}, "24 h"),
    ({"jobs__id_bytes": 8}, "id_bytes"),
    ({"jobs__retention_hours": 0}, "retention_hours"),
    ({"jobs__retention_hours": 200}, "7 days"),
])
def test_bad_deploy_config_values_raise(raw_config, change, match) -> None:
    with pytest.raises(ValueError, match=match):
        settings_with(raw_config, **change)


def test_deploy_config_rejects_unknown_and_missing_keys(raw_config) -> None:
    raw = copy.deepcopy(raw_config)
    raw["limits"]["max_rowz"] = 5
    with pytest.raises(KeyError, match="max_rowz"):
        deploy_settings_from_mapping(raw, "<test>")
    for section in ("web", "jobs"):
        raw = copy.deepcopy(raw_config)
        del raw[section]
        with pytest.raises(KeyError, match=section):
            deploy_settings_from_mapping(raw, "<test>")


def test_null_is_allowed_only_for_the_access_key_secret(raw_config) -> None:
    assert settings_with(raw_config, modal__access_key_secret=None).modal.access_key_secret is None
    with pytest.raises(ValueError, match="null"):
        settings_with(raw_config, modal__gpu=None)


# ---- parsing uploads ----------------------------------------------------------------------------

def test_upload_with_bom_mixed_case_columns_and_extra_columns(settings) -> None:
    rows = [{" ID ": "7", "Text": HI, "label": "AGAINST"}, {" ID ": "08", "Text": BN, "label": "FAVOUR"},
            {" ID ": "x9", "Text": "Sooooo true #climate https://example.org/a", "label": "NONE"}]
    parsed = parse_upload(csv_bytes(rows, bom=True), settings)
    frame = parsed.frame
    assert list(frame.columns) == ["row", "id", "lang", "lang_source", "text"] == list(FRAME_COLUMNS)
    assert frame["row"].tolist() == [1, 2, 3]  # 1-based input row
    assert frame["id"].tolist() == ["7", "08", "x9"]  # strings: the leading zero is kept
    assert frame["lang"].tolist() == ["hi", "bn", "und"]  # script detection passes through
    assert frame["lang_source"].tolist() == ["detected", "detected", "undetected"]
    assert frame["text"].iat[2] == "Soo true climate <url>"  # stance.normalize.clean_text, as in training
    assert "label" not in frame.columns  # a gold label column is never carried on
    info = parsed.info
    assert info["n_rows"] == 3 and info["n_columns_ignored"] == 1 and info["columns_used"] == [" ID ", "Text"]
    assert info["lang_counts"] == {"bn": 1, "hi": 1, "und": 1} and info["n_text_changed_by_cleaning"] == 1
    assert info["n_ids_formula_escaped"] == 0
    assert info["n_repeated_ids"] == 0 and info["n_rows_with_repeated_id"] == 0 and info["warnings"] == []


def test_quoted_commas_newlines_crlf_and_unicode_line_separators_survive(settings) -> None:
    rows = [{"id": "1", "text": 'He said, "warming is real"\nand left'}, {"id": "2", "text": HI}]
    frame = parse_upload(csv_bytes(rows), settings).frame
    assert frame["text"].iat[0] == 'He said, "warming is real" and left'  # whitespace collapsed by clean_text
    assert len(frame) == 2
    crlf = "id,text\r\n1,a\r\n\r\n2,b\r\n".encode()  # Excel line ends and a blank line
    assert parse_upload(crlf, settings).frame["id"].tolist() == ["1", "2"]
    sep = "id,text\n1,abc def\n2,x\u0085y\n".encode()  # U+2028 / U+0085 are text, not row breaks
    assert parse_upload(sep, settings).frame["id"].tolist() == ["1", "2"]


@pytest.mark.parametrize("data,status,match", [
    (b"", 400, "empty"),
    (b"   \n", 400, "empty"),
    ("id,text\n".encode(), 400, "no comments"),
    ("﻿id,text\n1,x\n".encode("utf-16"), 400, "UTF-16"),
    (b"id,text\n1,\xff\xfe\xfa\n", 400, "not UTF-8"),
    ("id;text\n1;x\n".encode(), 400, "';'"),
    ("ident,text\n1,x\n".encode(), 400, "no 'id' column"),
    ("id,text,ID\n1,x,2\n".encode(), 400, "more than one 'id'"),
    ("id,text\n1,x\n ,y\n".encode(), 400, "no id"),
    ("id,text\n1,x\n1,y\n ,z\n".encode(), 400, "no id"),  # repeated ids are accepted, a blank id never
    ('id,text\n1,"unclosed\n'.encode(), 400, "readable CSV"),
    ("id,text\n1,hello, world\n".encode(), 400, "Line 2 has 3 fields"),  # unquoted comma: would shift columns
    ("id,text\n1\n2,x\n".encode(), 400, "Line 2 has 1 fields"),  # a short row is refused too
    (b"id,text\n1,a\x00b\n", 400, "NUL bytes"),  # binary, or UTF-16 without a byte-order mark
    ("id,text\n1,x\n".encode("utf-16-le"), 400, "NUL bytes"),
])
def test_bad_uploads_are_refused_in_plain_language(settings, data, status, match) -> None:
    with pytest.raises(InputError, match=match) as err:
        parse_upload(data, settings)
    assert err.value.status == status


REPEATED = [
    [{"id": "1", "text": HI}, {"id": "1", "text": BN}],  # hi and bn files both numbered from 1, joined
    [{"id": "1", "lang": "hi", "text": HI}, {"id": "1", "lang": "bn", "text": BN}],  # lang is not read
    [{"id": "1", "text": HI}, {"id": " 1 ", "text": BN}],  # equal after stripping spaces
]


@pytest.mark.parametrize("rows", REPEATED)
def test_refuse_mode_refuses_repeated_ids_with_how_to_fix_it(refuse, rows) -> None:
    with pytest.raises(InputError) as err:
        parse_upload(csv_bytes(rows), refuse)
    message = str(err.value)
    assert err.value.status == 400
    assert message.startswith("1 duplicate ids (e.g. '1').")
    assert "two separate files" in message and "hi_1" in message and "only the id and text columns" in message


@pytest.mark.parametrize("rows", REPEATED)
def test_warn_mode_accepts_repeated_ids_with_a_warning(settings, rows) -> None:
    parsed = parse_upload(csv_bytes(rows), settings)
    assert parsed.frame["id"].tolist() == ["1", "1"] and parsed.frame["row"].tolist() == [1, 2]
    assert parsed.frame["lang"].tolist() == ["hi", "bn"]  # detected from the script, not from a lang column
    assert parsed.info["n_repeated_ids"] == 1 and parsed.info["n_rows_with_repeated_id"] == 2
    (warning,) = parsed.info["warnings"]
    assert warning.startswith("1 id repeats; output keeps your row order.")
    assert "Row k of the labels file is row k of your file" in warning and "'1'" not in warning  # no ids shown


def _hi_bn_upload(n: int) -> list[dict]:
    """SYNTHETIC teacher-like upload: n Hindi then n Bengali rows, each numbered 1..n."""
    return [{"id": str(i), "text": f"{text} {i}"} for text in (HI, BN) for i in range(1, n + 1)]


def test_hi_and_bn_numbered_from_1_in_one_file_keep_the_input_row_order(settings) -> None:
    """The case the hosted app must never refuse: ids 1..n twice. Every output row k is input row k."""
    parsed = parse_upload(csv_bytes(_hi_bn_upload(3)), settings)
    frame = parsed.frame
    assert frame["id"].tolist() == ["1", "2", "3", "1", "2", "3"] and frame["row"].tolist() == [1, 2, 3, 4, 5, 6]
    assert frame["lang"].tolist() == ["hi"] * 3 + ["bn"] * 3
    assert parsed.info["warnings"][0].startswith("3 ids repeat; output keeps your row order. 6 rows share an id")
    preds = ["FAVOUR", "AGAINST", "NONE", "NONE", "FAVOUR", "AGAINST"]  # SYNTHETIC, different per row
    details = assemble_details(frame, scored_table(frame, preds), LABELS, "NONE")
    assert details["row"].tolist() == [1, 2, 3, 4, 5, 6] and details["label"].tolist() == preds
    assert details["lang"].tolist() == ["hi"] * 3 + ["bn"] * 3
    labels = labels_csv(details, settings.output.header, BASE, escape=True, allow_repeated_ids=repeats_allowed(settings))
    assert labels.splitlines() == ["id,label", "1,FAVOUR", "2,AGAINST", "3,NONE", "1,NONE", "2,FAVOUR", "3,AGAINST"]
    back = pd.read_csv(io.StringIO(details_csv(details, 6, escape=True)), dtype=str, keep_default_na=False)
    assert list(back.columns[:4]) == ["row", "id", "label", "lang"]
    assert back["row"].tolist() == ["1", "2", "3", "4", "5", "6"] and back["label"].tolist() == preds
    summary = job_summary(details, parsed.info, run_id="r", seconds=1, prompt_tokens=1, oom_batch_sizes=[])
    assert summary["n_repeated_ids"] == 3 and summary["warnings"] == parsed.info["warnings"]


def test_the_labels_writer_still_refuses_repeated_ids_unless_told(settings) -> None:
    parsed = parse_upload(csv_bytes(_hi_bn_upload(2)), settings)
    details = assemble_details(parsed.frame, scored_table(parsed.frame), LABELS, "NONE")
    with pytest.raises(ValueError, match="duplicate ids"):
        labels_csv(details, settings.output.header, BASE, escape=True)  # a refuse-mode bug would fail loudly


def test_repeated_ids_warning_counts_and_grammar() -> None:
    assert repeated_ids(["1", "2", "1", "3", "2", "1"]) == {"1": 3, "2": 2}
    assert repeated_ids(["a", "b"]) == {}
    assert repeated_ids_warning(500, 1000).startswith("500 ids repeat; output keeps your row order. 1,000 rows")
    assert repeated_ids_warning(1, 2).startswith("1 id repeats; output keeps your row order. 2 rows")


def test_prefixed_hindi_and_bengali_ids_are_accepted(settings) -> None:
    rows = [{"id": "hi_1", "text": HI}, {"id": "bn_1", "text": BN}]
    frame = parse_upload(csv_bytes(rows), settings).frame
    assert frame["id"].tolist() == ["hi_1", "bn_1"] and frame["lang"].tolist() == ["hi", "bn"]


def test_misaligned_row_never_reaches_the_id_column(settings) -> None:
    """pandas.read_csv would silently make 'hello' the id of 'id,text / 1,hello, world'; we refuse instead."""
    with pytest.raises(InputError):
        parse_upload("id,text\n1,hello, world\n".encode(), settings)
    header, rows = read_table('id,text\n1,"hello, world"\n')
    assert header == ["id", "text"] and rows == [["1", "hello, world"]]


def test_row_and_byte_caps(raw_config) -> None:
    small = settings_with(raw_config, limits__max_rows=3, limits__max_bytes=200)
    ok = [{"id": str(i), "text": "x"} for i in range(3)]
    assert len(parse_upload(csv_bytes(ok), small).frame) == 3
    with pytest.raises(InputError, match="limit is 3") as err:
        parse_upload(csv_bytes(ok + [{"id": "3", "text": "x"}]), small)
    assert err.value.status == 413
    with pytest.raises(InputError, match="limit is 3") as err:  # repeated ids do not lift the row cap
        parse_upload(csv_bytes([{"id": "1", "text": "x"}] * 4), small)
    assert err.value.status == 413
    with pytest.raises(InputError, match="limit is") as err:
        parse_upload(csv_bytes([{"id": "1", "text": "y" * 300}]), small)
    assert err.value.status == 413
    with pytest.raises(InputError) as err:
        check_declared_size("201", 200)
    assert err.value.status == 413
    check_declared_size("200", 200)
    check_declared_size(None, 200)


def test_find_column_matches_case_and_spaces_only() -> None:
    assert find_column(["ID", " text "], "id") == 0
    assert find_column(["ID", " text "], "text") == 1
    with pytest.raises(InputError):
        find_column(["identifier"], "id")


# ---- CSV injection ------------------------------------------------------------------------------

@pytest.mark.parametrize("cell,expected", [
    ("=HYPERLINK(\"http://x\")", "'=HYPERLINK(\"http://x\")"),
    ("+cmd", "'+cmd"), ("-2+3", "'-2+3"), ("@SUM(A1)", "'@SUM(A1)"), ("\tx", "'\tx"), ("\rx", "'\rx"),
    ("-12", "-12"), ("+3.5", "+3.5"), ("-1e5", "-1e5"),  # plain numbers stay numbers
    ("hi_001", "hi_001"), ("123", "123"), ("a=b", "a=b"), ("", ""),
])
def test_escape_formula(cell, expected) -> None:
    assert escape_formula(cell) == expected


def test_formula_ids_are_escaped_in_both_files_and_counted(settings) -> None:
    rows = [{"id": "=1+1", "text": HI}, {"id": "@x", "text": ""}, {"id": "-7", "text": BN}, {"id": "a", "text": HI}]
    parsed = parse_upload(csv_bytes(rows), settings)
    assert parsed.info["n_ids_formula_escaped"] == 2
    frame = parsed.frame
    details = assemble_details(frame, scored_table(frame[~empty_text_mask(frame)]), LABELS, "NONE")
    labels = list(csv.reader(io.StringIO(labels_csv(details, settings.output.header, BASE, escape=True))))
    assert [r[0] for r in labels] == ["id", "'=1+1", "'@x", "-7", "a"]
    back = pd.read_csv(io.StringIO(details_csv(details, 6, escape=True)), dtype=str, keep_default_na=False)
    assert back["id"].tolist() == ["'=1+1", "'@x", "-7", "a"]
    assert not any(cell.startswith(("=", "+", "@")) for row in labels for cell in row)
    raw = list(csv.reader(io.StringIO(labels_csv(details, settings.output.header, BASE, escape=False))))
    assert raw[1][0] == "=1+1"  # the switch really controls it
    summary = job_summary(details, parsed.info, run_id="r", seconds=1, prompt_tokens=1, oom_batch_sizes=[])
    assert summary["n_ids_formula_escaped"] == 2


def test_ids_that_collide_after_escaping_follow_on_duplicate_ids(raw_config, settings, refuse) -> None:
    data = "id,text\n=1,x\n'=1,y\n".encode()
    with pytest.raises(InputError, match="same"):
        parse_upload(data, refuse)
    no_escape = settings_with(raw_config, output__escape_formula_ids=False, input__on_duplicate_ids="refuse")
    assert len(parse_upload(data, no_escape).frame) == 2
    parsed = parse_upload(data, settings)  # warn: written ids repeat ('=1 twice), so the order rule applies
    assert parsed.info["n_repeated_ids"] == 1 and parsed.info["warnings"][0].startswith("1 id repeats")


# ---- outputs ------------------------------------------------------------------------------------

def scored_table(frame: pd.DataFrame, preds: list[str] | None = None) -> pd.DataFrame:
    """SYNTHETIC scores in stance.llm.model.predictions_table shape, rows as in `frame` (never results)."""
    n = len(frame)
    probs = np.tile([0.7, 0.2, 0.1], (n, 1))
    table = pd.DataFrame({"id": frame["id"].to_numpy(), "lang": frame["lang"].to_numpy(),
                          "pred": preds or ["FAVOUR"] * n})
    table[[f"p_{lab}" for lab in LABELS]] = probs
    table["label_mass"] = 0.99
    table["truncated"] = [False] * n
    return table.reset_index(drop=True)


def test_empty_text_rows_get_the_configured_label_and_a_flag(settings) -> None:
    rows = [{"id": "a", "text": HI}, {"id": "b", "text": "   "}, {"id": "c", "text": "\n\t "}, {"id": "d", "text": BN}]
    frame = parse_upload(csv_bytes(rows), settings).frame
    empty = empty_text_mask(frame)
    assert empty.tolist() == [False, True, True, False]  # whitespace-only is empty after clean_text
    details = assemble_details(frame, scored_table(frame[~empty]), LABELS, settings.input.empty_text_label)
    assert details["id"].tolist() == ["a", "b", "c", "d"]  # input order
    assert details["label"].tolist() == ["FAVOUR", "NONE", "NONE", "FAVOUR"]
    assert details["empty_text"].tolist() == [False, True, True, False]
    assert details["p_FAVOUR"].isna().tolist() == [False, True, True, False]
    assert details["row"].tolist() == [1, 2, 3, 4]
    assert list(details.columns) == ["row", "id", "label", "lang", "lang_source", "p_FAVOUR", "p_AGAINST", "p_NONE",
                                     "label_mass", "truncated", "empty_text"]


def test_empty_rows_between_repeated_ids_keep_every_row_in_place(settings) -> None:
    rows = [{"id": "1", "text": HI}, {"id": "2", "text": " "}, {"id": "1", "text": BN}, {"id": "2", "text": BN}]
    frame = parse_upload(csv_bytes(rows), settings).frame
    scored = scored_table(frame[~empty_text_mask(frame)], ["AGAINST", "FAVOUR", "NONE"])
    details = assemble_details(frame, scored, LABELS, "NONE")
    assert details["id"].tolist() == ["1", "2", "1", "2"] and details["row"].tolist() == [1, 2, 3, 4]
    assert details["label"].tolist() == ["AGAINST", "NONE", "FAVOUR", "NONE"]
    assert details["empty_text"].tolist() == [False, True, False, False]


def test_assemble_details_refuses_mismatched_scores(settings) -> None:
    frame = parse_upload(csv_bytes([{"id": "a", "text": HI}, {"id": "b", "text": BN}]), settings).frame
    with pytest.raises(ValueError, match="scored rows"):
        assemble_details(frame, scored_table(frame.iloc[:1]), LABELS, "NONE")
    with pytest.raises(ValueError, match="in input order"):  # scores are placed by position: order must match
        assemble_details(frame, scored_table(frame).iloc[::-1].reset_index(drop=True), LABELS, "NONE")
    with pytest.raises(ValueError, match="empty_text_label"):
        assemble_details(frame, scored_table(frame), LABELS, "NEUTRAL")


def test_labels_file_is_id_label_in_input_order_without_bom(settings) -> None:
    frame = parse_upload(csv_bytes([{"id": " 10 ", "text": HI}, {"id": "2", "text": ""}]), settings).frame
    details = assemble_details(frame, scored_table(frame.iloc[:1]), LABELS, "NONE")
    text = labels_csv(details, settings.output.header, BASE, escape=True)
    assert not text.startswith("﻿")
    assert text == "id,label\n10,FAVOUR\n2,NONE\n"
    back = pd.read_csv(io.StringIO(details_csv(details, 6, escape=True)), dtype=str, keep_default_na=False)
    assert back["p_FAVOUR"].tolist() == ["0.700000", ""] and back["empty_text"].tolist() == ["False", "True"]


def test_ids_with_commas_and_quotes_round_trip_through_the_labels_file(settings) -> None:
    rows = [{"id": 'a,"b"', "text": HI}, {"id": "c d", "text": BN}]
    frame = parse_upload(csv_bytes(rows), settings).frame
    details = assemble_details(frame, scored_table(frame), LABELS, "NONE")
    back = list(csv.reader(io.StringIO(labels_csv(details, settings.output.header, BASE, escape=True))))
    assert back == [["id", "label"], ['a,"b"', "FAVOUR"], ["c d", "FAVOUR"]]


def test_job_summary_counts(settings) -> None:
    parsed = parse_upload(csv_bytes([{"id": "a", "text": HI}, {"id": "b", "text": ""}]), settings)
    details = assemble_details(parsed.frame, scored_table(parsed.frame.iloc[:1]), LABELS, "NONE")
    summary = job_summary(details, parsed.info, run_id="r", seconds=1.234, prompt_tokens=50, oom_batch_sizes=[2])
    assert summary["label_counts"] == {"FAVOUR": 1, "NONE": 1} and summary["n_empty_text"] == 1
    assert summary["n_repeated_ids"] == 0 and summary["warnings"] == []
    assert summary["lang_counts"] == {"hi": 1, "und": 1} and summary["seconds"] == 1.2
    assert summary["oom_batch_sizes"] == [2] and HI not in str(summary)  # no comment text


# ---- jobs ---------------------------------------------------------------------------------------

def test_job_ids_are_unguessable_random_tokens() -> None:
    n_bytes = 32
    ids = [new_job_id(n_bytes) for _ in range(2000)]
    assert len(set(ids)) == len(ids)  # no repeats
    assert all(len(i) == job_id_length(n_bytes) == 43 and valid_job_id(i, n_bytes) for i in ids)
    assert n_bytes * 8 >= 128  # >= 128 random bits from the OS source (secrets)
    # no shared prefix (not time- or counter-based): the first 6 characters alone are almost all distinct
    assert len({i[:6] for i in ids}) > 1990
    # characters are spread over the whole base64url alphabet, roughly uniformly
    counts = Counter("".join(ids))
    assert len(counts) == 64 and max(counts.values()) / min(counts.values()) < 1.6


def test_valid_job_id_refuses_everything_else() -> None:
    good = new_job_id(32)
    assert valid_job_id(good, 32) and not valid_job_id(good, 16)
    for bad in ("", "fc-01ABCdef", good[:-1], good + "A", good[:-1] + "/", good[:-1] + ".", "../" + good[3:],
                good[:-1] + "%", None, 42):
        assert not valid_job_id(bad, 32), bad


def test_job_keys_and_retention() -> None:
    assert job_key(META, "abc") == "meta:abc" and job_key(RESULT, "abc") == "result:abc"
    with pytest.raises(ValueError):
        job_key("other", "abc")
    assert is_expired(0.0, 3600.0, 3600.0) and not is_expired(1.0, 3600.0, 3600.0)
    now, keep = 100_000.0, 3600.0
    items = [("meta:old", {"created": now - 4000}), ("result:old", {"created": now - 4000, "labels_csv": "x"}),
             ("progress:new", {"created": now - 10}), ("meta:new", {"created": now - 10}),
             ("result:broken", {"labels_csv": "x"}), ("meta:bool", {"created": True}), ("progress:none", None),
             (SUBMISSIONS_KEY, [now - 90_000]), ("other", {"created": 0}), ("meta", {"created": 0})]
    assert stale_keys(items, now, keep) == ["meta:bool", "meta:old", "progress:none", "result:broken", "result:old"]


def test_admit_job_rate_limits() -> None:
    now = 100_000.0
    ok, reason, times = admit_job([now - 90_000, now - 10], now, max_per_hour=2, max_per_day=3)
    assert ok and reason is None and times == [now - 10, now]  # the day-old time is dropped
    ok, reason, _ = admit_job([now - 10, now - 3000], now, max_per_hour=2, max_per_day=5)
    assert not ok and "last hour" in reason and "10 minutes" in reason
    ok, reason, _ = admit_job([now - 7200, now - 8000, now - 9000], now, max_per_hour=2, max_per_day=3)
    assert not ok and "24 hours" in reason


def test_status_payload_shapes() -> None:
    assert status_payload(QUEUED) == {"state": "queued"}
    assert status_payload(SCORING, progress={"done": 4, "total": 10, "created": 1}) == {"state": "scoring", "done": 4,
                                                                                         "total": 10}
    assert status_payload(DONE, summary={"n_rows": 2}) == {"state": "done", "summary": {"n_rows": 2}}
    assert status_payload(FAILED, error="x") == {"state": "failed", "error": "x"}
    with pytest.raises(ValueError):
        status_payload("lost")


def test_access_key_check_fails_closed() -> None:
    assert access_allowed(False, None, None)
    assert access_allowed(True, "k3y", "k3y")
    assert not access_allowed(True, "k3y", "key")
    assert not access_allowed(True, "k3y", None)
    assert not access_allowed(True, None, "anything")  # secret configured but empty: refuse everyone


def test_open_endpoint_warning_only_without_an_access_key(raw_config) -> None:
    open_ = open_endpoint_warning(settings_with(raw_config, modal__access_key_secret=None,
                                                limits__max_jobs_per_hour=4, limits__max_jobs_per_day=12))
    assert open_.startswith("WARNING") and "4 files per hour, 12 per 24 h" in open_ and "step 9" in open_
    assert open_endpoint_warning(settings_with(raw_config, modal__access_key_secret="stance-access-key")) is None


def test_refuse_mode_warning_only_when_repeated_ids_are_refused(settings, refuse) -> None:
    assert refuse_mode_warning(settings) is None  # the deployed default (warn) accepts the teacher's file
    text = refuse_mode_warning(refuse)
    assert text.startswith("WARNING") and "refused with 400" in text and "'warn'" in text


def test_progress_throttle_reports_at_most_every_interval_and_at_the_end() -> None:
    clock = iter([0.0, 1.0, 2.0, 6.0, 7.0]).__next__
    throttle = ProgressThrottle(total=10, min_interval_s=5.0, clock=clock)
    assert throttle.add(2) == {"state": "scoring", "done": 2, "total": 10}  # first call always reports
    assert throttle.add(2) is None
    assert throttle.add(2) is None
    assert throttle.add(2) == {"state": "scoring", "done": 8, "total": 10}
    assert throttle.add(5) == {"state": "scoring", "done": 10, "total": 10}  # capped at total; the end reports


def test_progress_key_kind_names_are_distinct() -> None:
    assert len({job_key(k, "x") for k in (META, PROGRESS, RESULT)}) == 3 and SUBMISSIONS_KEY.count(":") == 0


# ---- cost arithmetic ----------------------------------------------------------------------------

def test_eval_throughput_and_cost_arithmetic(settings) -> None:
    record = {"evals": 4, "wall_time_s": 1100.0, "train_time_s": 100.0}
    assert eval_tokens_per_s(record, dev_prompt_tokens=100, extra_slice_tokens=600) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        eval_tokens_per_s({"evals": 1, "wall_time_s": 5, "train_time_s": 5}, 1, 1)
    est = estimate_job_cost(1000, 200.0, 1000.0, settings, cold_start=True)
    c, m = settings.cost, settings.modal
    per_s = c.gpu_usd_per_s + m.gpu_cpu_cores * c.cpu_usd_per_core_s + m.gpu_memory_mib / 1024 * c.memory_usd_per_gib_s
    assert usd_per_gpu_container_s(settings) == pytest.approx(per_s)
    assert est["scoring_s"] == pytest.approx(200.0)
    assert est["billed_s"] == pytest.approx(200.0 + c.assumed_cold_start_s + m.scaledown_window_s)
    assert est["usd"] == pytest.approx(est["billed_s"] * per_s)
    warm = estimate_job_cost(1000, 200.0, 1000.0, settings, cold_start=False)
    assert warm["load_s"] == 0 and warm["usd"] < est["usd"]


def test_worst_case_daily_cost_is_capped_by_jobs_and_by_one_day(raw_config) -> None:
    s = settings_with(raw_config, limits__max_rows=100, limits__max_jobs_per_day=10, limits__max_jobs_per_hour=2)
    w = worst_case_daily_cost(1000, 100.0, s)  # 100 rows x 1000 tokens / 100 tok/s = 1000 s per job + cold start
    job_s = 1000 + s.cost.assumed_cold_start_s
    assert w["job_s"] == pytest.approx(job_s)
    assert w["busy_s"] == pytest.approx(10 * job_s + s.modal.scaledown_window_s)
    assert w["usd"] == pytest.approx(w["busy_s"] * usd_per_gpu_container_s(s))
    slow = worst_case_daily_cost(1000, 1.0, s)  # jobs would need far more than a day: one GPU-day at most
    assert slow["busy_s"] == pytest.approx(86400.0 * s.modal.max_gpu_containers)
    assert math.isclose(slow["days_to_spend_credit"], s.cost.monthly_credit_usd / slow["usd"])

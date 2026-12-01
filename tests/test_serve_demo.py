"""The single-sentence check of the hosted app (POST /demo, the page's "Try one sentence" box).

stance.serve (demo_text, demo_upload, parse_demo, demo_result, per-type retention, the sweep), stance.serve_config
([demo] validation) and stance.serve_api (the /demo route, its own quota, the demo_result status), driven
through ASGI with the FAKE runner / store of tests/test_serve_api.py. Every sentence, score and label here is
SYNTHETIC (written in this file); no test, gold or holdout data is read. CPU only, no model, no Modal.
"""

from __future__ import annotations

import ast
import asyncio
import json
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("starlette")

from test_serve_api import (  # noqa: E402
    GOOD_CSV, NOW, ORIGIN, Clock, api, call, finish, make_settings, send_request, submit,
)

from stance.config import load_config  # noqa: E402
from stance.normalize import clean_text  # noqa: E402
from stance.serve import (  # noqa: E402
    DEMO_JOB, DEMO_ROW_ID, DEMO_SUBMISSIONS_KEY, DONE, FILE_JOB, META, PROGRESS, QUEUED, RESULT, SCORING,
    SUBMISSIONS_KEY, InputError, admit_job, assemble_details, demo_result, demo_text, demo_upload, details_csv,
    empty_text_mask, job_key, job_summary, job_type, labels_csv, open_endpoint_warning, parse_demo, parse_upload,
    past_retention, repeats_allowed, retention_hours, stale_keys, status_payload, unfinished_calls,
    usd_per_gpu_container_s, worst_case_demo_daily_cost,
)
from stance.serve_api import FINISHED, GONE, CallState, hours_text  # noqa: E402
from stance.serve_config import JSON_BYTES_PER_CHAR, JSON_WRAPPER_BYTES, deploy_settings_from_mapping  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE = load_config(ROOT / "configs" / "default.yaml")
LABELS = list(BASE.labels)
JSON, TEXT = "application/json", "text/plain"
JSON_HEADERS = {"content-type": JSON}
# SYNTHETIC sentences (written for these tests; not from any dataset)
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन एक गंभीर समस्या है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")
EMPTY_AFTER_CLEANING = "_x000D_ _x0009_"  # spreadsheet escapes of CR and TAB only: clean_text leaves nothing
SECRET = "SYNTHETIC-sentence-7f3a: the climate is fine, says nobody"  # must never reach a log or the store


def jbody(obj: object) -> bytes:
    return json.dumps(obj).encode("utf-8")


@pytest.fixture(scope="module")
def settings():
    return make_settings()


# ---- the sentence: reading and checking the request body ----------------------------------------

@pytest.mark.parametrize("body,ctype,expected", [
    # returned AS SENT, never stripped: clean_text must see the raw text, exactly as it sees a file cell
    (jbody({"text": f"  {HI}  "}), JSON, f"  {HI}  "),
    (jbody({"text": HI, "lang": "bn"}), "application/json; charset=utf-8", HI),  # other keys ignored
    (json.dumps({"text": BN}, ensure_ascii=True).encode(), "Application/JSON", BN),  # \u escapes; any case
    (jbody({"text": f"\n{BN}\t"}), "application/json;charset=UTF-8", f"\n{BN}\t"),  # spaces kept
    ("\ufeff".encode() + jbody({"text": "climate"}), JSON, "climate"),  # a UTF-8 byte-order mark is dropped
    (jbody({"text": 'He said, "warming is real"\nand left'}), JSON, 'He said, "warming is real"\nand left'),
])
def test_demo_text_reads_json(settings, body, ctype, expected) -> None:
    assert demo_text(body, ctype, settings.demo.max_chars) == expected


@pytest.mark.parametrize("body,ctype,status,match", [
    (jbody({"text": ""}), JSON, 400, "the text is empty"),
    (jbody({"text": " \n\t  "}), JSON, 400, "the text is empty"),  # whitespace only (NBSP too)
    (b"", JSON, 400, "not valid JSON"),
    (b"[" * 5000 + b"]" * 5000, JSON, 400, "not valid JSON"),  # deep nesting: RecursionError, not a 500
    (jbody({"text": HI}), TEXT, 415, "Content-Type application/json"),  # text/plain skips the CORS preflight
    (HI.encode("utf-8"), "text/plain; charset=utf-8", 415, "Content-Type application/json"),
    (b"{not json", JSON, 400, "not valid JSON"),
    (jbody([HI]), JSON, 400, 'a JSON object whose "text" is a string'),
    (jbody({"text": 5}), JSON, 400, 'a JSON object whose "text" is a string'),
    (jbody({"text": None}), JSON, 400, 'a JSON object whose "text" is a string'),
    (jbody({"sentence": HI}), JSON, 400, 'a JSON object whose "text" is a string'),
    (b"\xff\xfe\xfa", JSON, 400, "not UTF-8"),
    (b'{"text": "\xff"}', JSON, 400, "not UTF-8"),
    (jbody({"text": "a\u0000b"}), JSON, 400, "NUL character"),
    (b'{"text": "a\\ud800b"}', JSON, 400, "unpaired surrogate"),  # a broken \u escape is not Unicode text
    (jbody({"text": HI}), "text/csv", 415, "Content-Type application/json"),
    (jbody({"text": HI}), None, 415, "Content-Type application/json"),
    (jbody({"text": HI}), "multipart/form-data; boundary=x", 415, "Content-Type application/json"),
    (jbody({"text": HI}), "application/x-www-form-urlencoded", 415, "Content-Type application/json"),
])
def test_bad_sentences_are_refused_in_plain_language(settings, body, ctype, status, match) -> None:
    with pytest.raises(InputError, match=match) as err:
        demo_text(body, ctype, settings.demo.max_chars)
    assert err.value.status == status


def test_the_length_cap_counts_code_points_after_stripping(settings) -> None:
    m = settings.demo.max_chars
    padded = "  " + "क" * m + "  "
    assert demo_text(jbody({"text": padded}), JSON, m) == padded  # spaces do not count, and are passed on
    globe = "\U0001F30D"  # one code point, two UTF-16 units: counted once, as the page counts it
    assert len(demo_text(jbody({"text": globe * m}), JSON, m)) == m
    with pytest.raises(InputError, match=f"The sentence is {m + 1:,} characters; the limit is {m:,}") as err:
        demo_text(jbody({"text": "a" * (m + 1)}), JSON, m)
    assert err.value.status == 413


# SYNTHETIC mojibake: UTF-8 bytes read back as latin-1 / cp1252. The last character's final byte is 0xA0 (NBSP) or
# 0x85 (NEL), both whitespace to str.strip / String.trim, so stripping before clean_text would break the repair.
GARBLED_ENDING = {
    "hi tha, latin-1 (ends in U+00A0)": (("x " + "ठ").encode("utf-8").decode("latin-1"), "x ठ"),
    "hi a, latin-1 (ends in U+0085)": (("x " + "अ").encode("utf-8").decode("latin-1"), "x अ"),
    "bn tha, cp1252 (ends in U+00A0)": (("x " + "ঠ").encode("utf-8").decode("cp1252"), "x ঠ"),
    "a-grave, latin-1 (ends in U+00A0)": (("x " + "à").encode("utf-8").decode("latin-1"), "x à"),
    "stray A-circumflex before trailing space": ("climate is real Â ", "climate is real"),
}


@pytest.mark.parametrize("text", [HI, BN, "climate change is a hoax", 'He said, "warming is real"\nand left',
                                  "a,b,c", "=HYPERLINK(1)", "x\r\ny", "Sooooo true #climate https://example.org/a",
                                  "  climate is real  ", f"\n{BN}\t",
                                  *(raw for raw, _ in GARBLED_ENDING.values())])
def test_a_sentence_is_prepared_exactly_like_one_row_of_a_file(settings, text) -> None:
    """No second path: the check's frame equals that of a spreadsheet-written id,text file with the same text."""
    via_check = parse_demo(jbody({"text": text}), JSON, settings)
    file = pd.DataFrame({"id": [DEMO_ROW_ID], "text": [text]}).to_csv(index=False).encode("utf-8")
    via_file = parse_upload(file, settings)
    pd.testing.assert_frame_equal(via_check.frame, via_file.frame)
    assert via_check.info == via_file.info and via_check.info["n_rows"] == 1
    assert via_check.frame["text"].iat[0] == clean_text(text)  # the training-time cleaning
    assert via_check.frame["row"].tolist() == [1] and via_check.frame["id"].tolist() == [DEMO_ROW_ID]


@pytest.mark.parametrize("raw,repaired", list(GARBLED_ENDING.values()), ids=list(GARBLED_ENDING))
def test_a_garbled_sentence_is_repaired_as_in_a_file(settings, raw, repaired) -> None:
    """The model sees the repaired text, not mojibake: the check passes the raw sentence on to clean_text."""
    assert clean_text(raw) == repaired and clean_text(raw.strip()) != repaired  # stripping first breaks the repair
    assert parse_demo(jbody({"text": raw}), JSON, settings).frame["text"].iat[0] == repaired


def test_a_sentence_gets_the_script_language(settings) -> None:
    langs = [parse_demo(jbody({"text": t}), JSON, settings).frame["lang"].iat[0] for t in (HI, BN, "warming")]
    assert langs == ["hi", "bn", settings.input.undetected_lang]


def test_demo_upload_is_a_quoted_one_row_csv(settings) -> None:
    data = demo_upload('say "hi", then\nleave', settings)
    assert data.decode("utf-8") == 'id,text\ndemo,"say ""hi"", then\nleave"\n'


# ---- the result of a finished check --------------------------------------------------------------

def check_details(settings, text: str, pred: str = "AGAINST", probs: tuple = (0.25, 0.5, 0.25),
                  truncated: bool = False) -> pd.DataFrame:
    """The details table the GPU worker builds for a check, from SYNTHETIC scores (never results)."""
    frame = parse_demo(jbody({"text": text}), JSON, settings).frame
    scored = None
    if not empty_text_mask(frame).all():
        scored = pd.DataFrame({"id": frame["id"], "lang": frame["lang"], "pred": [pred], "label_mass": [0.99],
                               "truncated": [truncated]})
        for lab, p in zip(LABELS, probs):
            scored[f"p_{lab}"] = [p]
    return assemble_details(frame, scored, LABELS, settings.input.empty_text_label)


def finish_check(runner, store, job_id: str, text: str, pred: str = "AGAINST", probs: tuple = (0.25, 0.5, 0.25),
                 truncated: bool = False) -> dict:
    """What the GPU worker writes at the end of a check (engine.JobOutput.payload, SYNTHETIC scores), then returns."""
    settings = make_settings()
    details = check_details(settings, text, pred, probs, truncated)
    meta = store.data[job_key(META, job_id)]
    escape = settings.output.escape_formula_ids
    result = {"labels_csv": labels_csv(details, settings.output.header, BASE, escape=escape,
                                       allow_repeated_ids=repeats_allowed(settings)),
              "details_csv": details_csv(details, settings.output.probability_decimals, escape=escape),
              "summary": job_summary(details, {"n_rows": 1}, run_id="run-x", seconds=1.0, prompt_tokens=9,
                                     oom_batch_sizes=[]),
              "created": meta["created"]}
    store.data[job_key(RESULT, job_id)] = result
    runner.states[meta["call_id"]] = CallState(FINISHED)
    return result


def test_demo_result_reads_the_checks_details_file(settings) -> None:
    text = details_csv(check_details(settings, BN, "AGAINST", (0.125, 0.75, 0.125)), 6, escape=True)
    got = demo_result(text)
    assert got == {"label": "AGAINST", "p_FAVOUR": 0.125, "p_AGAINST": 0.75, "p_NONE": 0.125, "lang": "bn",
                   "empty_text": False, "truncated": False}
    assert list(got) == ["label", *(f"p_{lab}" for lab in LABELS), "lang", "empty_text", "truncated"]
    flagged = demo_result(details_csv(check_details(settings, HI, "FAVOUR", truncated=True), 6, escape=True))
    assert flagged["truncated"] is True and flagged["label"] == "FAVOUR" and flagged["lang"] == "hi"


def test_a_check_that_is_empty_after_cleaning_has_no_probabilities(settings) -> None:
    assert clean_text(EMPTY_AFTER_CLEANING) == "" and EMPTY_AFTER_CLEANING.strip()  # passes demo_text, then empty
    got = demo_result(details_csv(check_details(settings, EMPTY_AFTER_CLEANING), 6, escape=True))
    assert got == {"label": settings.input.empty_text_label, "p_FAVOUR": None, "p_AGAINST": None, "p_NONE": None,
                   "lang": settings.input.undetected_lang, "empty_text": True, "truncated": False}


@pytest.mark.parametrize("details,match", [
    (None, "missing"),
    ("row,id,label,lang,p_FAVOUR,truncated,empty_text\n", "0 rows"),
    ("row,id,label,lang,p_FAVOUR,truncated,empty_text\n1,a,NONE,und,0.1,False,False\n2,b,NONE,und,0.1,False,False\n",
     "2 rows"),
    ("row,id,label,lang,truncated,empty_text\n1,demo,NONE,und,False,False\n", "p_<label>"),
    ("row,id,label,p_NONE,truncated,empty_text\n1,demo,NONE,0.5,False,False\n", "lang"),
    ("row,id,label,lang,p_NONE,truncated,empty_text\n1,demo,NONE,und,0.5,False,yes\n", "True or False"),
])
def test_demo_result_refuses_a_details_file_of_another_shape(details, match) -> None:
    with pytest.raises(ValueError, match=match):
        demo_result(details)


def test_status_payload_carries_demo_result_only_when_done() -> None:
    result = {"label": "NONE", "p_NONE": 0.9, "lang": "und", "empty_text": False, "truncated": False}
    assert status_payload(DONE, demo=result) == {"state": "done", "demo_result": result}
    assert status_payload(QUEUED, demo=result) == {"state": "queued"}
    assert status_payload(SCORING, demo=result, progress={"done": 0, "total": 1}) == {"state": "scoring", "done": 0,
                                                                                       "total": 1}


# ---- job types, retention and the sweep ----------------------------------------------------------

def test_job_type_and_retention_per_type(settings) -> None:
    assert job_type({"type": DEMO_JOB}) == DEMO_JOB
    assert job_type({}) == FILE_JOB and job_type({"type": "other"}) == FILE_JOB  # metas from before checks existed
    assert retention_hours(settings, DEMO_JOB) == settings.demo.retention_hours
    assert retention_hours(settings, FILE_JOB) == settings.jobs.retention_hours
    assert hours_text(1) == "1 hour" and hours_text(24) == "24 hours" and hours_text(0.5) == "0.5 hours"


def test_the_sweep_deletes_checks_after_their_own_retention() -> None:
    now, day, hour = 100_000.0, 86_400.0, 3_600.0
    items = [("meta:chk", {"created": now - 4000, "type": DEMO_JOB, "call_id": "c1"}),
             ("progress:chk", {"created": now - 4000}), ("result:chk", {"created": now - 4000, "details_csv": "x"}),
             ("meta:new", {"created": now - 60, "type": DEMO_JOB}), ("result:new", {"created": now - 60}),
             ("meta:file", {"created": now - 4000, "call_id": "f1"}), ("result:file", {"created": now - 4000}),
             ("result:orphan", {"created": now - 4000}),  # its meta is gone: the file retention applies
             (DEMO_SUBMISSIONS_KEY, [now - 90_000]), (SUBMISSIONS_KEY, [now - 90_000])]
    assert stale_keys(items, now, day, demo_retention_s=hour) == ["meta:chk", "progress:chk", "result:chk"]
    assert stale_keys(items, now, day) == []  # without a demo retention every job keeps the file retention
    assert stale_keys(iter(items), now, day, demo_retention_s=hour) == ["meta:chk", "progress:chk", "result:chk"]


def test_the_modal_sweep_passes_the_demo_retention_and_the_gpu_has_one_scoring_method() -> None:
    source = (ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    assert "demo_retention_s=SETTINGS.demo.retention_hours * SECONDS_PER_HOUR" in source
    tree = ast.parse(source)
    scorer = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Scorer")
    methods = [n.name for n in scorer.body if isinstance(n, ast.FunctionDef)]
    assert methods == ["load", "predict", "rescore_dev"]  # a check uses predict, like a file: no second path


def test_past_retention_counts_from_created_by_job_type(settings) -> None:
    demo_s, file_s = settings.demo.retention_hours * 3600, settings.jobs.retention_hours * 3600
    check, upload = {"created": NOW, "type": DEMO_JOB}, {"created": NOW}
    assert not past_retention(check, NOW + demo_s - 1, settings) and past_retention(check, NOW + demo_s, settings)
    assert not past_retention(upload, NOW + demo_s, settings) and past_retention(upload, NOW + file_s, settings)
    for bad in ({"type": DEMO_JOB}, {"created": "x"}, {"created": True}):  # as stale_keys: no valid time = stale
        assert past_retention(bad, NOW, settings), bad
    assert not past_retention(None, NOW + 10 * file_s, settings)  # no meta yet: the API writes it after the spawn


def test_the_sweep_cancels_unfinished_jobs_before_deleting_them() -> None:
    now, day, hour = 100_000.0, 86_400.0, 3_600.0
    items = [("meta:queued", {"created": now - 4000, "type": DEMO_JOB, "call_id": "c-queued"}),  # still waiting
             ("meta:done", {"created": now - 4000, "type": DEMO_JOB, "call_id": "c-done"}),
             ("result:done", {"created": now - 4000, "details_csv": "x"}),  # finished: deleted, not cancelled
             ("meta:fresh", {"created": now - 60, "type": DEMO_JOB, "call_id": "c-fresh"}),  # inside its retention
             ("meta:oldfile", {"created": now - day, "call_id": "c-file"}),
             ("meta:nocall", {"created": now - 4000, "type": DEMO_JOB}),
             ("progress:orphan", {"created": now - day}), (DEMO_SUBMISSIONS_KEY, [now - 60])]
    stale = stale_keys(items, now, day, demo_retention_s=hour)
    assert "meta:queued" in stale and "meta:fresh" not in stale
    assert unfinished_calls(items, stale) == ["c-file", "c-queued"]
    assert unfinished_calls(items, []) == [] and unfinished_calls(iter(items), stale) == ["c-file", "c-queued"]


def _modal_function(name: str) -> str:
    source = (ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    node = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node)


def test_the_modal_sweep_cancels_before_it_deletes_and_the_worker_skips_expired_jobs() -> None:
    sweep = _modal_function("sweep_jobs")
    assert "unfinished_calls(items, stale)" in sweep
    assert sweep.index("modal.FunctionCall.from_id(call_id).cancel()") < sweep.index("jobs.pop(")
    predict = _modal_function("predict")
    guard = predict.index("serve.past_retention(jobs.get(serve.job_key(serve.META, job_id)), time.time(), SETTINGS)")
    assert guard < predict.index("jobs.put(") < predict.index("engine.predict_upload(")  # nothing written or scored


# ---- the [demo] settings -------------------------------------------------------------------------

def _raw() -> dict:
    raw = yaml.safe_load((ROOT / "deploy" / "config.yaml").read_text(encoding="utf-8"))
    raw["web"]["allowed_origins"] = [ORIGIN]
    return raw


def test_demo_config_loads_and_is_consistent(settings) -> None:
    d = settings.demo
    assert d.max_chars > 0 and d.max_body_bytes >= JSON_BYTES_PER_CHAR * d.max_chars + JSON_WRAPPER_BYTES
    assert 0 < d.max_per_hour <= d.max_per_day and 0 < d.retention_hours <= settings.jobs.retention_hours
    assert d.poll_interval_s > 0


@pytest.mark.parametrize("change,match", [
    ({"max_chars": 0}, "max_chars must be > 0"),
    ({"max_per_hour": 0}, "max_per_hour must be > 0"),
    ({"max_per_day": 5, "max_per_hour": 6}, "max_per_day must be >= max_per_hour"),
    ({"max_chars": 1000, "max_body_bytes": 12 * 1000 + 63}, "max_body_bytes must be >= 12064"),
    ({"retention_hours": 0}, "retention_hours must be > 0"),
    ({"retention_hours": float("nan")}, "retention_hours must be > 0 and finite"),
    ({"poll_interval_s": float("inf")}, "poll_interval_s must be > 0 and finite"),
    ({"retention_hours": 169}, "7 days"),
    ({"poll_interval_s": 0}, "poll_interval_s must be > 0"),
    ({"max_chars": "1000"}, "integer"),
    ({"retention_hours": True}, "number"),
    ({"max_per_day": None}, "null"),
])
def test_bad_demo_settings_raise(change, match) -> None:
    raw = _raw()
    raw["demo"].update(change)
    with pytest.raises(ValueError, match=match):
        deploy_settings_from_mapping(raw, "<test>")


def test_demo_section_is_required_and_typo_guarded() -> None:
    raw = _raw()
    del raw["demo"]
    with pytest.raises(KeyError, match="demo"):
        deploy_settings_from_mapping(raw, "<test>")
    raw = _raw()
    raw["demo"]["max_per_dya"] = 3
    with pytest.raises(KeyError, match="max_per_dya"):
        deploy_settings_from_mapping(raw, "<test>")


def test_refusals_name_what_was_counted() -> None:
    ok, reason, _ = admit_job([NOW - 10.0] * 3, NOW, 3, 10, noun="sentence checks")
    assert not ok and reason.startswith("The service accepted 3 sentence checks in the last hour (limit 3).")
    _, reason, _ = admit_job([NOW - 10.0] * 3, NOW, 3, 10)
    assert reason.startswith("The service accepted 3 files in the last hour")  # the file wording is unchanged


def test_open_endpoint_warning_names_both_quotas() -> None:
    raw = _raw()
    raw["modal"]["access_key_secret"] = None
    raw["demo"].update(max_per_hour=7, max_per_day=21)
    text = open_endpoint_warning(deploy_settings_from_mapping(raw, "<test>"))
    assert "4 files per hour, 12 per 24 h" in text and "7 sentence checks per hour, 21 per 24 h" in text


def test_worst_case_demo_cost_is_capped_by_checks_and_by_one_day() -> None:
    raw = _raw()
    raw["demo"].update(max_per_hour=5, max_per_day=10)
    s = deploy_settings_from_mapping(raw, "<test>")
    w = worst_case_demo_daily_cost(1000, 100.0, s)  # 1,000 tokens at 100 tok/s = 10 s of scoring per check
    check_s = s.cost.assumed_cold_start_s + 10.0 + s.modal.scaledown_window_s
    assert w["check_s"] == pytest.approx(check_s) and w["busy_s"] == pytest.approx(10 * check_s)
    assert w["usd"] == pytest.approx(10 * check_s * usd_per_gpu_container_s(s))
    assert w["days_to_spend_credit"] == pytest.approx(s.cost.monthly_credit_usd / w["usd"])
    raw["demo"].update(max_per_hour=1000, max_per_day=1000)
    many = worst_case_demo_daily_cost(1000, 100.0, deploy_settings_from_mapping(raw, "<test>"))
    assert many["busy_s"] == pytest.approx(86_400.0 * s.modal.max_gpu_containers)  # one GPU-day at most


# ---- POST /demo through the HTTP layer -------------------------------------------------------------

def check(app, text: str = HI, headers: dict | None = None):
    return call(app, "POST", "/demo", jbody({"text": text}), {**JSON_HEADERS, **(headers or {})})


def check_ok(app, text: str = HI, headers: dict | None = None) -> str:
    status, _, reply = check(app, text, headers)
    assert status == 202, reply
    return json.loads(reply)["job_id"]


def test_a_check_starts_a_one_row_job_on_the_file_path() -> None:
    app, runner, store, _ = api()
    status, headers, body = check(app, f"  {BN}  ")
    reply = json.loads(body)
    assert status == 202 and set(reply) == {"job_id", "lang", "retention_hours"}
    assert reply["lang"] == "bn" and reply["retention_hours"] == make_settings().demo.retention_hours
    assert headers["cache-control"] == "no-store"
    ((job_id, records, info, created),) = runner.spawned
    assert job_id == reply["job_id"] and created == NOW
    same = parse_upload(pd.DataFrame({"id": [DEMO_ROW_ID], "text": [f"  {BN}  "]}).to_csv(index=False).encode(),
                        make_settings())
    assert records == same.frame.to_dict("records") and info == same.info  # what a one-row file would send
    assert records[0]["text"] == clean_text(BN)  # the spaces are removed by clean_text, as in a file
    assert store.data[job_key(META, job_id)] == {"call_id": "fc-call1", "created": NOW, "n_rows": 1, "type": DEMO_JOB}
    assert store.data[DEMO_SUBMISSIONS_KEY] == [NOW] and SUBMISSIONS_KEY not in store.data


def test_a_bare_sentence_as_text_plain_is_refused_without_a_job() -> None:
    """text/plain is a CORS-safelisted type: another site could POST it with no preflight, so it is refused."""
    app, runner, store, _ = api()
    status, _, body = call(app, "POST", "/demo", HI.encode("utf-8"), {"content-type": "text/plain; charset=utf-8"})
    assert status == 415 and "application/json" in json.loads(body)["error"]
    assert runner.spawned == [] and store.data == {}


@pytest.mark.parametrize("body,ctype,status,match", [
    (jbody({"text": ""}), JSON, 400, "the text is empty"),
    (jbody({"text": "   "}), JSON, 400, "the text is empty"),
    (jbody({"text": "a" * 1001}), JSON, 413, "1,001 characters; the limit is 1,000"),
    (b"not json", JSON, 400, "not valid JSON"),
    (jbody({"text": 7}), JSON, 400, '"text" is a string'),
    (jbody([HI]), JSON, 400, '"text" is a string'),
    (b"\xff\xfe", JSON, 400, "not UTF-8"),
    (b"[" * 5000 + b"]" * 5000, JSON, 400, "not valid JSON"),
    (jbody({"text": HI}), TEXT, 415, "Content-Type"),
    (jbody({"text": HI}), "text/csv", 415, "Content-Type"),
    (jbody({"text": HI}), None, 415, "Content-Type"),
    (jbody({"text": HI}), "multipart/form-data; boundary=x", 415, "Content-Type"),
])
def test_bad_checks_are_refused_without_a_job(body, ctype, status, match) -> None:
    assert make_settings().demo.max_chars == 1000  # the 413 row is written for the deployed cap
    app, runner, store, _ = api()
    got, _, reply = call(app, "POST", "/demo", body, {"content-type": ctype} if ctype else None)
    assert got == status and match in json.loads(reply)["error"]
    assert runner.spawned == [] and store.data == {}  # nothing spawned, nothing counted


def test_an_oversized_body_is_refused_while_reading() -> None:
    app, runner, store, _ = api()
    d = make_settings().demo
    status, _, reply = call(app, "POST", "/demo", b"x" * 10, {**JSON_HEADERS, "content-length": str(d.max_body_bytes + 1)})
    assert status == 413 and f"the limit is {d.max_chars:,} characters" in json.loads(reply)["error"]
    status, _, _ = call(app, "POST", "/demo", jbody({"text": "a" * d.max_body_bytes}), JSON_HEADERS)  # streamed
    assert status == 413 and runner.spawned == [] and store.data == {}


def test_the_longest_sentence_fits_the_body_cap_even_fully_escaped() -> None:
    app, runner, *_ = api()
    m = make_settings().demo.max_chars
    body = json.dumps({"text": "\U0001F30D" * m}).encode()  # ensure_ascii: 12 bytes (a surrogate pair) per character
    assert len(body) > JSON_BYTES_PER_CHAR * m
    assert call(app, "POST", "/demo", body, JSON_HEADERS)[0] == 202
    status, _, reply = call(app, "POST", "/demo", json.dumps({"text": "\U0001F30D" * (m + 1)}).encode(), JSON_HEADERS)
    assert status == 413 and f"{m + 1:,} characters" in json.loads(reply)["error"] and len(runner.spawned) == 1


def test_checks_never_use_up_the_file_quota() -> None:
    app, runner, store, _ = api(demo__max_per_hour=2, demo__max_per_day=3)
    check_ok(app)
    check_ok(app)
    status, _, reply = check(app)
    assert status == 429 and "2 sentence checks in the last hour (limit 2)" in json.loads(reply)["error"]
    assert store.data[DEMO_SUBMISSIONS_KEY] == [NOW, NOW] and SUBMISSIONS_KEY not in store.data
    for _ in range(make_settings().limits.max_jobs_per_hour):  # every file upload of the hour is still there
        submit(app)
    assert call(app, "POST", "/jobs", GOOD_CSV)[0] == 429
    assert store.data[DEMO_SUBMISSIONS_KEY] == [NOW, NOW]  # file uploads never touch the check counter


def test_a_full_file_quota_does_not_block_checks() -> None:
    app, runner, store, _ = api()
    full = [NOW - 60.0] * make_settings().limits.max_jobs_per_day
    store.data[SUBMISSIONS_KEY] = list(full)
    assert call(app, "POST", "/jobs", GOOD_CSV)[0] == 429
    check_ok(app)
    assert store.data[SUBMISSIONS_KEY] == full and store.data[DEMO_SUBMISSIONS_KEY] == [NOW]


def test_the_daily_check_cap() -> None:
    app, runner, store, _ = api()
    d = make_settings().demo
    store.data[DEMO_SUBMISSIONS_KEY] = [NOW - 7200.0] * d.max_per_day  # older than an hour, inside the day
    status, _, reply = check(app)
    assert status == 429 and runner.spawned == []
    assert f"{d.max_per_day} sentence checks in the last 24 hours (limit {d.max_per_day})" in json.loads(reply)["error"]


def test_both_limits_are_exact_under_concurrent_checks_and_uploads() -> None:
    app, runner, store, _ = api(demo__max_per_hour=3, demo__max_per_day=3)

    async def burst():
        checks = [send_request(app, "POST", "/demo", jbody({"text": HI}), JSON_HEADERS) for _ in range(8)]
        files = [send_request(app, "POST", "/jobs", GOOD_CSV) for _ in range(6)]
        return await asyncio.gather(*checks, *files)

    replies = asyncio.run(burst())
    n_files = make_settings().limits.max_jobs_per_hour
    assert sorted(r[0] for r in replies[:8]) == [202] * 3 + [429] * 5
    assert sorted(r[0] for r in replies[8:]) == [202] * n_files + [429] * (6 - n_files)
    assert len(store.data[DEMO_SUBMISSIONS_KEY]) == 3 and len(store.data[SUBMISSIONS_KEY]) == n_files
    assert len(runner.spawned) == 3 + n_files


def test_a_failed_check_spawn_answers_503_and_is_not_counted(capsys) -> None:
    app, runner, store, _ = api()

    async def broken(*args):
        raise ConnectionError(f"modal unreachable while sending {SECRET}")

    runner.spawn = broken
    status, headers, reply = check(app, SECRET, {"origin": ORIGIN})
    assert status == 503 and "try again" in json.loads(reply)["error"].lower()
    assert headers["access-control-allow-origin"] == ORIGIN and store.data == {}
    out = capsys.readouterr()
    assert "ConnectionError" in out.out and SECRET not in out.out + out.err  # only the exception type is logged


def test_check_status_lifecycle_and_demo_result() -> None:
    app, runner, store, _ = api()
    job = check_ok(app, BN)
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 202 and json.loads(body) == {"state": QUEUED}
    store.data[job_key(PROGRESS, job)] = {"state": SCORING, "done": 0, "total": 1, "created": NOW}
    assert json.loads(call(app, "GET", f"/jobs/{job}")[2]) == {"state": SCORING, "done": 0, "total": 1}
    finish_check(runner, store, job, BN, "AGAINST", (0.25, 0.5, 0.25))
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 200 and json.loads(body) == {"state": DONE, "demo_result": {
        "label": "AGAINST", "p_FAVOUR": 0.25, "p_AGAINST": 0.5, "p_NONE": 0.25, "lang": "bn", "empty_text": False,
        "truncated": False}}
    assert call(app, "GET", f"/jobs/{job}/labels.csv")[2].decode() == f"id,label\n{DEMO_ROW_ID},AGAINST\n"


def test_a_check_that_is_empty_after_cleaning_reports_it() -> None:
    app, runner, store, _ = api()
    job = check_ok(app, EMPTY_AFTER_CLEANING)
    assert empty_text_mask(pd.DataFrame(runner.spawned[0][1])).all()  # the GPU worker will not score it
    finish_check(runner, store, job, EMPTY_AFTER_CLEANING)
    result = json.loads(call(app, "GET", f"/jobs/{job}")[2])["demo_result"]
    assert result["empty_text"] is True and result["label"] == "NONE" and result["p_FAVOUR"] is None


def test_an_unreadable_check_result_fails_cleanly(capsys) -> None:
    app, runner, store, _ = api()
    job = check_ok(app)
    store.data[job_key(RESULT, job)] = {"labels_csv": "id,label\n", "details_csv": "id,label\n", "created": NOW}
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 200 and json.loads(body) == {
        "state": "failed", "error": "The check finished but its result could not be read. Check the sentence again."}
    assert "ValueError" in capsys.readouterr().out


def test_lost_checks_say_to_check_the_sentence_again() -> None:
    app, runner, store, _ = api()
    gone = check_ok(app)
    runner.states["fc-call1"] = CallState(GONE)
    status, _, body = call(app, "GET", f"/jobs/{gone}")
    assert status == 410 and json.loads(body)["error"].endswith("Check the sentence again.")
    finished = check_ok(app)
    runner.states["fc-call2"] = CallState(FINISHED)  # returned, but its result entry is missing
    assert json.loads(call(app, "GET", f"/jobs/{finished}")[2]) == {
        "state": "failed", "error": "The job finished but its results are gone. Check the sentence again."}


def test_a_check_expires_after_the_demo_retention_while_a_file_job_stays() -> None:
    clock = Clock()
    app, runner, store, _ = api(clock=clock)
    hours = make_settings().demo.retention_hours
    sentence = check_ok(app)
    finish_check(runner, store, sentence, HI)
    upload = submit(app)
    finish(runner, store, upload)
    clock.now = NOW + hours * 3600 - 1
    assert call(app, "GET", f"/jobs/{sentence}")[0] == 200  # still inside the check's retention
    clock.now = NOW + hours * 3600
    status, _, body = call(app, "GET", f"/jobs/{sentence}")
    assert status == 410 and json.loads(body) == {"state": "expired", "error": (
        f"This check's result was deleted (it is kept for {hours_text(hours)}). Check the sentence again.")}
    assert not any(k.endswith(sentence) for k in store.data) and call(app, "GET", f"/jobs/{sentence}")[0] == 404
    assert call(app, "GET", f"/jobs/{upload}")[0] == 200  # the file job keeps jobs.retention_hours
    assert runner.cancelled == []  # a finished check is deleted, never cancelled


def test_the_check_retention_comes_from_the_config() -> None:
    clock = Clock()
    app, runner, store, _ = api(clock=clock, demo__retention_hours=0.5)
    job = check_ok(app)
    clock.now = NOW + 1799
    assert call(app, "GET", f"/jobs/{job}")[0] == 202
    clock.now = NOW + 1800
    assert "no result after 0.5 hours" in json.loads(call(app, "GET", f"/jobs/{job}")[2])["error"]


@pytest.mark.parametrize("kind", [DEMO_JOB, FILE_JOB])
def test_a_job_still_waiting_at_its_retention_is_cancelled_and_says_so(kind) -> None:
    """A check queued behind long files for more than its retention: its GPU call is cancelled before its entries
    are deleted (else it would still run and write entries no meta points to), and the reply does not claim a
    result that never existed."""
    clock = Clock()
    app, runner, store, _ = api(clock=clock)
    job = check_ok(app) if kind == DEMO_JOB else submit(app)
    hours = retention_hours(make_settings(), kind)
    clock.now = NOW + hours * 3600 - 1
    assert call(app, "GET", f"/jobs/{job}")[0] == 202 and runner.cancelled == []  # still waiting for the GPU
    clock.now = NOW + hours * 3600
    status, _, body = call(app, "GET", f"/jobs/{job}")
    what, again = ("check", "Check the sentence again.") if kind == DEMO_JOB else ("job", "Upload the file again.")
    assert status == 410 and json.loads(body) == {"state": "expired", "error": (
        f"This {what} had no result after {hours_text(hours)}, so it was stopped and deleted. {again}")}
    assert runner.cancelled == ["fc-call1"] and not any(k.endswith(job) for k in store.data)
    assert call(app, "GET", f"/jobs/{job}")[0] == 404 and runner.cancelled == ["fc-call1"]


def test_deleting_a_running_check_cancels_it() -> None:
    app, runner, store, _ = api()
    job = check_ok(app)
    assert json.loads(call(app, "DELETE", f"/jobs/{job}")[2]) == {"deleted": True}
    assert runner.cancelled == ["fc-call1"] and not any(k.endswith(job) for k in store.data)


def test_info_exposes_the_check_settings() -> None:
    app, *_ = api(demo__max_chars=200, demo__max_body_bytes=4096, demo__retention_hours=0.5)
    info = json.loads(call(app, "GET", "/info")[2])
    d = make_settings().demo
    assert {k: info[k] for k in info if k.startswith("demo_")} == {
        "demo_max_chars": 200, "demo_max_per_hour": d.max_per_hour, "demo_max_per_day": d.max_per_day,
        "demo_retention_hours": 0.5, "demo_poll_interval_s": d.poll_interval_s}
    assert info["retention_hours"] == make_settings().jobs.retention_hours  # the file values are unchanged


def test_checks_need_the_access_key_when_one_is_configured() -> None:
    app, runner, store, _ = api(key="s3cret", modal__access_key_secret="stance-access-key")
    assert check(app)[0] == 401 and check(app, headers={"x-access-key": "wrong"})[0] == 401
    assert runner.spawned == [] and store.data == {}
    job = check_ok(app, headers={"x-access-key": "s3cret"})
    assert call(app, "GET", f"/jobs/{job}")[0] == 401
    assert call(app, "GET", f"/jobs/{job}", headers={"x-access-key": "s3cret"})[0] == 202


def test_cors_allows_checks_only_from_the_site() -> None:
    app, *_ = api()
    preflight = {"origin": ORIGIN, "access-control-request-method": "POST",
                 "access-control-request-headers": "content-type"}
    status, headers, _ = call(app, "OPTIONS", "/demo", headers=preflight)
    assert status == 200 and headers["access-control-allow-origin"] == ORIGIN
    status, headers, _ = call(app, "OPTIONS", "/demo", headers={**preflight, "origin": "https://evil.example"})
    assert status == 400 and "access-control-allow-origin" not in headers
    _, headers, _ = check(app, HI, {"origin": ORIGIN})
    assert headers["access-control-allow-origin"] == ORIGIN
    _, headers, _ = check(app, HI, {"origin": "https://evil.example"})
    assert "access-control-allow-origin" not in headers


def test_the_sentence_is_never_logged_or_stored(capsys) -> None:
    app, runner, store, _ = api()
    job = check_ok(app, SECRET)
    call(app, "GET", f"/jobs/{job}")
    finish_check(runner, store, job, SECRET, "NONE", (0.1, 0.1, 0.8))
    for path in (f"/jobs/{job}", f"/jobs/{job}/labels.csv", f"/jobs/{job}/details.csv"):
        assert SECRET not in call(app, "GET", path)[2].decode()
    assert SECRET not in repr(store.data)  # meta, result and the quota hold no text
    assert call(app, "DELETE", f"/jobs/{job}")[0] == 200
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err

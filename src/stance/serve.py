"""Hosted-app logic that needs no model, no GPU and no Modal: upload checks, output files, job helpers.

Used by deploy/modal_app.py (Modal backend), deploy/engine.py (model side) and src/stance/serve_api.py
(HTTP layer); unit-tested on CPU in tests/test_serve.py. Settings come from deploy/config.yaml
(stance.serve_config). Nothing here stores the uploaded text: it is parsed, cleaned and handed on.

Upload contract (what a person may send):
  - a UTF-8 CSV (a UTF-8 byte-order mark is fine; UTF-16 and other encodings are refused with a hint);
  - a header row with an id and a text column (names from the config, matched case-insensitively and
    ignoring surrounding spaces); other columns (e.g. a gold label) are IGNORED and never read further;
  - every row has exactly as many fields as the header (a text with an unquoted comma or line break
    would otherwise shift its fields into the id column; such a file is refused, naming the line);
    blank lines are skipped;
  - 1..max_rows rows, at most max_bytes bytes; ids non-blank after stripping spaces;
  - ids that repeat (compared after stripping spaces and after the formula escape below), by
    input.on_duplicate_ids: 'warn' accepts the file and every output keeps the input row order (the
    labels file has one row per input row, row k = input row k; the details file adds 'row', the 1-based
    position of the comment among the file's data rows), and the job reply and summary carry a warning;
    'refuse' answers 400 with how to make the ids unique. The likely case: Hindi and Bengali files that
    are each numbered 1..500, joined into one upload.
Then, exactly as scripts/predict_llm.py treats an id,text file (stance.prediction_inputs):
the text is cleaned with stance.normalize.clean_text, the language is detected from the script
(Devanagari -> hi, Bengali -> bn, else 'und'; reporting only, the prompt never sees it).
Empty text (after cleaning): the row is NOT scored; it gets the configured label (NONE: an empty
comment states no stance) and empty_text=True in the details file.

Outputs: the labels file (header from the config, default id,label; one row per input row, input
order; written by stance.submission.write_submission) and a details file (row, id, label, lang,
lang_source, p_<label>..., label_mass, truncated, empty_text), also one row per input row in input
order. Scores are matched to input rows by position, never by id, so repeated ids are safe. CSV injection: with
output.escape_formula_ids, an id starting with = + - @ TAB or CR that is not a plain number is
written with a leading apostrophe (OWASP "CSV Injection"), so a spreadsheet shows it as text.
Labels, languages, numbers and flags come from fixed vocabularies and need no escaping.

Jobs: a job id is secrets.token_urlsafe(jobs.id_bytes) (256 random bits by default), never Modal's
own call id. The jobs store (a modal.Dict) holds, per job, '<kind>:<job id>' entries (meta, progress,
result), each with the upload time 'created'; entries older than the job's retention are deleted
when read and by a scheduled sweep (stale_keys).

Single-sentence check (POST /demo, the page's "Try one sentence" box): the body is JSON {"text": ...}
only; text/plain is refused because it skips the CORS preflight (demo_text checks it: non-empty after stripping, at most demo.max_chars characters, valid
UTF-8, no NUL; the sentence itself is passed on unstripped, as a file cell is). The sentence then becomes a
ONE-ROW id,text CSV (demo_upload) that goes through
parse_upload and the same GPU job as any file, so cleaning, language tagging, prompt and scoring are the
file path, not a copy of it. A check is a job whose meta entry has type 'demo': it is admitted against its
own caps (DEMO_SUBMISSIONS_KEY, demo.max_per_*), never the file caps, and kept for demo.retention_hours.
Its status reply carries demo_result (label, p_<label>..., lang, empty_text, truncated), read back from
the job's own details file. The sentence is never logged or stored by our code.
"""

from __future__ import annotations

import csv
import hmac
import io
import json
import math
import re
import secrets
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from stance.config import Config
from stance.prediction_inputs import InputOptions, prepare_prediction_inputs
from stance.serve_config import ON_DUPLICATE_WARN, DeploySettings
from stance.submission import write_submission

UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")
OTHER_SEPARATORS = (";", "\t", "|")
SECONDS_PER_HOUR, SECONDS_PER_DAY = 3600.0, 86400.0
# Job states shown to the user. queued: waiting for the GPU (includes a cold start); scoring: rows
# being scored; done; failed; expired (deleted after the retention, or unknown to Modal any more).
QUEUED, SCORING, DONE, FAILED, EXPIRED = "queued", "scoring", "done", "failed", "expired"
STATES = (QUEUED, SCORING, DONE, FAILED, EXPIRED)
UPLOAD_NAME = "upload"
# Jobs store layout: '<kind>:<job id>' -> dict with 'created'; SUBMISSIONS_KEY -> list of upload times;
# DEMO_SUBMISSIONS_KEY -> list of single-sentence check times (a separate quota).
META, PROGRESS, RESULT = "meta", "progress", "result"
JOB_KINDS = (META, PROGRESS, RESULT)
SUBMISSIONS_KEY = "submissions"
DEMO_SUBMISSIONS_KEY = "demo_submissions"
# Job types, stored as meta['type']. A meta without 'type' is a file job (written before checks existed).
FILE_JOB, DEMO_JOB = "file", "demo"
# The id of the one row a sentence check becomes (internal; the page never shows it).
DEMO_ROW_ID = "demo"
JSON_MEDIA = "application/json"
DEMO_BODY_HELP = 'Send {"text": "<one sentence>"}: a JSON object whose "text" is a string.'
URLSAFE = re.compile(r"[A-Za-z0-9_-]+")
# OWASP CSV Injection: cells starting with these characters may be run as a formula by a spreadsheet.
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
PLAIN_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
FORMULA_PREFIX = "'"
# Columns of a parsed upload (ParsedUpload.frame), in this order; also the records handed to the GPU job.
# row = 1-based position of the comment among the file's data rows (header not counted, blank lines skipped).
FRAME_COLUMNS = ("row", "id", "lang", "lang_source", "text")
# Shown when ids repeat and input.on_duplicate_ids is 'refuse'. The likely case: Hindi and Bengali files
# that are each numbered 1..500, joined.
DUPLICATE_ID_HELP = (
    "Every id must be unique in one file, because the labels file is matched to your comments by id. "
    "If your Hindi and Bengali comments are both numbered 1..500, upload them as two separate files, or "
    "make the ids unique (for example hi_1 and bn_1). A language column does not help: only the id and "
    "text columns are read.")


class InputError(ValueError):
    """A problem with an uploaded file, worded for the person who uploaded it. `status` = HTTP code."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ParsedUpload:
    """frame: FRAME_COLUMNS (row, id, lang, lang_source, text cleaned), in file order; info: counts and
    warnings for the job reply and summary."""

    frame: pd.DataFrame
    info: dict


# ------------------------------------------------------------------------------- reading uploads

def _mib(n_bytes: int) -> str:
    return f"{n_bytes / 1048576:.1f} MB"


def size_error(max_bytes: int, n_bytes: int | None = None) -> InputError:
    """InputError 413 for an upload over the byte cap (n_bytes None: size unknown, reading was stopped)."""
    size = _mib(n_bytes) if n_bytes is not None else f"larger than {_mib(max_bytes)}"
    return InputError(f"The file is {size}; the limit is {_mib(max_bytes)}. Split it into smaller files.", 413)


def check_declared_size(content_length: str | None, max_bytes: int) -> None:
    """InputError 413 when a Content-Length header already exceeds the cap (before reading the body)."""
    if content_length is not None and content_length.strip().isdigit() and int(content_length) > max_bytes:
        raise size_error(max_bytes, int(content_length))


def decode_upload(data: bytes, max_bytes: int) -> str:
    """The upload as text: UTF-8 with an optional byte-order mark; InputError otherwise."""
    if not data or not data.strip():
        raise InputError("The file is empty.")
    if len(data) > max_bytes:
        raise size_error(max_bytes, len(data))
    if data.startswith(UTF16_BOMS):
        raise InputError("The file is saved as UTF-16 (\"Unicode text\"). Save it as \"CSV UTF-8\" and upload again.")
    if b"\x00" in data:
        raise InputError("The file contains NUL bytes, so it is not a text CSV (maybe UTF-16 without a byte-order "
                         "mark, or an .xlsx workbook). Save it as \"CSV UTF-8 (comma delimited)\" and upload again.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise InputError(f"The file is not UTF-8 text (first unreadable byte at position {err.start}). "
                         "Save it as \"CSV UTF-8 (comma delimited)\" and upload again.") from None


def read_table(text: str) -> tuple[list[str], list[list[str]]]:
    """(header, rows) of a comma-separated text; every row has exactly len(header) fields.

    Strict on purpose: a row with more or fewer fields than the header means an unquoted comma or line
    break, which would move text into the id column. Blank lines are skipped. InputError otherwise.
    """
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)  # newline='': csv module docs
    header: list[str] | None = None
    rows: list[list[str]] = []
    try:
        for fields_ in reader:
            if not fields_ or (len(fields_) == 1 and fields_[0].strip() == "" and header is not None):
                continue  # a blank line
            if header is None:
                header = fields_
                continue
            if len(fields_) != len(header):
                raise InputError(f"Line {reader.line_num} has {len(fields_)} fields but the header has {len(header)}. "
                                 "Put double quotes around texts that contain commas or line breaks "
                                 "(spreadsheet programs do this when saving as CSV).")
            rows.append(fields_)
    except csv.Error as err:
        raise InputError(f"The file is not a readable CSV (line {reader.line_num}: {str(err)[:160]}). Check the "
                         "quotes around texts that contain commas or line breaks.") from None
    if header is None:
        raise InputError("The file has no header row.")
    return header, rows


def find_column(columns: Sequence[object], wanted: str) -> int:
    """Position of the one column named `wanted` ignoring case and surrounding spaces; InputError otherwise."""
    matches = [i for i, c in enumerate(columns) if str(c).strip().lower() == wanted.strip().lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise InputError(f"The file has more than one '{wanted}' column: {[str(columns[i]) for i in matches]}.")
    shown = ", ".join(repr(str(c)) for c in list(columns)[:10])
    hint = ""
    if len(columns) == 1 and any(sep in str(columns[0]) for sep in OTHER_SEPARATORS):
        hint = " The file seems to use ';' or tabs between columns; save it as comma-separated CSV."
    raise InputError(f"The file has no '{wanted}' column (found: {shown}). The first row must name the "
                     f"columns, for example: id,text.{hint}")


def duplicate_id_error(ids: pd.Series) -> InputError | None:
    """InputError naming repeated ids (compared after stripping spaces), with how to fix it; else None.

    Blank ids are skipped here; prepare_prediction_inputs refuses them (and still re-checks duplicates).
    """
    stripped = ids.astype(str).str.strip()
    stripped = stripped[stripped != ""]
    dupes = stripped[stripped.duplicated()]
    if dupes.empty:
        return None
    return InputError(f"{len(dupes)} duplicate ids (e.g. {dupes.iat[0]!r}). {DUPLICATE_ID_HELP}")


def repeated_ids(ids: Iterable[str]) -> dict[str, int]:
    """{id: number of rows} for every id that occurs on more than one row, in first-seen order."""
    counts = Counter(ids)
    return {i: n for i, n in counts.items() if n > 1}


def repeated_ids_warning(n_ids: int, n_rows: int) -> str:
    """The plain-language warning for an accepted upload whose ids repeat (no ids, no text: counts only)."""
    head = "1 id repeats" if n_ids == 1 else f"{n_ids:,} ids repeat"
    return (f"{head}; output keeps your row order. {n_rows:,} rows share an id with another row (for example "
            "Hindi and Bengali comments both numbered from 1). Row k of the labels file is row k of your file, "
            "so match labels to comments by position, not by id. The details file adds each row's number "
            "(row, 1 = first comment) and its detected language (lang).")


def repeats_allowed(settings: DeploySettings) -> bool:
    """True when the deploy config accepts uploads whose ids repeat (input.on_duplicate_ids: warn)."""
    return settings.input.on_duplicate_ids == ON_DUPLICATE_WARN


def parse_upload(data: bytes, settings: DeploySettings) -> ParsedUpload:
    """Validate one uploaded CSV and prepare it exactly like predict_llm.py prepares an id,text file.

    InputError (400, or 413 for size/row caps) names the first problem in plain language. Repeated ids
    follow input.on_duplicate_ids (module docstring); info['warnings'] lists what the person should know.
    """
    header, rows = read_table(decode_upload(data, settings.limits.max_bytes))
    id_pos = find_column(header, settings.input.id_column)
    text_pos = find_column(header, settings.input.text_column)
    n_rows = len(rows)
    if n_rows == 0:
        raise InputError("The file has a header row but no comments.")
    if n_rows > settings.limits.max_rows:
        raise InputError(f"The file has {n_rows:,} rows; the limit is {settings.limits.max_rows:,} per upload. "
                         "Split it into smaller files.", 413)
    pair = pd.DataFrame({"id": [r[id_pos] for r in rows], "text": [r[text_pos] for r in rows]}, dtype=str)
    allow_repeats = repeats_allowed(settings)
    if not allow_repeats:
        duplicate = duplicate_id_error(pair["id"])
        if duplicate is not None:
            raise duplicate
    options = InputOptions(id_column="id", text_column="text", undetected_lang=settings.input.undetected_lang,
                           clean_text=True, allow_duplicate_ids=allow_repeats)
    try:
        frame, info = prepare_prediction_inputs(pair, options, UPLOAD_NAME)
    except ValueError as err:
        raise InputError(f"Problem in the file: {err}.") from None
    escaped = output_ids(frame["id"], settings.output.escape_formula_ids)
    repeats = repeated_ids(escaped)  # as written to the output files
    if repeats and not allow_repeats:
        raise InputError("Two ids become the same once ids that start with = + - or @ are written with a leading "
                         "' (spreadsheet-formula protection). Rename one of them.")
    info = {key: info[key] for key in ("n_rows", "n_text_changed_by_cleaning", "n_empty_text", "lang_counts",
                                       "lang_source_counts", "scripts")}
    info["columns_used"] = [header[id_pos], header[text_pos]]
    info["n_columns_ignored"] = len(header) - 2
    info["n_ids_formula_escaped"] = int(sum(a != b for a, b in zip(escaped, frame["id"])))
    info["n_repeated_ids"] = len(repeats)
    info["n_rows_with_repeated_id"] = int(sum(repeats.values()))
    info["warnings"] = [repeated_ids_warning(len(repeats), info["n_rows_with_repeated_id"])] if repeats else []
    frame.insert(0, "row", np.arange(1, len(frame) + 1, dtype=int))
    return ParsedUpload(frame=frame[list(FRAME_COLUMNS)], info=info)


# ------------------------------------------------------------------------------- single-sentence check

def demo_too_long(max_chars: int, n_chars: int | None = None) -> InputError:
    """InputError 413 for a sentence over demo.max_chars (n_chars None: the request body was already too big)."""
    size = f"{n_chars:,} characters" if n_chars is not None else "too long"
    return InputError(f"The sentence is {size}; the limit is {max_chars:,} characters. Shorten it, or upload "
                      "longer texts as a CSV file.", 413)


def _media_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def demo_text(data: bytes, content_type: str | None, max_chars: int) -> str:
    """The sentence of a POST /demo body AS SENT (not stripped); InputError (worded for the page) otherwise.

    Content-Type application/json only: {"text": "<sentence>"} (other keys are ignored). text/plain is refused
    (415) because a browser sends it from any site without a CORS preflight, so other pages could spend the
    check quota through their visitors. Read as UTF-8 (a byte-order mark is dropped); characters are Unicode
    code points.
    The empty and length checks ignore surrounding whitespace, but the text is passed on unchanged, so
    stance.normalize.clean_text sees the raw text exactly as it sees a file cell: its mojibake repair needs a
    trailing NBSP (U+00A0) or NEL (U+0085), the last byte of some garbled characters, which strip() removes.
    """
    media = _media_type(content_type)
    if media != JSON_MEDIA:  # text/plain is refused: browsers send it cross-site WITHOUT a CORS preflight
        raise InputError(f"{DEMO_BODY_HELP} Use Content-Type {JSON_MEDIA}.", 415)
    try:
        body = data.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise InputError(f"The text is not UTF-8 (first unreadable byte at position {err.start}).") from None
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):  # RecursionError: a deeply nested body under max_body_bytes
        raise InputError(f"The request is not valid JSON. {DEMO_BODY_HELP}") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise InputError(DEMO_BODY_HELP)
    body = payload["text"]
    shown = body.strip()  # for the checks only; `body` is returned unchanged (docstring)
    if not shown:
        raise InputError("Type a sentence first: the text is empty.")
    if len(shown) > max_chars:
        raise demo_too_long(max_chars, len(shown))
    if "\x00" in body:
        raise InputError("The text contains a NUL character. Remove it and try again.")
    try:
        body.encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate from a JSON \\ud800-style escape
        raise InputError("The text contains an unpaired surrogate (a broken \\u escape), so it is not valid "
                         "Unicode text.") from None
    return body


def demo_upload(text: str, settings: DeploySettings) -> bytes:
    """The one-row id,text CSV (UTF-8) a sentence check becomes; quoted by the csv module like a spreadsheet."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([settings.input.id_column, settings.input.text_column])
    writer.writerow([DEMO_ROW_ID, text])
    return buffer.getvalue().encode("utf-8")


def parse_demo(data: bytes, content_type: str | None, settings: DeploySettings) -> ParsedUpload:
    """A POST /demo body checked (demo_text) and prepared exactly like a one-row upload (parse_upload)."""
    return parse_upload(demo_upload(demo_text(data, content_type, settings.demo.max_chars), settings), settings)


def _flag(value: str, column: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"details file: {column} must be True or False, got {value!r}")
    return value == "True"


def demo_result(details_text: object) -> dict:
    """{label, p_<label>..., lang, empty_text, truncated} of a finished check, read from its details file.

    `details_text` = the job's details file (details_csv): exactly one row. Probabilities are floats, or None
    for a text that was empty after cleaning (not scored). ValueError if the file is not that shape.
    """
    if not isinstance(details_text, str):
        raise ValueError("details file missing")
    rows = list(csv.DictReader(io.StringIO(details_text, newline="")))
    if len(rows) != 1:
        raise ValueError(f"details file has {len(rows)} rows, expected 1")
    row = rows[0]
    probs = {col: (float(value) if value != "" else None) for col, value in row.items() if col.startswith("p_")}
    missing = [col for col in ("label", "lang", "empty_text", "truncated") if col not in row]
    if missing or not probs:
        raise ValueError(f"details file lacks {missing or ['p_<label>']}")
    return {"label": row["label"], **probs, "lang": row["lang"],
            "empty_text": _flag(row["empty_text"], "empty_text"), "truncated": _flag(row["truncated"], "truncated")}


# ------------------------------------------------------------------------------- outputs

def escape_formula(cell: str) -> str:
    """`cell` with a leading apostrophe when a spreadsheet would read it as a formula (OWASP), else unchanged.

    Plain numbers such as -12 or +3.5 are left alone: spreadsheets read them as numbers, not formulas.
    """
    if cell.startswith(FORMULA_START) and not PLAIN_NUMBER.fullmatch(cell):
        return FORMULA_PREFIX + cell
    return cell


def output_ids(ids: Iterable[object], escape: bool) -> list[str]:
    """Ids as written to the output files (formula-escaped when `escape`)."""
    return [escape_formula(str(i)) if escape else str(i) for i in ids]


def empty_text_mask(frame: pd.DataFrame) -> pd.Series:
    """True where the (cleaned) text is empty: such rows are not scored."""
    return frame["text"].astype(str).str.strip() == ""


def prob_columns(labels: Sequence[str]) -> list[str]:
    return [f"p_{lab}" for lab in labels]


def details_columns(labels: Sequence[str]) -> list[str]:
    """Columns of the details file, in order."""
    return ["row", "id", "label", "lang", "lang_source", *prob_columns(labels), "label_mass", "truncated",
            "empty_text"]


def assemble_details(frame: pd.DataFrame, scored: pd.DataFrame | None, labels: Sequence[str],
                     empty_label: str) -> pd.DataFrame:
    """One row per input row (input order): details_columns(labels).

    `frame` = ParsedUpload.frame. `scored` holds the scored (non-empty) rows IN INPUT ORDER: id, pred,
    p_<label>..., label_mass, truncated (stance.llm.model.predictions_table keeps the order of the rows it
    was given). Scores are placed by position, not by id, so repeated ids cannot mix up rows. Empty-text
    rows get `empty_label`, no probabilities. ValueError if the scored ids are not exactly the non-empty
    input ids in input order.
    """
    labels = list(labels)
    if empty_label not in labels:
        raise ValueError(f"empty_text_label {empty_label!r} is not one of the labels {labels}")
    empty = empty_text_mask(frame).to_numpy()
    expected = frame.loc[~empty, "id"].tolist()
    got = [] if scored is None else scored["id"].tolist()
    if got != expected:
        raise ValueError(f"scored rows are not the non-empty input rows in input order ({len(got)} scored, "
                         f"{len(expected)} expected)")
    out = frame[["row", "id", "lang", "lang_source"]].reset_index(drop=True).copy()
    out["label"] = empty_label
    for col in [*prob_columns(labels), "label_mass"]:
        out[col] = np.nan
    out["truncated"] = False
    out["empty_text"] = empty
    if scored is not None and len(scored):
        rows = ~empty
        out.loc[rows, "label"] = scored["pred"].to_numpy()
        for col in [*prob_columns(labels), "label_mass"]:
            out.loc[rows, col] = scored[col].astype(float).to_numpy()
        out.loc[rows, "truncated"] = scored["truncated"].astype(bool).to_numpy()
    bad = sorted(set(out["label"]) - set(labels))
    if bad:
        raise ValueError(f"labels {bad} outside {labels}")
    return out[details_columns(labels)]


def labels_csv(details: pd.DataFrame, header: Sequence[str], base: Config, *, escape: bool,
               allow_repeated_ids: bool = False) -> str:
    """The labels file (header, then id,label rows in input order) via stance.submission.write_submission.

    allow_repeated_ids = repeats_allowed(settings): an id may then occur on several rows (row k = input row k).
    """
    cfg = replace(base, submission_header=tuple(header))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "labels.csv"
        write_submission(output_ids(details["id"], escape), details["label"].tolist(), path, cfg,
                         allow_duplicate_ids=allow_repeated_ids)
        return path.read_text(encoding="utf-8")


def details_csv(details: pd.DataFrame, decimals: int, *, escape: bool) -> str:
    """The details file as UTF-8 CSV text (empty cells for rows that were not scored)."""
    out = details.assign(id=output_ids(details["id"], escape))
    return out.to_csv(index=False, lineterminator="\n", float_format=f"%.{decimals}f")


def job_summary(details: pd.DataFrame, info: Mapping, *, run_id: str, seconds: float, prompt_tokens: int,
                oom_batch_sizes: Sequence[int]) -> dict:
    """Counts and warnings shown to the user when a job is done (no text, no ids, no probabilities)."""
    return {
        "run_id": run_id, "n_rows": int(len(details)),
        "label_counts": {str(k): int(v) for k, v in details["label"].value_counts().sort_index().items()},
        "lang_counts": dict(info.get("lang_counts", {})),
        "n_empty_text": int(details["empty_text"].sum()), "n_truncated": int(details["truncated"].sum()),
        "n_text_changed_by_cleaning": int(info.get("n_text_changed_by_cleaning", 0)),
        "n_columns_ignored": int(info.get("n_columns_ignored", 0)),
        "n_ids_formula_escaped": int(info.get("n_ids_formula_escaped", 0)),
        "n_repeated_ids": int(info.get("n_repeated_ids", 0)),
        "warnings": [str(w) for w in info.get("warnings", [])],
        "seconds": round(float(seconds), 1), "prompt_tokens": int(prompt_tokens),
        "oom_batch_sizes": [int(b) for b in oom_batch_sizes],
    }


# ------------------------------------------------------------------------------- jobs

def job_id_length(id_bytes: int) -> int:
    """Length of secrets.token_urlsafe(id_bytes): unpadded base64url of id_bytes bytes."""
    return math.ceil(id_bytes * 4 / 3)


def new_job_id(id_bytes: int) -> str:
    """A fresh, unguessable job id: id_bytes x 8 bits from the OS random source (secrets), URL-safe."""
    return secrets.token_urlsafe(id_bytes)


def valid_job_id(job_id: object, id_bytes: int) -> bool:
    """True for a string shaped like new_job_id(id_bytes); anything else is refused before any lookup."""
    return (isinstance(job_id, str) and len(job_id) == job_id_length(id_bytes)
            and bool(URLSAFE.fullmatch(job_id)))


def job_key(kind: str, job_id: str) -> str:
    """Jobs-store key of one job entry ('meta', 'progress' or 'result')."""
    if kind not in JOB_KINDS:
        raise ValueError(f"unknown job entry kind {kind!r}")
    return f"{kind}:{job_id}"


def is_expired(created: float, now: float, retention_s: float) -> bool:
    return now - float(created) >= retention_s


def job_type(meta: Mapping) -> str:
    """DEMO_JOB for a single-sentence check, else FILE_JOB (also for metas written before checks existed)."""
    return DEMO_JOB if meta.get("type") == DEMO_JOB else FILE_JOB


def retention_hours(settings: DeploySettings, kind: str) -> float:
    """How long a job of type `kind` keeps its results: demo.retention_hours or jobs.retention_hours."""
    return settings.demo.retention_hours if kind == DEMO_JOB else settings.jobs.retention_hours


def past_retention(meta: object, now: float, settings: DeploySettings) -> bool:
    """True when a job's meta entry says the job is past its retention (retention_hours of its type, counted from
    its submission time 'created'); a meta without a valid 'created' counts as past it, as in stale_keys.

    False for a missing meta (not a mapping): the API writes the meta just AFTER the spawn, so the GPU worker can
    start before it exists.
    """
    if not isinstance(meta, Mapping):
        return False
    created = meta.get("created")
    if not isinstance(created, (int, float)) or isinstance(created, bool):
        return True
    return is_expired(created, now, retention_hours(settings, job_type(meta)) * SECONDS_PER_HOUR)


def unfinished_calls(items: Iterable[tuple[object, object]], keys: Iterable[str]) -> list[str]:
    """Call ids of the jobs whose meta entry is among `keys` (about to be deleted) and that have no result entry in
    `items` (the whole jobs store): still queued or scoring. The sweep cancels them before deleting, otherwise
    such a call would still run later and write entries that no meta points to."""
    data = {key: value for key, value in items if isinstance(key, str)}
    calls = []
    for key in keys:
        kind, _, job_id = key.partition(":")
        meta = data.get(key)
        if (kind == META and job_id and isinstance(meta, Mapping) and meta.get("call_id") is not None
                and data.get(job_key(RESULT, job_id)) is None):
            calls.append(str(meta["call_id"]))
    return calls


def stale_keys(items: Iterable[tuple[object, object]], now: float, retention_s: float, *,
               demo_retention_s: float | None = None) -> list[str]:
    """Job keys to delete: entries older than their job's retention, and job entries without a valid 'created'.

    Entries of a job whose meta has type 'demo' use `demo_retention_s` (None = retention_s); an entry whose
    meta is already gone uses `retention_s`. The submission-times keys are kept (admit_job prunes them).
    Unknown keys are left alone.
    """
    items = list(items)
    demo_ids = set()
    if demo_retention_s is not None:
        demo_ids = {key.split(":", 1)[1] for key, value in items
                    if isinstance(key, str) and key.startswith(f"{META}:") and isinstance(value, Mapping)
                    and job_type(value) == DEMO_JOB}
    stale = []
    for key, value in items:
        if not isinstance(key, str) or key.split(":", 1)[0] not in JOB_KINDS or ":" not in key:
            continue
        keep = demo_retention_s if key.split(":", 1)[1] in demo_ids else retention_s
        created = value.get("created") if isinstance(value, Mapping) else None
        if not isinstance(created, (int, float)) or isinstance(created, bool) or is_expired(created, now, keep):
            stale.append(key)
    return sorted(stale)


def admit_job(recent: Sequence[float], now: float, max_per_hour: int, max_per_day: int, *, noun: str = "files"
              ) -> tuple[bool, str | None, list[float]]:
    """(admitted?, plain-language refusal, submission timestamps to store) for a new job at `now`.

    `recent` = earlier submission times (seconds since the epoch). Times older than a day are dropped.
    The caps count every user together: they bound GPU spend, not one person's use. `noun` names what is
    counted in the refusal ("files", "sentence checks").
    """
    kept = sorted(t for t in recent if 0 <= now - t < SECONDS_PER_DAY)
    last_hour = sum(1 for t in kept if now - t < SECONDS_PER_HOUR)
    if last_hour >= max_per_hour:
        wait = math.ceil((min(t for t in kept if now - t < SECONDS_PER_HOUR) + SECONDS_PER_HOUR - now) / 60)
        return False, (f"The service accepted {last_hour} {noun} in the last hour (limit {max_per_hour}). "
                       f"Try again in about {wait} minutes."), kept
    if len(kept) >= max_per_day:
        return False, (f"The service accepted {len(kept)} {noun} in the last 24 hours (limit {max_per_day}). "
                       "Try again later."), kept
    return True, None, [*kept, now]


def status_payload(state: str, *, progress: Mapping | None = None, summary: Mapping | None = None,
                   demo: Mapping | None = None, error: str | None = None) -> dict:
    """The JSON body of GET /jobs/<id>. `demo` = demo_result(...) of a finished single-sentence check."""
    if state not in STATES:
        raise ValueError(f"unknown job state {state!r}")
    body: dict = {"state": state}
    if progress and state == SCORING:
        done, total = int(progress.get("done", 0)), int(progress.get("total", 0))
        body.update(done=done, total=total)
    if summary is not None and state == DONE:
        body["summary"] = dict(summary)
    if demo is not None and state == DONE:
        body["demo_result"] = dict(demo)
    if error is not None and state in (FAILED, EXPIRED):
        body["error"] = error
    return body


def access_allowed(required: bool, expected: str | None, given: str | None) -> bool:
    """Shared access key check (constant time). required with no configured key fails closed."""
    if not required:
        return True
    if not expected or given is None:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def open_endpoint_warning(settings: DeploySettings) -> str | None:
    """A warning when no shared access key is configured (anyone with the URL can use the global caps)."""
    if settings.modal.access_key_secret is not None:
        return None
    lim, demo = settings.limits, settings.demo
    return (f"WARNING: modal.access_key_secret is null, so the API is open to anyone with its URL. The caps "
            f"({lim.max_jobs_per_hour} files per hour, {lim.max_jobs_per_day} per 24 h; {demo.max_per_hour} "
            f"sentence checks per hour, {demo.max_per_day} per 24 h) count ALL users together: a stranger can use "
            "them up and lock the teacher out for up to 24 hours, and spaced-out checks can keep the GPU awake "
            "(see the worst-case cost below). Set a shared access key before sharing the URL "
            "(deploy/README.md step 9).")


def refuse_mode_warning(settings: DeploySettings) -> str | None:
    """A warning when input.on_duplicate_ids is 'refuse': a teacher file joining hi and bn rows that are both
    numbered from 1 would then be refused (400). None in the default 'warn' mode."""
    if repeats_allowed(settings):
        return None
    return ("WARNING: input.on_duplicate_ids is 'refuse', so a file whose ids repeat (e.g. Hindi and Bengali "
            "comments both numbered 1..500 in one upload) is refused with 400. Set it to 'warn' to accept such "
            "files and keep the input row order (deploy/README.md).")


@dataclass
class ProgressThrottle:
    """Counts scored rows; add() returns a progress dict at most every `min_interval_s` (and at the end)."""

    total: int
    min_interval_s: float
    clock: Callable[[], float] = time.monotonic
    done: int = 0
    _last: float = field(default=-math.inf, repr=False)

    def add(self, n_rows: int) -> dict | None:
        self.done = min(self.total, self.done + int(n_rows))
        now = self.clock()
        if self.done >= self.total or now - self._last >= self.min_interval_s:
            self._last = now
            return {"state": SCORING, "done": self.done, "total": self.total}
        return None


# ------------------------------------------------------------------------------- cost estimate

def eval_tokens_per_s(record: Mapping, dev_prompt_tokens: int, extra_slice_tokens: int) -> float:
    """LOWER BOUND of scoring throughput (prompt tokens/s) from a finished LLM run record.

    Scoring tokens = run.json 'evals' x selection-dev prompt tokens + the extra slices' prompt tokens;
    time = run.json 'wall_time_s' - 'train_time_s'. That time also holds model loading, adapter saves
    and data preparation, so the true scoring rate is higher.
    """
    seconds = float(record["wall_time_s"]) - float(record["train_time_s"])
    if seconds <= 0:
        raise ValueError("wall_time_s - train_time_s must be > 0")
    return (int(record["evals"]) * dev_prompt_tokens + extra_slice_tokens) / seconds


def usd_per_gpu_container_s(settings: DeploySettings) -> float:
    """Price of one running GPU container per second: GPU + requested cores + requested memory."""
    c, m = settings.cost, settings.modal
    return c.gpu_usd_per_s + m.gpu_cpu_cores * c.cpu_usd_per_core_s + (m.gpu_memory_mib / 1024) * c.memory_usd_per_gib_s


def estimate_job_cost(n_rows: int, mean_prompt_tokens: float, tokens_per_s: float, settings: DeploySettings, *,
                      cold_start: bool) -> dict:
    """Seconds and USD of one job on one GPU container (scoring + optional cold start + idle window)."""
    c, m = settings.cost, settings.modal
    scoring_s = n_rows * mean_prompt_tokens / tokens_per_s
    load_s = c.assumed_cold_start_s if cold_start else 0.0
    billed_s = scoring_s + load_s + m.scaledown_window_s
    per_s = usd_per_gpu_container_s(settings)
    return {"scoring_s": scoring_s, "load_s": load_s, "idle_s": float(m.scaledown_window_s), "billed_s": billed_s,
            "usd_per_s": per_s, "usd": billed_s * per_s, "gpu_only_usd": billed_s * c.gpu_usd_per_s,
            "jobs_per_monthly_credit": c.monthly_credit_usd / (billed_s * per_s)}


def worst_case_daily_cost(max_prompt_tokens: int, tokens_per_s: float, settings: DeploySettings) -> dict:
    """Upper bound of one day's GPU spend if someone uses every allowed job with max-size, max-length files.

    Every job: max_rows comments cut at max_prompt_tokens, plus a cold start; the GPU never idles less
    than one day allows (max_gpu_containers containers for at most 24 h).
    """
    lim, m = settings.limits, settings.modal
    job_s = lim.max_rows * max_prompt_tokens / tokens_per_s + settings.cost.assumed_cold_start_s
    busy_s = min(lim.max_jobs_per_day * job_s + m.scaledown_window_s, SECONDS_PER_DAY * m.max_gpu_containers)
    usd = busy_s * usd_per_gpu_container_s(settings)
    return {"job_s": job_s, "busy_s": busy_s, "usd": usd,
            "days_to_spend_credit": settings.cost.monthly_credit_usd / usd}


def worst_case_demo_daily_cost(max_prompt_tokens: int, tokens_per_s: float, settings: DeploySettings) -> dict:
    """Upper bound of one day's GPU spend from single-sentence checks alone (demo.max_per_day of them).

    Worst spacing: every check arrives just after the GPU container scaled to zero, so each one pays a cold
    start, one prompt cut at max_prompt_tokens and the whole idle window; at most max_gpu_containers GPU-days.
    """
    m = settings.modal
    check_s = settings.cost.assumed_cold_start_s + max_prompt_tokens / tokens_per_s + m.scaledown_window_s
    busy_s = min(settings.demo.max_per_day * check_s, SECONDS_PER_DAY * m.max_gpu_containers)
    usd = busy_s * usd_per_gpu_container_s(settings)
    return {"check_s": check_s, "busy_s": busy_s, "usd": usd,
            "days_to_spend_credit": settings.cost.monthly_credit_usd / usd}

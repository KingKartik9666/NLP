"""Check a submission / labels CSV against the INPUT CSV it was predicted from. No gold is read.

Used by scripts/validate_submission.py; settings in configs/submission.yaml (label set, input
columns, and one profile per output format: header, which input column the output ids come from,
the row order, and which optional input columns the writer uses). The input is read the way the
writer of that output read it (stance.prediction_inputs: ids stripped, language given or detected
from the script):
  local  scripts/predict_llm.py uses a 'lang' and a 'raw_id' column when the file has them
         (exact names), so the processed test table keeps its given language and raw ids;
  app    the hosted app (stance.serve.parse_upload) reads only the id and text columns and always
         detects the language, so any other column of an upload (lang, raw_id, a gold label) is ignored.
Only the id column, the optional columns of the profile and, when the language must be detected,
the text column are loaded (pandas usecols); no other column is ever read. When the language is
given the text is not loaded at all (it would only serve language detection).

Matching output rows to input rows:
  by id         (ids unique in the input): every input id once, in the documented order;
  by row order  (ids repeat in the input; only for a profile with allow_repeated_ids, i.e. the app with
                deploy/config.yaml input.on_duplicate_ids 'warn', whose files keep the input row order):
                data row k of the output must carry the id of input row k, and the output must have
                exactly one row per input row. No 'missing' / 'extra' / 'duplicate id' report is made
                from ids then, because the same id legitimately names several rows.
Errors (the file must not be handed in): unreadable or non-UTF-8 file, a byte-order mark, wrong
header, rows without exactly two fields, blank or space-padded ids, duplicate ids (by id), labels
outside the label set (exact strings), ids missing from or not in the input (by id), a row count or a
row id that differs from the input (by row order), rows out of the documented order (profile order
'input'), a per-language row count that differs from an expected count, and, when OUR prediction table
is given (read_reference), labels that differ from it row by row (by id, or by position when ids
repeat). That last check is the only one that tells Hindi and Bengali rows with the same ids apart:
the per-language files of the processed test table (raw ids 1..500 each), and the halves of one app
upload whose hi and bn ids are both 1..500.
Warnings (worth a look, not fatal): blank lines, order differences under order 'any', a label
never predicted, a language whose rows all got one label, input ids the app writes with its
spreadsheet formula escape (profile formula_escape: stance.serve.output_ids gives the expected id),
input ids that repeat (rows then matched by row order).
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from stance.prediction_inputs import InputOptions, prepare_prediction_inputs
from stance.serve import output_ids

ORDERS = ("input", "any")
ID_SOURCES = ("id", "raw_id")
OPTIONAL_COLUMNS = ("lang", "raw_id")  # the input columns stance.prediction_inputs uses when present
BOM = "\ufeff"
SHOW = 5  # examples named per problem
SPEC_KEYS = {"labels", "input", "default_profile", "profiles"}
INPUT_KEYS = {"id_column", "text_column", "undetected_lang", "refused_name_parts"}
PROFILE_KEYS = {"header", "id_from", "order", "optional_columns", "formula_escape", "allow_repeated_ids"}
FRAME_COLUMNS = ["id", "raw_id", "lang", "lang_source"]
BY_ID, BY_ROW_ORDER = "id", "row order"  # Report.matched_by
ROW_COLUMN = "row"  # 1-based input row number in the app's details file (stance.serve.FRAME_COLUMNS)


@dataclass(frozen=True)
class Profile:
    """One output format: exact header (id column, label column), id source, row order, the
    optional input columns (subset of OPTIONAL_COLUMNS, exact names) its writer uses when present,
    whether its writer applies the app's spreadsheet-formula escape to ids (stance.serve.output_ids),
    and whether its writer accepts inputs whose ids repeat (then rows are matched by row order)."""

    name: str
    header: tuple[str, str]
    id_from: str
    order: str
    optional_columns: tuple[str, ...]
    formula_escape: bool = False
    allow_repeated_ids: bool = False


@dataclass(frozen=True)
class Reference:
    """OUR prediction table the output was written from: written ids and labels, in input row order."""

    keys: tuple[str, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class SubmissionSpec:
    labels: tuple[str, ...]
    id_column: str
    text_column: str
    undetected_lang: str
    refused_name_parts: tuple[str, ...]
    default_profile: str
    profiles: Mapping[str, Profile]

    def profile(self, name: str | None = None) -> Profile:
        key = name or self.default_profile
        if key not in self.profiles:
            raise KeyError(f"unknown profile {key!r}; have {sorted(self.profiles)}")
        return self.profiles[key]


@dataclass
class Report:
    """Outcome of one check. ok = no errors. Counts cover the well-formed output rows."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_expected: int = 0
    n_rows: int = 0
    matched_by: str = BY_ID
    rows_per_lang: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    labels_per_lang: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {"ok": self.ok, **asdict(self)}


# ---------------------------------------------------------------------------------------- config

def _keys(raw: object, allowed: set[str], where: str) -> Mapping:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: expected a mapping")
    unknown, missing = sorted(set(raw) - allowed), sorted(allowed - set(raw))
    if unknown or missing:
        raise KeyError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return raw


def _strings(raw: object, where: str, *, n: int | None = None, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(raw, list) or (not raw and not allow_empty) \
            or not all(isinstance(s, str) and s.strip() for s in raw):
        raise ValueError(f"{where}: expected a list of non-empty strings, got {raw!r}")
    if n is not None and len(raw) != n:
        raise ValueError(f"{where}: expected {n} entries, got {len(raw)}")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{where}: duplicate entries in {raw!r}")
    return tuple(raw)


def _profile(name: str, raw: object) -> Profile:
    raw = _keys(raw, PROFILE_KEYS, f"profiles.{name}")
    if raw["id_from"] not in ID_SOURCES:
        raise ValueError(f"profiles.{name}.id_from must be one of {ID_SOURCES}, got {raw['id_from']!r}")
    if raw["order"] not in ORDERS:
        raise ValueError(f"profiles.{name}.order must be one of {ORDERS}, got {raw['order']!r}")
    header = _strings(raw["header"], f"profiles.{name}.header", n=2)
    optional = _strings(raw["optional_columns"], f"profiles.{name}.optional_columns", allow_empty=True)
    bad = [c for c in optional if c not in OPTIONAL_COLUMNS]
    if bad:
        raise ValueError(f"profiles.{name}.optional_columns: {bad} not in {OPTIONAL_COLUMNS}")
    for key in ("formula_escape", "allow_repeated_ids"):
        if not isinstance(raw[key], bool):
            raise ValueError(f"profiles.{name}.{key} must be true or false, got {raw[key]!r}")
    if raw["allow_repeated_ids"] and raw["order"] != "input":
        raise ValueError(f"profiles.{name}: allow_repeated_ids needs order 'input' (rows whose ids repeat can "
                         "only be matched by position)")
    return Profile(name=name, header=(header[0], header[1]), id_from=raw["id_from"], order=raw["order"],
                   optional_columns=optional, formula_escape=raw["formula_escape"],
                   allow_repeated_ids=raw["allow_repeated_ids"])


def spec_from_mapping(raw: object) -> SubmissionSpec:
    """Typed spec; KeyError for unknown or missing keys, ValueError for bad values."""
    raw = _keys(raw, SPEC_KEYS, "submission spec")
    inp = _keys(raw["input"], INPUT_KEYS, "input")
    for key in ("id_column", "text_column", "undetected_lang"):
        if not isinstance(inp[key], str) or not inp[key].strip():
            raise ValueError(f"input.{key}: expected a non-empty string, got {inp[key]!r}")
    if not isinstance(raw["profiles"], Mapping) or not raw["profiles"]:
        raise ValueError("profiles: expected a non-empty mapping")
    profiles = {str(name): _profile(str(name), body) for name, body in raw["profiles"].items()}
    if raw["default_profile"] not in profiles:
        raise ValueError(f"default_profile {raw['default_profile']!r} is not one of {sorted(profiles)}")
    return SubmissionSpec(labels=_strings(raw["labels"], "labels"), id_column=inp["id_column"],
                          text_column=inp["text_column"], undetected_lang=inp["undetected_lang"],
                          refused_name_parts=_strings(inp["refused_name_parts"], "input.refused_name_parts"),
                          default_profile=raw["default_profile"], profiles=profiles)


def load_spec(path: Path) -> SubmissionSpec:
    return spec_from_mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------------------- inputs

def check_input_name(path: Path, spec: SubmissionSpec) -> None:
    """PermissionError when the input file name marks a file with gold labels (never opened)."""
    hits = [part for part in spec.refused_name_parts if part.lower() in Path(path).name.lower()]
    if hits:
        raise PermissionError(f"{Path(path).name}: refused, the name contains {hits}; the validator never "
                              "opens files with gold labels (holdout, gold, guard state)")


def _match(columns: Sequence[str], wanted: str) -> str | None:
    """The one column equal to `wanted` ignoring case and surrounding spaces (the app's rule), else None."""
    hits = [c for c in columns if str(c).strip().lower() == wanted.strip().lower()]
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} columns match {wanted!r}: {hits}")
    return hits[0] if hits else None


def read_inputs(path: Path, spec: SubmissionSpec, profile: Profile) -> pd.DataFrame:
    """Frame (id, raw_id, lang, lang_source) in input order, as the profile's writer saw the file.

    The id and text columns are matched case-insensitively (spec names); the profile's optional
    columns by exact name, as stance.prediction_inputs does. The text is loaded only when the
    language has to be detected. ValueError for a missing id or text column, blank ids, duplicate ids
    (unless the profile allows repeated ids), a blank given lang or a repeated raw_id
    (stance.prediction_inputs rules); PermissionError for a file whose name marks gold labels.
    """
    path = Path(path)
    check_input_name(path, spec)
    header = [str(c) for c in pd.read_csv(path, encoding="utf-8-sig", dtype=str, nrows=0).columns]
    id_col, text_col = _match(header, spec.id_column), _match(header, spec.text_column)
    missing = [name for name, col in ((spec.id_column, id_col), (spec.text_column, text_col)) if col is None]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing} (have {header})")
    optional = [c for c in profile.optional_columns if c in header]
    rename = {id_col: "id", **{c: c for c in optional}}
    if "lang" not in optional:
        rename[text_col] = "text"
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                      usecols=list(rename)).rename(columns=rename)
    if "text" not in raw.columns:
        raw["text"] = ""  # language given: the text is never needed, so it is never loaded
    options = InputOptions(undetected_lang=spec.undetected_lang, allow_duplicate_ids=profile.allow_repeated_ids)
    frame, _ = prepare_prediction_inputs(raw[["id", "text", *optional]], options, path.name)
    return frame[FRAME_COLUMNS]


def expected_rows(frame: pd.DataFrame, profile: Profile, lang: str | None = None) -> pd.DataFrame:
    """(key, lang, escaped) rows the output must hold, in the documented order.

    key = the profile's id source as its writer writes it: with the app's formula escape
    (stance.serve.output_ids) when the profile has formula_escape; `escaped` marks keys it changed.
    ValueError when `lang` selects no row, or when the keys repeat and the profile does not allow it
    (a raw_id is unique per language only). Repeated keys mean matching by row order (keys_repeat).
    """
    part = frame if lang is None else frame[frame["lang"] == lang]
    if part.empty:
        raise ValueError(f"no input rows with lang {lang!r}; have {sorted(frame['lang'].unique())}")
    raw_keys = part[profile.id_from].tolist()
    keys = pd.Series(output_ids(raw_keys, profile.formula_escape), dtype=str)
    dupes = keys[keys.duplicated()]
    if len(dupes) and not profile.allow_repeated_ids:
        hint = "" if lang else "; pass --lang to check one per-language file"
        raise ValueError(f"input {profile.id_from} repeats ({len(dupes)} repeats, e.g. {dupes.iat[0]!r}){hint}")
    return pd.DataFrame({"key": keys.to_numpy(), "lang": part["lang"].to_numpy(),
                         "escaped": [k != r for k, r in zip(keys, raw_keys)]})


def keys_repeat(expected: pd.DataFrame) -> bool:
    """True when an expected key occurs on more than one row: rows are then matched by row order."""
    return bool(expected["key"].duplicated().any())


def read_reference(path: Path, spec: SubmissionSpec, profile: Profile, lang: str | None = None, *,
                   by_order: bool = False) -> Reference:
    """Written ids and labels, in input row order, from OUR prediction table the output was written from.

    That is scripts/predict_llm.py's predictions/<run_id>_<out-name>.csv (key column raw_id) or the
    app's details file (key column id, already formula-escaped like its labels file). The key column is
    the profile's id_from; with `lang`, only that language's rows. by_order (the input's ids repeat):
    keys may repeat, and when the table has a 'row' column (the app's details file) its rows are put
    back in that order. The file must have a p_<label> column per label, so a gold file (id, text,
    label) is refused (ValueError) before its rows are read, and a file whose name marks gold labels
    is refused unopened (PermissionError). ValueError also for missing columns, a non-integer 'row',
    or a repeated key when not by_order.
    """
    path = Path(path)
    check_input_name(path, spec)
    header = [str(c) for c in pd.read_csv(path, encoding="utf-8-sig", dtype=str, nrows=0).columns]
    probs = [f"p_{lab}" for lab in spec.labels]
    if not all(p in header for p in probs):
        raise ValueError(f"{path.name}: not a prediction table (no {probs} columns); only our own "
                         "predictions / details files are accepted as --predictions, never a gold file")
    needed = [profile.id_from, "label", *(["lang"] if lang is not None else [])]
    missing = [c for c in needed if c not in header]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing} (have {header})")
    use_row = by_order and ROW_COLUMN in header and ROW_COLUMN not in needed
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
                        usecols=needed + ([ROW_COLUMN] if use_row else []))
    if lang is not None:
        table = table[table["lang"] == lang]
    if use_row:
        try:
            order = table[ROW_COLUMN].str.strip().astype(int)
        except ValueError:
            raise ValueError(f"{path.name}: the '{ROW_COLUMN}' column must hold whole row numbers") from None
        table = table.assign(_order=order.to_numpy()).sort_values("_order", kind="stable")
    keys = table[profile.id_from].str.strip()
    dupes = keys[keys.duplicated()]
    if len(dupes) and not by_order:
        raise ValueError(f"{path.name}: {profile.id_from} repeats ({len(dupes)} repeats, e.g. {dupes.iat[0]!r})"
                         + ("" if lang else "; pass --lang"))
    return Reference(keys=tuple(keys), labels=tuple(table["label"]))


def _check_reference(ids: Sequence[str], labs: Sequence[str], reference: Reference, report: Report) -> None:
    """By id: errors when output rows are absent from, or disagree with, the prediction table they came from."""
    by_key = dict(zip(reference.keys, reference.labels))
    absent = [i for i in ids if i not in by_key]
    if absent:
        report.errors.append(f"{len(absent)} output ids are not in the predictions table: {_shown(absent)}")
    differ = [f"{i}: {lab} vs {by_key[i]}" for i, lab in zip(ids, labs) if i in by_key and by_key[i] != lab]
    if differ:
        report.errors.append(f"{len(differ)} labels differ from the predictions table (output vs table; wrong "
                             f"language file or a stale file?): {_shown(differ)}")


def _check_reference_by_order(ids: Sequence[str], labs: Sequence[str], reference: Reference, report: Report) -> None:
    """By row order (ids repeat): data row k of the output against row k of the prediction table."""
    if len(reference.keys) != len(ids):
        report.errors.append(f"the predictions table has {len(reference.keys)} rows but the output has {len(ids)} "
                             "(ids repeat, so rows are matched by position)")
    other = [f"{n}: {i} vs {k}" for n, (i, k) in enumerate(zip(ids, reference.keys), 1) if i != k]
    if other:
        report.errors.append(f"{len(other)} output rows have another id than the predictions table row at the same "
                             f"position (data row: output vs table): {_shown(other)}")
    differ = [f"{n}: {i} {lab} vs {ref}" for n, (i, lab, ref) in enumerate(zip(ids, labs, reference.labels), 1)
              if lab != ref]
    if differ:
        report.errors.append(f"{len(differ)} labels differ from the predictions table at the same row (data row: id "
                             "output vs table; rows moved, e.g. the Hindi and Bengali halves swapped, or a stale "
                             f"file?): {_shown(differ)}")


# ---------------------------------------------------------------------------------------- output

@dataclass(frozen=True)
class OutputFile:
    header: list[str]
    rows: list[list[str]]     # data rows (blank lines dropped)
    lines: list[int]          # the file line where each data row ends
    bom: bool
    blank_lines: int


def parse_output(data: bytes) -> OutputFile:
    """Strict parse of an output file's bytes; ValueError if they are not UTF-8."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise ValueError(f"not UTF-8 ({err})") from err
    bom = text.startswith(BOM)
    reader = csv.reader(io.StringIO(text[1:] if bom else text, newline=""))
    header: list[str] = []
    rows: list[list[str]] = []
    lines: list[int] = []
    blank = 0
    for i, row in enumerate(reader):
        if i == 0:
            header = row
        elif not row:
            blank += 1
        else:
            rows.append(row)
            lines.append(reader.line_num)
    return OutputFile(header=header, rows=rows, lines=lines, bom=bom, blank_lines=blank)


def _shown(items: Sequence[object]) -> str:
    more = f" (+{len(items) - SHOW} more)" if len(items) > SHOW else ""
    return ", ".join(repr(i) for i in items[:SHOW]) + more


def _count(values: Sequence[str], order: Sequence[str]) -> dict[str, int]:
    """Counts in `order` first (zeros kept), then any other value sorted."""
    counts = Counter(values)
    return {**{k: counts.get(k, 0) for k in order}, **{k: counts[k] for k in sorted(set(counts) - set(order))}}


def _check_rows(out: OutputFile, labels: Sequence[str], report: Report, *,
                allow_repeats: bool = False) -> tuple[list[str], list[str]]:
    """(ids, labels) of the two-field rows; records field-count, id and label errors.

    allow_repeats (matching by row order): a repeated id is not an error here; the position check is.
    """
    ragged = [line for row, line in zip(out.rows, out.lines) if len(row) != 2]
    if ragged:
        report.errors.append(f"{len(ragged)} rows do not have exactly 2 fields (lines {_shown(ragged)})")
    good = [row for row in out.rows if len(row) == 2]
    ids, labs = [r[0] for r in good], [r[1] for r in good]
    blank = [n for n, i in enumerate(ids, 1) if not i.strip()]
    if blank:
        report.errors.append(f"{len(blank)} rows have a blank id (data rows {_shown(blank)})")
    padded = [i for i in ids if i.strip() and i != i.strip()]
    if padded:
        report.errors.append(f"{len(padded)} ids have surrounding spaces: {_shown(padded)}")
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes and not allow_repeats:
        report.errors.append(f"{len(dupes)} duplicate ids: {_shown(dupes)}")
    bad = Counter(lab for lab in labs if lab not in labels)
    if bad:
        report.errors.append(f"{sum(bad.values())} labels outside {list(labels)}: "
                             + ", ".join(f"{k!r} x{v}" for k, v in bad.most_common(SHOW)))
    return ids, labs


def _match_by_id(ids: Sequence[str], keys: Sequence[str], profile: Profile, report: Report) -> None:
    """Unique input ids: none missing, none extra, in the documented order."""
    known, given = set(keys), set(ids)
    missing = [k for k in keys if k not in given]
    extra = [i for i in dict.fromkeys(ids) if i not in known]
    if missing:
        report.errors.append(f"{len(missing)} input ids missing from the output: {_shown(missing)}")
    if extra:
        report.errors.append(f"{len(extra)} output ids not in the input: {_shown(extra)}")
    same_ids = not missing and not extra and len(ids) == len(keys) == len(given)  # a permutation of the input ids
    if same_ids and list(ids) != list(keys):
        pos = next(n for n, (a, b) in enumerate(zip(ids, keys)) if a != b)
        msg = f"rows are not in input order (first difference at data row {pos + 1}: {ids[pos]!r}, expected {keys[pos]!r})"
        (report.errors if profile.order == "input" else report.warnings).append(msg)


def _match_by_order(ids: Sequence[str], keys: Sequence[str], report: Report) -> None:
    """Repeated input ids: one output row per input row, data row k carrying the id of input row k."""
    repeats = [k for k, n in Counter(keys).items() if n > 1]
    shared = sum(n for n in Counter(keys).values() if n > 1)
    report.warnings.append(f"{len(repeats)} input ids repeat ({shared} rows share an id, e.g. {repeats[0]!r}); rows "
                           "are matched by row order: data row k of the output must be input row k")
    if len(ids) != len(keys):
        report.errors.append(f"the output has {len(ids)} rows but the input has {len(keys)}; with repeated ids every "
                             "input row needs its own output row, in input order")
    other = [f"{n}: {i} vs {k}" for n, (i, k) in enumerate(zip(ids, keys), 1) if i != k]
    if other:
        report.errors.append(f"{len(other)} output rows have another id than the input row at the same position "
                             f"(data row: output vs input): {_shown(other)}")


def check_submission(expected: pd.DataFrame, out: OutputFile, profile: Profile, labels: Sequence[str], *,
                     expect_rows: Mapping[str, int] | None = None,
                     reference: Reference | None = None) -> Report:
    """Check one parsed output against the (key, lang) rows it must hold (see module docstring) and,
    with `reference` (read_reference), against the prediction table it was written from.

    Rows are matched by id, or by row order when the expected keys repeat (keys_repeat; the profile must
    allow repeated ids, else ValueError).
    """
    by_order = keys_repeat(expected)
    if by_order and not profile.allow_repeated_ids:
        raise ValueError(f"the input keys repeat but profile {profile.name!r} does not allow repeated ids")
    report = Report(n_expected=len(expected), matched_by=BY_ROW_ORDER if by_order else BY_ID)
    if out.bom:
        report.errors.append("file starts with a UTF-8 byte-order mark (re-save as UTF-8 without BOM)")
    if not out.header:
        report.errors.append("empty file: no header row")
        return report
    if out.header != list(profile.header):
        case_only = [h.strip().lower() for h in out.header] == [h.lower() for h in profile.header]
        report.errors.append(f"header {out.header} != expected {list(profile.header)}"
                             + (" (differs only in case or spaces)" if case_only else ""))
    if out.blank_lines:
        report.warnings.append(f"{out.blank_lines} blank lines (ignored by most CSV readers)")
    ids, labs = _check_rows(out, labels, report, allow_repeats=by_order)
    report.n_rows = len(out.rows)
    keys = expected["key"].tolist()
    n_escaped = int(expected["escaped"].sum()) if "escaped" in expected else 0
    if n_escaped:
        report.warnings.append(f"{n_escaped} input ids start with a spreadsheet formula character; the app writes "
                               "them with a leading ' and they are expected that way")
    if by_order:
        _match_by_order(ids, keys, report)
        expected_langs = expected["lang"].tolist()
        langs = [expected_langs[n] if n < len(expected_langs) else "?" for n in range(len(ids))]
    else:
        _match_by_id(ids, keys, profile, report)
        lang_of = dict(zip(keys, expected["lang"]))
        langs = [lang_of.get(i, "?") for i in ids]
    if reference is not None:
        (_check_reference_by_order if by_order else _check_reference)(ids, labs, reference, report)
    report.rows_per_lang = _count(langs, sorted(set(expected["lang"])))
    report.labels = _count(labs, labels)
    report.labels_per_lang = {g: _count([lab for lab, x in zip(labs, langs) if x == g], labels)
                              for g in report.rows_per_lang}
    for lang, n in (expect_rows or {}).items():
        if report.rows_per_lang.get(lang, 0) != n:
            report.errors.append(f"lang {lang}: {report.rows_per_lang.get(lang, 0)} rows, expected {n}")
    never = [lab for lab in labels if report.labels.get(lab, 0) == 0]
    if never and labs:
        report.warnings.append(f"labels never predicted: {never}")
    for lang, counts in report.labels_per_lang.items():
        used = [lab for lab, n in counts.items() if n]
        if len(used) == 1 and report.rows_per_lang[lang] > 1:
            report.warnings.append(f"lang {lang}: all {report.rows_per_lang[lang]} rows are {used[0]}")
    return report


def _dist(counts: Mapping[str, int]) -> str:
    total = sum(counts.values())
    return " ".join(f"{k} {n} ({n / total:.1%})" for k, n in counts.items()) if total else "(none)"


def format_report(report: Report, *, title: str) -> list[str]:
    """Human-readable lines: verdict, rows, rows per language, label distribution (overall, per language)."""
    lines = [f"{'OK' if report.ok else 'FAIL'}  {title}",
             f"rows: {report.n_rows} (input rows expected: {report.n_expected})",
             f"rows matched by: {report.matched_by}",
             "rows per language: " + " ".join(f"{k} {n}" for k, n in report.rows_per_lang.items()),
             f"labels: {_dist(report.labels)}"]
    lines += [f"labels[{lang}]: {_dist(c)}" for lang, c in report.labels_per_lang.items()]
    lines += [f"ERROR: {e}" for e in report.errors] + [f"warning: {w}" for w in report.warnings]
    return lines

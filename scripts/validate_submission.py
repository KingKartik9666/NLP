"""Validate a submission / labels CSV against the INPUT CSV it was predicted from (no gold labels read).

    CUDA_VISIBLE_DEVICES= k:/NLP/.venv/Scripts/python.exe -X utf8 scripts/validate_submission.py \
        --inputs data/processed/test_inputs.csv --output predictions/<run_id>_submission_hi.csv \
        --profile local --lang hi --expect-rows hi=500 --predictions predictions/<run_id>_test.csv
    CUDA_VISIBLE_DEVICES= k:/NLP/.venv/Scripts/python.exe -X utf8 scripts/validate_submission.py \
        --inputs deploy/examples/smoke_dev.csv --output <downloaded labels file>.csv --profile app

Profiles, label set and input columns: configs/submission.yaml (src/stance/submission_check.py).
  local  scripts/predict_llm.py files: header ID,Label; ids = the input's raw_id; input order within
         --lang (a per-language file) or over all rows (<...>_submission_all.csv of an id,text input).
         A 'lang' / 'raw_id' input column is used when present, exactly as predict_llm.py uses it.
  app    the hosted app's labels file: header id,label; ids = the uploaded ids; input order; only the
         id and text columns of the input are read and the language is detected, as the app does.
         Ids may repeat in the input (e.g. hi 1..500 + bn 1..500 in one upload; deploy/config.yaml
         input.on_duplicate_ids: warn): rows are then matched BY ROW ORDER (data row k of the output =
         input row k; "rows matched by: row order"), never by id, so no false missing / extra reports.
Checks: UTF-8 without BOM, exact header, two fields per row, ids non-blank / unpadded / unique (by id),
labels exactly FAVOUR / AGAINST / NONE, the same ids as the input (none missing or extra) in the
documented order, or by row order the same row count and the input's id on every row, optional
--expect-rows LANG=N per language and, with --predictions, the same label as OUR prediction table on
every row (predict_llm.py's <run_id>_<out-name>.csv or the app's details file, matched by id or, when
ids repeat, by row; this is what tells Hindi and Bengali rows with the same ids apart: the hi and bn
test files, which both use raw ids 1..500, or swapped halves of one app upload; a file without
p_<label> columns, e.g. a gold file, is refused). Prints rows per language and the label
distribution (overall and per language). Reads only the input's id column, the profile's optional
columns and, when the language must be detected, its text column; never an input label column. An input
whose file name marks gold labels (holdout, gold, guard state) is refused unopened.
Exit 0 = valid (warnings allowed), 1 = invalid, 2 = the files could not be checked.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECT = re.compile(r"([A-Za-z_]+)=(\d+)")


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _expect(value: str) -> tuple[str, int]:
    match = EXPECT.fullmatch(value.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"expected LANG=N (e.g. hi=500), got {value!r}")
    return match.group(1), int(match.group(2))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True, help="the CSV the output was predicted from (id + text columns)")
    p.add_argument("--output", required=True, help="the submission / labels CSV to check")
    p.add_argument("--profile", help="output format in configs/submission.yaml (default: its default_profile)")
    p.add_argument("--lang", help="check a per-language file: only input rows with this lang")
    p.add_argument("--expect-rows", type=_expect, action="append", default=[], metavar="LANG=N",
                   help="fail unless the output holds N rows of LANG (repeatable)")
    p.add_argument("--predictions", help="OUR prediction table the output was written from; labels must agree "
                                         "row by row (predict_llm.py <run_id>_test.csv or the app's details file)")
    p.add_argument("--spec", default="configs/submission.yaml")
    p.add_argument("--report", help="also write the report as JSON here")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from stance.submission_check import (check_submission, expected_rows, format_report, keys_repeat, load_spec,
                                         parse_output, read_inputs, read_reference)

    args = parse_args(argv)
    inputs, output = _abs(args.inputs), _abs(args.output)
    try:
        spec = load_spec(_abs(args.spec))
        profile = spec.profile(args.profile)
        frame = read_inputs(inputs, spec, profile)
        expected = expected_rows(frame, profile, args.lang)
        parsed = parse_output(output.read_bytes())
        reference = (read_reference(_abs(args.predictions), spec, profile, args.lang, by_order=keys_repeat(expected))
                     if args.predictions else None)
    except (OSError, KeyError, ValueError) as err:  # PermissionError is an OSError
        print(f"cannot check: {err}", file=sys.stderr)
        return 2
    report = check_submission(expected, parsed, profile, spec.labels, expect_rows=dict(args.expect_rows),
                              reference=reference)
    lang = f", lang {args.lang}" if args.lang else ""
    for line in format_report(report, title=f"{args.output} vs {args.inputs} (profile {profile.name}{lang})"):
        print(line)
    if args.report:
        out = _abs(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"inputs": args.inputs, "output": args.output, "predictions": args.predictions,
                   "profile": profile.name, "lang": args.lang, **report.to_dict()}
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Check a labels file downloaded from the hosted app for deploy/examples/smoke_dev.csv.

    python deploy/check_smoke.py <downloaded smoke_dev_labels.csv>

Standard library + pyyaml only (runs in the project venv or the Modal CLI venv). Checks: the header is
the configured one, the ids are exactly the uploaded ids in the uploaded order, every label is a known
label, and each label equals the deployed run's saved dev prediction (deploy/examples/smoke_dev_expected.csv).
Exit 0 when everything matches, 1 otherwise. The rows are dev rows: this checks plumbing, not accuracy.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
import yaml  # noqa: E402

from stance.serve_config import load_deploy_settings  # noqa: E402  (yaml only)


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def check(labels_path: Path, examples: Path = HERE / "examples", config: Path = HERE / "config.yaml") -> list[str]:
    """Problems found (empty = all good)."""
    settings = load_deploy_settings(config)
    run_cfg = ROOT / "runs" / settings.run.run_id / "llm_config.yaml"
    labels = yaml.safe_load(run_cfg.read_text(encoding="utf-8"))["labels"]
    header, rows = read_rows(labels_path)
    _, uploaded = read_rows(examples / "smoke_dev.csv")
    _, expected_rows = read_rows(examples / "smoke_dev_expected.csv")
    expected = {r[0]: r[3] for r in expected_rows}
    problems = []
    if header != list(settings.output.header):
        problems.append(f"header {header} != configured {list(settings.output.header)}")
    got_ids = [r[0] for r in rows]
    if got_ids != [r[0] for r in uploaded]:
        problems.append("ids differ from the uploaded ids or their order")
    for row_id, label in ((r[0], r[1]) for r in rows):
        if label not in labels:
            problems.append(f"{row_id}: unknown label {label!r}")
        elif expected.get(row_id) != label:
            problems.append(f"{row_id}: got {label}, the run's saved dev prediction is {expected.get(row_id)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    problems = check(Path(args[0]))
    for problem in problems:
        print("MISMATCH:", problem)
    print("smoke check:", "OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

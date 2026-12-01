"""Merge QLoRA runs trained on a cloud GPU (Colab / Kaggle) into ml_pipeline/runs.jsonl and runs/.

    python -X utf8 scripts/merge_cloud_runs.py --cloud-dir K:\\colab_downloads\\runs --dry-run
    python -X utf8 scripts/merge_cloud_runs.py --cloud-dir K:\\colab_downloads\\runs

--cloud-dir is the downloaded <drive-out> folder: runs.jsonl as the cloud runner wrote it, plus one
folder per run_id (directly inside, or inside runs/ as in the Kaggle runs.zip). Every run is checked
first; NOTHING is written unless every run passes (all or nothing). A run is refused when
  - it is a smoke run (config.limit, 'smoke' in its notes) or the log is runs_smoke.jsonl;
  - it is not kind llm-qlora, or its lines are not [final], [selection] or [selection, final] with one
    seed and one config_id, or a config_id does not match its config;
  - its run_id is already in the local runs.jsonl or runs/<run_id> exists (a run merged before, with
    byte-identical lines and its folder present, is skipped instead);
  - its folder lacks run.json (equal to its last line), llm_config.yaml or adapter/adapter_config.json,
    or holds run_invalid.json;
  - its logged config differs from what stance.llm.train.run_config logs for the expected --config of
    the same name (same seed, the record's platform tag and data fingerprints): revision, model_name
    and every other key that defines a run; or its resolved_revision is not that revision (None is
    accepted only for a local model directory);
  - its prompt_sha differs from this checkout's stance.llm.prompt.prompt_sha();
  - any data file it logged (train, dev, extra slices) is missing locally or has a different sha256.
Lines are appended verbatim (record run_dir still names the cloud path; the folder name is the run_id).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = ("configs/llm/qwen3_8b_qlora_en_hi_bn.yaml",)
CLOUD_LOG = "runs.jsonl"
SMOKE_LOG = "runs_smoke.jsonl"
STAGE_PATTERNS = (("final",), ("selection",), ("selection", "final"))
REQUIRED_FILES = ("run.json", "llm_config.yaml", "adapter/adapter_config.json")
INVALID_FILE = "run_invalid.json"
TAG_KEYS = ("platform",)  # tags a cloud runner adds to the logged config ('limit' marks a smoke run: refused)
FINGERPRINT_KEYS = ("train_fingerprint", "dev_fingerprint")  # data identity; the files' sha256 are checked too


@dataclass
class Verdict:
    run_id: str
    lines: list[str]
    records: list[dict]
    source: Path | None = None
    action: str = "merge"  # merge | skip | refuse
    reasons: list[str] = field(default_factory=list)

    def refuse(self, reason: str) -> None:
        self.action = "refuse"
        self.reasons.append(reason)


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def read_lines(path: Path, *, strict: bool) -> list[tuple[str, dict]]:
    """(raw line, record) per non-empty line; a malformed line raises if `strict`, else is skipped."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            rec = None
        if not isinstance(rec, dict) or "run_id" not in rec:
            if strict:
                raise SystemExit(f"{path} line {n}: not a run record")
            continue
        out.append((line.strip(), rec))
    return out


def group(pairs: list[tuple[str, dict]]) -> dict[str, Verdict]:
    out: dict[str, Verdict] = {}
    for line, rec in pairs:
        verdict = out.setdefault(str(rec["run_id"]), Verdict(str(rec["run_id"]), [], []))
        verdict.lines.append(line)
        verdict.records.append(rec)
    return out


def run_source(cloud_dir: Path, run_id: str) -> Path | None:
    for candidate in (cloud_dir / run_id, cloud_dir / "runs" / run_id):
        if candidate.is_dir():
            return candidate
    return None


def check_shape(v: Verdict) -> None:
    """Smoke / kind / stage pattern / seed and config_id consistency."""
    from stance.runlog import config_id

    for rec in v.records:
        config = rec.get("config") or {}
        if "limit" in config or "smoke" in str(rec.get("notes", "")).lower():
            v.refuse(f"smoke run (limit={config.get('limit')}, notes={rec.get('notes')!r}): never merged")
            return
        if rec.get("kind") != "llm-qlora":
            v.refuse(f"kind {rec.get('kind')!r} is not llm-qlora")
        if config_id(config) != rec.get("config_id"):
            v.refuse("config_id does not match its config (edited record?)")
    stages = tuple(rec.get("record_stage") for rec in v.records)
    if stages not in STAGE_PATTERNS:
        v.refuse(f"record stages {list(stages)} are not one of {[list(p) for p in STAGE_PATTERNS]}")
    if len({rec.get("seed") for rec in v.records}) != 1 or len({rec.get("config_id") for rec in v.records}) != 1:
        v.refuse("lines of one run_id disagree on seed or config_id")


def check_duplicate(v: Verdict, local: dict[str, list[str]], runs_dir: Path) -> None:
    present = (runs_dir / v.run_id).exists()
    if v.run_id in local:
        if local[v.run_id] == v.lines and present:
            v.action = "skip"
            v.reasons.append("already merged (identical lines, folder present)")
        else:
            v.refuse(f"run_id already in the local log with different lines{'' if present else ' and no folder'}")
    elif present:
        v.refuse(f"{runs_dir / v.run_id} exists but the local log has no record of it")


def check_folder(v: Verdict, cloud_dir: Path) -> None:
    v.source = run_source(cloud_dir, v.run_id)
    if v.source is None:
        v.refuse(f"no folder {v.run_id} in {cloud_dir} (or its runs/)")
        return
    missing = [rel for rel in REQUIRED_FILES if not (v.source / rel).is_file()]
    if missing:
        v.refuse(f"run folder lacks {missing}")
    if (v.source / INVALID_FILE).exists():
        v.refuse(f"run folder holds {INVALID_FILE} (aborted run)")
    if (v.source / "run.json").is_file():
        try:
            saved = json.loads((v.source / "run.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            saved = None
        if saved != v.records[-1]:
            v.refuse("run.json differs from the run's last runs.jsonl line")


def check_config(v: Verdict, expected: dict, run_config) -> None:
    """The logged config must equal what stance.llm.train.run_config logs for the expected config
    (same seed, the record's platform tag and data fingerprints); revision and prompt_sha are reported
    on their own lines (check_prompt), every other differing key by name."""
    rec = v.records[-1]
    config = rec.get("config") or {}
    cfg = expected.get(config.get("name"))
    if cfg is None:
        v.refuse(f"no expected config named {config.get('name')!r} (pass it with --config)")
        return
    if config.get("revision") != cfg.revision:
        v.refuse(f"revision {config.get('revision')} != expected {cfg.revision}")
    tags = {key: config[key] for key in TAG_KEYS if key in config}
    extra = {key: config[key] for key in FINGERPRINT_KEYS if key in config}
    want = run_config(cfg, rec.get("seed"), tags, **extra)
    missing = object()
    differing = sorted(key for key in set(want) | set(config) if key not in ("revision", "prompt_sha")
                       and want.get(key, missing) != config.get(key, missing))
    if differing:
        v.refuse(f"config differs from the expected {cfg.name}.yaml on {differing}")
    resolved = rec.get("resolved_revision")
    if resolved is not None and resolved != cfg.revision:
        v.refuse(f"resolved_revision {resolved} != revision {cfg.revision}")
    if resolved is None and not Path(cfg.model_name).is_dir():
        v.refuse("resolved_revision is missing for a Hub model (snapshot not pinned)")


def check_prompt(v: Verdict, local_sha: str) -> None:
    sha = (v.records[-1].get("config") or {}).get("prompt_sha")
    if sha != local_sha:
        v.refuse(f"prompt_sha {sha} != this checkout's {local_sha} (prompt wording changed)")


def logged_files(rec: dict) -> dict[str, str]:
    """{file name: sha256} of every data file the record logged (train, selection dev, extra slices)."""
    files = {**(rec.get("train") or {}).get("files", {}), **(rec.get("dev") or {}).get("files", {})}
    for report in (rec.get("dev_slices") or {}).values():
        files.update(report.get("files") or {})
    return files


def check_data(v: Verdict, data_dirs: tuple[Path, ...]) -> None:
    from stance.split_files import file_sha256

    files = logged_files(v.records[-1])
    if not files:
        v.refuse("the record logs no data files")
    for name, sha in sorted(files.items()):
        local = next((d / name for d in data_dirs if (d / name).is_file()), None)
        if local is None:
            v.refuse(f"data file {name} not found locally in {[str(d) for d in data_dirs]}; cannot verify")
        elif file_sha256(local) != sha:
            v.refuse(f"data file {name}: local sha256 differs from the one the cloud run trained/scored on")


def expected_configs(paths: list[str]) -> dict:
    """{config name: LLMConfig} of the configs the cloud runs are expected to use."""
    from stance.llm.config import load_llm_config

    configs = [load_llm_config(_abs(path)) for path in paths]
    return {cfg.name: cfg for cfg in configs}


def append_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(("\n" if needs_newline else "") + "".join(line + "\n" for line in lines))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cloud-dir", required=True, help="downloaded <drive-out> folder (runs.jsonl + <run_id>/)")
    p.add_argument("--config", nargs="+", default=list(DEFAULT_CONFIGS), help="expected config(s) of the runs")
    p.add_argument("--runs-log", default="ml_pipeline/runs.jsonl")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--synthetic-dir", default="data/synthetic")
    p.add_argument("--dry-run", action="store_true", help="check and report only; write nothing")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from stance.llm.prompt import prompt_sha
    from stance.llm.train import run_config

    cloud_dir = Path(args.cloud_dir)
    log_path = cloud_dir / CLOUD_LOG
    if not log_path.is_file():
        smoke = " (it holds runs_smoke.jsonl: smoke runs are never merged)" if (cloud_dir / SMOKE_LOG).exists() else ""
        raise SystemExit(f"{log_path} not found{smoke}")
    runs_log, runs_dir = _abs(args.runs_log), _abs(args.runs_dir)
    data_dirs = (_abs(args.data_dir), _abs(args.synthetic_dir))
    local: dict[str, list[str]] = {}
    for line, rec in read_lines(runs_log, strict=False):
        local.setdefault(str(rec["run_id"]), []).append(line)
    expected = expected_configs(args.config)
    local_prompt = prompt_sha()

    verdicts = list(group(read_lines(log_path, strict=True)).values())
    if not verdicts:
        raise SystemExit(f"{log_path} holds no runs")
    for v in verdicts:
        check_shape(v)
        if v.action == "refuse":
            continue
        check_duplicate(v, local, runs_dir)
        if v.action == "skip":
            continue
        check_folder(v, cloud_dir)
        check_config(v, expected, run_config)
        check_prompt(v, local_prompt)
        check_data(v, data_dirs)

    for v in verdicts:
        rec = v.records[-1]
        f1 = ((rec.get("dev") or {}).get("metrics") or {}).get("macro_f1")
        shown = f"{f1:.4f}" if isinstance(f1, (int, float)) else "-"
        print(f"{v.action.upper():<7} {v.run_id}  seed {rec.get('seed')}  stage {rec.get('record_stage')}  "
              f"selection-dev Macro-F1 {shown}")
        for reason in v.reasons:
            print(f"        - {reason}")
    refused = [v for v in verdicts if v.action == "refuse"]
    todo = [v for v in verdicts if v.action == "merge"]
    if refused:
        print(f"{len(refused)} run(s) refused: nothing written", file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"dry run: would merge {len(todo)} run(s) into {runs_log} and {runs_dir}; nothing written")
        return 0
    for v in todo:
        shutil.copytree(v.source, runs_dir / v.run_id)
        append_lines(runs_log, v.lines)
    print(f"merged {len(todo)} run(s) into {runs_log} and {runs_dir}; skipped {len(verdicts) - len(todo)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

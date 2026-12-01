"""Typed settings of the hosted app, loaded from deploy/config.yaml.

Imports only yaml and the standard library: deploy/modal_app.py reads these settings on the user's
machine inside a small venv that has only `modal` and `pyyaml` (no pandas, no torch). Every number the
app uses (row and byte caps, timeouts, GPU, origins, prices) lives in the YAML; this module parses and
validates it. Unknown or missing keys raise KeyError (typo guard), bad values raise ValueError.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

SHA256 = re.compile(r"[0-9a-f]{64}")
# A CORS origin is compared verbatim by browsers: scheme + host (+ port), no path, no trailing slash.
ORIGIN = re.compile(r"https://[A-Za-z0-9.-]+(:[0-9]{1,5})?|http://(localhost|127\.0\.0\.1)(:[0-9]{1,5})?")
HEADER_NAME = re.compile(r"[A-Za-z0-9-]+")
ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
RESOURCE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
MIN_JOB_ID_BYTES = 16  # 128 random bits: a job id cannot be guessed or enumerated
# A modal.Dict entry expires after 7 days without reads or writes (modal.com/docs/reference/modal.Dict),
# so a longer retention could not be honoured.
MAX_RETENTION_HOURS = 7 * 24
# input.on_duplicate_ids: what an upload whose ids repeat gets (stance.serve.parse_upload).
#   warn   accepted; every row labelled in input order; the API reply and the page say how many ids repeat
#   refuse 400 with how to make the ids unique
ON_DUPLICATE_WARN, ON_DUPLICATE_REFUSE = "warn", "refuse"
DUPLICATE_ID_MODES = (ON_DUPLICATE_WARN, ON_DUPLICATE_REFUSE)
# demo.max_body_bytes must hold any allowed sentence as JSON: a character outside the Basic Multilingual Plane
# written as two \uXXXX escapes is 12 bytes, plus the {"text": ""} wrapper and some spacing.
JSON_BYTES_PER_CHAR, JSON_WRAPPER_BYTES = 12, 64


@dataclass(frozen=True)
class RunSettings:
    run_id: str
    adapter_file: str  # relative to the run dir; checked against adapter_sha256 when the run has an adapter
    adapter_sha256: str
    files: tuple[str, ...]  # what the run Volume must hold under <run_id>/ (README upload list)
    inference_overrides: dict  # stance.llm.overrides keys; {} = the run's own settings


@dataclass(frozen=True)
class ModalSettings:
    app_name: str
    python_version: str
    torch_version: str
    torch_index_url: str
    gpu: str
    run_volume: str
    run_mount: str
    hf_volume: str
    hf_mount: str
    jobs_dict: str
    project_root: str
    job_timeout_s: int
    startup_timeout_s: int
    scaledown_window_s: int
    max_gpu_containers: int
    gpu_cpu_cores: float
    gpu_memory_mib: int
    web_max_containers: int
    web_max_concurrent_inputs: int
    download_timeout_s: int
    download_allow_patterns: tuple[str, ...]
    access_key_secret: str | None
    access_key_env: str


@dataclass(frozen=True)
class LimitSettings:
    max_rows: int
    max_bytes: int
    max_jobs_per_hour: int
    max_jobs_per_day: int


@dataclass(frozen=True)
class JobSettings:
    id_bytes: int  # random bytes per job id (secrets.token_urlsafe); >= MIN_JOB_ID_BYTES
    retention_hours: float  # results are deleted this long after the upload
    sweep_every_minutes: int  # how often the scheduled sweep deletes expired job entries


@dataclass(frozen=True)
class DemoSettings:
    """The single-sentence check (POST /demo): own caps and retention, separate from the file jobs."""

    max_chars: int  # characters of the sentence after stripping surrounding spaces
    max_body_bytes: int  # request body cap (>= JSON_BYTES_PER_CHAR x max_chars + JSON_WRAPPER_BYTES)
    max_per_hour: int  # checks per rolling hour, all users together (own counter, not limits.max_jobs_*)
    max_per_day: int
    retention_hours: float  # a check's result is deleted this long after the check
    poll_interval_s: float  # how often the page asks for a check's status


@dataclass(frozen=True)
class InputSettings:
    id_column: str
    text_column: str
    undetected_lang: str
    empty_text_label: str
    on_duplicate_ids: str  # one of DUPLICATE_ID_MODES


@dataclass(frozen=True)
class OutputSettings:
    header: tuple[str, str]
    probability_decimals: int
    escape_formula_ids: bool  # prefix ids a spreadsheet would run as a formula with ' (stance.serve)


@dataclass(frozen=True)
class WebSettings:
    allowed_origins: tuple[str, ...]
    access_key_header: str
    poll_interval_s: float
    progress_update_s: float
    cors_max_age_s: int


@dataclass(frozen=True)
class CostSettings:
    gpu_usd_per_s: float
    cpu_usd_per_core_s: float
    memory_usd_per_gib_s: float
    monthly_credit_usd: float
    expected_job_rows: int
    assumed_cold_start_s: float
    prices_checked: str


@dataclass(frozen=True)
class DeploySettings:
    run: RunSettings
    modal: ModalSettings
    limits: LimitSettings
    jobs: JobSettings
    demo: DemoSettings
    input: InputSettings
    output: OutputSettings
    web: WebSettings
    cost: CostSettings


SECTIONS = {"run": RunSettings, "modal": ModalSettings, "limits": LimitSettings, "jobs": JobSettings,
            "demo": DemoSettings, "input": InputSettings, "output": OutputSettings, "web": WebSettings,
            "cost": CostSettings}
OPTIONAL_NULL = {("modal", "access_key_secret")}  # may be null (= no shared access key)


def _keys(raw: Any, expected: set[str], where: str) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(raw).__name__}")
    missing, unknown = sorted(expected - set(raw)), sorted(set(raw) - expected)
    if missing or unknown:
        raise KeyError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    return raw


def _coerce(value: Any, kind: Any, where: str) -> Any:
    """Type-check one value against its dataclass annotation (strings; no silent conversion)."""
    kind = str(kind)
    if kind.endswith("| None") and value is None:
        return None
    if kind.startswith("tuple"):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where}: expected a list of strings, got {value!r}")
        return tuple(value)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{where}: expected true or false, got {value!r}")
        return value
    if kind == "dict":
        if not isinstance(value, dict):
            raise ValueError(f"{where}: expected a mapping, got {value!r}")
        return dict(value)
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: expected an integer, got {value!r}")
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: expected a non-empty string, got {value!r}")
    return value.strip()


def _section(raw: dict, name: str, cls: type, source: str):
    body = _keys(raw[name], {f.name for f in fields(cls)}, f"{source} [{name}]")
    values = {}
    for f in fields(cls):
        value = body[f.name]
        if value is None and (name, f.name) not in OPTIONAL_NULL:
            raise ValueError(f"{source} [{name}].{f.name} must not be null")
        values[f.name] = _coerce(value, f.type, f"{source} [{name}].{f.name}")
    return cls(**values)


def _positive(where: str, **values: float) -> None:
    for key, value in values.items():
        if not math.isfinite(value) or value <= 0:  # NaN would pass a plain '<= 0' test
            raise ValueError(f"{where}.{key} must be > 0 and finite, got {value}")


def _validate_demo(d: DemoSettings, source: str) -> None:
    _positive(f"{source} [demo]", max_chars=d.max_chars, max_body_bytes=d.max_body_bytes,
              max_per_hour=d.max_per_hour, max_per_day=d.max_per_day, retention_hours=d.retention_hours,
              poll_interval_s=d.poll_interval_s)
    if d.max_per_day < d.max_per_hour:
        raise ValueError(f"{source} [demo]: max_per_day must be >= max_per_hour")
    need = JSON_BYTES_PER_CHAR * d.max_chars + JSON_WRAPPER_BYTES
    if d.max_body_bytes < need:
        raise ValueError(f"{source} [demo].max_body_bytes must be >= {need} ({JSON_BYTES_PER_CHAR} x max_chars + "
                         f"{JSON_WRAPPER_BYTES}), so every sentence within max_chars fits in the request body")
    if d.retention_hours > MAX_RETENTION_HOURS:
        raise ValueError(f"{source} [demo].retention_hours must be <= {MAX_RETENTION_HOURS} (Modal Dict entries "
                         "expire after 7 days without use)")


def _validate(s: DeploySettings, source: str) -> None:
    if not SHA256.fullmatch(s.run.adapter_sha256):
        raise ValueError(f"{source} [run].adapter_sha256 must be 64 lowercase hex characters")
    if s.run.adapter_file not in s.run.files:
        raise ValueError(f"{source} [run].adapter_file must be one of [run].files")
    bad_paths = [f for f in s.run.files if f.startswith(("/", "\\")) or ".." in f.replace("\\", "/").split("/")]
    if bad_paths:
        raise ValueError(f"{source} [run].files must be relative paths inside the run dir, got {bad_paths}")
    m = s.modal
    _positive(f"{source} [modal]", job_timeout_s=m.job_timeout_s, startup_timeout_s=m.startup_timeout_s,
              scaledown_window_s=m.scaledown_window_s, max_gpu_containers=m.max_gpu_containers,
              gpu_cpu_cores=m.gpu_cpu_cores, gpu_memory_mib=m.gpu_memory_mib,
              web_max_containers=m.web_max_containers, web_max_concurrent_inputs=m.web_max_concurrent_inputs,
              download_timeout_s=m.download_timeout_s)
    for key in ("run_volume", "hf_volume", "jobs_dict", "app_name"):
        if not RESOURCE_NAME.fullmatch(getattr(m, key)):
            raise ValueError(f"{source} [modal].{key} must be lowercase letters, digits and '-'")
    if m.access_key_secret is not None and not RESOURCE_NAME.fullmatch(m.access_key_secret):
        raise ValueError(f"{source} [modal].access_key_secret must be null or a Modal Secret name")
    if not ENV_NAME.fullmatch(m.access_key_env):
        raise ValueError(f"{source} [modal].access_key_env must be an UPPER_CASE environment variable name")
    for key in ("run_mount", "hf_mount", "project_root"):
        if not getattr(m, key).startswith("/"):
            raise ValueError(f"{source} [modal].{key} must be an absolute container path")
    # Modal's documented ranges: scaledown_window 2 s .. 20 min (guide/cold-start), timeouts 1 s .. 24 h
    # (guide/timeouts). Checked here so a bad value fails on the user's machine, not at deploy time.
    if not 2 <= m.scaledown_window_s <= 1200:
        raise ValueError(f"{source} [modal].scaledown_window_s must be in [2, 1200] seconds")
    for key in ("job_timeout_s", "startup_timeout_s", "download_timeout_s"):
        if getattr(m, key) > 86400:
            raise ValueError(f"{source} [modal].{key} must be <= 86400 seconds (24 h)")
    if m.web_max_containers != 1:
        raise ValueError(f"{source} [modal].web_max_containers must be 1: the rate limit and job counts are kept "
                         "exact by one lock inside one API container")
    lim = s.limits
    _positive(f"{source} [limits]", max_rows=lim.max_rows, max_bytes=lim.max_bytes,
              max_jobs_per_hour=lim.max_jobs_per_hour, max_jobs_per_day=lim.max_jobs_per_day)
    if lim.max_jobs_per_day < lim.max_jobs_per_hour:
        raise ValueError(f"{source} [limits]: max_jobs_per_day must be >= max_jobs_per_hour")
    j = s.jobs
    if j.id_bytes < MIN_JOB_ID_BYTES:
        raise ValueError(f"{source} [jobs].id_bytes must be >= {MIN_JOB_ID_BYTES} (unguessable job ids)")
    _positive(f"{source} [jobs]", retention_hours=j.retention_hours, sweep_every_minutes=j.sweep_every_minutes)
    if j.retention_hours > MAX_RETENTION_HOURS:
        raise ValueError(f"{source} [jobs].retention_hours must be <= {MAX_RETENTION_HOURS} (Modal Dict entries "
                         "expire after 7 days without use)")
    _validate_demo(s.demo, source)
    if len(s.output.header) != 2 or len(set(h.lower() for h in s.output.header)) != 2:
        raise ValueError(f"{source} [output].header must name two different columns (id, label)")
    if not 0 <= s.output.probability_decimals <= 12:
        raise ValueError(f"{source} [output].probability_decimals must be in [0, 12]")
    if s.input.id_column.lower() == s.input.text_column.lower():
        raise ValueError(f"{source} [input]: id_column and text_column must differ")
    if s.input.on_duplicate_ids not in DUPLICATE_ID_MODES:
        raise ValueError(f"{source} [input].on_duplicate_ids must be one of {list(DUPLICATE_ID_MODES)}, "
                         f"got {s.input.on_duplicate_ids!r}")
    w = s.web
    bad = [o for o in w.allowed_origins if not ORIGIN.fullmatch(o)]
    if bad:
        raise ValueError(f"{source} [web].allowed_origins must be https://host[:port] (or http://localhost) with "
                         f"no path or trailing slash, got {bad}")
    if not HEADER_NAME.fullmatch(w.access_key_header):
        raise ValueError(f"{source} [web].access_key_header must be letters, digits and '-'")
    _positive(f"{source} [web]", poll_interval_s=w.poll_interval_s, progress_update_s=w.progress_update_s,
              cors_max_age_s=w.cors_max_age_s)
    c = s.cost
    _positive(f"{source} [cost]", gpu_usd_per_s=c.gpu_usd_per_s, cpu_usd_per_core_s=c.cpu_usd_per_core_s,
              memory_usd_per_gib_s=c.memory_usd_per_gib_s, monthly_credit_usd=c.monthly_credit_usd,
              expected_job_rows=c.expected_job_rows, assumed_cold_start_s=c.assumed_cold_start_s)


def deploy_settings_from_mapping(raw: Any, source: str) -> DeploySettings:
    """Parse and validate one deploy config mapping; `source` names it in every error."""
    body = _keys(raw, set(SECTIONS), source)
    settings = DeploySettings(**{name: _section(body, name, cls, source) for name, cls in SECTIONS.items()})
    _validate(settings, source)
    return settings


def load_deploy_settings(path: Path) -> DeploySettings:
    """Read deploy/config.yaml."""
    path = Path(path)
    return deploy_settings_from_mapping(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))

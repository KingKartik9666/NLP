"""Static checks of deploy/: image pins = the deployed run's logged versions, the Modal app uses only
config values and current API names, each container / venv imports only what it installs, the web page
loads nothing third-party, build.sh writes config.js, the smoke files come from OUR dev rows only, and
rescore_remote's local verdict agrees with the project's metrics. No Modal, no network, no model.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from stance.metrics import evaluate
from stance.serve import parse_upload
from stance.serve_config import load_deploy_settings

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
WEB = DEPLOY / "web"
SETTINGS = load_deploy_settings(DEPLOY / "config.yaml")
RUN_DIR = ROOT / "runs" / SETTINGS.run.run_id
FORBIDDEN = ("test_inputs", "holdout", "aisome2026_test", "test_en.csv", "predict_test", "final_test")
LABELS = ["FAVOUR", "AGAINST", "NONE"]


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"deploy_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    return pins


@pytest.mark.skipif(not (RUN_DIR / "run.json").is_file(), reason="deployed run not present locally")
def test_gpu_image_pins_equal_the_runs_logged_versions() -> None:
    logged = json.loads((RUN_DIR / "run.json").read_text(encoding="utf-8"))["versions"]
    pins = _pins(DEPLOY / "requirements-modal.txt")
    for pkg in ("transformers", "peft", "bitsandbytes", "accelerate"):
        assert pins[pkg] == logged[pkg], pkg
    assert logged["torch"].split("+")[0] == pins["torch"] == SETTINGS.modal.torch_version
    assert SETTINGS.modal.torch_index_url.endswith("/" + logged["torch"].split("+")[1])  # cu130 build


def test_web_image_pins_are_the_tested_versions() -> None:
    from importlib.metadata import version

    for pkg, pinned in _pins(DEPLOY / "requirements-web.txt").items():
        assert version(pkg) == pinned, pkg  # tests/test_serve_api.py ran against these


# ---- the Modal app ------------------------------------------------------------------------------

MODAL_SOURCE = (DEPLOY / "modal_app.py").read_text(encoding="utf-8")
MODAL_TREE = ast.parse(MODAL_SOURCE)


def _decorators(name: str) -> list[ast.expr]:
    node = next(n for n in ast.walk(MODAL_TREE) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    return node.decorator_list


def _decorator_calls() -> list[ast.Call]:
    return [d for node in ast.walk(MODAL_TREE) if isinstance(node, (ast.FunctionDef, ast.ClassDef))
            for d in node.decorator_list if isinstance(d, ast.Call)]


def test_modal_app_uses_config_values_and_current_api_names() -> None:
    assert "web_endpoint" not in MODAL_SOURCE and "fastapi_endpoint" not in MODAL_SOURCE  # we serve an ASGI app
    for removed in ("concurrency_limit", "container_idle_timeout", "keep_warm", "allow_concurrent_inputs"):
        assert removed not in MODAL_SOURCE, removed  # renamed in Modal 1.0: max_containers, scaledown_window, ...
    for call in _decorator_calls():  # every decorator setting comes from deploy/config.yaml, never a literal
        for kw in call.keywords:
            literals = [n for n in ast.walk(kw.value) if isinstance(n, ast.Constant)]
            assert not literals, f"literal in {kw.arg}={ast.unparse(kw.value)}"
    names = re.findall(r'"((?:deploy|scripts|configs|data)/[^"]+)"', MODAL_SOURCE)
    assert names and all((ROOT / n).is_file() for n in names), names
    assert all(not n.startswith("data/") or Path(n).name.startswith("dev") for n in names)  # only our dev files


def test_modal_app_scales_to_zero_and_caps_concurrency() -> None:
    keywords = {kw.arg for call in _decorator_calls() for kw in call.keywords}
    assert not keywords & {"min_containers", "buffer_containers"}  # nothing kept warm: scale to zero
    scorer = {kw.arg: ast.unparse(kw.value) for d in _decorators("Scorer") if isinstance(d, ast.Call)
              for kw in d.keywords}
    assert scorer["gpu"] == "M.gpu" and scorer["max_containers"] == "M.max_gpu_containers"
    assert {"timeout", "startup_timeout", "scaledown_window"} <= set(scorer)
    assert not any("concurrent" in ast.unparse(d) for d in _decorators("Scorer"))  # one job at a time per GPU
    api = [ast.unparse(d) for d in _decorators("api")]
    assert api[0].startswith("app.function(") and "max_containers=M.web_max_containers" in api[0]
    assert api[1].startswith("modal.concurrent(") and api[2] == "modal.asgi_app()"  # documented order
    sweep = ast.unparse(_decorators("sweep_jobs")[0])
    assert "schedule=modal.Period(minutes=J.sweep_every_minutes)" in sweep
    assert SETTINGS.modal.max_gpu_containers == 1 and SETTINGS.modal.web_max_containers == 1


def test_modal_app_module_level_imports_fit_the_cli_venv() -> None:
    """The user's Modal venv has only modal + pyyaml: top-level imports must need nothing else."""
    top = set()
    for node in MODAL_TREE.body:
        if isinstance(node, ast.Import):
            top |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module)
    assert top <= {"__future__", "json", "sys", "time", "pathlib", "modal", "stance", "stance.serve_config"}, top


def _import_with_blocked(modules: list[str], blocked: list[str], extra: str = "") -> subprocess.CompletedProcess:
    """Import `modules` in a fresh interpreter where importing any of `blocked` raises ImportError."""
    code = (
        "import sys, importlib.abc\n"
        f"BLOCKED = {blocked!r}\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('blocked: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        + "".join(f"import {m}\n" for m in modules) + extra
    )
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)


def test_web_container_needs_only_the_web_requirements() -> None:
    heavy = ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "sklearn", "huggingface_hub", "modal"]
    proc = _import_with_blocked(["stance.serve", "stance.serve_api", "stance.llm.config"], heavy)
    assert proc.returncode == 0, proc.stderr
    allowed = {"starlette", "pandas", "numpy", "pyyaml"}
    assert set(_pins(DEPLOY / "requirements-web.txt")) == allowed


def test_cli_venv_scripts_need_only_modal_and_pyyaml() -> None:
    heavy = ["torch", "transformers", "pandas", "numpy", "starlette", "sklearn", "modal"]
    load = ("import importlib.util\n"
            f"for name in ('rescore_remote', 'check_smoke'):\n"
            f"    spec = importlib.util.spec_from_file_location(name, {str(DEPLOY)!r} + '/' + name + '.py')\n"
            "    spec.loader.exec_module(importlib.util.module_from_spec(spec))\n")
    proc = _import_with_blocked(["stance.serve_config", "stance.runlog"], heavy, load)
    assert proc.returncode == 0, proc.stderr
    assert set(_pins(DEPLOY / "requirements-cli.txt")) <= {"pyyaml"}  # modal itself is unpinned on purpose


@pytest.mark.parametrize("path", [*DEPLOY.glob("*.py"), WEB / "app.js", WEB / "index.html"], ids=lambda p: p.name)
def test_deploy_code_never_names_test_or_holdout_files(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for needle in FORBIDDEN:
        assert needle not in text, f"{path.name} mentions {needle}"


# ---- the web page -------------------------------------------------------------------------------

def test_web_page_loads_only_its_own_files_and_labels_every_control() -> None:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for ref in re.findall(r'(?:src|href)="([^"]+)"', html):
        assert not re.match(r"[a-z]+:|//", ref), ref  # no external scripts, styles or fonts
    assert 'http-equiv="Content-Security-Policy"' in html and "connect-src https://*.modal.run" in html
    assert "script-src 'self'" in html and "unsafe-inline" not in html
    inputs = re.findall(r'<input id="([^"]+)"', html)
    assert inputs and all(f'<label for="{i}">' in html for i in inputs)
    assert 'aria-live="polite"' in html and 'role="alert"' in html and '<html lang="en">' in html
    assert "<noscript>" in html and 'id="delete"' in html
    buttons = re.findall(r"<button[^>]*>([^<]*)</button>", html)
    assert buttons and all(b.strip() for b in buttons)  # every button has a visible name
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"https?://", js) and "innerHTML" not in js and "eval(" not in js
    assert "localStorage" not in js and "document.cookie" not in js
    assert re.search(r"JOB_HASH = /\^#job=\(\[A-Za-z0-9_-\]\{16,128\}\)\$/", js)  # matches our job ids
    ids_in_js = set(re.findall(r'el\("([a-z-]+)"\)', js))
    assert ids_in_js and all(f'id="{i}"' in html for i in ids_in_js)  # no lookups of missing elements


def test_secondary_button_hover_keeps_text_readable() -> None:
    css = (WEB / "style.css").read_text(encoding="utf-8")
    rule = re.search(r"button\.secondary:hover\s*\{([^}]*)\}", css).group(1)
    assert "color: var(--accent-text)" in rule and "background: var(--accent-hover)" in rule


def test_hidden_elements_stay_hidden_despite_display_rules() -> None:
    """`.actions {display:flex}` and `dl {display:grid}` beat the browser's [hidden] rule unless we restate it."""
    css = (WEB / "style.css").read_text(encoding="utf-8")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert re.search(r"\.actions\s*\{[^}]*display:\s*flex", css) and 'class="actions" hidden' in html
    assert re.search(r"\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}", css)


def test_render_blueprint_matches_the_web_folder() -> None:
    blueprint = yaml.safe_load((DEPLOY / "render.yaml").read_text(encoding="utf-8"))
    (site,) = blueprint["services"]
    assert site["type"] == "web" and site["runtime"] == "static" and site["rootDir"] == "deploy/web"
    assert site["buildCommand"] == "sh build.sh" and site["staticPublishPath"] == "public"
    csp = next(h["value"] for h in site["headers"] if h["name"] == "Content-Security-Policy")
    assert "connect-src https://*.modal.run" in csp and "frame-ancestors 'none'" in csp


def test_preflight_prints_both_daily_worst_cases() -> None:
    """The open-endpoint warning points to the worst-case cost below it; the check caps must be in it too."""
    from stance.serve import worst_case_daily_cost, worst_case_demo_daily_cost

    preflight = _load(DEPLOY / "preflight.py")
    rate, max_len = 759.0, 1280  # any positive rate: the printed numbers must be the functions' numbers
    lines = preflight.cost_lines(SETTINGS, rate, 179.1, max_len)
    (files,) = [line for line in lines if "worst case per day under the caps" in line]
    (checks,) = [line for line in lines if "sentence checks alone" in line]
    (both,) = [line for line in lines if "files + checks together" in line]
    w, d = worst_case_daily_cost(max_len, rate, SETTINGS), worst_case_demo_daily_cost(max_len, rate, SETTINGS)
    assert f"<= ${w['usd']:.2f}/day" in files
    assert f"{SETTINGS.demo.max_per_day} checks/day, {SETTINGS.demo.max_per_hour}/hour" in checks
    assert f"GPU busy <= {d['busy_s'] / 3600:.1f} h, <= ${d['usd']:.2f}/day" in checks
    assert f"{d['days_to_spend_credit']:.1f} such days" in checks
    both_s = min(w["busy_s"] + d["busy_s"], 86_400.0 * SETTINGS.modal.max_gpu_containers)
    assert f"GPU busy <= {both_s / 3600:.1f} h/day" in both


SH = shutil.which("sh")


@pytest.mark.skipif(SH is None, reason="no POSIX sh on PATH")
@pytest.mark.parametrize("url,ok", [
    ("", True),
    ("https://ws--indic-climate-stance-api.modal.run/", True),
    ("http://ws--x.modal.run", False),
    ("https://evil.example", False),
    ('https://a".modal.run', False),
])
def test_build_script_writes_config_js(tmp_path: Path, url: str, ok: bool) -> None:
    site = tmp_path / "web"
    shutil.copytree(WEB, site, ignore=shutil.ignore_patterns("public"))
    env = {"PATH": str(Path(SH).parent), **({"STANCE_API_URL": url} if url else {})}
    proc = subprocess.run([SH, "build.sh"], cwd=site, env=env, capture_output=True, text=True)
    assert (proc.returncode == 0) is ok, proc.stderr
    if not ok:
        return
    assert sorted(p.name for p in (site / "public").iterdir()) == ["app.js", "config.js", "index.html", "style.css"]
    config = (site / "public" / "config.js").read_text(encoding="utf-8")
    if url:
        assert config == f'window.STANCE_API_URL = "{url.rstrip("/")}";\n'
    else:
        assert config == (WEB / "config.js").read_text(encoding="utf-8")


# ---- smoke files ---------------------------------------------------------------------------------

def test_smoke_files_are_our_dev_rows_and_parse(tmp_path: Path) -> None:
    smoke = (DEPLOY / "examples" / "smoke_dev.csv").read_bytes()
    parsed = parse_upload(smoke, SETTINGS)
    ids = parsed.frame["id"].tolist()
    dev_ids = set()
    for name in ("dev.csv", "dev_hi.csv", "dev_bn.csv"):
        dev_ids |= set(pd.read_csv(ROOT / "data" / "processed" / name, dtype=str)["id"])
    synthetic = [i for i in ids if i not in dev_ids]
    assert synthetic == ["smoke-empty-SYNTHETIC"]  # every other row is one of OUR dev rows
    assert parsed.info["n_empty_text"] == 1 and parsed.info["n_text_changed_by_cleaning"] == 0
    assert set(parsed.frame["lang"]) == {"hi", "bn", "und"}
    expected = pd.read_csv(DEPLOY / "examples" / "smoke_dev_expected.csv", dtype=str, keep_default_na=False)
    assert expected["id"].tolist() == ids
    if (RUN_DIR / "dev_predictions.csv").is_file():
        saved = pd.read_csv(RUN_DIR / "dev_predictions.csv", dtype=str).set_index("id")["pred"]
        rows = expected[expected["id"] != "smoke-empty-SYNTHETIC"]
        assert (rows["expected_label"].to_numpy() == saved.loc[rows["id"]].to_numpy()).all()


@pytest.mark.skipif(not (RUN_DIR / "dev_predictions.csv").is_file(), reason="deployed run not present locally")
def test_smoke_files_regenerate_identically(tmp_path: Path) -> None:
    assert _load(DEPLOY / "make_smoke_csv.py").main(["--out-dir", str(tmp_path)]) == 0
    for name in ("smoke_dev.csv", "smoke_dev_expected.csv"):
        assert (tmp_path / name).read_bytes() == (DEPLOY / "examples" / name).read_bytes(), name


@pytest.mark.skipif(not (RUN_DIR / "llm_config.yaml").is_file(), reason="deployed run not present locally")
def test_check_smoke_accepts_the_expected_file_and_flags_changes(tmp_path: Path) -> None:
    mod = _load(DEPLOY / "check_smoke.py")
    expected = pd.read_csv(DEPLOY / "examples" / "smoke_dev_expected.csv", dtype=str, keep_default_na=False)
    good = tmp_path / "good.csv"
    with good.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SETTINGS.output.header)
        writer.writerows(zip(expected["id"], expected["expected_label"]))
    assert mod.check(good) == []
    bad = tmp_path / "bad.csv"
    rows = list(zip(expected["id"], expected["expected_label"]))
    flipped = "AGAINST" if rows[0][1] != "AGAINST" else "FAVOUR"
    with bad.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SETTINGS.output.header)
        writer.writerows([(rows[0][0], flipped), *rows[2:], rows[1]])
    problems = mod.check(bad)
    assert any("order" in p for p in problems) and any(rows[0][0] in p for p in problems)


# ---- rescore_remote: the local verdict ----------------------------------------------------------

def _synthetic_predictions(n: int, seed: int) -> list[dict]:
    """SYNTHETIC rows (never results): random gold and predictions."""
    rng = random.Random(seed)
    return [{"id": f"r{i}", "lang": "en", "label": rng.choice(LABELS), "pred": rng.choice(LABELS)} for i in range(n)]


def _write(rows: list[dict], path: Path | None = None) -> str:
    text = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
    if path is not None:
        path.write_text(text, encoding="utf-8")
    return text


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_local_macro_f1_equals_the_project_metric(seed: int) -> None:
    mod = _load(DEPLOY / "rescore_remote.py")
    rows = _synthetic_predictions(200, seed)
    gold, pred = [r["label"] for r in rows], [r["pred"] for r in rows]
    assert mod.macro_f1(gold, pred, LABELS) == pytest.approx(evaluate(gold, pred, LABELS)["macro_f1"], abs=1e-12)


def test_local_verdict_applies_the_rescore_criteria(tmp_path: Path) -> None:
    mod = _load(DEPLOY / "rescore_remote.py")
    criteria = {k: v for k, v in yaml.safe_load((ROOT / "configs" / "rescore.yaml").read_text(encoding="utf-8")).items()
                if k in ("min_label_agreement", "max_abs_macro_f1_delta")}
    saved = _synthetic_predictions(300, 7)
    saved_csv = tmp_path / "dev_predictions.csv"
    _write(saved, saved_csv)
    same = mod.local_verdict(_write(saved[::-1]), saved_csv, LABELS, criteria)  # order does not matter
    assert same["reproduced"] and same["label_agreement"] == 1.0 and same["macro_f1_delta"] == 0.0
    flipped = [dict(r, pred=("NONE" if r["pred"] != "NONE" else "FAVOUR")) if i < 6 else r for i, r in enumerate(saved)]
    verdict = mod.local_verdict(_write(flipped), saved_csv, LABELS, criteria)
    assert verdict["label_agreement"] == pytest.approx(294 / 300) and not verdict["reproduced"]  # 0.98 < 0.99
    with pytest.raises(ValueError, match="ids differ"):
        mod.local_verdict(_write(saved[1:]), saved_csv, LABELS, criteria)
    with pytest.raises(ValueError, match="gold labels"):
        mod.local_verdict(_write([dict(saved[0], label="X"), *saved[1:]]), saved_csv, LABELS, criteria)


def test_rescore_output_dirs_never_overwrite(tmp_path: Path) -> None:
    mod = _load(DEPLOY / "rescore_remote.py")
    assert mod.output_dir(tmp_path, "rescore_") == tmp_path / "rescore_modal"
    (tmp_path / "rescore_modal").mkdir()
    (tmp_path / "rescore_modal_2").mkdir()
    assert mod.output_dir(tmp_path, "rescore_") == tmp_path / "rescore_modal_3"

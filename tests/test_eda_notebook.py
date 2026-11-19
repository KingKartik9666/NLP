"""Tests for the step 1-3 EDA notebook ml_pipeline/01_eda.py. All data here is SYNTHETIC.

The notebook is executed headlessly as a script (`python 01_eda.py` calls `app.run()`), with
STANCE_DATA_PATH / STANCE_STATE_DIR pointing into tmp_path so no figure, profile or ledger line
lands in the real ml_pipeline/ directory. The pure helpers are also tested directly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "ml_pipeline" / "01_eda.py"
REAL_STATE = ROOT / "ml_pipeline"

# SYNTHETIC rows: an exact duplicate (s4/s5), a near duplicate with a different label (s1/s2),
# an empty text (s7), a URL, romanized text and both Indic scripts, so every branch draws.
SYNTHETIC_CSV = """id,text,label,lang
s1,जलवायु परिवर्तन गंभीर है,FAVOUR,hi
s2,जलवायु परिवर्तन गंभीर है!!,AGAINST,hi
s3,यह सब झूठ है,AGAINST,hi
s4,এটা গুরুতর সমস্যা,FAVOUR,bn
s5,এটা গুরুতর সমস্যা,FAVOUR,bn
s6,nice video bhai,NONE,hi
s7,,NONE,bn
s8,climate change is real yaar https://x.co,FAVOUR,hi
s9,সব মিথ্যা কথা,AGAINST,bn
s10,গান টা ভালো,NONE,bn
"""

EXPECTED_FIGURES = {
    "01_missingness.png",
    "02_target_balance.png",
    "02_distributions.png",
    "02_correlations.png",
    "02_label_balance_by_group.png",
    "02_length_by_label.png",
    "02_script_mix_by_label.png",
    "02_duplicates.png",
}


def _snapshot_real_state() -> dict:
    md = REAL_STATE / "PIPELINE.md"
    figures = REAL_STATE / "figures"
    return {
        "pipeline_md": hashlib.sha256(md.read_bytes()).hexdigest() if md.is_file() else None,
        "figures": sorted(
            (p.name, p.stat().st_mtime_ns) for p in figures.iterdir()
        ) if figures.is_dir() else None,
        "profile": (REAL_STATE / "data_profile.json").stat().st_mtime_ns
        if (REAL_STATE / "data_profile.json").is_file() else None,
    }


@pytest.fixture
def real_state_untouched():
    """Fail if a test writes into the real ml_pipeline/ state (figures, profile, ledger)."""
    before = _snapshot_real_state()
    yield
    assert _snapshot_real_state() == before, "notebook wrote into the real ml_pipeline/ directory"


def _run_notebook(tmp_path: Path, data_path: Path) -> tuple[subprocess.CompletedProcess, Path]:
    state = tmp_path / "state"
    env = {k: v for k, v in os.environ.items() if not k.startswith("STANCE_")}
    env.update(
        STANCE_DATA_PATH=str(data_path),
        STANCE_STATE_DIR=str(state),
        STANCE_CONFIG_PATH=str(ROOT / "configs" / "default.yaml"),
        MPLBACKEND="Agg",
        PYTHONIOENCODING="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(NOTEBOOK)], cwd=tmp_path, env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    return proc, state


@pytest.fixture(scope="module")
def nb():
    """The notebook imported as a module, exposing its @app.function helpers."""
    spec = importlib.util.spec_from_file_location("eda_notebook_under_test", NOTEBOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ (a) compiles
def test_notebook_compiles(tmp_path):
    # same check as `python -m py_compile`, with the .pyc written to tmp_path instead of the repo
    code = "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)"
    proc = subprocess.run([sys.executable, "-c", code, str(NOTEBOOK), str(tmp_path / "nb.pyc")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------------ (b) headless run
def test_headless_run_on_synthetic_csv_writes_figures_to_tmp(tmp_path, real_state_untouched):
    data = tmp_path / "train.csv"
    data.write_text(SYNTHETIC_CSV, encoding="utf-8")
    # Start from a copy of the real ledger: guard appends to it with the platform default encoding,
    # so this exercises the read-then-append path the first real run will take.
    state = tmp_path / "state"
    state.mkdir()
    original = (REAL_STATE / "PIPELINE.md").read_bytes()
    (state / "PIPELINE.md").write_bytes(original)
    proc, state = _run_notebook(tmp_path, data)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    produced = {p.name for p in (state / "figures").glob("*.png")}
    assert produced == EXPECTED_FIGURES
    assert all((state / "figures" / name).stat().st_size > 0 for name in produced)
    profile = json.loads((state / "data_profile.json").read_text(encoding="utf-8"))
    assert "dup_stance_conflict" not in profile["columns"]  # label-derived, kept out of guard
    # guard rewrites the whole file in text mode, so on Windows LF becomes CRLF; compare content only.
    head = original.replace(b"\r\n", b"\n").rstrip(b"\n")
    updated = (state / "PIPELINE.md").read_bytes().replace(b"\r\n", b"\n")
    assert updated.startswith(head), "existing PIPELINE.md content was altered"
    ledger = updated[len(head):].decode("ascii")
    for name in EXPECTED_FIGURES:
        assert f"- Figure {name}: " in ledger
    # explanations are computed from the data, not boilerplate
    assert "4 rows fall in 2 near-duplicate groups" in ledger
    assert "1 of them with conflicting labels" in ledger


def test_missing_data_path_stops_cleanly(tmp_path, real_state_untouched):
    proc, state = _run_notebook(tmp_path, tmp_path / "does_not_exist.csv")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STOPPED: training file not found" in proc.stdout
    assert not (state / "figures").exists()
    assert not (state / "data_profile.json").exists()


def test_wrong_columns_stop_with_file_header_in_message(tmp_path, real_state_untouched):
    data = tmp_path / "train.csv"
    data.write_text("comment_id,comment,stance\nx1,some text,FAVOUR\n", encoding="utf-8")
    proc, state = _run_notebook(tmp_path, data)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STOPPED: could not load" in proc.stdout
    assert "comment_id" in proc.stdout and "stance" in proc.stdout
    assert not (state / "figures").exists()


def test_unknown_label_stops_with_label_hint(tmp_path, real_state_untouched):
    data = tmp_path / "train.csv"
    data.write_text("id,text,label\na,x y,FAVOUR\nb,z,MAYBE\n", encoding="utf-8")
    proc, state = _run_notebook(tmp_path, data)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STOPPED: could not load" in proc.stdout
    assert "MAYBE" in proc.stdout and "label_aliases" in proc.stdout
    assert not (state / "figures").exists()


# ------------------------------------------------------------------ pure helpers
def test_near_dup_key_ignores_case_punctuation_digits_placeholders(nb):
    assert nb.near_dup_key("Climate is REAL!! 100% <url>") == nb.near_dup_key("climate is real")
    assert nb.near_dup_key("जलवायु परिवर्तन गंभीर है!!") == nb.near_dup_key("जलवायु  परिवर्तन गंभीर है")
    assert nb.near_dup_key("जलवायु") != nb.near_dup_key("जलवाय")  # vowel signs are kept
    # joiners (ZWJ/ZWNJ, kept by stance.normalize) are deleted, not turned into word breaks
    assert nb.near_dup_key("র‍্যাব ভালো") == nb.near_dup_key("র্যাব ভালো")
    assert nb.near_dup_key("क्‌ष") == nb.near_dup_key("क्ष")
    assert nb.near_dup_key("a\tb\nc") == "a b c"  # control whitespace still separates words
    assert nb.near_dup_key("123 !!! <user>") == ""
    assert nb.near_dup_key(None) == ""


def test_build_manifest_flags(nb):
    comments = pd.DataFrame({
        "id": ["a", "b", "c", "d", "e", "f"],
        "text": ["Hot planet!", "hot planet", "hot planet", "", "", "123"],
        "label": ["FAVOUR", "AGAINST", "AGAINST", "NONE", "NONE", "NONE"],
        "script": ["latin", "latin", "latin", "empty", "empty", "other"],
    })
    m = nb.build_manifest(comments)
    assert "lang" not in m.columns
    assert m["n_words"].tolist() == [2, 2, 2, 0, 0, 1]
    assert m["is_empty"].tolist() == [False, False, False, True, True, False]
    assert m["is_exact_dup"].tolist() == [False, True, True, False, False, False]  # empties never dups
    assert m["is_near_dup"].tolist() == [True, True, True, False, False, False]
    assert m["near_dup_group_size"].tolist() == [3, 3, 3, 1, 1, 1]
    assert m["dup_stance_conflict"].tolist() == [True, True, True, False, False, False]

    s = nb.duplicate_summary(m, comments["text"])
    assert s == {
        "n_rows": 6, "empty_texts": 2, "exact_dup_rows": 2, "exact_dup_extra_copies": 1,
        "near_dup_rows": 3, "near_dup_groups": 1, "conflicting_label_groups": 1, "conflicting_label_rows": 3,
    }


def test_figure_explanations_handle_degenerate_data(nb):
    import matplotlib.pyplot as plt

    comments = pd.DataFrame({
        "id": ["a", "b"], "text": ["one", "two words"],
        "label": ["NONE", "NONE"], "script": ["latin", "latin"],
    })
    m = nb.build_manifest(comments)
    builders = [
        nb.label_balance_figure(m),
        nb.length_figure(m, 128),
        nb.script_mix_figure(m),
        nb.duplicates_figure(nb.duplicate_summary(m, comments["text"])),
    ]
    for figure, explanation in builders:
        assert explanation.strip()
        assert nb.ascii_safe(explanation) == explanation
        plt.close(figure)
    assert "no lang column" in builders[0][1]
    assert builders[3][1].startswith("No empty, exact-duplicate or near-duplicate")


def test_resolve_path_and_ascii_safe(nb, tmp_path):
    assert nb.resolve_path("data/x.csv", tmp_path) == tmp_path / "data" / "x.csv"
    assert nb.resolve_path(str(tmp_path / "y.csv"), Path("/elsewhere")) == tmp_path / "y.csv"
    assert nb.ascii_safe("hi → है") == "hi \\u2192 \\u0939\\u0948"

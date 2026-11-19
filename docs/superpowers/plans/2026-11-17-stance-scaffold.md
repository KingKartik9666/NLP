# Indic Stance Scaffold (data-independent layer) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the parts of the Hindi/Bengali stance system that need no data and no fitting: config, label scheme, text normalization, metrics, submission writer.

**Architecture:** A flat `src/stance/` package of small pure modules with typed functions, configured by `configs/default.yaml`. Nothing here fits or trains anything, so it does not touch the ml-pipeline gates. Views, heads, fusion and training are Phase 2 and start only after Gate B.

**Tech Stack:** Python 3.11 (`k:\NLP\.venv`), pandas, scikit-learn (metrics only), pyyaml, pytest.

**Spec:** [CLAUDE.md](../../../CLAUDE.md)

## Global Constraints

- Dependencies: runtime `torch, transformers, scikit-learn, pandas, pyyaml`; dev `pytest, matplotlib, marimo`. Nothing else.
- Labels are exactly `FAVOUR`, `AGAINST`, `NONE`; the scheme lives in config, never hard-coded in logic.
- Primary metric Macro-F1; also balanced accuracy (= macro recall), accuracy, per-class P/R/F1, confusion matrix, per-language slices.
- No `.fit(`, `Trainer(`, or optimizer code in this plan (hook-blocked before Gate A/B).
- No metric or score value is written into code or docs unless it came from a logged run. Test fixtures are synthetic and marked `SYNTHETIC`.
- Run tests with `k:\NLP\.venv\Scripts\python.exe -m pytest`.

## Review Focus

- Empty, whitespace-only, or NaN `text` in `normalize` and `load_comments`: return `""` / reject with a clear error, never crash on `None`.
- Label variants (`"Favour "`, `"favor"`, lowercase) in the loader: map via config aliases or fail loudly listing the unknown value.
- Zero-width non-joiner and virama sequences in Bengali/Devanagari must survive normalization (conjuncts must not be broken).
- `evaluate` when `y_true` lacks a class or a language slice has one class: finite numbers with `zero_division=0`, no exception.
- CSV with UTF-8 BOM (Excel export) reads correctly; submission writes UTF-8 without BOM and preserves ID order.
- Romanized Hindi/Bengali is `latin` script: `detect_script` must not claim a language, only a script.

---

### Task 1: Project skeleton and config

**Files:**
- Create: `pyproject.toml`, `configs/default.yaml`, `src/stance/__init__.py`, `src/stance/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Config` (frozen dataclass: `labels: tuple[str, ...]`, `label_aliases: dict[str, str]`, `columns: dict[str, str]`, `max_len: int`, `seed: int`); `load_config(path: Path) -> Config`.

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`: `test_load_default_config` asserts `cfg.labels == ("FAVOUR","AGAINST","NONE")`, `cfg.max_len == 128`, `cfg.seed == 42`; `test_missing_key_raises` writes a yaml without `labels` and asserts `pytest.raises(KeyError)`; `test_config_is_frozen` asserts assignment raises `FrozenInstanceError`.
- [ ] **Step 2: Run** `pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Create** `pyproject.toml` (package `stance` under `src/`, pytest `pythonpath = ["src"]`), `configs/default.yaml` (labels, `label_aliases` `{"FAVOR": "FAVOUR", "NEUTRAL": "NONE"}`, `columns` `{id: id, text: text, label: label, lang: lang}`, `max_len: 128`, `seed: 42`), and `load_config` using `yaml.safe_load`, raising `KeyError` naming the missing key.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: project skeleton and typed config`.

### Task 2: Label scheme (two-stage mapping)

**Files:**
- Create: `src/stance/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `Config` from Task 1.
- Produces: `canonical(label: str, cfg: Config) -> str` (strip, upper, apply aliases, else `ValueError` listing allowed labels); `to_stage1(label: str) -> int` (1 if has stance, 0 if `NONE`); `to_stage2(label: str) -> int | None` (1 `FAVOUR`, 0 `AGAINST`, `None` for `NONE`); `decode(has_stance: bool, favours: bool) -> str`.

- [ ] **Step 1: Write failing tests:** `canonical(" favour ", cfg) == "FAVOUR"`; `canonical("Favor", cfg) == "FAVOUR"`; `canonical("maybe", cfg)` raises `ValueError` whose message contains `"FAVOUR"`; `to_stage1("NONE") == 0`, `to_stage1("AGAINST") == 1`; `to_stage2("NONE") is None`, `to_stage2("FAVOUR") == 1`; `decode(False, True) == "NONE"`, `decode(True, False) == "AGAINST"`.
- [ ] **Step 2: Run** the file. Expected: FAIL.
- [ ] **Step 3: Implement** the four functions in `src/stance/labels.py`; stage logic derived from the three label names only.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: label scheme and two-stage mapping`.

### Task 3: Text normalization

**Files:**
- Create: `src/stance/normalize.py`
- Test: `tests/test_normalize.py`

**Interfaces:**
- Produces: `detect_script(text: str) -> str` returning one of `"devanagari" | "bengali" | "latin" | "mixed" | "other" | "empty"`; `normalize(text: str | None) -> str`.

- [ ] **Step 1: Write failing tests** (all marked `SYNTHETIC`): `normalize(None) == ""`; `normalize("  hi   there ") == "hi there"`; URLs become `<url>` (`"see https://x.co/a ok"` -> `"see <url> ok"`); `@user` becomes `<user>`; `#ClimateChange` becomes `ClimateChange`; elongation `"sooooo bad"` -> `"soo bad"`; NFC applied (`"e\u0301"` -> `"\u00e9"`); a Bengali string containing ZWNJ (`"\u09b0\u200c\u09b8"`) is unchanged; a Devanagari conjunct (`"\u0915\u094d\u0937"`) is unchanged; `detect_script("नमस्ते")=="devanagari"`, `detect_script("নমস্কার")=="bengali"`, `detect_script("namaste")=="latin"`, `detect_script("नमस्ते hello")=="mixed"`, `detect_script("   ")=="empty"`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with `unicodedata.normalize("NFC")` and regexes; script detection by Unicode block ranges (Devanagari U+0900-097F, Bengali U+0980-09FF, Latin letters). Squash only runs of 3+ identical letters to 2. Do not strip ZWJ/ZWNJ or virama.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: normalization and script detection`.

### Task 4: Data loader

**Files:**
- Create: `src/stance/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `Config`, `canonical` (Task 2), `normalize`, `detect_script` (Task 3).
- Produces: `load_comments(path: Path, cfg: Config, labelled: bool = True) -> pd.DataFrame` with columns `id, text, label, script` (`label` absent when `labelled=False`).

- [ ] **Step 1: Write failing tests** using `tmp_path` CSVs (SYNTHETIC): a normal file loads with canonical labels; a UTF-8-BOM file (`encoding="utf-8-sig"`) loads with correct column names; an unknown label raises `ValueError`; duplicate `id` raises `ValueError`; empty `text` rows are kept with `text == ""` and logged count returned via `df.attrs["n_empty"]`; `labelled=False` works with no label column.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `load_comments` reading with `encoding="utf-8-sig"`, renaming via `cfg.columns`, applying `canonical`, `normalize`, `detect_script`. The real file's column names are unconfirmed until Step 1 of the pipeline, which is why they come from config.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: schema-validated comment loader`.

### Task 5: Metrics

**Files:**
- Create: `src/stance/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `evaluate(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str], langs: Sequence[str] | None = None) -> dict` with keys `macro_f1, balanced_accuracy, accuracy, per_class (dict label -> precision, recall, f1, support), confusion (list[list[int]]), per_language (dict lang -> same top-level metrics)`.

- [ ] **Step 1: Write failing tests** with hand-computed SYNTHETIC cases: perfect predictions give `macro_f1 == 1.0` and `balanced_accuracy == 1.0`; all-wrong gives `0.0`; `y_true` missing a class does not raise and returns finite values; `langs=["hi","hi","bn","bn"]` yields `per_language` keys `{"hi","bn"}`; a single-class language slice does not raise; confusion matrix rows follow `labels` order.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with `sklearn.metrics` (`f1_score(average="macro", labels=labels, zero_division=0)`, `balanced_accuracy_score` computed as macro recall over `labels` so it matches CLAUDE.md, `confusion_matrix(labels=labels)`).
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat: metrics with per-class and per-language slices`.

### Task 6: Submission writer

**Files:**
- Create: `src/stance/submission.py`
- Test: `tests/test_submission.py`

**Interfaces:**
- Consumes: `Config`, `canonical`.
- Produces: `write_submission(ids: Sequence[str], labels: Sequence[str], path: Path, cfg: Config) -> None` writing header `ID,Predicted Label`.

- [ ] **Step 1: Write failing tests:** output header is exactly `ID,Predicted Label`; row order equals input order; file has no BOM (first bytes are `b"ID"`); length mismatch raises `ValueError`; a label outside the scheme raises `ValueError`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** with the `csv` module, UTF-8, `newline=""`. Confirm the exact header text against the course brief before submission; it is taken from slide 9 of the deck, not the brief.
- [ ] **Step 4: Run the full suite** `pytest -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat: submission writer`.

---

## Phase 2 (blocked until Gate A and Gate B; outline only, no code written)

1. Dataset inspection + EDA notebooks (`ml_pipeline/01_eda.py`) — needs the data.
2. `views/` (TF-IDF, encoder), `heads.py`, `fusion.py`, `train.py` — one agent writes `Protocol` interfaces first; others implement against them; reviewer last.
3. Baselines (majority, TF-IDF + linear SVM), then the improvement loop in CLAUDE.md.

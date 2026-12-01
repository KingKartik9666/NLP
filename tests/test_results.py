"""stance.results (results.md + paper tables). Every record and prediction here is SYNTHETIC."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from stance.config import load_config
from stance.metrics import evaluate
from stance.report import aggregate
from stance.results import (
    Collected,
    collect,
    excluded_run_id,
    exclusion_of,
    fmt,
    is_excluded,
    load_excluded_run_ids,
    load_results_settings,
    method_of,
    on_main_dev,
    parse_excluded_run_ids,
    stat,
    tex_escape,
    train_of,
    weighted_f1,
    write_results,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]
GOLD = ["FAVOUR", "AGAINST", "NONE", "FAVOUR", "AGAINST", "NONE"]  # SYNTHETIC 6-row dev
LANGS = ["en", "en", "hi", "hi", "bn", "bn"]
FILES = {"dev.csv": "a" * 64, "dev_hi.csv": "b" * 64, "dev_bn.csv": "c" * 64}
FP = "f" * 64


@pytest.fixture
def cfg():
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture
def settings(tmp_path: Path):
    """Shipped settings pointed at tmp_path, with a SYNTHETIC 6-row main dev and slice gold file."""
    base = load_results_settings(ROOT / "configs" / "results.yaml")
    sl = tmp_path / "data" / "dev_toyslice.csv"
    sl.parent.mkdir(parents=True)
    pd.DataFrame({"id": ["t0", "t1", "t2"], "text": ["x", "y", "z"], "label": ["FAVOUR", "NONE", "AGAINST"],
                  "lang": "bn"}).to_csv(sl, index=False)
    return replace(base, runs_log="runs.jsonl", out_md="out/results.md", figure="out/fig.png",
                   paper_dir="out/paper", main_dev_n_rows=6, main_dev_fingerprint=FP, main_dev_files=dict(FILES),
                   slices={"toyslice": "data/dev_toyslice.csv"}, slice_display={"toyslice": "Toy slice"})


def _pred(n_wrong: int) -> list[str]:
    pred = list(GOLD)
    for i in range(n_wrong):
        pred[i] = "NONE" if GOLD[i] != "NONE" else "FAVOUR"
    return pred


def _rec(run_id: str, *, config_id: str, seed: int, n_wrong: int, kind: str | None = "llm-qlora",
         model: str = "toy-model", n_rows: int = 6, langs=LANGS, files=FILES, fp=FP, slice_f1: float | None = None,
         config: dict | None = None, stage: str | None = None, timestamp: str = "2026-11-30T00:00:00+00:00") -> dict:
    """SYNTHETIC runlog record shaped like the real ones."""
    metrics = evaluate(GOLD[:n_rows], _pred(n_wrong)[:n_rows], LABELS, langs=list(langs)[:n_rows])
    rec = {"run_id": run_id, "timestamp": timestamp, "model": model, "name": f"{config_id} | toy", "seed": seed,
           "config_id": config_id, "config": {"name": config_id, "peft_method": "lora", **(config or {})},
           "train": {"n_rows": 12, "langs": {"en": 4, "hi": 4, "bn": 4}},
           "dev": {"files": files, "n_rows": n_rows, "langs": {g: 2 for g in set(list(langs)[:n_rows])},
                   "fingerprint": fp, "metrics": metrics}}
    if kind:
        rec["kind"] = kind
    if stage:
        rec["record_stage"] = stage
    if slice_f1 is not None:
        rec["dev_slices"] = {"toyslice": {"metrics": {"macro_f1": slice_f1}}}
    return rec


def _calibrated(parent: dict, method: str, cal_f1: float) -> dict:
    """SYNTHETIC kind='calibrated' record for `parent`."""
    rec = _rec(f"{parent['run_id']}__cal-{method}", config_id=f"cal{method}", seed=parent["seed"], n_wrong=0,
               kind="calibrated", model=parent["model"], config={"bias_reference": "FAVOUR"})
    rec["dev"]["metrics"]["macro_f1"] = cal_f1
    rec.update(parent_run_id=parent["run_id"], method=method,
               uncalibrated={"dev": parent["dev"]["metrics"]},
               calibration_scores={"dev": {"uncalibrated": {"nll": 1.0, "ece": 0.2},
                                           "crossfit": {"nll": 0.8, "ece": 0.1}}},
               fitted_params={"temperature": 1.5,
                              "bias": {"FAVOUR": 0.0, "AGAINST": -0.5 if "bias" in method else 0.0, "NONE": 0.0}},
               dev_slices={"toyslice": {"metrics": {"macro_f1": 0.4}, "uncalibrated_metrics": {"macro_f1": 0.5}}},
               calib_dir=f"K:\\NLP\\runs\\calibrated\\{parent['run_id']}")
    return rec


def _records() -> list[dict]:
    a1 = _rec("qa_s42", config_id="cfgA", seed=42, n_wrong=1, slice_f1=0.30)
    a2 = _rec("qa_s43", config_id="cfgA", seed=43, n_wrong=2, slice_f1=0.40)
    b_sel = _rec("qb_s42", config_id="cfgB", seed=42, n_wrong=0, stage="selection")
    b_fin = _rec("qb_s42", config_id="cfgB", seed=42, n_wrong=0, stage="final", slice_f1=0.25)
    maj = _rec("maj", config_id="cfgM", seed=42, n_wrong=4, kind=None, model="majority", files=FILES, fp=None)
    smoke = _rec("smk", config_id="cfgA", seed=44, n_wrong=6, config={"limit": 60})
    other = _rec("en_only", config_id="cfgE", seed=42, n_wrong=1, n_rows=2, files={"dev.csv": "a" * 64}, fp=None)
    rescore = {"run_id": "rs", "kind": "rescore", "parent_run_id": "qb_s42"}
    return [a1, a2, b_sel, b_fin, maj, smoke, other, rescore,
            _calibrated(b_fin, "temperature", b_fin["dev"]["metrics"]["macro_f1"]),
            _calibrated(b_fin, "temperature+bias", 0.9)]


# ------------------------------------------------------------------------------- helpers

def test_stat_and_fmt_mark_single_seed_and_partial_slices() -> None:
    assert math.isnan(stat([0.5]).sd) and stat([None, float("nan")]).n == 0
    assert fmt(stat([0.75912]), 4, mark_single=True) == "0.7591 (n=1)"
    assert fmt(stat([0.7, 0.8]), 3) == "0.750 +- 0.071"
    assert fmt(stat([0.3]), 3, n_total=3) == "0.300 (1/3)"
    assert fmt(stat([]), 3) == "-"


def test_weighted_f1_recomputed_equals_logged() -> None:
    m = evaluate(GOLD, _pred(3), LABELS)
    logged = m["weighted_f1"]
    del m["weighted_f1"]
    assert weighted_f1(m) == pytest.approx(logged, abs=1e-12)


def test_main_dev_and_smoke_filters(settings) -> None:
    assert on_main_dev(_rec("x", config_id="c", seed=1, n_wrong=0), settings)
    assert not on_main_dev(_rec("x", config_id="c", seed=1, n_wrong=0, fp="0" * 64), settings)
    assert not on_main_dev(_rec("x", config_id="c", seed=1, n_wrong=0, files={**FILES, "dev.csv": "0" * 64}), settings)
    assert not on_main_dev(_rec("x", config_id="c", seed=1, n_wrong=0, n_rows=2), settings)
    assert is_excluded(_rec("x", config_id="c", seed=1, n_wrong=0, config={"limit": 5}), settings)
    smoke_dir = {**_rec("x", config_id="c", seed=1, n_wrong=0), "run_dir": "K:\\NLP\\runs\\smoke\\x"}
    assert is_excluded(smoke_dir, settings)
    assert not is_excluded({**smoke_dir, "run_dir": "K:\\NLP\\runs\\x"}, settings)


def test_tex_escape() -> None:
    assert tex_escape("dhoroni_bn 50% & #1") == r"dhoroni\_bn 50\% \& \#1"
    assert tex_escape("(6699 -> 8586) <x>") == r"(6699 -\textgreater{} 8586) \textless{}x\textgreater{}"


def test_imbalance_ablations_are_labelled_apart_from_their_twin() -> None:
    """Rounds B1/B2 share model, langs and train files with L1: the Method and Train columns must tell them apart."""
    base = _rec("l1", config_id="c1", seed=42, n_wrong=0, config={"class_weighted": False, "oversample": False})
    base["train"] = {"n_rows": 12, "langs": {"en": 4, "hi": 4, "bn": 4},
                     "label_counts_trained": {"FAVOUR": 5, "AGAINST": 2, "NONE": 5}}
    cw = {**base, "config": {**base["config"], "class_weighted": True}}
    over = {**base, "config": {**base["config"], "oversample": True},
            "train": {**base["train"], "label_counts_trained": {"FAVOUR": 6, "AGAINST": 6, "NONE": 6}}}
    plus = {**base, "config": {**base["config"], "optimizer": "loraplus"}}
    assert (method_of(base, LABELS), train_of(base)) == ("QLoRA LoRA", "en+hi+bn (12)")
    assert (method_of(cw, LABELS), train_of(cw)) == ("QLoRA LoRA, class-weighted CE", "en+hi+bn (12)")
    assert (method_of(over, LABELS), train_of(over)) == ("QLoRA LoRA", "en+hi+bn oversampled (12 -> 18)")
    assert method_of(plus, LABELS) == "QLoRA LoRA+"
    no_counts = {**over, "train": {"n_rows": 12, "langs": {"en": 4, "hi": 4, "bn": 4}}}
    assert train_of(no_counts) == "en+hi+bn oversampled (12)"  # trained row count not logged: unique rows only


# ------------------------------------------------------------------------------- collect

def test_collect_groups_dedups_and_splits(settings, cfg, tmp_path: Path) -> None:
    c: Collected = collect(_records(), settings, cfg, tmp_path)
    assert c.counts["smoke_excluded"] == 1 and c.counts["duplicates_ignored"] == 1 and c.counts["unusable"] == 1
    assert c.skipped_kinds == {"rescore": 1}
    main = {r.config_id: r for r in c.main}
    assert set(main) == {"cfgA", "cfgB", "cfgM"} and [r.config_id for r in c.other] == ["cfgE"]
    a = main["cfgA"]
    f1s = [evaluate(GOLD, _pred(w), LABELS)["macro_f1"] for w in (1, 2)]
    assert a.seeds == (42, 43) and a.metrics["macro_f1"].mean == pytest.approx(sum(f1s) / 2)
    assert a.metrics["macro_f1"].sd == pytest.approx(abs(f1s[0] - f1s[1]) / math.sqrt(2))
    assert a.slices["toyslice"].mean == pytest.approx(0.35)
    b = main["cfgB"]  # the 'final' line (with its slice) replaced the 'selection' line
    assert b.seeds == (42,) and b.slices["toyslice"].mean == pytest.approx(0.25)
    assert [r.family for r in c.main][0] == "majority"  # baselines first (family_order)
    assert main["cfgM"].method == "-" and a.method == "QLoRA LoRA"


def test_calibrated_rows(settings, cfg, tmp_path: Path) -> None:
    c = collect(_records(), settings, cfg, tmp_path)
    rows = {r.method: r for r in c.calibrated}
    assert set(rows) == {"temperature", "temperature+bias"}
    tb = rows["temperature+bias"]
    assert tb.parent_name == "cfgB" and tb.raw.mean == pytest.approx(1.0) and tb.cal.mean == pytest.approx(0.9)
    assert tb.delta.mean == pytest.approx(-0.1) and set(tb.bias) == {"AGAINST", "NONE"} and tb.bias_reference == "FAVOUR"
    assert rows["temperature"].bias == {} and tb.slices["toyslice"][0].mean == pytest.approx(0.5)


def test_slice_from_saved_predictions_and_gold_check(settings, cfg, tmp_path: Path) -> None:
    rec = _rec("enc_s43", config_id="cfgK", seed=43, n_wrong=0, kind="encoder")
    run_dir = tmp_path / "runs" / "enc_s43"
    run_dir.mkdir(parents=True)
    pd.DataFrame({"id": ["t0", "t1", "t2"], "lang": "bn", "label": ["FAVOUR", "NONE", "AGAINST"],
                  "pred": ["FAVOUR", "NONE", "NONE"]}).to_csv(run_dir / "dev_toyslice_predictions.csv", index=False)
    c = collect([rec], settings, cfg, tmp_path)
    expected = evaluate(["FAVOUR", "NONE", "AGAINST"], ["FAVOUR", "NONE", "NONE"], LABELS)["macro_f1"]
    assert c.main[0].slices["toyslice"].mean == pytest.approx(expected) and c.slice_from_files == {"enc_s43"}
    bad = pd.read_csv(run_dir / "dev_toyslice_predictions.csv")
    bad.loc[0, "label"] = "AGAINST"
    bad.to_csv(run_dir / "dev_toyslice_predictions.csv", index=False)
    with pytest.raises(ValueError, match="gold labels"):
        collect([rec], settings, cfg, tmp_path)


# ------------------------------------------------------------------------------- write

def test_write_results_outputs(settings, cfg, tmp_path: Path) -> None:
    with (tmp_path / "runs.jsonl").open("w", encoding="utf-8") as fh:
        for r in _records():
            fh.write(json.dumps(r) + "\n")
    summary = write_results(settings, cfg, tmp_path)
    md = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    md.encode("ascii")
    assert "## Main table" in md and "## Calibrated variants" in md and "## Other dev scopes" in md
    assert "(n=1)" in md and "qa_s42" in md and "smk" not in md and "rescore 1" in md
    tex = (tmp_path / "out" / "paper" / "main_results.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\bottomrule" in tex and r"$^{\dagger}$" in tex and "Toy slice" in tex
    assert tex.count(r"\begin{tabular}") == 2 and "qa_s42" not in tex
    paper_md = (tmp_path / "out" / "paper" / "main_results.md").read_text(encoding="utf-8")
    assert "Table 1" in paper_md and "Table 2" in paper_md
    assert summary["main_configs"] == 3 and (tmp_path / "out" / "fig.png").exists()


# ------------------------------------------------------------------------------- exclusions

DROP, KEEP = "dup_s42_drop", "dup_s42_keep"  # SYNTHETIC run ids


def _table_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("|")]


def _dup_records() -> list[dict]:
    """SYNTHETIC: two seed-42 records of one config; the EXCLUDED one is the later (it would win the dedup)."""
    keep = _rec(KEEP, config_id="cfgD", seed=42, n_wrong=2, timestamp="2026-11-30T10:00:00+00:00", slice_f1=0.2)
    drop = _rec(DROP, config_id="cfgD", seed=42, n_wrong=0, timestamp="2026-11-30T11:00:00+00:00", slice_f1=0.9)
    other = _rec("other_s42", config_id="cfgO", seed=42, n_wrong=1)
    return [keep, drop, other, _calibrated(drop, "temperature+bias", 0.95)]


def test_excluded_run_id_never_reaches_any_table(settings, cfg, tmp_path: Path) -> None:
    s = replace(settings, exclude_run_ids={DROP: "SYNTHETIC duplicate from a second queue"})
    unfiltered = collect(_dup_records(), replace(settings, exclude_run_ids={}), cfg, tmp_path)
    assert {r.config_id: r.run_ids for r in unfiltered.main}["cfgD"] == (DROP,)  # latest-wins alone keeps DROP
    c = collect(_dup_records(), s, cfg, tmp_path)
    rows = {r.config_id: r for r in c.main}
    assert rows["cfgD"].run_ids == (KEEP,) and rows["cfgD"].slices["toyslice"].mean == pytest.approx(0.2)
    keep_f1 = evaluate(GOLD, _pred(2), LABELS)["macro_f1"]
    assert rows["cfgD"].metrics["macro_f1"].mean == pytest.approx(keep_f1)
    every_row = [*c.main, *c.other]
    assert all(DROP not in r.run_ids for r in every_row) and c.calibrated == []  # its calibrated child too
    assert all(r.get("run_id") != DROP for r in c.main_records)
    assert set(aggregate(c.main_records)["config_id"]) == {"cfgD", "cfgO"}  # the figure's input
    assert aggregate(c.main_records).set_index("config_id").loc["cfgD", "macro_f1_mean"] == pytest.approx(keep_f1)
    assert c.counts["run_id_excluded"] == 2 and c.counts["duplicates_ignored"] == 0
    assert c.excluded_run_ids == {DROP: 2}

    with (tmp_path / "runs.jsonl").open("w", encoding="utf-8") as fh:
        for r in _dup_records():
            fh.write(json.dumps(r) + "\n")
    write_results(s, cfg, tmp_path)
    md = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert not any(DROP in line for line in _table_lines(md)) and any(KEEP in line for line in _table_lines(md))
    assert f"  - {DROP} (2 record(s) in the log): SYNTHETIC duplicate from a second queue" in md
    paper = tmp_path / "out" / "paper"
    paper_md = (paper / "main_results.md").read_text(encoding="utf-8")
    tex = (paper / "main_results.tex").read_text(encoding="utf-8")
    assert DROP not in paper_md and DROP not in tex
    # the cfgD Macro-F1 cell is KEEP's value; DROP's (every row right = 1.000) appears in no Macro-F1 cell
    assert f"| {keep_f1:.3f} (n=1) |" in paper_md and "| 1.000 (n=1) |" not in paper_md
    assert f"{keep_f1:.3f}" + r"$^{\dagger}$" in tex and r"1.000$^{\dagger}$" not in tex


def test_excluded_run_ids_need_reasons_and_unknown_ids_are_reported(settings, cfg, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reason"):
        parse_excluded_run_ids({"run_ids": {"x": ""}})
    with pytest.raises(ValueError, match="map"):
        parse_excluded_run_ids({"run_ids": ["x"]})
    assert parse_excluded_run_ids({"run_ids": None}) == {}
    assert excluded_run_id({"run_id": "c", "parent_run_id": "x"}, {"x": "r"}) == "x"
    assert excluded_run_id({"run_id": "c"}, {"x": "r"}) is None
    (tmp_path / "runs.jsonl").write_text(json.dumps(_rec("qa_s42", config_id="cfgA", seed=42, n_wrong=1)) + "\n",
                                         encoding="utf-8")
    write_results(replace(settings, exclude_run_ids={"never_logged": "SYNTHETIC reason"}), cfg, tmp_path)
    md = (tmp_path / "out" / "results.md").read_text(encoding="utf-8")
    assert "  - never_logged (not in the log): SYNTHETIC reason" in md and "qa_s42" in md


def test_rescore_calibrated_and_smoke_records_never_enter_the_main_table(settings, cfg, tmp_path: Path) -> None:
    """Even when they carry full metrics on the main dev, which real rescore records do not."""
    base = _rec("base_s42", config_id="cfgP", seed=42, n_wrong=1)
    rescore = {**_rec("rs_s42", config_id="cfgR", seed=42, n_wrong=0, kind="rescore"), "parent_run_id": "base_s42"}
    smoke_dir = {**_rec("smk_dir", config_id="cfgS", seed=42, n_wrong=0), "run_dir": "K:\\NLP\\runs\\smoke\\smk_dir"}
    smoke_cal = {**_calibrated(smoke_dir, "temperature", 1.0), "calib_dir": "K:\\NLP\\runs\\smoke\\calibrated\\x"}
    cal = _calibrated(base, "temperature+bias", 0.99)
    records = [base, rescore, smoke_dir, smoke_cal, cal]
    assert [exclusion_of(r, settings) for r in records] == [None, "kind", "smoke", "smoke", None]
    c = collect(records, settings, cfg, tmp_path)
    assert [r.config_id for r in c.main] == ["cfgP"] and c.other == []
    assert [r.run_ids for r in c.calibrated] == [(cal["run_id"],)]  # calibrated: own block only
    assert {r["run_id"] for r in c.main_records} == {"base_s42"}
    assert c.counts["kind_excluded"] == 1 and c.counts["smoke_excluded"] == 2
    assert all(r.family not in ("rescore", "calibrated") for r in c.main)


# ------------------------------------------------------------------------------- shipped config

def test_shipped_config_excludes_the_duplicate_mbert_run() -> None:
    """2026-11-30 queue incident: d0eac9 is the duplicate, f54ae9 the canonical seed-42 record."""
    s = load_results_settings(ROOT / "configs" / "results.yaml")
    dup, canonical = ("mbert_en_hi_bn_synth_s42_20261130-145418_d0eac9", "mbert_en_hi_bn_synth_s42_20261130-150431_f54ae9")
    assert dup in s.exclude_run_ids and canonical in s.exclude_run_ids[dup] and canonical not in s.exclude_run_ids
    assert "rescore" in s.exclude_kinds
    assert load_excluded_run_ids(ROOT / "configs" / "results.yaml") == dict(s.exclude_run_ids)


def test_shipped_main_dev_matches_current_dev_files() -> None:
    """configs/results.yaml must describe the dev files on disk (else every row would fall out of the table)."""
    s = load_results_settings(ROOT / "configs" / "results.yaml")
    data = ROOT / "data" / "processed"
    if not (data / "dev.csv").exists():
        pytest.skip("processed dev files not present")
    for name, sha in s.main_dev_files.items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == sha, name
    assert set(s.slices) and all((ROOT / p).name.startswith("dev_") for p in s.slices.values())

"""scripts/paper_figures.py: record loading, aggregation and layout checks.

All run records, CSVs and figures below are SYNTHETIC fixtures (numbers are never results). The one
integration test at the end builds the real figures into a temporary directory from the real config.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import yaml  # noqa: E402

from stance.results import load_results_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]
LANGS = ["en", "hi", "bn"]
DEPLOYED = "qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061"


def _script():
    spec = importlib.util.spec_from_file_location("script_paper_figures", ROOT / "scripts" / "paper_figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


pf = _script()


@pytest.fixture
def settings():
    """SYNTHETIC selection dev (6 rows) and exclusions on top of the real results config."""
    real = load_results_settings(ROOT / "configs" / "results.yaml")
    return dataclasses.replace(
        real, main_dev_n_rows=6, main_dev_langs=("en", "hi", "bn"), main_dev_fingerprint="fp-syn",
        main_dev_files={"dev.csv": "h-en", "dev_hi.csv": "h-hi", "dev_bn.csv": "h-bn"},
        exclude_run_ids={"dup_run": "SYNTHETIC duplicate"}, exclude_kinds=("rescore",))


def rec(run_id: str, config: str, seed: int | None, f1: float, *, kind: str = "llm-qlora", lang_f1=None,
        recall=None, n_rows: int = 6, fingerprint: str = "fp-syn", **extra) -> dict:
    """SYNTHETIC run record scored on the synthetic selection dev."""
    lang_f1 = lang_f1 or {g: f1 for g in LANGS}
    recall = recall or {lab: f1 for lab in LABELS}
    return {"run_id": run_id, "kind": kind, "model": "toy-model", "seed": seed, "config": {"name": config},
            "dev": {"n_rows": n_rows, "langs": {g: 2 for g in LANGS}, "fingerprint": fingerprint,
                    "files": {"dev.csv": "h-en", "dev_hi.csv": "h-hi", "dev_bn.csv": "h-bn"},
                    "metrics": {"macro_f1": f1,
                                "per_language": {g: {"macro_f1": v} for g, v in lang_f1.items()},
                                "per_class": {lab: {"recall": v} for lab, v in recall.items()}}},
            **extra}


# ------------------------------------------------------------------------------------ record selection

def test_last_record_per_run_id_wins(settings):
    recs = [rec("r1", "cfgA", 42, 0.70, record_stage="selection"), rec("r1", "cfgA", 42, 0.71, record_stage="final")]
    out = pf.dev_records(recs, settings)
    assert list(out) == ["cfgA"] and len(out["cfgA"]) == 1
    assert out["cfgA"][0]["dev"]["metrics"]["macro_f1"] == 0.71


def test_derived_record_written_later_never_replaces_the_training_record(settings):
    """A calibrated or derived record appended after training (same run id) is ignored."""
    recs = [rec("r1", "cfgA", 42, 0.70),
            rec("r1", "cfgA", 42, 0.99, kind="calibrated"),
            rec("r1", "cfgA", 42, 0.98, kind="something-new", parent_run_id="r1")]
    out = pf.dev_records(recs, settings)
    assert [r["dev"]["metrics"]["macro_f1"] for r in out["cfgA"]] == [0.70]


@pytest.mark.parametrize("bad", [
    {"kind": "calibrated"},
    {"kind": "rescore"},
    {"parent_run_id": "r0"},
    {"run_id": "dup_run"},
    {"config": {"name": "cfgA", "limit": 24}},
    {"run_dir": "runs/smoke/x"},
])
def test_excluded_records_are_dropped(settings, bad):
    r = rec("r1", "cfgA", 42, 0.7)
    r.update(bad)
    assert pf.dev_records([r], settings) == {}


@pytest.mark.parametrize("change", [
    {"n_rows": 5}, {"fingerprint": "other"},
])
def test_records_off_the_selection_dev_are_dropped(settings, change):
    assert pf.dev_records([rec("r1", "cfgA", 42, 0.7, **change)], settings) == {}


def test_record_with_other_dev_files_is_dropped(settings):
    r = rec("r1", "cfgA", 42, 0.7)
    r["dev"]["files"]["dev_bn.csv"] = "other"
    assert pf.dev_records([r], settings) == {}


def test_two_run_ids_for_one_seed_raise(settings):
    with pytest.raises(ValueError, match="several run ids"):
        pf.dev_records([rec("r1", "cfgA", 42, 0.7), rec("r2", "cfgA", 42, 0.8)], settings)


def test_groups_are_sorted_by_seed(settings):
    out = pf.dev_records([rec("c", "cfgA", 44, 0.7), rec("a", "cfgA", 42, 0.7), rec("b", "cfgA", 43, 0.7)], settings)
    assert [r["seed"] for r in out["cfgA"]] == [42, 43, 44]


# ------------------------------------------------------------------------------------ aggregation

def test_result_row_mean_sd_per_language(settings):
    vals = [0.70, 0.73, 0.71]
    hi = [0.60, 0.66, 0.65]
    recs = [rec(f"r{s}", "cfgA", s, v, lang_f1={"en": v, "hi": h, "bn": v})
            for s, v, h in zip((42, 43, 44), vals, hi)]
    row = pf.result_row({"label": "A", "configs": ["cfgA"]}, "sec", pf.dev_records(recs, settings), LANGS, {})
    assert row.status == "plotted" and row.overall.n == 3 and row.seeds == (42, 43, 44)
    assert row.overall.mean == pytest.approx(np.mean(vals))
    assert row.overall.sd == pytest.approx(np.std(vals, ddof=1))
    assert row.per_lang["hi"].mean == pytest.approx(np.mean(hi))
    assert row.per_lang["hi"].sd == pytest.approx(np.std(hi, ddof=1))


def test_single_seed_has_no_sd(settings):
    row = pf.result_row({"label": "A", "configs": ["cfgA"]}, "s", pf.dev_records([rec("r", "cfgA", 42, 0.7)], settings),
                        LANGS, {})
    assert row.overall.n == 1 and math.isnan(row.overall.sd)
    assert pf.value_text(row, 3) == "0.700  (n = 1)"


def test_best_mean_pick_and_display_name(settings):
    by = pf.dev_records([rec("a", "enc_a", 42, 0.60), rec("b", "enc_b", 42, 0.65)], settings)
    row = pf.result_row({"label": "{model} enc", "configs": ["enc_a", "enc_b"], "pick": "best_mean"}, "s", by, LANGS,
                        {"toy-model": "Toy"})
    assert row.config == "enc_b" and row.label == "Toy enc" and row.overall.mean == pytest.approx(0.65)


def test_several_configs_need_pick(settings):
    by = pf.dev_records([rec("a", "enc_a", 42, 0.60), rec("b", "enc_b", 42, 0.65)], settings)
    with pytest.raises(ValueError, match="pick"):
        pf.result_row({"label": "x", "configs": ["enc_a", "enc_b"]}, "s", by, LANGS, {})


def test_missing_config_raises_unless_pending(settings):
    by = pf.dev_records([rec("a", "cfgA", 42, 0.6)], settings)
    with pytest.raises(ValueError, match="no plottable records"):
        pf.result_row({"label": "x", "configs": ["missing"]}, "s", by, LANGS, {})
    row = pf.result_row({"label": "x", "configs": ["missing"], "when_missing": "pending"}, "s", by, LANGS, {})
    assert row.status == "pending" and row.overall is None and pf.value_text(row, 3) == "pending"


def test_pending_row_is_plotted_once_logged(settings):
    by = pf.dev_records([rec("a", "cfgA", 42, 0.6)], settings)
    row = pf.result_row({"label": "x", "configs": ["cfgA"], "when_missing": "pending"}, "s", by, LANGS, {})
    assert row.status == "plotted"


def test_non_finite_metric_raises(settings):
    by = pf.dev_records([rec("a", "cfgA", 42, float("nan"))], settings)
    with pytest.raises(ValueError, match="finite"):
        pf.result_row({"label": "x", "configs": ["cfgA"]}, "s", by, LANGS, {})


def test_reference_threshold_uses_the_larger_margin(settings):
    by = pf.dev_records([rec(f"r{s}", "L1", s, v) for s, v in zip((42, 43, 44), (0.71, 0.72, 0.73))], settings)
    margin = pf.acceptance_margin({"acceptance": {"min_gain_seed_noise": 0.014, "min_gain_abs": 0.01}})
    ref = pf.reference_of("L1", by, margin)
    assert margin == 0.014 and ref.threshold == pytest.approx(0.72 + 0.014)
    assert pf.acceptance_margin({"acceptance": {"min_gain_seed_noise": 0.005, "min_gain_abs": 0.01}}) == 0.01


def test_reference_needs_two_seeds(settings):
    with pytest.raises(ValueError, match=">= 2 seeds"):
        pf.reference_of("L1", pf.dev_records([rec("a", "L1", 42, 0.7)], settings), 0.014)


def test_off_scale_whole_row_only(settings):
    by = pf.dev_records([rec("a", "maj", 42, 0.16), rec("b", "part", 42, 0.6, lang_f1={"en": 0.6, "hi": 0.3, "bn": 0.6})],
                        settings)
    maj = pf.result_row({"label": "m", "configs": ["maj"]}, "s", by, LANGS, {})
    part = pf.result_row({"label": "p", "configs": ["part"]}, "s", by, LANGS, {})
    assert pf.off_scale(maj, 0.4, 0.9) is True
    with pytest.raises(ValueError, match="partly outside"):
        pf.off_scale(part, 0.4, 0.9)


def test_recall_row_seed_and_mean(settings):
    recs = [rec(f"r{s}", "L1", s, 0.7, recall={"FAVOUR": f, "AGAINST": a, "NONE": 0.8})
            for s, f, a in zip((42, 43, 44), (0.70, 0.74, 0.75), (0.60, 0.70, 0.80))]
    by = pf.dev_records(recs, settings)
    one = pf.recall_row({"label": "s42", "config": "L1", "seed": 42}, by, LABELS)
    mean = pf.recall_row({"label": "mean", "config": "L1", "reference": True}, by, LABELS)
    assert one.recall["AGAINST"].mean == pytest.approx(0.60) and one.recall["AGAINST"].n == 1
    assert mean.recall["AGAINST"].mean == pytest.approx(0.70)
    assert mean.recall["AGAINST"].sd == pytest.approx(np.std([0.6, 0.7, 0.8], ddof=1))
    assert pf.recall_reference([one, mean]) is mean
    with pytest.raises(ValueError, match="records for seed"):
        pf.recall_row({"label": "x", "config": "L1", "seed": 7}, by, LABELS)
    with pytest.raises(ValueError, match="reference"):
        pf.recall_reference([one])


def test_single_seed_note(settings):
    by = pf.dev_records([rec("a", "A", 42, 0.7), rec("b", "B", 42, 0.6), rec("c", "C", 43, 0.6)], settings)
    rows = {c: pf.result_row({"label": c, "configs": [c]}, "s", by, LANGS, {}) for c in "ABC"}
    assert pf.single_seed_note([rows["A"], rows["B"]]) == " (n = 1: seed 42)"
    assert pf.single_seed_note(list(rows.values())) == ""


# ------------------------------------------------------------------------------------ files

def _csv(path: Path, labels: list[str], lang: str | None = None) -> Path:
    df = pd.DataFrame({"id": [f"syn:{i}" for i in range(len(labels))], "text": [f"toy {i}" for i in range(len(labels))],
                       "label": labels})
    if lang:
        df["lang"] = lang
    df.to_csv(path, index=False)
    return path


def test_label_counts_sums_files(tmp_path, cfg):
    a = _csv(tmp_path / "a.csv", ["FAVOUR", "FAVOUR", "NONE"])
    b = _csv(tmp_path / "b.csv", ["AGAINST", "NONE"], lang="hi")
    per_file, counts = pf.label_counts([a, b], cfg)
    assert per_file == (3, 2) and counts == {"FAVOUR": 2, "AGAINST": 1, "NONE": 2}
    assert pf.split_text(per_file) == "n = 5 (3 + 2)" and pf.split_text((2233,)) == "n = 2,233"


@pytest.mark.parametrize("name", ["test_inputs.csv", "holdout.csv", "aisome2026_test/x.csv"])
def test_label_counts_refuses_test_and_holdout(tmp_path, cfg, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _csv(path, ["FAVOUR"])
    with pytest.raises(PermissionError):
        pf.label_counts([path], cfg)


def test_hidden_counts_reads_only_row_counts(tmp_path):
    p = tmp_path / "stats.json"
    p.write_text(json.dumps({"test_rows": {"hi": 5, "bn": 7}}), encoding="utf-8")
    assert pf.hidden_counts(p, "test_rows") == {"hi": 5, "bn": 7}
    p.write_text(json.dumps({"test_rows": 12}), encoding="utf-8")
    with pytest.raises(ValueError):
        pf.hidden_counts(p, "test_rows")


def test_join_predictions_and_row_normalised():
    gold = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": ["FAVOUR", "FAVOUR", "AGAINST", "NONE"],
                         "lang": ["en"] * 4})
    pred = gold.assign(pred=["FAVOUR", "NONE", "AGAINST", "NONE"]).iloc[::-1]
    merged = pf.join_predictions(pred, gold)
    counts, shares = pf.row_normalised(merged["label"], merged["pred"], LABELS)
    assert counts.tolist() == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
    assert shares[0].tolist() == [0.5, 0.0, 0.5]
    with pytest.raises(ValueError, match="ids differ"):
        pf.join_predictions(pred.iloc[1:], gold)
    with pytest.raises(ValueError, match="gold labels"):
        pf.join_predictions(pred.assign(label="NONE"), gold)


def test_check_logged_detects_a_stale_record():
    gold = pd.DataFrame({"id": list("abcdefghi"), "lang": [g for g in LANGS for _ in LABELS], "label": LABELS * 3})
    merged = gold.assign(pred=list(gold["label"][:3]) + ["FAVOUR", "FAVOUR", "NONE"] + list(gold["label"][6:]))
    panels = pf.confusion_panels(merged, LABELS, ["en", "hi", "bn"])
    good = {"dev": {"metrics": {"macro_f1": panels[0].macro_f1,
                                "per_language": {p.key: {"macro_f1": p.macro_f1} for p in panels[1:]}}}}
    pf.check_logged(panels, good, 1e-9)
    good["dev"]["metrics"]["per_language"]["hi"]["macro_f1"] -= 0.01
    with pytest.raises(ValueError, match="hi: recomputed"):
        pf.check_logged(panels, good, 1e-9)


def test_method_box_bodies_are_line_lists():
    """Regression: a multi-line YAML double-quoted string folds into one line and overflows its box."""
    raw = yaml.safe_load((ROOT / "configs" / "paper_figures.yaml").read_text(encoding="utf-8"))
    for box in raw["method"]["boxes"]:
        assert isinstance(box.get("body", []), list), box["id"]
    with pytest.raises(ValueError, match="list of lines"):
        pf.body_lines({"id": "x", "body": "one\ntwo"})


def test_serving_caption_names_existing_deploy_files():
    """Regression: the method caption once named the old front-end host after the diagram had switched.

    Both now come from configs/paper_figures.yaml; every repo path the caption cites must exist."""
    sec = yaml.safe_load((ROOT / "configs" / "paper_figures.yaml").read_text(encoding="utf-8"))["method"]
    paths = [tok.strip(" ,;()") for tok in sec["serving_caption"].split() if "/" in tok]
    assert paths, "serving_caption should cite the deploy files it describes"
    for rel in paths:
        assert (ROOT / rel).is_file(), rel


# ------------------------------------------------------------------------------------ layout checks

def test_layout_checks_find_clipped_overlapping_and_small_text(tmp_path):
    fig = plt.figure(figsize=(2, 1))
    fig.text(0.95, 0.5, "runs off the right edge", fontsize=8)
    fig.text(0.1, 0.2, "first label", fontsize=8)
    fig.text(0.12, 0.2, "second label", fontsize=8)
    fig.text(0.1, 0.8, "tiny", fontsize=6)
    problems = pf.layout_problems(fig, 8)
    assert any("outside the canvas" in p for p in problems)
    assert any("overlap" in p and "first label" in p for p in problems)
    assert any("font below" in p and "tiny" in p for p in problems)
    with pytest.raises(ValueError):
        pf.save(fig, tmp_path, "fig_bad", ["png"], 100, 8)
    assert not (tmp_path / "fig_bad.png").exists()


def test_rotated_neighbours_are_not_flagged_but_crossing_texts_are():
    fig = plt.figure(figsize=(3, 2))
    fig.text(0.2, 0.5, "AGAINST", rotation=30, fontsize=8)
    fig.text(0.5, 0.5, "AGAINST", rotation=30, fontsize=8)
    assert pf.layout_problems(fig, 8) == []
    fig.text(0.25, 0.52, "CROSSING", rotation=-30, fontsize=8)
    assert any("CROSSING" in p for p in pf.layout_problems(fig, 8))
    plt.close(fig)


def test_polygons_overlap():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    assert pf.polygons_overlap(sq, sq + 5)
    assert not pf.polygons_overlap(sq, sq + 10.2)
    diamond = np.array([[15, 5], [20, 0], [25, 5], [20, 10]], dtype=float)
    assert not pf.polygons_overlap(sq, diamond)


# ------------------------------------------------------------------------------------ integration (real data)

@pytest.mark.skipif(not (ROOT / "runs" / DEPLOYED / "dev_predictions.csv").exists(),
                    reason="needs the deployed run's saved dev predictions")
def test_real_config_builds_every_figure(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "paper_figures.yaml").read_text(encoding="utf-8"))
    raw["out_dir"] = str(tmp_path)
    raw["captions_file"] = str(tmp_path / "captions.md")
    config = tmp_path / "paper_figures.yaml"
    config.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    values = pf.run(config, ROOT)
    for stem in ("fig_data_balance", "fig_main_results", "fig_imbalance", "fig_confusion_8b", "fig_method"):
        for ext in ("png", "pdf"):
            assert (tmp_path / f"{stem}.{ext}").stat().st_size > 1000, stem
        assert f"**{stem}**" in (tmp_path / "captions.md").read_text(encoding="utf-8")
    method_caption = [line for line in (tmp_path / "captions.md").read_text(encoding="utf-8").splitlines()
                      if line.startswith("- **fig_method**")]
    assert len(method_caption) == 1 and raw["method"]["serving_caption"] in method_caption[0]
    rows = {r["label"]: r for r in values["fig_main_results"]["values"]["rows"]}
    assert all(r["status"] in ("plotted", "pending") for r in rows.values())
    logged = [json.loads(line) for line in (ROOT / "ml_pipeline" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    deployed = [r for r in logged if r.get("run_id") == DEPLOYED and r.get("kind") == "llm-qlora"][-1]
    assert rows["Qwen3-8B (deployed)"]["macro_f1"]["mean"] == pytest.approx(deployed["dev"]["metrics"]["macro_f1"])
    assert rows["Qwen3-8B (deployed)"]["run_ids"] == [DEPLOYED]
    excluded = set(load_results_settings(ROOT / "configs" / "results.yaml").exclude_run_ids)
    plotted_ids = {i for r in rows.values() for i in r["run_ids"]}
    assert not plotted_ids & excluded and not any("__cal" in i or "__rescore" in i for i in plotted_ids)
    conf = values["fig_confusion_8b"]["values"]["all"]
    assert conf["macro_f1"] == pytest.approx(deployed["dev"]["metrics"]["macro_f1"])
    assert conf["counts"] == deployed["dev"]["metrics"]["confusion"]

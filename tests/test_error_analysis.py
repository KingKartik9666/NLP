"""scripts/error_analysis.py (pipeline step 13) on SYNTHETIC data only.

Every frame, prediction, text and probability here is synthetic and made up for the tests;
nothing produced in this file is a result. The end-to-end test writes only into tmp_path.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("FAVOUR", "AGAINST", "NONE")


def _script():
    spec = importlib.util.spec_from_file_location("script_error_analysis", ROOT / "scripts" / "error_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


ea = _script()


def _frame(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """SYNTHETIC scored rows: (base_id, lang, gold, pred) -> the columns the analysis functions use."""
    df = pd.DataFrame(rows, columns=["base_id", "lang", "label", "pred"])
    df["id"] = [b if g == "en" else f"{b}#{g}" for b, g in zip(df["base_id"], df["lang"])]
    df["correct"] = df["label"] == df["pred"]
    for lab in LABELS:
        df[f"p_{lab}"] = np.where(df["pred"] == lab, 0.8, 0.1)
    df["max_prob"] = 0.8
    return df


# ------------------------------------------------------------------------------- pure functions

def test_allocate_minimum_then_proportional():
    alloc = ea.allocate({"A": 50, "B": 10, "C": 2}, n=12, min_per_cell=3)
    assert sum(alloc.values()) == 12
    assert alloc["C"] == 2  # never more than the cell holds
    assert alloc["A"] > alloc["B"] >= 3


def test_allocate_caps_at_total_and_rejects_small_n():
    assert ea.allocate({"A": 2, "B": 1}, n=30, min_per_cell=3) == {"A": 2, "B": 1}
    with pytest.raises(ValueError):
        ea.allocate({"A": 5, "B": 5, "C": 5}, n=4, min_per_cell=2)


def test_macro_f1_batch_matches_sklearn():
    rng = np.random.default_rng(0)  # SYNTHETIC labels
    t, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    p[p == 1] = 0  # class 1 never predicted: sklearn zero_division=0 must agree
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (t, p), 1)
    expected = f1_score(t, p, average="macro", labels=[0, 1, 2], zero_division=0)
    assert ea.macro_f1_batch(cm) == pytest.approx(expected)


def test_chrf_identical_and_disjoint():
    assert ea.chrf("same text here", "same text here", 6, 2.0) == pytest.approx(100.0)
    assert ea.chrf("aaaa", "bbbb", 6, 2.0) == 0.0
    assert 0 < ea.chrf("climate change is real", "climate change is a hoax", 6, 2.0) < 100


def test_cross_lingual_counts_translation_effects():
    df = _frame([
        ("b1", "en", "FAVOUR", "FAVOUR"), ("b1", "hi", "FAVOUR", "NONE"), ("b1", "bn", "FAVOUR", "FAVOUR"),
        ("b2", "en", "AGAINST", "NONE"), ("b2", "hi", "AGAINST", "AGAINST"), ("b2", "bn", "AGAINST", "NONE"),
        ("b3", "en", "NONE", "NONE"), ("b3", "hi", "NONE", "NONE"), ("b3", "bn", "NONE", "NONE"),
    ])
    out = ea.cross_lingual(df, LABELS, ("en", "hi", "bn"))
    assert out["n_base"] == 3
    assert out["all_agree"] == pytest.approx(1 / 3)
    assert out["pairs"]["hi"]["ref_right_lang_wrong"] == 1
    assert out["pairs"]["hi"]["ref_right_lang_wrong_ids"] == ["b1"]
    assert out["pairs"]["hi"]["ref_wrong_lang_right"] == 1
    assert out["pairs"]["bn"]["ref_right_lang_wrong"] == 0
    assert out["agree_and_wrong"] == 0.0


def test_paired_bootstrap_identical_models_is_zero():
    df = _frame([(f"b{i}", g, LABELS[i % 3], LABELS[(i + (g == "hi")) % 3])
                 for i in range(12) for g in ("en", "hi")])
    res = ea.paired_bootstrap(df, df.copy(), LABELS, n_resamples=200, seed=1, ci=0.9)
    assert res["n_base"] == 12
    assert res["observed_diff"] == 0.0
    assert res["ci_low"] == res["ci_high"] == 0.0


def test_paired_bootstrap_better_model_positive():
    gold = [(f"b{i}", "en", LABELS[i % 3]) for i in range(30)]
    good = _frame([(b, g, y, y) for b, g, y in gold])
    bad = _frame([(b, g, y, "NONE") for b, g, y in gold])
    res = ea.paired_bootstrap(good, bad, LABELS, n_resamples=300, seed=2, ci=0.95)
    assert res["observed_diff"] > 0.5
    assert res["ci_low"] > 0
    assert res["p_diff_le_0"] == 0.0


def test_seed_flips_and_threshold():
    base = [("b1", "en", "FAVOUR"), ("b2", "en", "NONE"), ("b3", "en", "AGAINST")]
    runs = {
        "s1": _frame([(b, g, y, y) for b, g, y in base]),
        "s2": _frame([(b, g, y, p) for (b, g, y), p in zip(base, ["NONE", "NONE", "AGAINST"])]),
        "s3": _frame([(b, g, y, y) for b, g, y in base]),
    }
    out = ea.seed_flips(runs, LABELS, ("en",))
    assert out["n_flip"] == 1 and out["flip_ids"] == ["b1"]
    assert out["transitions"] == {"FAVOUR / NONE": 1}
    assert out["correct_in_k_runs"]["3"] == 2 and out["correct_in_k_runs"]["2"] == 1
    assert out["single_seed_threshold"] == pytest.approx(np.sqrt(2) * out["macro_f1_sd"])


def test_row_compare_fixed_and_broken():
    old = _frame([("b1", "en", "FAVOUR", "NONE"), ("b2", "en", "NONE", "NONE"), ("b3", "en", "AGAINST", "NONE")])
    new = _frame([("b1", "en", "FAVOUR", "FAVOUR"), ("b2", "en", "NONE", "FAVOUR"), ("b3", "en", "AGAINST", "NONE")])
    out = ea.row_compare(new, old, ("en",))
    assert (out["fixed"], out["broken"], out["both_wrong"], out["net"]) == (1, 1, 1, 0)
    assert out["fixed_by_old_cell"] == {"FAVOUR->NONE": 1}
    assert out["broken_by_new_cell"] == {"NONE->FAVOUR": 1}


def test_shift_compare_recall_confusion_and_moves():
    """SYNTHETIC: `new` fixes two AGAINST->NONE rows and breaks one bn FAVOUR row into NONE."""
    ref = _frame([("a", "en", "AGAINST", "NONE"), ("a", "bn", "AGAINST", "NONE"), ("b", "en", "FAVOUR", "FAVOUR"),
                  ("b", "bn", "FAVOUR", "FAVOUR"), ("c", "en", "NONE", "NONE"), ("c", "bn", "NONE", "NONE")])
    new = ref.assign(pred=["AGAINST", "AGAINST", "FAVOUR", "NONE", "NONE", "NONE"])
    new["correct"] = new["label"] == new["pred"]
    sh = ea.shift_compare(new.iloc[::-1], ref, LABELS, ("en", "bn"))  # row order must not matter
    i = {lab: k for k, lab in enumerate(LABELS)}
    assert sh["recall"]["AGAINST"] == {"ref": 0.0, "new": 1.0, "delta": 1.0}
    assert sh["recall"]["FAVOUR"]["delta"] == pytest.approx(-0.5)
    assert sh["recall_by_lang"]["bn"]["FAVOUR"] == {"ref": 1.0, "new": 0.0, "delta": -1.0}
    assert sh["recall_by_lang"]["en"]["FAVOUR"]["delta"] == 0.0
    assert sh["confusion"]["delta"][i["FAVOUR"]][i["NONE"]] == 1
    assert sh["confusion"]["delta"][i["AGAINST"]][i["NONE"]] == -2
    assert all(sum(row) == 0 for row in sh["confusion"]["delta"])  # same gold rows on both sides
    assert sh["confusion_by_lang"]["en"]["delta"][i["FAVOUR"]][i["NONE"]] == 0
    assert sh["confusion_by_lang"]["bn"]["new"][i["FAVOUR"]][i["NONE"]] == 1
    assert sh["pred_counts"]["NONE"] == {"ref": 4, "new": 3, "delta": -1}
    assert (sh["fixed"], sh["broken"], sh["net"]) == (2, 1, 1)
    assert sh["fixed_by_gold"] == {"FAVOUR": 0, "AGAINST": 2, "NONE": 0}
    assert sh["broken_by_gold"] == {"FAVOUR": 1, "AGAINST": 0, "NONE": 0}
    assert sh["changed"] == {"AGAINST: NONE->AGAINST": 2, "FAVOUR: FAVOUR->NONE": 1}
    assert sh["macro_f1"]["delta"] == pytest.approx(sh["macro_f1"]["new"] - sh["macro_f1"]["ref"])
    with pytest.raises(ValueError, match="same rows"):
        ea.shift_compare(new.iloc[1:], ref, LABELS, ("en", "bn"))


def test_stratified_sample_covers_cells_and_avoids_repeat_bases():
    rows = [(f"b{i}", g, "FAVOUR", "NONE") for i in range(10) for g in ("en", "hi")]
    rows += [("c1", "en", "AGAINST", "FAVOUR"), ("c2", "en", "NONE", "AGAINST")]
    df = _frame(rows).assign(source="syn", en_text="t", text="t", back_translation="")
    sample = ea.stratified_error_sample(df, LABELS, n=6, min_per_cell=1, seed=0)
    assert len(sample) == 6
    assert set(sample["cell"]) == {"FAVOUR->NONE", "AGAINST->FAVOUR", "NONE->AGAINST"}
    assert not sample["base_id"].duplicated().any()
    assert {"pred_en", "pred_hi"} <= set(sample.columns)
    again = ea.stratified_error_sample(df, LABELS, n=6, min_per_cell=1, seed=0)
    assert sample["id"].tolist() == again["id"].tolist()  # deterministic for a fixed seed


def test_marker_retention_kept_vs_lost():
    df = _frame([("b1", "en", "AGAINST", "AGAINST"), ("b1", "hi", "AGAINST", "NONE"),
                 ("b2", "en", "AGAINST", "AGAINST"), ("b2", "hi", "AGAINST", "AGAINST")])
    df["en_text"] = df["base_id"].map({"b1": "climate alarmists again", "b2": "what a hoax"})
    df["back_translation"] = df["base_id"].map({"b1": "climate warners again", "b2": "what a hoax"})
    df.loc[df["lang"] == "en", "back_translation"] = ""
    out = ea.marker_retention(df, ("alarm", "hoax"), "AGAINST")
    assert out["n_rows"] == 2
    assert out["lost"]["n"] == 1 and out["lost"]["accuracy"] == 0.0 and out["lost"]["en_accuracy"] == 1.0
    assert out["kept"]["n"] == 1 and out["kept"]["accuracy"] == 1.0


def test_load_predictions_refuses_mismatch(tmp_path):
    gold = pd.DataFrame({"id": ["a", "b"], "lang": ["en", "en"], "label": ["FAVOUR", "NONE"], "base_id": ["a", "b"]})
    good = pd.DataFrame({"id": ["a", "b"], "lang": ["en", "en"], "label": ["FAVOUR", "NONE"], "pred": ["NONE", "NONE"],
                         "p_FAVOUR": [0.2, 0.1], "p_AGAINST": [0.1, 0.1], "p_NONE": [0.7, 0.8]})
    path = tmp_path / "dev_predictions.csv"
    good.to_csv(path, index=False)
    out = ea.load_predictions(path, gold, LABELS)
    assert out["correct"].tolist() == [False, True] and out["truncated"].isna().all()
    good.assign(label=["NONE", "NONE"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="disagree"):
        ea.load_predictions(path, gold, LABELS)
    good.iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="ids do not match"):
        ea.load_predictions(path, gold, LABELS)


def test_refuses_holdout_and_test_paths(tmp_path):
    gold = pd.DataFrame({"id": ["a"], "lang": ["en"], "label": ["NONE"], "base_id": ["a"]})
    for name in ("holdout_predictions.csv", "test_predictions.csv"):
        with pytest.raises(PermissionError):
            ea.load_predictions(tmp_path / name, gold, LABELS)
    with pytest.raises(PermissionError):
        ea.load_predictions(tmp_path / "aisome2026_test" / "dev_predictions.csv", gold, LABELS)


# ------------------------------------------------------------------------------- end to end

def _write_project(root: Path) -> Path:
    """A SYNTHETIC mini project: dev en/hi/bn + back-translations, Dhoroni slice + raw table, 3 runs, config."""
    data = root / "data"
    data.mkdir()
    rng = np.random.default_rng(7)
    n = 18
    base = pd.DataFrame({"id": [f"syn:{i}" for i in range(n)],
                         "text": [f"synthetic sentence number {i} " + ("alarmists" if i % 3 == 1 else "words") * (1 + i % 4)
                                  for i in range(n)],
                         "label": [LABELS[i % 3] for i in range(n)],
                         "source": ["gwsd" if i % 2 else "semeval2016" for i in range(n)],
                         "group": [f"g{i}" for i in range(n)]})
    base.to_csv(data / "dev.csv", index=False)
    for lang in ("hi", "bn"):
        tr = base.assign(id=base["id"] + f"#{lang}", lang=lang, text=f"{lang} synthetic " + base["id"])
        tr.to_csv(data / f"dev_{lang}.csv", index=False)
        tr.assign(text=base["text"].str.replace("alarmists", "warners")).to_csv(data / f"dev_{lang}_en.csv", index=False)
    dh = pd.DataFrame({"id": [f"dhoroni:{i}" for i in range(12)], "text": ["synthetic article " * (2 + 5 * i) for i in range(12)],
                       "label": [LABELS[i % 3] for i in range(12)], "lang": "bn"})
    dh.to_csv(data / "dev_dhoroni_bn.csv", index=False)
    raw = pd.DataFrame({"File": [f"ID-{i}.txt" for i in range(12)], "Title": [f"synthetic title {i}" for i in range(12)],
                        "Target": "N/A", "Authority Involvement": "N/A", "Location": "Nowhere"})
    raw.to_csv(data / "dhoroni_table.csv", index=False)

    gold = pd.concat([base.assign(lang="en"), *[base.assign(id=base["id"] + f"#{g}", lang=g) for g in ("hi", "bn")]])
    for k, name in enumerate(("m1", "m2", "m3")):
        run = root / "runs" / name
        run.mkdir(parents=True)
        for frame, file in ((gold, "dev_predictions.csv"), (dh, "dev_dhoroni_bn_predictions.csv")):
            p = rng.dirichlet(np.ones(3), size=len(frame))
            flip = rng.random(len(frame)) < 0.6 - 0.15 * k
            pred = np.where(flip, np.array(LABELS)[p.argmax(1)], frame["label"])
            out = pd.DataFrame({"id": frame["id"].values, "lang": frame["lang"].values, "label": frame["label"].values,
                                "pred": pred, **{f"p_{lab}": p[:, i] for i, lab in enumerate(LABELS)}})
            if file.startswith("dev_dhoroni"):
                out["truncated"] = [bool(i % 2) for i in range(len(out))]
            out.to_csv(run / file, index=False)

    cfg = yaml.safe_load((ROOT / "configs" / "error_analysis.yaml").read_text(encoding="utf-8"))
    cfg.update({
        "base_config": str(ROOT / "configs" / "default.yaml"), "data_dir": str(data), "runs_dir": str(root / "runs"),
        "runs_log": str(root / "runs.jsonl"),
        "models": {"m1": "m1", "m2": "m2", "m3": "m3"}, "primary": "m1", "seed_group": ["m2", "m3"],
        "row_compare": {"new": "m1", "old": "m2"}, "line_models": ["m1", "m2"], "figure_models": ["m1", "m2"],
        "shift_pairs": [{"title": "toy shift", "new": "m3", "ref": "m2"}],
        "bootstrap": {"pairs": [["m1", "m2"]], "n_resamples": 50, "seed": 1, "ci": 0.9},
        "length_bins_words": [0, 8, 1000],
        "outputs": {"json": str(root / "out" / "ea.json"), "tables_md": str(root / "out" / "ea.md"),
                    "sample_csv": str(root / "out" / "sample.csv"), "figures_dir": str(root / "out" / "fig"),
                    "figure_prefix": "13_", "dpi": 40},
    })
    cfg["dhoroni"].update({"raw_table": str(data / "dhoroni_table.csv"), "length_bins_chars": [0, 100, 100000],
                           "title_sample_per_label": 2})
    cfg["sample"].update({"n": 8, "min_per_cell": 1, "annotations": str(root / "ann.csv")})
    path = root / "ea.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_end_to_end_writes_only_into_tmp(tmp_path):
    cfg_path = _write_project(tmp_path)
    s = ea.load_settings(cfg_path, root=tmp_path)
    a = ea.build(s)
    written = ea.write_outputs(a, figures=True)
    assert all(str(p).startswith(str(tmp_path)) for p in written)
    assert len([p for p in written if p.suffix == ".png"]) == len(ea.FIGURES)
    report = json.loads((tmp_path / "out" / "ea.json").read_text(encoding="utf-8"))
    assert set(report["metrics"]) == {"m1", "m2", "m3"}
    assert report["gold"]["n_rows"] == 54 and report["gold"]["n_base"] == 18
    assert report["provenance"]["m1"]["logged_dev_macro_f1"] is None  # no runs.jsonl in the synthetic project
    assert report["dhoroni"]["m1"]["truncation_logged"] is True
    assert report["sample_annotations"]["present"] is False
    assert len(pd.read_csv(tmp_path / "out" / "sample.csv")) == 8
    md = (tmp_path / "out" / "ea.md").read_text(encoding="utf-8")
    assert "## 14. Dhoroni" in md and "## 10b. Shifts of one run vs a reference" in md and "toy shift" in md
    (shift,) = report["shift"]
    assert (shift["title"], shift["new"], shift["ref"]) == ("toy shift", "m3", "m2")
    assert shift["macro_f1"]["new"] == pytest.approx(report["metrics"]["m3"]["macro_f1"])
    assert ea._colours(a) == dict(zip(["m1", "m2"], s.style.palette))  # figures draw figure_models only


def test_annotations_join_and_category_check(tmp_path):
    cfg_path = _write_project(tmp_path)
    s = ea.load_settings(cfg_path, root=tmp_path)
    sample_ids = ea.build(s).sample["id"].tolist()
    pd.DataFrame({"id": sample_ids[:2], "category": ["topic drift", "other"], "note": ["syn", "syn"]}).to_csv(
        tmp_path / "ann.csv", index=False)
    status = ea.build(s).report["sample_annotations"]
    assert status["present"] and status["category_counts"] == {"topic drift": 1, "other": 1}
    assert status["missing_ids"] == sorted(sample_ids[2:])
    pd.DataFrame({"id": sample_ids[:1], "category": ["not a category"], "note": ["syn"]}).to_csv(
        tmp_path / "ann.csv", index=False)
    with pytest.raises(ValueError, match="not in the configured list"):
        ea.build(s)


def test_settings_reject_unknown_model_names(tmp_path):
    cfg_path = _write_project(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["primary"] = "missing_model"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="not keys of `models`"):
        ea.load_settings(cfg_path, root=tmp_path)


@pytest.mark.parametrize("change,match", [
    ({"figure_models": ["m1", "nope"]}, "not keys of `models`"),
    ({"shift_pairs": [{"title": "t", "new": "m1", "ref": "zz"}]}, "not keys of `models`"),
    ({"shift_pairs": [{"title": "t", "new": "m1", "ref": "m1"}]}, "shift_pairs"),
    ({"figure_models": ["m2", "m3"], "line_models": ["m2"]}, "primary"),
    ({"figure_models": ["m1", "m3"]}, "line_models"),
    ({"figure_models": ["m1", "m2", "m3"], "style_palette": ["#000000", "#111111"]}, "palette"),
])
def test_settings_check_figure_models_and_shift_pairs(tmp_path, change, match):
    cfg_path = _write_project(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if "style_palette" in change:
        cfg["style"]["palette"] = change.pop("style_palette")
    cfg.update(change)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        ea.load_settings(cfg_path, root=tmp_path)


def test_figure_models_default_to_every_model_and_shift_pairs_to_none(tmp_path):
    cfg_path = _write_project(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    del cfg["figure_models"], cfg["shift_pairs"]
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    s = ea.load_settings(cfg_path, root=tmp_path)
    assert s.figure_models == ("m1", "m2", "m3") and s.shift_pairs == ()

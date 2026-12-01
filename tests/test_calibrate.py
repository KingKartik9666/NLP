"""stance.calibrate on SYNTHETIC probabilities (seeded random draws with a known structure).

Nothing here is real data; numbers produced by these tests are never results.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stance.calibrate import (
    METHODS,
    Calibrator,
    base_ids,
    calibration_scores,
    crossfit,
    fit,
    fit_bias,
    fit_temperature,
    fold_assignment,
    load_settings,
    log_probs,
    macro_f1_idx,
    make_grid,
    read_predictions,
    softmax,
)
from stance.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "calibration.yaml"
LABELS = ("FAVOUR", "AGAINST", "NONE")


@pytest.fixture
def settings():
    return load_settings(CONFIG, LABELS)


def _draw(n: int, seed: int, *, scale: float = 1.0, shift=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """SYNTHETIC: true logits z ~ N(0, 2); y ~ softmax(z); the 'model' reports softmax(scale * z + shift)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 2.0, size=(n, 3))
    p_true = softmax(z)
    y = np.array([rng.choice(3, p=p) for p in p_true])
    return softmax(scale * z + np.asarray(shift)), y


# ---- settings -----------------------------------------------------------------------------

def test_project_calibration_config_loads(settings) -> None:
    assert set(settings.methods) <= set(METHODS) and settings.methods
    assert 0.0 in settings.bias_grid and settings.bias_reference == "FAVOUR"
    assert settings.n_folds == 5 and settings.group_by_base_id
    assert settings.slices == {"dhoroni_bn": "data/processed/dev_dhoroni_bn.csv"}
    assert not any(Path(p).name.startswith(("holdout", "test")) for p in settings.slices.values())
    params = settings.fit_params()
    assert "slices" not in params and "out_dir" not in params and "methods" not in params


def _write_cfg(tmp_path: Path, **changes) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    for dotted, value in changes.items():
        node = raw
        *head, last = dotted.split(".")
        for key in head:
            node = node[key]
        node[last] = value
    path = tmp_path / "cal.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("change, error", [
    ({"methods": ["platt"]}, "methods"),
    ({"methods": []}, "methods"),
    ({"bias.reference": "MAYBE"}, "reference"),
    ({"bias.grid_min": 0.5}, "grid"),
    ({"crossfit.n_folds": 1}, "n_folds"),
    ({"temperature.min": 2.0}, "temperature"),
    ({"prob_floor": 0.5}, "prob_floor"),
])
def test_bad_settings_raise(tmp_path: Path, change: dict, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        load_settings(_write_cfg(tmp_path, **change), LABELS)


def test_make_grid_contains_zero_and_bounds() -> None:
    grid = make_grid(-3.0, 3.0, 0.1)
    assert len(grid) == 61 and grid[0] == -3.0 and grid[-1] == 3.0 and 0.0 in grid
    assert make_grid(-1.0, 0.25, 0.5) == (-1.0, -0.5, 0.0)


# ---- maths --------------------------------------------------------------------------------

def test_macro_f1_idx_matches_metrics_evaluate() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, pred = rng.integers(0, 3, 50), rng.integers(0, 2, 50)  # class 2 never predicted
        ref = evaluate([LABELS[i] for i in y], [LABELS[i] for i in pred], LABELS)["macro_f1"]
        assert macro_f1_idx(y, pred, 3) == pytest.approx(ref)


def test_log_probs_validates_and_floors() -> None:
    z = log_probs(np.array([[1.0, 0.0, 0.0]]), 1e-12)
    assert np.isfinite(z).all() and z[0, 1] == pytest.approx(np.log(1e-12))
    for bad in (np.array([0.5, 0.5]), np.array([[0.5, -0.1, 0.6]]), np.array([[np.nan, 0.5, 0.5]])):
        with pytest.raises(ValueError):
            log_probs(bad, 1e-12)


def test_temperature_recovers_overconfidence() -> None:
    probs, y = _draw(4000, 1, scale=3.0)  # reports logits 3x too sharp -> T ~ 3
    t = fit_temperature(log_probs(probs, 1e-12), y, t_min=0.05, t_max=20.0, tol=1e-5)
    assert t == pytest.approx(3.0, rel=0.1)
    probs_u, y_u = _draw(4000, 2, scale=0.5)  # underconfident -> T ~ 0.5
    assert fit_temperature(log_probs(probs_u, 1e-12), y_u, t_min=0.05, t_max=20.0, tol=1e-5) == pytest.approx(0.5, rel=0.1)


def test_temperature_keeps_decisions_and_lowers_nll(settings) -> None:
    probs, y = _draw(800, 3, scale=4.0)
    cal = fit("temperature", probs, y, LABELS, settings)
    assert cal.bias == (0.0, 0.0, 0.0)
    assert (cal.predict_idx(probs) == probs.argmax(axis=1)).all()
    before = calibration_scores(probs, y, floor=1e-12, n_bins=15)
    after = calibration_scores(cal.transform(probs), y, floor=1e-12, n_bins=15)
    assert after["nll"] < before["nll"] and after["ece"] < before["ece"]


def test_temperature_hits_bound_on_separable_data() -> None:
    y = np.array([0, 1, 2] * 10)
    probs = np.full((30, 3), 0.2)
    probs[np.arange(30), y] = 0.6  # always right: sharper is always better -> T = t_min
    assert fit_temperature(log_probs(probs, 1e-12), y, t_min=0.05, t_max=20.0, tol=1e-6) == pytest.approx(0.05)


def test_bias_corrects_a_prior_shift(settings) -> None:
    probs, y = _draw(3000, 4, shift=(0.0, -2.0, 0.0))  # AGAINST pushed down by 2 nats
    cal = fit("bias", probs, y, LABELS, settings)
    assert cal.temperature == 1.0 and cal.bias[0] == 0.0  # FAVOUR is the reference
    assert cal.bias[1] == pytest.approx(2.0, abs=0.5)
    before = macro_f1_idx(y, probs.argmax(axis=1), 3)
    assert macro_f1_idx(y, cal.predict_idx(probs), 3) > before + 0.02


def test_fit_bias_never_lowers_training_macro_f1(settings) -> None:
    rng = np.random.default_rng(5)
    for _ in range(5):
        z = rng.normal(size=(120, 3))
        y = rng.integers(0, 3, 120)
        b = fit_bias(z, y, grid=settings.bias_grid, rounds=3, reference=0)
        assert b[0] == 0.0
        assert macro_f1_idx(y, (z + b).argmax(axis=1), 3) >= macro_f1_idx(y, z.argmax(axis=1), 3)


def test_bias_ties_keep_zero_correction(settings) -> None:
    y = np.array([0, 1, 2] * 10)
    z = np.full((30, 3), -5.0)
    z[np.arange(30), y] = 5.0  # already perfect; every small bias ties -> least correction (0)
    assert fit_bias(z, y, grid=settings.bias_grid, rounds=3, reference=0).tolist() == [0.0, 0.0, 0.0]


def test_calibration_scores_reference_values() -> None:
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    s = calibration_scores(perfect, y, floor=1e-12, n_bins=10)
    assert s["nll"] == pytest.approx(0.0) and s["ece"] == pytest.approx(0.0) and s["brier"] == pytest.approx(0.0)
    uniform = np.full((4, 3), 1 / 3)
    u = calibration_scores(uniform, y, floor=1e-12, n_bins=10)
    assert u["nll"] == pytest.approx(np.log(3)) and u["brier"] == pytest.approx(2 / 3)


def test_calibrator_round_trip_and_valid_probabilities(settings) -> None:
    probs, y = _draw(500, 6, scale=2.0, shift=(0.0, -1.0, 0.5))
    cal = fit("temperature+bias", probs, y, LABELS, settings)
    again = Calibrator.from_dict(cal.to_dict())
    assert again == cal
    q = cal.transform(probs)
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-12)
    assert (q.argmax(axis=1) == cal.predict_idx(probs)).all()
    assert cal.predict(probs[:2]) == [LABELS[i] for i in cal.predict_idx(probs[:2])]


def test_calibrator_rejects_bad_params() -> None:
    with pytest.raises(ValueError):
        Calibrator("platt", LABELS)
    with pytest.raises(ValueError):
        Calibrator("bias", LABELS, bias=(0.0, 1.0))
    with pytest.raises(ValueError):
        Calibrator("temperature", LABELS, temperature=0.0)


# ---- cross-fitting ------------------------------------------------------------------------

def _dev_like(n_items: int, seed: int) -> pd.DataFrame:
    """SYNTHETIC 3-language dev: each English item has '#hi' and '#bn' copies with the same label."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(LABELS, size=n_items, p=[0.55, 0.15, 0.30])
    rows = []
    for i, lab in enumerate(labels):
        for lang, suffix in (("en", ""), ("hi", "#hi"), ("bn", "#bn")):
            rows.append({"id": f"item{i}{suffix}", "lang": lang, "label": lab})
    return pd.DataFrame(rows)


def test_base_ids_strip_translation_suffix() -> None:
    assert base_ids(["a:1", "a:1#hi", "b#bn"]) == ["a:1", "a:1", "b"]


def test_fold_assignment_keeps_translations_together_and_is_seeded() -> None:
    dev = _dev_like(120, 0)
    args = (dev["label"].tolist(), dev["lang"].tolist(), dev["id"].tolist())
    fold = fold_assignment(*args, n_folds=5, seed=42, group_by_base_id=True)
    assert (fold >= 0).all() and set(fold) == set(range(5))
    per_item = pd.Series(fold).groupby(base_ids(dev["id"])).nunique()
    assert (per_item == 1).all()  # en/hi/bn copies of one item never straddle folds
    counts = pd.crosstab(fold, dev["label"])
    assert (counts.max() - counts.min()).max() <= 6  # stratified (3 copies per item -> steps of 3)
    again = fold_assignment(*args, n_folds=5, seed=42, group_by_base_id=True)
    other = fold_assignment(*args, n_folds=5, seed=7, group_by_base_id=True)
    assert (fold == again).all() and not (fold == other).all()
    ungrouped = fold_assignment(*args, n_folds=5, seed=42, group_by_base_id=False)
    assert (pd.Series(ungrouped).groupby(base_ids(dev["id"])).nunique() > 1).any()


def test_crossfit_calibrates_each_row_with_a_map_that_never_saw_it(settings) -> None:
    dev = _dev_like(60, 1)
    rng = np.random.default_rng(2)
    y = np.array([LABELS.index(x) for x in dev["label"]])
    z = rng.normal(size=(len(dev), 3))
    z[np.arange(len(dev)), y] += 1.0
    probs = softmax(3.0 * z)
    cf = crossfit("temperature+bias", probs, y, dev["lang"].tolist(), dev["id"].tolist(), LABELS, settings)
    assert cf.probs.shape == probs.shape and len(cf.calibrators) == settings.n_folds
    for f, cal in enumerate(cf.calibrators):
        held = cf.fold == f
        assert cal == fit("temperature+bias", probs[~held], y[~held], LABELS, settings)
        np.testing.assert_allclose(cf.probs[held], cal.transform(probs[held]))
        assert (cf.pred_idx[held] == cal.predict_idx(probs[held])).all()


def test_crossfit_does_not_reward_fitting_noise(settings) -> None:
    """On pure-noise scores an in-sample bias fit looks better than chance; the cross-fit must not."""
    gaps = []
    for seed in range(5):
        dev = _dev_like(100, seed)
        rng = np.random.default_rng(100 + seed)
        y = np.array([LABELS.index(x) for x in dev["label"]])
        probs = softmax(rng.normal(size=(len(dev), 3)))
        in_sample = fit("bias", probs, y, LABELS, settings).predict_idx(probs)
        cf = crossfit("bias", probs, y, dev["lang"].tolist(), dev["id"].tolist(), LABELS, settings)
        gaps.append(macro_f1_idx(y, in_sample, 3) - macro_f1_idx(y, cf.pred_idx, 3))
    assert np.mean(gaps) > 0.02 and min(gaps) > 0  # the in-sample fit is optimistic on every draw


def test_read_predictions_requires_probabilities(tmp_path: Path) -> None:
    path = tmp_path / "dev_predictions.csv"
    pd.DataFrame({"id": ["a"], "lang": ["en"], "label": ["NONE"], "pred": ["NONE"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="p_FAVOUR"):
        read_predictions(path, LABELS)
    pd.DataFrame({"id": ["a", "a"], "lang": ["en"] * 2, "label": ["NONE"] * 2, "p_FAVOUR": [0.2] * 2,
                  "p_AGAINST": [0.2] * 2, "p_NONE": [0.6] * 2}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path, LABELS)


def test_settings_replace_keeps_validated_grid(settings) -> None:
    small = replace(settings, n_folds=3, seed=7)
    params = small.fit_params()
    assert params["n_folds"] == 3 and params["bias_grid"] == [-3.0, 3.0, 61]
    assert params["crossfit_seed"] == 7 and "seed" not in params  # 'seed' belongs to the parent run

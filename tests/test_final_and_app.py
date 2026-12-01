"""Tests for step-14 winner selection (scripts/final_test.py) and the dev back-translation files.

Run records here are SYNTHETIC; no number is a result. (The old encoder demo server app/ and its
tests were removed on 2026-12-02; the hosted app is deploy/.)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


final_test = _load("final_test", "scripts/final_test.py")


# ---------------------------------------------------------------- winner selection (synthetic records)
def _rec(cid: str, seed: int, f1: float, *, langs=("en", "hi", "bn"), run_dir: str | None = "runs/x",
         ts: str = "2026-11-19T05:00:00+00:00") -> dict:
    return {"run_id": f"{cid}_s{seed}_{ts}", "config_id": cid, "name": cid, "seed": seed, "timestamp": ts,
            "run_dir": run_dir and f"{run_dir}/{cid}_{seed}",
            "dev": {"metrics": {"macro_f1": f1, "per_language": {g: {"macro_f1": f1} for g in langs}}}}


def _write(tmp_path: Path, records: list[dict]) -> Path:
    path = tmp_path / "runs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_selects_highest_mean_then_best_seed(tmp_path: Path) -> None:
    runs = [_rec("A", s, f) for s, f in [(42, 0.60), (43, 0.62), (44, 0.61)]]
    runs += [_rec("B", s, f) for s, f in [(42, 0.70), (43, 0.64), (44, 0.66)]]  # mean 0.6667, best seed 42
    best, ranking = final_test.select_winner(_write(tmp_path, runs))
    assert best["config_id"] == "B" and best["seed"] == 42
    assert [g["config_id"] for g in ranking] == ["B", "A"]


def test_ignores_baselines_english_only_dev_and_too_few_seeds(tmp_path: Path) -> None:
    runs = [_rec("A", s, 0.60) for s in (42, 43, 44)]
    runs += [_rec("tfidf", s, 0.90, run_dir=None) for s in (42, 43, 44)]            # no checkpoint
    runs += [_rec("enonly", s, 0.95, langs=("en",)) for s in (42, 43, 44)]          # old English-only dev
    runs += [_rec("two", s, 0.99) for s in (42, 43)]                                # 2 seeds only
    best, ranking = final_test.select_winner(_write(tmp_path, runs))
    assert best["config_id"] == "A"
    assert {g["config_id"]: g["eligible"] for g in ranking} == {"two": False, "A": True}


def test_rerun_replaces_older_record_of_same_seed(tmp_path: Path) -> None:
    old = [_rec("A", s, 0.99, langs=("en",), ts="2026-11-18T10:00:00+00:00") for s in (42, 43, 44)]
    new = [_rec("A", s, 0.50) for s in (42, 43, 44)]
    best, ranking = final_test.select_winner(_write(tmp_path, old + new))
    assert ranking[0]["mean_macro_f1"] == pytest.approx(0.50)


def test_no_eligible_config_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        final_test.select_winner(_write(tmp_path, [_rec("A", 42, 0.6)]))


def test_final_test_refuses_without_final_flag() -> None:
    assert final_test.main([]) == 2


# ---------------------------------------------------------------- back-translated dev files (real files)
@pytest.mark.parametrize("lang", ["hi", "bn"])
def test_dev_backtranslation_matches_dev(lang: str) -> None:
    path = PROC / f"dev_{lang}_en.csv"
    if not path.exists():
        pytest.skip(f"{path.name} not produced yet")
    dev = pd.read_csv(PROC / "dev.csv", dtype=str, keep_default_na=False)
    bt = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert sorted(bt["id"].str.removesuffix(f"#{lang}")) == sorted(dev["id"])
    assert (bt["lang"] == lang).all()
    assert (bt["text"].str.strip() != "").all()
    gold = dev.set_index("id")["label"]
    assert (bt["id"].str.removesuffix(f"#{lang}").map(gold) == bt["label"]).all()

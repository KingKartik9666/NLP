"""scripts/compare_runs.py on SYNTHETIC dev files and SYNTHETIC run directories (numbers are never results)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from stance.config import load_config
from stance.metrics import evaluate
from stance.split_files import frame_fingerprint, load_split_frames

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["FAVOUR", "AGAINST", "NONE"]


def _script():
    spec = importlib.util.spec_from_file_location("script_compare_runs", ROOT / "scripts" / "compare_runs.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def env(tmp_path: Path) -> dict:
    """SYNTHETIC dev (24 items x en/hi/bn), a small stats config and an empty run log."""
    data = tmp_path / "data"
    data.mkdir()
    n = 24
    en = pd.DataFrame({"id": [f"syn:{i}" for i in range(n)], "text": [f"toy text {i}" for i in range(n)],
                       "label": [LABELS[i % 3] for i in range(n)], "source": "syn", "group": [f"g{i}" for i in range(n)]})
    en.to_csv(data / "dev.csv", index=False)
    for lang in ("hi", "bn"):
        en.assign(id=en["id"] + f"#{lang}", text=en["text"] + f" {lang}", lang=lang).to_csv(
            data / f"dev_{lang}.csv", index=False)
    stats = yaml.safe_load((ROOT / "configs" / "stats.yaml").read_text(encoding="utf-8"))
    stats["bootstrap"]["n_boot"] = 300
    (tmp_path / "stats.yaml").write_text(yaml.safe_dump(stats), encoding="utf-8")
    cfg = load_config(ROOT / "configs" / "default.yaml")
    gold, _ = load_split_frames(data, "dev", ["en", "hi", "bn"], cfg, required=True)
    return {"tmp": tmp_path, "data": data, "gold": gold, "stats": tmp_path / "stats.yaml",
            "log": tmp_path / "runs.jsonl", "fp": frame_fingerprint(gold)}


def _make_run(env: dict, name: str, accuracy: float, seed: int, *, kind: str = "llm-qlora",
              write_json: bool = True, logged_shift: float = 0.0, fingerprint: str | None = None) -> Path:
    """SYNTHETIC run dir: predictions right with prob `accuracy`; record = run.json or a runs.jsonl line."""
    gold = env["gold"]
    rng = np.random.default_rng(seed)
    pred = [g if rng.random() < accuracy else LABELS[(LABELS.index(g) + 1) % 3] for g in gold["label"]]
    run_dir = env["tmp"] / ("runs/calibrated" if kind == "calibrated" else "runs") / name
    run_dir.mkdir(parents=True)
    file = "dev_crossfit_predictions.csv" if kind == "calibrated" else "dev_predictions.csv"
    frame = gold[["id", "lang", "label"]].assign(pred=pred).iloc[::-1]  # file order differs from gold order
    frame.to_csv(run_dir / file, index=False)
    metrics = evaluate(gold["label"], pred, LABELS, langs=gold["lang"])
    metrics["macro_f1"] += logged_shift
    rec = {"run_id": name, "kind": kind, "model": "toy", "name": name, "seed": seed,
           "dev": {"fingerprint": fingerprint or env["fp"], "metrics": metrics}}
    if write_json:
        (run_dir / "run.json").write_text(json.dumps(rec), encoding="utf-8")
    else:
        with env["log"].open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return run_dir


def _common(env: dict) -> list[str]:
    return ["--stats-config", str(env["stats"]), "--data-dir", str(env["data"]), "--runs-log", str(env["log"])]


def test_single_pair_prints_markdown_and_json(env: dict, capsys: pytest.CaptureFixture) -> None:
    a = _make_run(env, "run_a", 0.9, 1)
    b = _make_run(env, "run_b", 0.6, 2, write_json=False)  # record found in runs.jsonl
    out_json = env["tmp"] / "cmp.json"
    assert _script().main(["--a", str(a), "--b", str(b), "--json", str(out_json)] + _common(env)) == 0
    md = capsys.readouterr().out
    res = json.loads(out_json.read_text(encoding="utf-8"))
    gold = env["gold"]
    pa = pd.read_csv(a / "dev_predictions.csv").set_index("id").loc[gold["id"], "pred"]
    expected = evaluate(gold["label"], list(pa), LABELS)["macro_f1"]
    assert res["paired"]["slices"]["all"]["a"] == pytest.approx(expected)
    assert res["paired"]["n_groups"] == 24 and res["paired"]["n_rows"] == 72 and res["paired"]["n_boot"] == 300
    assert set(res["paired"]["slices"]) == {"all", "en", "hi", "bn", "hi+bn"}  # hi+bn: configs/stats.yaml
    assert f"{expected:.4f}" in md and "| all |" in md and "Single-seed rule" in md
    md.encode("ascii")


def test_stale_predictions_are_refused(env: dict) -> None:
    a = _make_run(env, "run_a", 0.9, 1, logged_shift=0.01)
    b = _make_run(env, "run_b", 0.6, 2)
    with pytest.raises(ValueError, match="stale"):
        _script().main(["--a", str(a), "--b", str(b)] + _common(env))


def test_fingerprint_mismatch_is_refused(env: dict) -> None:
    a = _make_run(env, "run_a", 0.9, 1, fingerprint="0" * 64)
    b = _make_run(env, "run_b", 0.6, 2)
    with pytest.raises(ValueError, match="fingerprint"):
        _script().main(["--a", str(a), "--b", str(b)] + _common(env))


def test_ids_outside_gold_are_refused(env: dict) -> None:
    a = _make_run(env, "run_a", 0.9, 1)
    b = _make_run(env, "run_b", 0.6, 2)
    df = pd.read_csv(a / "dev_predictions.csv")
    df.loc[0, "id"] = "syn:999"
    df.to_csv(a / "dev_predictions.csv", index=False)
    with pytest.raises(ValueError, match="ids differ"):
        _script().main(["--a", str(a), "--b", str(b)] + _common(env))


def test_calibrated_dir_uses_crossfit_predictions(env: dict) -> None:
    mod = _script()
    a = _make_run(env, "cal_a", 0.8, 3, kind="calibrated")
    settings = mod.load_stats_settings(env["stats"])
    cfg = load_config(ROOT / "configs" / "default.yaml")
    run = mod.load_run(str(a), settings, cfg, env["data"], env["log"])
    assert run.predictions_file.endswith("dev_crossfit_predictions.csv") and run.kind == "calibrated"
    assert list(run.frame["id"]) == list(env["gold"]["id"])  # re-ordered to gold order


def test_plan_writes_sections_matching_single_runs(env: dict, capsys: pytest.CaptureFixture) -> None:
    a = _make_run(env, "run_a", 0.9, 1)
    b = _make_run(env, "run_b", 0.6, 2)
    plan = {"out_md": str(env["tmp"] / "out" / "cmp.md"), "out_json": str(env["tmp"] / "out" / "cmp.json"),
            "pairs": [{"title": "toy A vs B", "a": str(a), "b": str(b), "note": "toy  note\n wrapped"},
                      {"title": "missing", "a": str(a), "b": str(env["tmp"] / "runs" / "nope")}]}
    (env["tmp"] / "plan.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    mod = _script()
    assert mod.main(["--plan", str(env["tmp"] / "plan.yaml")] + _common(env)) == 1  # one pair not run
    md = Path(plan["out_md"]).read_text(encoding="utf-8")
    assert "## 1. toy A vs B" in md and "NOT RUN" in md and "--stats-config" in md
    assert "Note: toy note wrapped" in md
    capsys.readouterr()
    assert mod.main(["--a", str(a), "--b", str(b)] + _common(env)) == 0
    assert capsys.readouterr().out in md  # the section body is exactly the single-pair output
    blobs = json.loads(Path(plan["out_json"]).read_text(encoding="utf-8"))
    assert blobs[0]["command"].startswith("python -X utf8 scripts/compare_runs.py --a ") and blobs[1]["error"]


def test_plan_summary_reports_the_pooled_hi_bn_slice(env: dict, capsys: pytest.CaptureFixture) -> None:
    """The shipped stats config pools hi+bn; its paired difference reaches the summary table and the JSON."""
    a = _make_run(env, "run_a", 0.9, 1)
    b = _make_run(env, "run_b", 0.6, 2)
    plan = {"out_md": str(env["tmp"] / "cmp.md"), "out_json": str(env["tmp"] / "cmp.json"),
            "pairs": [{"title": "toy A vs B", "a": str(a), "b": str(b)}]}
    (env["tmp"] / "plan.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    assert _script().main(["--plan", str(env["tmp"] / "plan.yaml")] + _common(env)) == 0
    capsys.readouterr()

    def hibn_f1(run_dir: Path) -> float:
        p = pd.read_csv(run_dir / "dev_predictions.csv")
        p = p[p["lang"].isin(["hi", "bn"])]
        return evaluate(p["label"], p["pred"], LABELS)["macro_f1"]

    pooled = json.loads(Path(plan["out_json"]).read_text(encoding="utf-8"))[0]["paired"]["slices"]["hi+bn"]
    assert pooled["a"] == pytest.approx(hibn_f1(a)) and pooled["b"] == pytest.approx(hibn_f1(b))
    md = Path(plan["out_md"]).read_text(encoding="utf-8")
    header, row = [line for line in md.splitlines() if line.startswith("| ")][:2]
    assert "hi+bn A - B" in header
    assert f"{pooled['a']:.4f} / {pooled['b']:.4f}" in row and f"{pooled['diff']['observed']:+.4f}" in row
    assert "| hi+bn |" in md  # the per-pair slice table lists it too


def test_excluded_run_ids_are_refused(env: dict) -> None:
    """A run (or a calibrated run whose parent is) listed in exclude.run_ids never reaches a comparison."""
    a = _make_run(env, "dup_run", 0.9, 1)  # SYNTHETIC excluded duplicate
    b = _make_run(env, "run_b", 0.6, 2)
    child = _make_run(env, "dup_run__cal", 0.8, 3, kind="calibrated")
    rec = json.loads((child / "run.json").read_text(encoding="utf-8"))
    (child / "run.json").write_text(json.dumps({**rec, "parent_run_id": "dup_run"}), encoding="utf-8")
    results = yaml.safe_load((ROOT / "configs" / "results.yaml").read_text(encoding="utf-8"))
    results["exclude"]["run_ids"] = {"dup_run": "SYNTHETIC duplicate"}
    (env["tmp"] / "results.yaml").write_text(yaml.safe_dump(results), encoding="utf-8")
    common = _common(env) + ["--results-config", str(env["tmp"] / "results.yaml")]
    mod = _script()
    for run in (a, child):
        with pytest.raises(ValueError, match="excluded from results .SYNTHETIC duplicate"):
            mod.main(["--a", str(run), "--b", str(b)] + common)
    plan = {"out_md": str(env["tmp"] / "cmp.md"), "pairs": [{"title": "dup vs B", "a": str(a), "b": str(b)}]}
    (env["tmp"] / "plan.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    assert mod.main(["--plan", str(env["tmp"] / "plan.yaml")] + common) == 1
    md = Path(plan["out_md"]).read_text(encoding="utf-8")
    assert "NOT RUN: dup_run: run id dup_run is excluded" in md and "--results-config" in md
    assert mod.main(["--a", str(b), "--b", str(b)] + common) == 0  # a run that is not listed still works


def test_args_need_a_pair_or_a_plan() -> None:
    with pytest.raises(SystemExit):
        _script().parse_args(["--a", "x"])
    with pytest.raises(SystemExit):
        _script().parse_args(["--a", "x", "--b", "y", "--plan", "p.yaml"])

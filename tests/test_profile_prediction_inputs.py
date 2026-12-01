"""scripts/profile_prediction_inputs.py on SYNTHETIC inputs with a tiny in-process tokenizer (CPU).

Nothing here reads the AISoMe test data; the speed record is synthetic. Numbers are never results.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pytest
import yaml
from _tiny_llm import base_mapping, make_tiny_llm_dir

ROOT = Path(__file__).resolve().parents[1]
HI = unicodedata.normalize("NFC", "जलवायु परिवर्तन गंभीर है")
BN = unicodedata.normalize("NFC", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"mod_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PROFILE = _load(ROOT / "scripts" / "profile_prediction_inputs.py")
SPEED = {"run_id": "synthetic", "model_load_s": 20.0,
         "slices": {"dev": {"tokens_per_s": 500.0, "seconds_per_row": 0.25, "prompt_tokens": 1000, "n_rows": 4}}}


def test_script_mix_counts_and_shares() -> None:
    mix = PROFILE.script_mix(["bengali", "devanagari", "bengali", "mixed"])
    assert mix == {"bengali": {"n": 2, "share": 0.5}, "devanagari": {"n": 1, "share": 0.25},
                   "mixed": {"n": 1, "share": 0.25}}
    assert PROFILE.script_mix([]) == {}


def test_token_summary() -> None:
    s = PROFILE.token_summary([10, 20, 30, 40], [10, 20, 30, 55], [False, False, False, True])
    assert (s["n_rows"], s["total"], s["max"], s["max_uncut"], s["n_cut"], s["tokens_dropped"]) == (4, 100, 40, 55, 1, 15)
    assert s["mean"] == 25.0 and s["p50"] == 25.0
    assert PROFILE.token_summary([], [], [])["total"] == 0
    with pytest.raises(ValueError):
        PROFILE.token_summary([1, 2], [1], [False, False])


def test_runtime_estimate_uses_tokens_and_rows() -> None:
    est = PROFILE.runtime_estimate(total_tokens=10_000, n_rows=100, speed=SPEED)
    assert est["tokens_based_s"] == 20.0 + 10_000 / 500.0
    assert est["rows_based_s"] == 20.0 + 100 * 0.25
    bad = json.loads(json.dumps(SPEED))
    bad["slices"]["dev"]["tokens_per_s"] = 0
    with pytest.raises(ValueError):
        PROFILE.runtime_estimate(1, 1, bad)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    """A SYNTHETIC run dir: llm_config.yaml of a tiny zero-shot config + tokenizer/."""
    tmp = tmp_path_factory.mktemp("profile_run")
    model = make_tiny_llm_dir(tmp / "run" / "tokenizer")
    raw = {"name": "tiny", **base_mapping(model, tmp, kind="llm-zeroshot")}
    (tmp / "run" / "llm_config.yaml").write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return tmp / "run"


def test_profile_counts_cuts_with_the_scoring_prompt_builder(run_dir: Path, tmp_path: Path, capsys) -> None:
    from stance.llm.config import load_saved_config
    from stance.llm.model import load_tokenizer

    texts = [HI, BN, f"{HI} {HI} {HI} {HI} {HI} {HI}", "climate change is real"]
    inputs = tmp_path / "inputs.csv"
    pd.DataFrame({"id": [f"r{i}" for i in range(len(texts))], "text": texts}).to_csv(inputs, index=False)
    cfg = load_saved_config(run_dir / "llm_config.yaml")
    tok = load_tokenizer(str(run_dir / "tokenizer"))
    _, full, _ = PROFILE._prompt_lengths(texts, tok, cfg, sys.maxsize)
    max_len = sorted(full)[-1] - 5  # only the longest prompt is cut
    speed = tmp_path / "rescore.json"
    speed.write_text(json.dumps(SPEED), encoding="utf-8")
    out = tmp_path / "profile.json"
    assert PROFILE.main(["--run-dir", str(run_dir), "--inputs", str(inputs), "--max-len", str(max_len),
                         "--speed", str(speed), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert HI not in capsys.readouterr().out and HI not in out.read_text(encoding="utf-8")  # no text leaks
    tokens = report["all"]["prompt_tokens"]
    assert tokens["n_rows"] == 4 and tokens["n_cut"] == 1 and tokens["max"] <= max_len
    assert tokens["max_uncut"] == max(full) and tokens["tokens_dropped"] >= 5
    assert tokens["total"] == sum(full) - tokens["tokens_dropped"]
    assert report["input_info"]["lang_counts"] == {"bn": 1, "hi": 2, "und": 1}
    assert report["per_language"]["hi"]["prompt_tokens"]["n_cut"] == 1
    assert report["all"]["scripts"]["latin"]["n"] == 1
    assert report["runtime_estimate"]["tokens_based_s"] == round(20.0 + tokens["total"] / 500.0, 1)

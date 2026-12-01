"""stance.llm.data: SFT encoding, left-pad collate, oversampling, few-shot picks, split loading.

All frames and files are SYNTHETIC (written under tmp_path); the tokenizer is a tiny in-process BPE.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from _tiny import synthetic_frame
from _tiny_llm import make_tokenizer, tiny_llm_config

from stance.config import load_config
from stance.llm.data import (
    DHORONI_SLICE, IGNORE_INDEX, SELECTION_SLICE, assert_trainable_path, bucketed_batches, build_prompts, collate,
    encode_sft,
    few_shot_pairs, limit_rows, load_dev_data, load_split, load_train_data, oversample, select_few_shot,
)
from stance.llm.prompt import n_tokens
from stance.llm.verbalizer import build_verbalizer

ROOT = Path(__file__).resolve().parents[1]
HINDI = "जलवायु परिवर्तन एक गंभीर चिंता है"


@pytest.fixture(scope="module")
def tok():
    return make_tokenizer()


@pytest.fixture
def cfg(tmp_path: Path):
    return tiny_llm_config(tmp_path / "model", tmp_path)


@pytest.fixture(scope="module")
def base():
    return load_config(ROOT / "configs" / "default.yaml")


# ---- SFT encoding -----------------------------------------------------------------------------

def test_encode_sft_masks_prompt_and_supervises_answer_plus_eot(tok, cfg) -> None:
    df = synthetic_frame(6, ["en"], "r")
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    examples = encode_sft(df, tok, v, cfg)
    assert len(examples) == 6
    for ex, label in zip(examples, df["label"]):
        target = [*v.answer_ids[label], v.eot_id]
        n_prompt = len(ex["input_ids"]) - len(target)
        assert ex["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
        assert ex["labels"][n_prompt:] == target == ex["input_ids"][n_prompt:]
        assert ex["class_idx"] == list(cfg.labels).index(label)
        assert not ex["truncated"] and len(ex["input_ids"]) <= cfg.max_len_train


def test_encode_sft_cuts_long_comments_to_max_len_train(tok, tmp_path: Path) -> None:
    cfg = tiny_llm_config(tmp_path, tmp_path, max_len_train=320)
    df = pd.DataFrame({"id": ["a", "b"], "text": [" ".join([HINDI] * 50), "warming is real"],
                       "label": ["FAVOUR", "NONE"], "lang": ["hi", "en"]})
    v = build_verbalizer(tok, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    examples = encode_sft(df, tok, v, cfg)
    assert [ex["truncated"] for ex in examples] == [True, False]
    assert all(len(ex["input_ids"]) <= cfg.max_len_train for ex in examples)
    assert examples[0]["labels"][-1] == v.eot_id  # the answer is never cut


def test_build_prompts_flags_truncation(tok, cfg) -> None:
    df = pd.DataFrame({"text": ["short one", " ".join([HINDI] * 80)]})
    prompts, cut = build_prompts(df, tok, cfg, max_len=400)
    assert cut == [False, True] and all(n_tokens(tok, p) <= 400 for p in prompts)


# ---- collate ----------------------------------------------------------------------------------

def test_collate_left_pads_and_marks_first_answer_token() -> None:
    batch = [
        {"input_ids": [5, 6, 7, 8], "labels": [IGNORE_INDEX, IGNORE_INDEX, 7, 8], "class_idx": 0},
        {"input_ids": [9, 7, 8], "labels": [IGNORE_INDEX, 7, 8], "class_idx": 2},
        {"input_ids": [3, 4, 5, 6, 7, 8], "labels": [IGNORE_INDEX] * 3 + [6, 7, 8], "class_idx": 1},
    ]
    out = collate(batch, pad_id=0)
    assert out["input_ids"].tolist() == [[0, 0, 5, 6, 7, 8], [0, 0, 0, 9, 7, 8], [3, 4, 5, 6, 7, 8]]
    assert out["attention_mask"][:, -1].all()  # every row ends at the last column
    assert out["attention_mask"].tolist()[1] == [0, 0, 0, 1, 1, 1]
    assert out["position_ids"].tolist()[1] == [0, 0, 0, 0, 1, 2]  # real tokens count from 0
    assert out["labels"].tolist()[1] == [IGNORE_INDEX] * 4 + [7, 8]
    assert out["answer_first"].sum(dim=1).tolist() == [1, 1, 1]
    assert out["answer_first"].nonzero().tolist() == [[0, 4], [1, 4], [2, 3]]
    assert out["class_idx"].tolist() == [0, 2, 1] and out["input_ids"].dtype == torch.long


# ---- oversampling and few-shot ----------------------------------------------------------------

def test_oversample_balances_each_language_and_keeps_originals() -> None:
    df = pd.concat([synthetic_frame(9, ["en"], "e", ["FAVOUR", "FAVOUR", "FAVOUR", "NONE", "NONE", "AGAINST"]),
                    synthetic_frame(4, ["hi"], "h", ["FAVOUR", "AGAINST"])], ignore_index=True)
    before = df.copy()
    out = oversample(df, seed=1)
    counts = out.groupby(["lang", "label"]).size()
    assert counts["en"].tolist() == [6, 6, 6] and counts["hi"].tolist() == [2, 2]  # en had F 6 / N 2 / A 1
    assert set(df["id"]) <= set(out["id"]) and set(out["id"]) == set(df["id"])  # copies repeat ids
    pd.testing.assert_frame_equal(df, before)  # input untouched
    pd.testing.assert_frame_equal(out, oversample(df, seed=1))  # seeded


def test_few_shot_one_per_class_from_pool_and_seeded() -> None:
    pool = synthetic_frame(30, ["en", "hi", "bn"], "tr")
    a = select_few_shot(pool, 1, 42, ("FAVOUR", "AGAINST", "NONE"))
    assert sorted(a["label"]) == ["AGAINST", "FAVOUR", "NONE"] and set(a["id"]) <= set(pool["id"])
    pd.testing.assert_frame_equal(a, select_few_shot(pool, 1, 42, ("FAVOUR", "AGAINST", "NONE")))
    picks = {tuple(select_few_shot(pool, 1, s, ("FAVOUR", "AGAINST", "NONE"))["id"]) for s in range(6)}
    assert len(picks) > 1  # the seed changes the examples
    assert few_shot_pairs(a, {"FAVOUR": "F", "AGAINST": "A", "NONE": "N"})[0][1] in {"F", "A", "N"}
    with pytest.raises(ValueError, match="AGAINST"):
        select_few_shot(pool[pool["label"] != "AGAINST"], 1, 0, ("FAVOUR", "AGAINST", "NONE"))


@pytest.mark.parametrize("bucket", [0, 8, 64])
def test_bucketed_batches_cover_every_row_once(bucket: int) -> None:
    lengths = [(i * 37) % 101 for i in range(50)]
    batches = bucketed_batches(lengths, 2, bucket, (7, 1))
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(50)) and len(batches) == 25
    assert batches == bucketed_batches(lengths, 2, bucket, (7, 1))  # seeded
    assert batches != bucketed_batches(lengths, 2, bucket, (7, 2))  # a new order each epoch


def test_bucketing_cuts_padding() -> None:
    lengths = [(i * 37) % 101 + 1 for i in range(256)]

    def padding(batches) -> int:
        return sum(max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b) for b in batches)

    assert padding(bucketed_batches(lengths, 4, 64, 0)) < 0.5 * padding(bucketed_batches(lengths, 4, 0, 0))


def test_limit_rows_keeps_every_cell() -> None:
    df = synthetic_frame(60, ["en", "hi"], "x")  # 2 langs x 3 labels = 6 cells
    out = limit_rows(df, 6, 0)
    assert len(out) == 6 and out.groupby(["lang", "label"]).ngroups == 6


# ---- loading (synthetic files under tmp_path) --------------------------------------------------

def _write_split(data_dir: Path, split: str, df: pd.DataFrame, langs=("hi", "bn")) -> None:
    df.drop(columns="lang").to_csv(data_dir / f"{split}.csv", index=False)
    for lang in langs:
        df.assign(id=df["id"] + f"#{lang}", lang=lang).to_csv(data_dir / f"{split}_{lang}.csv", index=False)


@pytest.mark.parametrize("path", [
    "data/processed/holdout.csv", "data/processed/holdout_hi.csv", "data/processed/test_inputs.csv",
    "data/processed/test_en.csv", "data/external/aisome2026_test/x.csv",
])
def test_forbidden_paths_are_refused(path: str) -> None:
    with pytest.raises(PermissionError):
        assert_trainable_path(Path(path))


def test_allowed_paths_pass() -> None:
    for path in ("data/processed/train.csv", "data/processed/dev_bn.csv", "data/processed/dev_dhoroni_bn.csv",
                 "data/synthetic/synth_hi.csv"):
        assert_trainable_path(Path(path))


def test_load_split_requires_every_translation(tmp_path: Path, base) -> None:
    _write_split(tmp_path, "train", synthetic_frame(9, ["en"], "t"), langs=("hi",))
    df, files = load_split(tmp_path, "train", ("en", "hi"), base)
    assert df["lang"].value_counts().to_dict() == {"en": 9, "hi": 9} and set(files) == {"train.csv", "train_hi.csv"}
    with pytest.raises(FileNotFoundError, match="bn"):
        load_split(tmp_path, "train", ("en", "hi", "bn"), base)


def test_load_train_and_dev_data_with_extras(tmp_path: Path, base) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_split(data, "train", synthetic_frame(9, ["en"], "t"))
    _write_split(data, "dev", synthetic_frame(6, ["en"], "d"))
    synthetic_frame(3, ["hi"], "syn").assign(source="llm", style="yt").to_csv(data / "synth_hi.csv", index=False)
    synthetic_frame(4, ["bn"], "dh").to_csv(data / "dev_dhoroni_bn.csv", index=False)

    cfg = tiny_llm_config(tmp_path, tmp_path, train_langs=["en", "hi", "bn"], synthetic_files=[str(data / "synth_hi.csv")],
                          dhoroni_dev=str(data / "dev_dhoroni_bn.csv"), eval_dhoroni=True)
    train, files = load_train_data(cfg, base, data, tmp_path)
    assert len(train) == 9 * 3 + 3 and "synth_hi.csv" in files
    frames, dev_files = load_dev_data(cfg, base, data, tmp_path)
    assert list(frames) == [SELECTION_SLICE, DHORONI_SLICE]
    assert len(frames[SELECTION_SLICE]) == 18 and set(frames[DHORONI_SLICE]["lang"]) == {"bn"}
    assert set(dev_files[DHORONI_SLICE]) == {"dev_dhoroni_bn.csv"}

    off = tiny_llm_config(tmp_path, tmp_path, dhoroni_dev=str(data / "dev_dhoroni_bn.csv"), eval_dhoroni=False)
    assert list(load_dev_data(off, base, data, tmp_path)[0]) == [SELECTION_SLICE]
    missing = tiny_llm_config(tmp_path, tmp_path, dhoroni_dev=str(data / "nope.csv"), eval_dhoroni=True)
    with pytest.raises(FileNotFoundError):
        load_dev_data(missing, base, data, tmp_path)


@pytest.mark.parametrize("name", [
    "data/dev_dhoroni_bn.csv", "data/dev_hi.csv", "data/DEV.csv", "dev/synth_hi.csv", "data/holdout_bn.csv",
    "data/test_x.csv", "data/synth_test.csv", "data/aisome2026_test/x.csv",
])
def test_synthetic_files_naming_an_evaluation_split_are_refused_before_reading(tmp_path: Path, base, name: str) -> None:
    """A dev file used as synthetic TRAIN data would be trained on while still reported as held out.
    The check runs before any file is read (no train files exist here), relative or absolute path."""
    for path in (name, str(tmp_path / name)):
        cfg = tiny_llm_config(tmp_path, tmp_path, synthetic_files=[path])
        with pytest.raises(PermissionError):
            load_train_data(cfg, base, tmp_path / "data", tmp_path)


def test_absolute_synthetic_paths_are_judged_relative_to_the_root(tmp_path: Path, base) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_split(data, "train", synthetic_frame(3, ["en"], "t"), langs=())
    synthetic_frame(2, ["hi"], "s").to_csv(data / "synth_hi.csv", index=False)
    cfg = tiny_llm_config(tmp_path, tmp_path, synthetic_files=[str(data / "synth_hi.csv")])
    train, files = load_train_data(cfg, base, data, tmp_path)  # judged as data/synth_hi.csv under the root
    assert len(train) == 5 and "synth_hi.csv" in files


def test_synthetic_file_without_lang_is_rejected(tmp_path: Path, base) -> None:
    _write_split(tmp_path, "train", synthetic_frame(3, ["en"], "t"), langs=())
    synthetic_frame(3, ["hi"], "s").drop(columns="lang").to_csv(tmp_path / "synth.csv", index=False)
    cfg = tiny_llm_config(tmp_path, tmp_path, synthetic_files=[str(tmp_path / "synth.csv")])
    with pytest.raises(ValueError, match="lang"):
        load_train_data(cfg, base, tmp_path, tmp_path)


# ---- round L3: synthetic TRAIN rows (cfg.synthetic_files) -------------------------------------------------
# SYNTHETIC fixtures only: toy rows under tmp_path, never the real data/synthetic files.

SYNTH_PATHS = ["data/synthetic/synth_hi.csv", "data/synthetic/synth_bn.csv"]


def _synth_rows(lang: str, n: int = 3) -> pd.DataFrame:
    """Toy synthetic comments with texts no dev fixture uses; row 0 carries a hashtag and a URL to clean."""
    df = synthetic_frame(n, [lang], f"synth_{lang}_")
    df["text"] = [f"{t} synthetic {lang} comment {i}" for i, t in enumerate(df["text"])]
    df.loc[0, "text"] = f"#SaveEarth warming real https://example.com {lang} toy"
    return df.assign(source="synthetic-test", style="short")


def _project(tmp_path: Path) -> tuple[Path, Path]:
    """(root, data dir): en/hi/bn train + dev splits and two synthetic train files under root."""
    data = tmp_path / "data" / "processed"
    data.mkdir(parents=True)
    _write_split(data, "train", synthetic_frame(9, ["en"], "t"))
    _write_split(data, "dev", synthetic_frame(6, ["en"], "d"))
    (tmp_path / "data" / "synthetic").mkdir()
    for lang in ("hi", "bn"):
        _synth_rows(lang).to_csv(tmp_path / "data" / "synthetic" / f"synth_{lang}.csv", index=False)
    return tmp_path, data


def _synth_cfg(tmp_path: Path, **overrides):
    return tiny_llm_config(tmp_path / "model", tmp_path, **{"train_langs": ["en", "hi", "bn"],
                                                            "synthetic_files": SYNTH_PATHS, **overrides})


def test_synthetic_rows_load_into_train_only_cleaned_and_tagged(tmp_path: Path, base) -> None:
    from stance.llm.data import ORIGIN
    from stance.normalize import clean_text
    from stance.split_files import file_sha256

    root, data = _project(tmp_path)
    cfg = _synth_cfg(tmp_path)
    train, files = load_train_data(cfg, base, data, root)
    assert train[ORIGIN].value_counts().to_dict() == {
        "train.csv": 9, "train_hi.csv": 9, "train_bn.csv": 9, "synth_hi.csv": 3, "synth_bn.csv": 3}
    assert files["synth_hi.csv"] == file_sha256(root / SYNTH_PATHS[0])
    assert files["synth_bn.csv"] == file_sha256(root / SYNTH_PATHS[1])
    synth = train[train[ORIGIN].str.startswith("synth_")]
    assert set(synth["lang"]) == {"hi", "bn"} and len(synth) == 6
    raw = _synth_rows("hi").loc[0, "text"]
    cleaned = synth.loc[synth["id"] == "synth_hi_0", "text"].iat[0]
    assert cleaned == clean_text(raw) and cleaned != raw and "#" not in cleaned and "<url>" in cleaned
    frames, dev_files = load_dev_data(cfg, base, data, root)
    for name, df in frames.items():  # dev never sees a synthetic row, and has no provenance column
        assert not set(df["id"]) & set(synth["id"]) and ORIGIN not in df.columns, name
    assert not any(n.startswith("synth_") for f in dev_files.values() for n in f)


def test_synthetic_rows_change_the_train_fingerprint_and_only_through_rows(tmp_path: Path, base) -> None:
    from stance.llm.data import ORIGIN, load_synthetic
    from stance.split_files import frame_fingerprint

    root, data = _project(tmp_path)
    core_cfg = tiny_llm_config(tmp_path / "model", tmp_path, train_langs=["en", "hi", "bn"])
    core, core_files = load_train_data(core_cfg, base, data, root)
    plain, _ = load_split(data, "train", ("en", "hi", "bn"), base)  # no ORIGIN column
    assert frame_fingerprint(core) == frame_fingerprint(plain)  # provenance column never enters the fingerprint
    assert set(core_files) == {"train.csv", "train_hi.csv", "train_bn.csv"}
    with_synth, _ = load_train_data(_synth_cfg(tmp_path), base, data, root)
    assert frame_fingerprint(with_synth) != frame_fingerprint(core)
    synth, _ = load_synthetic(SYNTH_PATHS, base, root)
    assert frame_fingerprint(with_synth) == frame_fingerprint(pd.concat([core, synth]).drop(columns=ORIGIN))


def test_synthetic_file_errors_are_raised_before_training(tmp_path: Path, base) -> None:
    root, data = _project(tmp_path)
    syn = root / "data" / "synthetic"
    with pytest.raises(FileNotFoundError, match="synth_xx"):
        load_train_data(_synth_cfg(tmp_path, synthetic_files=["data/synthetic/synth_xx.csv"]), base, data, root)
    _synth_rows("hi").assign(id="synth_bn_0").head(1).to_csv(syn / "synth_dup.csv", index=False)
    with pytest.raises(ValueError, match="repeat id"):
        load_train_data(_synth_cfg(tmp_path, synthetic_files=[*SYNTH_PATHS, "data/synthetic/synth_dup.csv"]),
                        base, data, root)
    (syn / "extra").mkdir()
    _synth_rows("hi").to_csv(syn / "extra" / "train.csv", index=False)
    with pytest.raises(ValueError, match="share a name"):
        load_train_data(_synth_cfg(tmp_path, synthetic_files=["data/synthetic/extra/train.csv"]), base, data, root)
    empty = _synth_rows("hi")
    empty.loc[1, "text"] = "\x81"  # a C1 control: not blank, but nothing is left after clean_text
    empty.to_csv(syn / "synth_empty.csv", index=False)
    with pytest.raises(ValueError, match="empty after clean_text"):
        load_train_data(_synth_cfg(tmp_path, synthetic_files=["data/synthetic/synth_empty.csv"]), base, data, root)


def test_rows_per_file_lists_every_logged_file() -> None:
    from stance.llm.data import ORIGIN, rows_per_file

    df = synthetic_frame(6, ["en", "hi"], "r").assign(**{ORIGIN: ["a.csv"] * 4 + ["stray.csv"] * 2})
    out = rows_per_file(df, {"a.csv": "sha-a", "b.csv": "sha-b"}, ["FAVOUR", "AGAINST", "NONE"])
    assert out["a.csv"] == {"sha256": "sha-a", "n_rows": 4, "langs": {"en": 2, "hi": 2},
                            "label_counts": {"FAVOUR": 2, "AGAINST": 1, "NONE": 1}}
    assert out["b.csv"]["n_rows"] == 0 and out["stray.csv"]["sha256"] is None and out["stray.csv"]["n_rows"] == 2
    assert rows_per_file(df.drop(columns=ORIGIN), {"a.csv": "x"}, ["FAVOUR"]) is None


def test_assert_no_eval_text_compares_stripped_exact_text() -> None:
    from stance.llm.data import assert_no_eval_text

    rows = pd.DataFrame({"id": ["s1", "s2"], "text": ["unique toy text", "  shared toy text "]})
    dev = {"dev": pd.DataFrame({"id": ["d1"], "text": ["shared toy text"]})}
    with pytest.raises(ValueError, match="s2"):
        assert_no_eval_text(rows, dev, "synthetic train")
    assert_no_eval_text(rows.head(1), dev, "synthetic train")
    assert_no_eval_text(rows.iloc[0:0], dev, "synthetic train")

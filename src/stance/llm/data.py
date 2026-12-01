"""Frames -> prompts -> supervised token sequences for QLoRA, plus split loading and few-shot picks.

Only train*/dev* split files (and train-only synthetic files) are read here. Holdout and test
files are refused (stance.split_files.assert_allowed) and so is anything under the AISoMe test
directory; the gated scripts/predict_llm.py is the only code that reads test inputs.

Train frames from load_train_data carry an extra column ORIGIN (the file name each row was read
from): provenance for the run record (rows per file) and for the synthetic-row leakage check in
stance.llm.train. It is never a feature and never enters the data fingerprint (id, lang, label, text).
Synthetic rows (cfg.synthetic_files) are written by hand/LLM, not by the processed-data pipeline, so
they are passed through stance.normalize.clean_text here, exactly as the processed splits were.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch

from stance.config import TRAIN_LANGS, Config
from stance.llm.config import LLMConfig
from stance.llm.prompt import FewShot, fit_prompt
from stance.llm.verbalizer import Verbalizer
from stance.normalize import clean_text
from stance.split_files import (
    assert_allowed, assert_train_only, file_sha256, load_extra_labelled, load_labelled_split, load_translated_split,
)

IGNORE_INDEX = -100  # label value torch's cross-entropy skips (prompt tokens and padding)
SELECTION_SLICE = "dev"  # the 555-row en+hi+bn dev that early stopping and model selection use
DHORONI_SLICE = "dhoroni_bn"
FORBIDDEN_DIRS = ("aisome2026_test",)
ORIGIN = "origin"  # train frames only: file name each row came from (provenance, never a feature)
log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------- loading

def assert_trainable_path(path: Path) -> None:
    """Refuse holdout*/test* files and anything inside the AISoMe test directory."""
    assert_allowed(path)
    parts = {p.lower() for p in Path(path).parts}
    if parts & set(FORBIDDEN_DIRS):
        raise PermissionError(f"{path}: test-set files are never read by training or selection code")


def load_split(data_dir: Path, split: str, langs: Sequence[str], base: Config, *,
               origin: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """English `<split>.csv` plus `<split>_<lang>.csv` for every other lang; all REQUIRED.

    Returns (frame with id,text,label,lang [+ ORIGIN = file name if `origin`]; {file name: sha256}).
    A missing or incomplete translation raises, so a run can never silently drop a language from
    train or the selection dev.
    """
    data_dir = Path(data_dir)
    parent_path = data_dir / f"{split}.csv"
    assert_trainable_path(parent_path)
    parent = load_labelled_split(parent_path, base, lang="en")
    frames, files = [parent], {parent_path.name: file_sha256(parent_path)}
    for lang in langs:
        if lang == "en":
            continue
        path = data_dir / f"{split}_{lang}.csv"
        assert_trainable_path(path)
        df, note = load_translated_split(path, parent, lang, base)
        if df is None:
            raise FileNotFoundError(f"{split} translation for {lang!r} not usable: {note}")
        frames.append(df)
        files[path.name] = file_sha256(path)
    if origin:
        frames = [df.assign(**{ORIGIN: name}) for df, name in zip(frames, files, strict=True)]
    return pd.concat(frames, ignore_index=True), files


def load_extra(path: Path, base: Config, lang: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """One labelled file (synthetic train rows, the Dhoroni slice); FileNotFoundError if absent.

    `lang` fills the lang column only when the file has none; every lang must be en/hi/bn.
    """
    path = Path(path)
    assert_trainable_path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    df = load_labelled_split(path, base, lang=lang)
    bad = sorted(set(df["lang"]) - set(TRAIN_LANGS))
    if bad:
        raise ValueError(f"{path}: lang values {bad} outside {TRAIN_LANGS}")
    return df, {path.name: file_sha256(path)}


def _resolve(root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def assert_synthetic_path(root: Path, path: str | Path) -> None:
    """PermissionError if a synthetic TRAIN file names an evaluation split or directory.

    stance.split_files.assert_train_only checks the path relative to `root` (the absolute part
    above the project is not judged): no component may start with dev/holdout/test, end in
    '_test' or be the AISoMe test directory. So a dev file (e.g. dev_dhoroni_bn.csv) can never be
    trained on while it is still reported as a held-out slice.
    """
    path, root = Path(path), Path(root)
    resolved = _resolve(root, path)
    try:
        shown = resolved.relative_to(root)
    except ValueError:
        shown = path
    assert_train_only(shown)


def clean_rows(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, int]:
    """(`df` with stance.normalize.clean_text applied to text, rows whose text changed).

    The same cleaning the processed splits and the test inputs went through; ValueError if a text is
    empty after cleaning (a row with nothing left to classify is a data error, not a training example).
    """
    cleaned = df["text"].astype(str).map(clean_text)
    empty = cleaned.str.strip() == ""
    if empty.any():
        raise ValueError(f"{source}: {int(empty.sum())} rows are empty after clean_text, e.g. id "
                         f"{df.loc[empty, 'id'].iat[0]!r}")
    return df.assign(text=cleaned), int((cleaned != df["text"].astype(str)).sum())


def load_synthetic(paths: Sequence[str], base: Config, root: Path) -> tuple[pd.DataFrame | None, dict[str, str]]:
    """Train-only labelled files (cfg.synthetic_files); (rows with ORIGIN = file name, or None; {file name: sha256}).

    Every path is checked with assert_synthetic_path BEFORE any file is read. Each file needs its OWN
    lang column (en/hi/bn on every row; stance.split_files.load_extra_labelled) and unique ids;
    texts are cleaned with clean_text (clean_rows). Raises FileNotFoundError for a missing file and
    ValueError for two files with the same name (records key data files by name) or an id repeated
    across files.
    """
    for path in paths:
        assert_synthetic_path(root, path)
    frames, files = [], {}
    for raw in paths:
        path, name = _resolve(root, raw), file_name(raw)
        assert_trainable_path(path)
        if not path.is_file():
            raise FileNotFoundError(f"synthetic train file {raw} does not exist")
        if name in files:
            raise ValueError(f"two synthetic files are named {name}: run records key data files by name")
        df, changed = clean_rows(load_extra_labelled(path, base), str(raw))
        log.info("synthetic TRAIN file %s: %d rows %s; clean_text changed %d", raw, len(df),
                 df.groupby(["lang", "label"]).size().to_dict(), changed)
        frames.append(df.assign(**{ORIGIN: name}))
        files[name] = file_sha256(path)
    if not frames:
        return None, files
    out = pd.concat(frames, ignore_index=True)
    repeated = out["id"].duplicated()
    if repeated.any():
        raise ValueError(f"synthetic files repeat id {out.loc[repeated, 'id'].iat[0]!r}")
    return out, files


def load_train_data(cfg: LLMConfig, base: Config, data_dir: Path, root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Train rows for cfg.train_langs plus cfg.synthetic_files (train-only); (frame, {file name: sha256}).

    The frame has id, text, label, lang and ORIGIN (file name per row). Synthetic paths are checked
    BEFORE any file is read (load_synthetic). Their rows never reach dev, early stopping or a few-shot
    pool: stance.llm.config allows synthetic_files only for kind llm-qlora, and stance.llm.train
    refuses a synthetic text that equals any dev-slice text.
    """
    for path in cfg.synthetic_files:
        assert_synthetic_path(root, path)
    df, files = load_split(data_dir, "train", cfg.train_langs, base, origin=True)
    synthetic, synthetic_files = load_synthetic(cfg.synthetic_files, base, root)
    clash = sorted(set(files) & set(synthetic_files))
    if clash:
        raise ValueError(f"synthetic files {clash} share a name with a train split file")
    files.update(synthetic_files)
    frames = [df] if synthetic is None else [df, synthetic]
    return pd.concat(frames, ignore_index=True), files


def assert_no_eval_text(rows: pd.DataFrame, eval_frames: Mapping[str, pd.DataFrame], what: str) -> None:
    """ValueError if any of `rows` has a text (whitespace-stripped, exact) equal to a text in an eval frame.

    Exact-string only: a near-duplicate or a translation of an eval text is NOT detected.
    """
    if rows.empty:
        return
    texts = set()
    for df in eval_frames.values():
        texts.update(df["text"].astype(str).str.strip())
    leaked = rows["text"].astype(str).str.strip().isin(texts)
    if leaked.any():
        raise ValueError(f"{int(leaked.sum())} {what} rows repeat a dev/eval-slice text, e.g. id "
                         f"{rows.loc[leaked, 'id'].iat[0]!r}")


def rows_per_file(df: pd.DataFrame, files: Mapping[str, str], labels: Sequence[str]) -> dict[str, dict] | None:
    """{file name: {sha256, n_rows, langs, label_counts}} per train file; None if `df` has no ORIGIN column.

    Every logged file is listed (counts are the rows of `df`, i.e. after any --limit, so a file with
    no row left reports 0); a file that rows came from but the caller did not log gets sha256 None.
    """
    if ORIGIN not in df.columns:
        return None
    origins = df[ORIGIN].astype(str)
    names = list(files) + sorted(set(origins) - set(files))
    out = {}
    for name in names:
        part = df[origins == name]
        out[name] = {"sha256": files.get(name), "n_rows": len(part),
                     "langs": {str(k): int(v) for k, v in part["lang"].value_counts().sort_index().items()},
                     "label_counts": {lab: int((part["label"] == lab).sum()) for lab in labels}}
    return out


def file_name(path: str | Path) -> str:
    """The file name of a config path, '/' or '\\' separated alike (records key data files by name)."""
    return PurePosixPath(str(path).replace("\\", "/")).name


def synthetic_names(cfg: LLMConfig) -> set[str]:
    """File names of cfg.synthetic_files (the ORIGIN values of their rows)."""
    return {file_name(p) for p in cfg.synthetic_files}


def load_dev_data(cfg: LLMConfig, base: Config, data_dir: Path, root: Path
                  ) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
    """{'dev': en + cfg.dev_langs selection dev, 'dhoroni_bn': proxy (only if cfg.eval_dhoroni)}."""
    dev, files = load_split(data_dir, "dev", cfg.dev_langs, base)
    frames, all_files = {SELECTION_SLICE: dev}, {SELECTION_SLICE: files}
    if cfg.eval_dhoroni:
        frames[DHORONI_SLICE], all_files[DHORONI_SLICE] = load_extra(_resolve(root, cfg.dhoroni_dev), base, lang="bn")
    return frames, all_files


def limit_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Smoke runs only: at most n rows, round-robin over (lang, label) cells so no class drops out."""
    shuffled = df.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby(["lang", "label"], sort=True).cumcount()
    return shuffled.assign(_r=rank).sort_values("_r", kind="stable").head(n).drop(columns="_r").reset_index(drop=True)


# ------------------------------------------------------------------------------- prompts

def select_few_shot(pool: pd.DataFrame, per_class: int, seed: int, labels: Sequence[str]) -> pd.DataFrame:
    """`per_class` TRAIN rows per label, seeded, in a seeded shuffled order (no label-ordered recency)."""
    rng = np.random.default_rng(seed)
    picks = []
    for lab in labels:
        rows = pool.index[pool["label"] == lab].to_numpy()
        if len(rows) < per_class:
            raise ValueError(f"few-shot pool has {len(rows)} rows for {lab}, need {per_class}")
        picks.extend(rng.choice(rows, size=per_class, replace=False).tolist())
    order = rng.permutation(len(picks))
    return pool.loc[[picks[i] for i in order], ["id", "text", "label", "lang"]].reset_index(drop=True)


def few_shot_pairs(shots: pd.DataFrame, answers: Mapping[str, str]) -> list[tuple[str, str]]:
    """(text, answer word) pairs for stance.llm.prompt.build_messages."""
    return [(str(t), answers[lab]) for t, lab in zip(shots["text"], shots["label"])]


def build_prompts(df: pd.DataFrame, tokenizer, cfg: LLMConfig, *, max_len: int, few_shot: FewShot = (),
                  reserve: int = 0) -> tuple[list[str], list[bool]]:
    """Rendered prompts for every row (comment cut to fit `max_len - reserve`) and truncated flags."""
    out = [fit_prompt(tokenizer, str(t), cfg.claim, max_len, few_shot=few_shot, answers=cfg.answers,
                      reserve=reserve) for t in df["text"]]
    return [p for p, _ in out], [cut for _, cut in out]


def encode_sft(df: pd.DataFrame, tokenizer, verbalizer: Verbalizer, cfg: LLMConfig) -> list[dict]:
    """One supervised example per row: prompt tokens get IGNORE_INDEX, answer + end-of-turn are targets.

    Each dict holds input_ids, labels (python lists), class_idx (label position in cfg.labels) and
    truncated (bool). The comment is cut so prompt + longest answer + end-of-turn <= max_len_train.
    With cfg.label_head == 'label_rows' the sequence is the prompt only (every label IGNORE_INDEX):
    the head's last-position logits are scored against class_idx, so nothing is appended.
    """
    rows_head = cfg.label_head == "label_rows"
    reserve = 0 if rows_head else verbalizer.max_answer_len + 1
    prompts, cut = build_prompts(df, tokenizer, cfg, max_len=cfg.max_len_train, reserve=reserve)
    class_idx = {lab: i for i, lab in enumerate(cfg.labels)}
    examples = []
    for prompt, truncated, label in zip(prompts, cut, df["label"]):
        prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        target = [] if rows_head else verbalizer.target_ids(label)
        examples.append({
            "input_ids": prompt_ids + target,
            "labels": [IGNORE_INDEX] * len(prompt_ids) + target,
            "class_idx": class_idx[label],
            "truncated": truncated,
        })
    return examples


def collate(batch: Sequence[dict], pad_id: int) -> dict[str, torch.Tensor]:
    """LEFT-pad a batch so every row ends at the last position (answer + end-of-turn at the end).

    Returns input_ids, attention_mask, position_ids (counted from each row's first real token, so
    padding never shifts RoPE positions), labels (IGNORE_INDEX on padding), answer_first (bool mask
    of each row's first supervised token) and class_idx.
    """
    width = max(len(ex["input_ids"]) for ex in batch)
    n = len(batch)
    input_ids = torch.full((n, width), pad_id, dtype=torch.long)
    labels = torch.full((n, width), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((n, width), dtype=torch.long)
    for i, ex in enumerate(batch):
        size = len(ex["input_ids"])
        input_ids[i, width - size:] = torch.tensor(ex["input_ids"], dtype=torch.long)
        labels[i, width - size:] = torch.tensor(ex["labels"], dtype=torch.long)
        attention[i, width - size:] = 1
    supervised = labels != IGNORE_INDEX
    first = supervised & (supervised.cumsum(dim=1) == 1)
    return {
        "input_ids": input_ids,
        "attention_mask": attention,
        "position_ids": (attention.cumsum(dim=1) - 1).clamp(min=0),
        "labels": labels,
        "answer_first": first,
        "class_idx": torch.tensor([ex["class_idx"] for ex in batch], dtype=torch.long),
    }


def bucketed_batches(lengths: Sequence[int], batch_size: int, bucket: int,
                     seed: int | Sequence[int]) -> list[list[int]]:
    """Row indices grouped into batches: a seeded shuffle, then (if bucket > 0) each run of `bucket`
    rows is sorted by length, cut into batches and the batch order inside the run is shuffled.

    Rows of similar length share a batch (less left-padding) while the data order stays random at
    the scale of `bucket`. Every row appears exactly once; with bucket a multiple of batch_size the
    batch count is ceil(n / batch_size), as without bucketing.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths)).tolist()
    if bucket <= 0:
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    batches: list[list[int]] = []
    for start in range(0, len(order), bucket):
        run = sorted(order[start:start + bucket], key=lambda i: lengths[i])
        group = [run[i:i + batch_size] for i in range(0, len(run), batch_size)]
        batches.extend(group[j] for j in rng.permutation(len(group)))
    return batches


def oversample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """TRAIN only: within each language, resample every label (with replacement) up to that
    language's largest label count. Original rows are all kept; added copies repeat their ids."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, group in df.groupby("lang", sort=True):
        counts = group["label"].value_counts()
        target = int(counts.max())
        for lab in sorted(counts.index):
            rows = group[group["label"] == lab]
            parts.append(rows)
            extra = target - len(rows)
            if extra > 0:
                parts.append(rows.iloc[rng.integers(0, len(rows), size=extra)])
    return pd.concat(parts, ignore_index=True)

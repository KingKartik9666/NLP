"""Pipeline step 9: majority-class and TF-IDF + linear SVM baselines, scored on dev only.

Run (CPU only; safe while the GPU translates):
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\run_baselines.py

Variants (settings in configs/baselines.yaml, model hyperparameters in configs/models/tfidf.yaml):
  1. majority           DummyClassifier(most_frequent) fit on English train; scored on dev en plus
                        every complete dev translation (its labels are the English gold).
  2. tfidf train=en     English train -> dev en.                                   (all seeds)
  3. tfidf translate-train
                        English train + complete train_{hi,bn} translations -> dev en + complete
                        dev_{hi,bn}. Skipped until at least one train translation is complete.
  4. tfidf translate-test
                        English train -> English back-translations of dev_hi/dev_bn
                        (backtranslated_dev_pattern). Skipped while those files do not exist; this
                        script never creates them.
A translation file is used only when its base ids equal the parent split's ids exactly and no text
is empty (stance.split_files.load_translated_split), so a file still being written is skipped.
Holdout and test files are never read (stance.split_files.assert_allowed). Every run is appended
to ml_pipeline/runs.jsonl (schema: stance.runlog); the numbers printed at the end are read back
from that file.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier

from stance.config import Config, load_config
from stance.metrics import evaluate
from stance.models.tfidf import TfidfConfig, TfidfSvm, load_tfidf_config
from stance.runlog import append_run, config_id, make_record, read_runs
from stance.split_files import file_sha256, load_labelled_split, load_translated_split

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("run_baselines")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    train_file: str
    dev_file: str
    translated_langs: tuple[str, ...]
    translated_pattern: str
    backtranslated_dev_pattern: str
    seeds: tuple[int, ...]
    tfidf_config: Path
    runs_path: Path


def load_settings(path: Path, root: Path) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Settings(
        data_dir=root / raw["data_dir"],
        train_file=raw["train_file"],
        dev_file=raw["dev_file"],
        translated_langs=tuple(raw["translated_langs"]),
        translated_pattern=raw["translated_pattern"],
        backtranslated_dev_pattern=raw["backtranslated_dev_pattern"],
        seeds=tuple(int(s) for s in raw["seeds"]),
        tfidf_config=root / raw["tfidf_config"],
        runs_path=root / raw["runs_path"],
    )


@dataclass(frozen=True)
class Split:
    """Rows (id, text, label, lang) plus the source files they came from (name -> sha256)."""

    frame: pd.DataFrame
    files: dict[str, str]

    def describe(self) -> dict:
        return {
            "files": dict(self.files),
            "n_rows": int(len(self.frame)),
            "langs": {k: int(v) for k, v in self.frame["lang"].value_counts().sort_index().items()},
        }


def combine(parts: Sequence[tuple[pd.DataFrame, Path]]) -> Split:
    frame = pd.concat([df for df, _ in parts], ignore_index=True)
    if frame["id"].duplicated().any():
        raise ValueError("duplicate ids after combining split files")
    return Split(frame, {p.name: file_sha256(p) for _, p in parts})


@dataclass(frozen=True)
class Variant:
    key: str
    model: str  # 'majority' | 'tfidf'
    name: str
    train: Split
    dev: Split
    seeds: tuple[int, ...]


Predictor = Callable[[list[str], list[str], list[str], int], list[str]]


def predict_majority(train_x: list[str], train_y: list[str], dev_x: list[str], seed: int) -> list[str]:
    clf = DummyClassifier(strategy="most_frequent").fit([[0]] * len(train_y), train_y)
    return [str(p) for p in clf.predict([[0]] * len(dev_x))]


def tfidf_predictor(tcfg: TfidfConfig) -> Predictor:
    def predict(train_x: list[str], train_y: list[str], dev_x: list[str], seed: int) -> list[str]:
        return TfidfSvm(tcfg, seed=seed).fit(train_x, train_y).predict(dev_x)

    return predict


RunKey = tuple[str, int]  # (config_id, seed)


def logged_keys(runs_path: Path) -> set[RunKey]:
    return {(r["config_id"], r["seed"]) for r in read_runs(runs_path) if "config_id" in r and "seed" in r}


def run_variant(
    variant: Variant, predict: Predictor, params: dict, cfg: Config, runs_path: Path, logged: set[RunKey]
) -> tuple[list[RunKey], int]:
    """Fit + score one variant per seed and append each run, unless that (config_id, seed) is already
    logged (same params and same data-file hashes), so an unchanged rerun is a no-op.
    Returns (keys of all its runs, number newly logged).
    """
    tr, dv = variant.train.frame, variant.dev.frame
    keys: list[RunKey] = []
    n_new = 0
    for seed in variant.seeds:
        config = {
            "variant": variant.key,
            "params": params,
            "labels": list(cfg.labels),
            "train_files": variant.train.files,
            "dev_files": variant.dev.files,
            "seed": seed,
        }
        key = (config_id(config), seed)
        keys.append(key)
        if key in logged:
            continue
        pred = predict(tr["text"].tolist(), tr["label"].tolist(), dv["text"].tolist(), seed)
        metrics = evaluate(dv["label"].tolist(), pred, cfg.labels, langs=dv["lang"].tolist())
        rec = make_record(
            model=variant.model,
            name=variant.name,
            config=config,
            train=variant.train.describe(),
            dev=variant.dev.describe(),
            metrics=metrics,
            notes="step 9 baseline; dev only",
        )
        append_run(runs_path, rec)
        logged.add(key)
        n_new += 1
    return keys, n_new


def _translations(
    split: str, parent: pd.DataFrame, s: Settings, cfg: Config, pattern: str, notes: list[str]
) -> list[tuple[pd.DataFrame, Path]]:
    found = []
    for lang in s.translated_langs:
        path = s.data_dir / pattern.format(split=split, lang=lang)
        df, note = load_translated_split(path, parent, lang, cfg)
        if df is None:
            notes.append(f"skip {note}")
            log.warning("skipping %s", note)
        else:
            found.append((df, path))
    return found


def build_variants(s: Settings, cfg: Config, notes: list[str]) -> list[Variant]:
    train_path, dev_path = s.data_dir / s.train_file, s.data_dir / s.dev_file
    train_en, dev_en = load_labelled_split(train_path, cfg), load_labelled_split(dev_path, cfg)
    overlap = set(train_en["id"]) & set(dev_en["id"])
    if overlap:
        raise ValueError(f"train and dev share ids: {sorted(overlap)[:5]}")
    train_tr = _translations("train", train_en, s, cfg, s.translated_pattern, notes)
    dev_tr = _translations("dev", dev_en, s, cfg, s.translated_pattern, notes)
    dev_bt = _translations("dev", dev_en, s, cfg, s.backtranslated_dev_pattern, notes)

    en_train = combine([(train_en, train_path)])
    en_dev = combine([(dev_en, dev_path)])
    all_dev = combine([(dev_en, dev_path), *dev_tr])
    first_seed = s.seeds[:1]
    variants = [
        Variant("majority", "majority", "majority (most_frequent)", en_train, all_dev, first_seed),
        Variant("tfidf_en", "tfidf", "tfidf train=en", en_train, en_dev, s.seeds),
    ]
    if train_tr:
        langs = "+".join(df["lang"].iat[0] for df, _ in train_tr)
        variants.append(
            Variant(
                "tfidf_translate_train", "tfidf", f"tfidf translate-train train=en+{langs}",
                combine([(train_en, train_path), *train_tr]), all_dev, s.seeds,
            )
        )
    else:
        notes.append("skip variant 3 (translate-train): no complete train translation yet")
    if dev_bt:
        variants.append(
            Variant("tfidf_translate_test", "tfidf", "tfidf translate-test train=en",
                    en_train, combine(dev_bt), s.seeds)
        )
    else:
        notes.append("skip variant 4 (translate-test): no complete English back-translation of dev_hi/dev_bn")
    return variants


def _params(tcfg: TfidfConfig) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(tcfg).items()}


def summarize(runs_path: Path, keys: Sequence[RunKey]) -> list[str]:
    """One line per (config_id, seed) of this invocation, read back from runs.jsonl (latest record)."""
    latest = {(r.get("config_id"), r.get("seed")): r for r in read_runs(runs_path)}
    lines = []
    for key in keys:
        r = latest[key]
        m = r["dev"]["metrics"]
        per_lang = " ".join(f"{g}={v['macro_f1']:.4f}" for g, v in m["per_language"].items())
        recall = " ".join(f"{k}={v['recall']:.3f}" for k, v in m["per_class"].items())
        lines.append(
            f"{r['name']:<45} seed={r['seed']:<3} n_dev={m['support']:<4} macroF1={m['macro_f1']:.4f} "
            f"balAcc={m['balanced_accuracy']:.4f} acc={m['accuracy']:.4f} | recall {recall} | F1 {per_lang}"
        )
    return lines


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--settings", type=Path, default=root / "configs" / "baselines.yaml")
    ap.add_argument("--config", type=Path, default=root / "configs" / "default.yaml")
    ap.add_argument("--runs", type=Path, default=None, help="override runs_path from settings")
    args = ap.parse_args(argv)
    s = load_settings(args.settings, root)
    runs_path = args.runs or s.runs_path
    cfg = load_config(args.config)
    tcfg = load_tfidf_config(s.tfidf_config)

    notes: list[str] = []
    keys: list[RunKey] = []
    n_new = 0
    logged = logged_keys(runs_path)
    for v in build_variants(s, cfg, notes):
        if v.model == "majority":
            k, n = run_variant(v, predict_majority, {"strategy": "most_frequent"}, cfg, runs_path, logged)
        else:
            k, n = run_variant(v, tfidf_predictor(tcfg), _params(tcfg), cfg, runs_path, logged)
        keys += k
        n_new += n
    lines = summarize(runs_path, keys)
    print(f"logged {n_new} new runs to {runs_path} ({len(keys) - n_new} already logged, not rerun)")
    print("\n".join(lines))
    if notes:
        print("notes:\n  " + "\n  ".join(notes))
    return {"keys": keys, "n_new": n_new, "notes": notes, "lines": lines}


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    main(sys.argv[1:])

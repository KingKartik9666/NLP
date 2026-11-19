"""Pipeline step 7: IndicTrans2 translations of the frozen splits and of the test INPUTS.

Run:
    k:\\NLP\\.venv\\Scripts\\python.exe -X utf8 k:\\NLP\\scripts\\translate_all.py

Writes (data/processed/):
    {train,dev,holdout}_{hi,bn}.csv  en -> hi/bn copies: id '<id>#hi' / '<id>#bn', same label/source/group,
                                     lang = hi/bn, text = translation. Translations of holdout ids only
                                     ever go to holdout_*.csv (the split partition is kept by construction).
    dev_{hi,bn}_en.csv               hi/bn -> en back-translations of dev_{hi,bn}.csv (same ids and lang;
                                     text = English), for the TF-IDF translate-test baseline on dev.
    test_en.csv                      hi/bn -> en of test_inputs.csv: same columns and order, text = English
                                     translation, lang = the comment's ORIGINAL language; blank stays blank.
                                     Inputs only: nothing here labels, scores or tunes on the test comments.
    translation_log.csv              one row per output row: segments, source tokens, flags, output script.
    translate_all.stats.json         counts, timings, throughput, GPU peak memory, flags, settings.
Cache: data/cache/translations.jsonl, keyed by sha256(text, src, tgt, model, revision, dtype, beams,
max_length, budget, split policy). Re-running skips cached rows, so an interrupted run resumes; new rows
are appended after every chunk. Models are read from the local HF cache only (HF_HUB_OFFLINE=1 unless
the caller sets it), at the revisions pinned in configs/translate.yaml.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from stance.normalize import detect_script  # noqa: E402
from stance.split import load_split_frame  # noqa: E402
from stance.translate import (  # noqa: E402
    FLORES, TranslationCache, TranslationResult, Translator, cache_key, load_translate_config,
    load_translator)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SPLITS = ("train", "dev", "holdout")
TARGETS = ("hi", "bn")
EXPECTED_SCRIPT = {"hi": "devanagari", "bn": "bengali", "en": "latin"}
CHUNK_ROWS = 512  # rows per translate call; the cache is flushed after each chunk

log = logging.getLogger("translate_all")


def translate_job(translator: Translator, cache: TranslationCache, texts: list[str], src: str, tgt: str,
                  chunk_rows: int) -> dict:
    """Translate the distinct non-cached texts of one (src, tgt) job into the cache; return job stats."""
    s, t = FLORES[src], FLORES[tgt]
    settings = translator.settings
    distinct = sorted({x for x in texts})
    todo = [x for x in distinct if cache.get(cache_key(x, s, t, settings)) is None]
    seg0, gen0 = translator.stats["segments"], translator.stats["generate_s"]
    t0 = time.perf_counter()
    for i in range(0, len(todo), chunk_rows):
        chunk = todo[i:i + chunk_rows]
        results = translator.translate_detailed(chunk, s, t)
        cache.put_many([(cache_key(x, s, t, settings), x, s, t, r) for x, r in zip(chunk, results)])
        log.info("%s->%s: %d/%d new rows done (%.0f s)", src, tgt, min(i + chunk_rows, len(todo)), len(todo),
                 time.perf_counter() - t0)
    wall = time.perf_counter() - t0
    segments = translator.stats["segments"] - seg0
    return {"src": src, "tgt": tgt, "rows": len(texts), "distinct_texts": len(distinct),
            "translated_now": len(todo), "from_cache": len(distinct) - len(todo), "segments_translated": segments,
            "wall_s": round(wall, 2), "generate_s": round(translator.stats["generate_s"] - gen0, 2),
            "rows_per_s": round(len(todo) / wall, 2) if todo and wall else None,
            "segments_per_s": round(segments / wall, 2) if segments and wall else None}


def lookup(translator: Translator, cache: TranslationCache, texts: list[str], src: str, tgt: str) -> list[TranslationResult]:
    s, t = FLORES[src], FLORES[tgt]
    out = [cache.get(cache_key(x, s, t, translator.settings)) for x in texts]
    missing = sum(r is None for r in out)
    if missing:
        raise RuntimeError(f"{missing} rows of {src}->{tgt} are missing from the cache after translation")
    return out  # type: ignore[return-value]


def log_rows(ids: list[str], split: str, src: str, tgt: str, sources: list[str],
             results: list[TranslationResult]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": ids, "split": split, "src_lang": src, "tgt_lang": tgt,
        "src_blank": [not x.strip() for x in sources],
        "out_blank": [not r.text.strip() for r in results],
        "n_segments": [r.n_segments for r in results],
        "max_src_tokens": [r.max_src_tokens for r in results],
        "hit_max_length": [r.hit_max_length for r in results],
        "src_truncated": [r.src_truncated for r in results],
        "out_script": [detect_script(r.text) for r in results],
        "src_chars": [len(x) for x in sources], "out_chars": [len(r.text) for r in results]})


def summarise_flags(df: pd.DataFrame, expected: str) -> dict:
    nonblank = df[~df["src_blank"]]
    return {"rows": int(len(df)), "blank_inputs": int(df["src_blank"].sum()),
            "empty_outputs_for_nonblank_input": int(nonblank["out_blank"].sum()),
            "multi_segment_rows": int((nonblank["n_segments"] > 1).sum()),
            "max_segments": int(nonblank["n_segments"].max()) if len(nonblank) else 0,
            "max_src_tokens": int(nonblank["max_src_tokens"].max()) if len(nonblank) else 0,
            "hit_max_length": int(nonblank["hit_max_length"].sum()),
            "src_truncated": int(nonblank["src_truncated"].sum()),
            "expected_script": expected,
            "out_script_counts": {k: int(v) for k, v in nonblank["out_script"].value_counts().sort_index().items()}}


def gpu_peak(device: str) -> dict:
    if not device.startswith("cuda"):
        return {}
    return {"max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}


def release(translator: Translator) -> None:
    del translator.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "translate.yaml"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_translate_config(args.config)
    cache = TranslationCache(ROOT / cfg.cache_path)
    log.info("cache %s: %d rows", cfg.cache_path, len(cache))
    started = time.perf_counter()
    stats: dict = {"date": datetime.now().isoformat(timespec="seconds"), "device": args.device,
                   "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
                   "jobs": [], "outputs": {}, "gpu_peak": {}}
    logs: list[pd.DataFrame] = []

    # ---------------- en -> hi / bn for train, dev, holdout
    frames = {s: load_split_frame(PROC / f"{s}.csv") for s in SPLITS}
    english = [x for s in SPLITS for x in frames[s]["text"].tolist()]
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    translator = load_translator("en-indic", device=args.device, cfg=cfg)
    stats["load_s"] = {"en-indic": round(time.perf_counter() - t0, 2)}
    stats["settings"] = {"en-indic": translator.settings}
    for tgt in TARGETS:
        stats["jobs"].append(translate_job(translator, cache, english, "en", tgt, args.chunk_rows))
        for split in SPLITS:
            df = frames[split]
            results = lookup(translator, cache, df["text"].tolist(), "en", tgt)
            out = pd.DataFrame({"id": df["id"] + f"#{tgt}", "text": [r.text for r in results],
                                "label": df["label"], "source": df["source"], "group": df["group"], "lang": tgt})
            path = PROC / f"{split}_{tgt}.csv"
            out.to_csv(path, index=False, encoding="utf-8")
            lg = log_rows(out["id"].tolist(), split, "en", tgt, df["text"].tolist(), results)
            logs.append(lg)
            stats["outputs"][path.name] = summarise_flags(lg, EXPECTED_SCRIPT[tgt])
    stats["gpu_peak"]["en-indic"] = gpu_peak(args.device)
    stats["oom_retries"] = {"en-indic": translator.stats["oom_retries"]}
    release(translator)

    # ---------------- hi / bn -> en for the test INPUTS (no labels exist; inputs only)
    test = pd.read_csv(PROC / "test_inputs.csv", dtype=str, keep_default_na=False)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    translator = load_translator("indic-en", device=args.device, cfg=cfg)
    stats["load_s"]["indic-en"] = round(time.perf_counter() - t0, 2)
    stats["settings"]["indic-en"] = translator.settings
    english_out = pd.Series([""] * len(test), index=test.index, dtype=object)
    for src in TARGETS:
        part = test[test["lang"] == src]
        stats["jobs"].append(translate_job(translator, cache, part["text"].tolist(), src, "en", args.chunk_rows))
        results = lookup(translator, cache, part["text"].tolist(), src, "en")
        english_out.loc[part.index] = [r.text for r in results]
        lg = log_rows(part["id"].tolist(), "test", src, "en", part["text"].tolist(), results)
        logs.append(lg)
        stats["outputs"][f"test_en.csv[{src}]"] = summarise_flags(lg, "latin")
    other = test[~test["lang"].isin(TARGETS)]
    if len(other):
        raise RuntimeError(f"test_inputs.csv has unexpected languages {sorted(other['lang'].unique())}")
    test_en = test.copy()
    test_en["text"] = english_out.where(test["text"].str.strip() != "", "")  # blanks stay blank
    test_en.to_csv(PROC / "test_en.csv", index=False, encoding="utf-8")

    # ---------------- dev_{hi,bn} -> en back-translations (TF-IDF translate-test baseline on dev)
    for src in TARGETS:
        dev_tr = pd.read_csv(PROC / f"dev_{src}.csv", dtype=str, keep_default_na=False)
        stats["jobs"].append(translate_job(translator, cache, dev_tr["text"].tolist(), src, "en", args.chunk_rows))
        results = lookup(translator, cache, dev_tr["text"].tolist(), src, "en")
        bt = dev_tr.copy()
        bt["text"] = [r.text for r in results]  # same ids '<id>#<src>' and lang = src; text = English
        path = PROC / f"dev_{src}_en.csv"
        bt.to_csv(path, index=False, encoding="utf-8")
        lg = log_rows(bt["id"].tolist(), "dev_backtranslation", src, "en", dev_tr["text"].tolist(), results)
        logs.append(lg)
        stats["outputs"][path.name] = summarise_flags(lg, "latin")
    stats["gpu_peak"]["indic-en"] = gpu_peak(args.device)
    stats["oom_retries"]["indic-en"] = translator.stats["oom_retries"]
    release(translator)

    pd.concat(logs, ignore_index=True).to_csv(PROC / "translation_log.csv", index=False, encoding="utf-8")
    stats["total_s"] = round(time.perf_counter() - started, 2)
    stats["cache_rows_after"] = len(TranslationCache(ROOT / cfg.cache_path))
    (PROC / "translate_all.stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("done in %.0f s; stats in %s", stats["total_s"], PROC / "translate_all.stats.json")
    print(json.dumps({k: stats[k] for k in ("jobs", "gpu_peak", "total_s", "oom_retries")}, indent=2))


if __name__ == "__main__":
    main()

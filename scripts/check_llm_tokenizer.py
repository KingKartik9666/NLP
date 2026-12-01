"""Offline, CPU-only check of an LLM config's tokenizer, verbalizer and checkpoint layout; reads NO weights.

    set HF_HOME=K:\\hf_cache
    set HF_HUB_OFFLINE=1
    set CUDA_VISIBLE_DEVICES=
    python -X utf8 scripts/check_llm_tokenizer.py --config configs/llm/gemma3_4b_zeroshot.yaml --rows 20

Loads only the tokenizer and config.json at the config's pinned revision and prints one JSON object:
  model      the model class the pipeline builds (with text_only: the causal LM of the checkpoint's text
             sub-config) and its parameter count, from a model built on the meta device (no memory)
  verbalizer answer token ids / pieces in the chat-template context, distinct first ids, end-of-turn id
  prompt     the rendered prompt of an empty comment and its token count (instruction overhead)
  dev_rows   comment and full-prompt token counts for the first --rows rows of every non-English
             selection-dev language (dev_<lang>.csv; train/dev files only, read through stance.llm.data)
  checkpoint every parameter of that model must be found in the checkpoint after TEXT_ONLY_KEY_MAPPING
             (text_only) with the shape in the safetensors HEADER (headers only; no tensor is read)
Writes nothing. Exit 1 if the verbalizer cannot be built or a parameter is missing or mis-shaped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _abs(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/llm/<name>.yaml")
    p.add_argument("--rows", type=int, default=20, help="dev rows per non-English language")
    p.add_argument("--base-config", default="configs/default.yaml")
    p.add_argument("--data-dir", default="data/processed")
    return p.parse_args(argv)


def verbalizer_info(tokenizer, cfg) -> dict:
    from stance.llm.verbalizer import build_verbalizer

    v = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
    return {
        "first_ids": dict(zip(v.labels, v.first_ids)),
        "first_pieces": {lab: tokenizer.convert_ids_to_tokens(v.answer_ids[lab][0]) for lab in v.labels},
        "answer_ids": {lab: list(ids) for lab, ids in v.answer_ids.items()},
        "answer_pieces": {lab: tokenizer.convert_ids_to_tokens(list(ids)) for lab, ids in v.answer_ids.items()},
        "distinct_first_ids": len(set(v.first_ids)) == len(v.first_ids),
        "eot_token": cfg.eot_token, "eot_id": v.eot_id,
        "eos_token": tokenizer.eos_token, "eos_id": tokenizer.eos_token_id,
    }


def prompt_info(tokenizer, cfg) -> dict:
    from stance.llm.prompt import build_messages, n_tokens, render_prompt

    empty = render_prompt(tokenizer, build_messages("", cfg.claim, answers=cfg.answers))
    ids = tokenizer(empty, add_special_tokens=False)["input_ids"]
    bos = tokenizer.bos_token_id
    return {"empty_comment_prompt": empty, "overhead_tokens": n_tokens(tokenizer, empty),
            "bos_count": None if bos is None else ids.count(bos)}


def dev_rows(tokenizer, cfg, data_dir: Path, base_config: Path, rows: int) -> dict:
    """{lang: {rows: [{id, comment_tokens, prompt_tokens, truncated}], mean/max ...}} for non-English dev langs."""
    from stance.config import load_config
    from stance.llm.data import load_split
    from stance.llm.prompt import fit_prompt, n_tokens

    dev, _ = load_split(data_dir, "dev", cfg.dev_langs, load_config(base_config))
    out = {}
    for lang in (g for g in cfg.dev_langs if g != "en"):
        part = dev[dev["lang"] == lang].head(rows)
        items = []
        for rid, text in zip(part["id"], part["text"]):
            prompt, cut = fit_prompt(tokenizer, str(text), cfg.claim, cfg.max_len_infer, answers=cfg.answers)
            items.append({"id": rid, "comment_tokens": len(tokenizer(str(text), add_special_tokens=False)["input_ids"]),
                          "prompt_tokens": n_tokens(tokenizer, prompt), "truncated": cut})
        comments = [it["comment_tokens"] for it in items]
        out[lang] = {"n": len(items), "comment_tokens_mean": round(sum(comments) / len(comments), 1) if comments else None,
                     "comment_tokens_max": max(comments, default=None),
                     "prompt_tokens_max": max((it["prompt_tokens"] for it in items), default=None), "rows": items}
    return out


def _rename(key: str, mapping: dict[str, str]) -> str:
    for pattern, repl in mapping.items():
        key = re.sub(pattern, repl, key)
    return key


def checkpoint_info(cfg) -> dict:
    """Model class + parameter count (meta device) and checkpoint key/shape coverage from headers only."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.utils import cached_file

    from stance.llm.model import TEXT_ONLY_KEY_MAPPING, checkpoint_text_config

    text_config = checkpoint_text_config(cfg)  # the refusals of the real loader (dtype, text_only) apply here too
    build = text_config if text_config is not None else AutoConfig.from_pretrained(cfg.model_name, revision=cfg.revision)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(build)
    expected = {name: tuple(p.shape) for name, p in model.named_parameters()}  # a tied head is listed once

    def local(filename: str) -> str | None:
        return cached_file(cfg.model_name, filename, revision=cfg.revision, local_files_only=True,
                           _raise_exceptions_for_missing_entries=False)

    index = local("model.safetensors.index.json")
    if index is not None:
        weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = {}
        single = local("model.safetensors")
        if single is not None:
            with safe_open(single, framework="pt", device="cpu") as handle:
                weight_map = dict.fromkeys(handle.keys(), "model.safetensors")
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(local(shard), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                shapes[key] = tuple(handle.get_slice(key).get_shape())  # header only
    mapping = TEXT_ONLY_KEY_MAPPING if cfg.text_only else {}
    renamed = {_rename(key, mapping): key for key in weight_map}
    missing = sorted(n for n in expected if n not in renamed)
    mismatched = sorted(f"{n}: model {expected[n]} vs checkpoint {shapes[renamed[n]]}" for n in expected
                        if n in renamed and shapes[renamed[n]] != expected[n])
    unloaded = Counter(".".join(k.split(".")[:2]) for k in weight_map if _rename(k, mapping) not in expected)
    return {"model_class": type(model).__name__, "model_type": build.model_type, "text_only": cfg.text_only,
            "parameters": sum(p.numel() for p in model.parameters()), "tensors": len(expected),
            "tie_word_embeddings": bool(getattr(build, "tie_word_embeddings", False)),
            "checkpoint_tensors": len(weight_map), "missing": missing, "mismatched": mismatched,
            "unloaded_prefixes": dict(sorted(unloaded.items()))}


def check(config_path: Path, *, rows: int, data_dir: Path, base_config: Path) -> dict:
    from stance.llm.config import load_llm_config
    from stance.llm.model import load_tokenizer

    cfg = load_llm_config(config_path)
    tokenizer = load_tokenizer(cfg.model_name, cfg.revision)
    return {"config": cfg.name, "model_name": cfg.model_name, "revision": cfg.revision,
            "tokenizer": type(tokenizer).__name__, "vocab": len(tokenizer),
            "checkpoint": checkpoint_info(cfg), "verbalizer": verbalizer_info(tokenizer, cfg),
            "prompt": prompt_info(tokenizer, cfg), "dev_rows": dev_rows(tokenizer, cfg, data_dir, base_config, rows)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = check(_abs(args.config), rows=args.rows, data_dir=_abs(args.data_dir), base_config=_abs(args.base_config))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    ck = out["checkpoint"]
    return 0 if out["verbalizer"]["distinct_first_ids"] and not ck["missing"] and not ck["mismatched"] else 1


if __name__ == "__main__":
    sys.exit(main())

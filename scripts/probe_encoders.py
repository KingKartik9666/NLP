"""Probe candidate encoders: tokenizer fit and forward-only GPU memory/throughput.

Measurement only. No model is trained, tuned or updated here: inference runs
under torch.no_grad() in eval mode, and no gradients or optimizer states exist.

What it measures, per encoder:
  (a) tokenizer fertility (subword tokens per whitespace word), [UNK] rates,
      multi-piece word share, share of sentences that overflow max_len 128,
      and a decode round-trip check (does the tokenizer drop characters?),
      on Hindi (Devanagari), Bengali (Bengali script) and SYNTHETIC Romanized
      Hindi/Bengali text;
  (b) parameter count (sum of p.numel()), split into input embeddings vs rest;
  (c) forward-only peak VRAM (torch.cuda.max_memory_allocated) at max_len 128,
      batch sizes 8/16/32, fp32 weights + bf16 autocast, plus throughput.

Native-script source: ai4bharat/IndicSentiment raw JSONL (test split), pinned
revision, fetched with urllib. coild-aikosh/Climate (the preferred source) is
manually gated on the Hub and was not accessible without an approved token.

Usage:
  k:/NLP/.venv/Scripts/python.exe scripts/probe_encoders.py \
      --out-json <path.json> --out-md <path.md>
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

import torch
import transformers
from transformers import AutoModel, AutoTokenizer

SEED = 20261117
MAX_LEN = 128
N_PER_LANG = 300
BATCH_SIZES = (8, 16, 32)
WARMUP_STEPS = 3
TIMED_REPEATS = 5

# Pinned Hub revisions (commit shas read from https://huggingface.co/api/models/<id>).
MODELS: tuple[tuple[str, str], ...] = (
    ("google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f"),
    ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    ("ai4bharat/IndicBERTv2-MLM-only", "8598f13fe52443bc3fc054fcd665944560145b5c"),
)

DATA_REPO = "ai4bharat/IndicSentiment"
DATA_REVISION = "dc8f3f66886531c6897fedffca1e938a68fc5013"
DATA_SPLIT = "test"
DATA_LANGS = ("hi", "bn")
DATA_TEXT_FIELD = "INDIC REVIEW"
DATA_URL = "https://huggingface.co/datasets/{repo}/resolve/{rev}/data/{split}/{lang}.json"

# ---------------------------------------------------------------------------
# SYNTHETIC, LOW-EVIDENCE. Written by the assistant (Claude) on 2026-11-17 for
# this probe only. Not real user text, not sampled from any corpus, and not
# representative of the spelling variation in real Romanized comments.
# Never report these as data or use them for training/evaluation.
# ---------------------------------------------------------------------------
SYNTHETIC_ROMANIZED: dict[str, tuple[str, ...]] = {
    "hi_rom_SYNTHETIC": (
        "Garmi har saal badhti ja rahi hai, climate change sach mein serious hai bhai",
        "Ye sab global warming ka drama hai, pehle bhi itni garmi padti thi",
        "Hamare gaon mein is baar baarish bilkul time pe nahi hui",
        "Pedh lagao, paani bachao, warna aane wali generation kya karegi",
        "Sarkar ko pollution pe sakht kadam uthana chahiye",
        "Mujhe nahi lagta ki insaan ki wajah se mausam badal raha hai",
        "Delhi ki hawa itni zehreeli ho gayi hai ki saans lena mushkil hai",
        "Video accha tha, lekin isme solution ke baare mein kuch nahi bataya",
        "Glacier pighal rahe hain, ye koi mazaak nahi hai",
        "Bas ek aur fake news, scientists paise ke liye darate hain",
        "Plastic ka use kam karo yaar, nadiyan bhar gayi hain kachre se",
        "Kisan sabse zyada pareshan hain kyunki fasal barbaad ho rahi hai",
        "Bhai ye gaana kaunsa hai background mein?",
        "Electric gaadi lena chahta hoon par charging station kahan hai",
        "Har saal baadh aati hai aur log phir bhi nahi sudharte",
    ),
    "bn_rom_SYNTHETIC": (
        "Ei bochor gorom ta shotti ashohjo, climate change ke halka bhabe neoa uchit na",
        "Global warming sob mithye kotha, aage o eto gorom porto",
        "Amader gram e brishti ekdom thik shomoy e hoyni",
        "Gach lagao, jol bachao, na hole bhobishshot e kharap din ashche",
        "Sarkar ke dushon niye kora podokkhep nite hobe",
        "Ami mone kori na je manush er jonno abohawa bodlacche",
        "Kolkata r batash e eto dhulo je nishshash nite kosto hoy",
        "Video ta bhalo chhilo kintu kono shomadhan er kotha bolle na",
        "Sundarban e nodir jol bere jacche, eta niye keu bhabche na",
        "Abar ekta bhuyo khobor, bigganira taka er jonno bhoy dekhay",
        "Plastic er beshi byabohar bondho koro, nodi gulo noshto hoye jacche",
        "Krishok ra shobcheye beshi koshte ache karon fosol noshto hocche",
        "Dada background e kon gaan ta bajche?",
        "Electric gari kinte chai kintu charging er jayga kothay",
        "Protibochor bonna hoy tobuo manush shodhray na",
    ),
}

MIB = 1024 * 1024


# --------------------------------------------------------------------------- utils
def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalize_text(text: str) -> str:
    """NFC + whitespace collapse. Nothing else (no lowercasing, no stripping)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def nvidia_smi() -> dict[str, str]:
    query = "name,memory.total,memory.used,memory.free,driver_version"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout.strip()
        return dict(zip(query.split(","), [v.strip() for v in out.split(",")]))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": repr(exc)}


# --------------------------------------------------------------------------- data
@dataclass
class Slice:
    name: str
    sentences: list[str]
    synthetic: bool
    provenance: dict = field(default_factory=dict)


def load_native_slices() -> tuple[list[Slice], dict]:
    """Seeded sample of N_PER_LANG parallel rows (same row indices in hi and bn)."""
    rows_by_lang: dict[str, list[dict]] = {}
    files: dict[str, dict] = {}
    for lang in DATA_LANGS:
        url = DATA_URL.format(repo=DATA_REPO, rev=DATA_REVISION, split=DATA_SPLIT, lang=lang)
        raw = fetch(url)
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        rows_by_lang[lang] = rows
        files[lang] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(),
                       "bytes": len(raw), "n_rows": len(rows)}

    n_rows = min(len(r) for r in rows_by_lang.values())
    usable = [
        i for i in range(n_rows)
        if all(isinstance(rows_by_lang[l][i].get(DATA_TEXT_FIELD), str)
               and rows_by_lang[l][i][DATA_TEXT_FIELD].strip() for l in DATA_LANGS)
    ]
    rng = random.Random(SEED)
    picked = sorted(rng.sample(usable, N_PER_LANG))
    slices = [
        Slice(name=lang,
              sentences=[normalize_text(rows_by_lang[lang][i][DATA_TEXT_FIELD]) for i in picked],
              synthetic=False,
              provenance={"source": DATA_REPO, "split": DATA_SPLIT, "field": DATA_TEXT_FIELD})
        for lang in DATA_LANGS
    ]
    provenance = {
        "repo": DATA_REPO, "revision": DATA_REVISION, "split": DATA_SPLIT,
        "text_field": DATA_TEXT_FIELD, "files": files,
        "rows_in_file_min": n_rows,
        "rows_dropped_empty_or_null": n_rows - len(usable),
        "sampling": f"random.Random({SEED}).sample(usable_row_indices, {N_PER_LANG}), sorted; "
                    "same indices for hi and bn (parallel translations of the same English review)",
        "row_indices_0based": picked,
    }
    return slices, provenance


def synthetic_slices() -> list[Slice]:
    return [Slice(name=k, sentences=[normalize_text(s) for s in v], synthetic=True,
                  provenance={"source": "SYNTHETIC, written by assistant, low-evidence"})
            for k, v in SYNTHETIC_ROMANIZED.items()]


# --------------------------------------------------------------------------- tokenizer
def tokenizer_info(tok) -> dict:
    info = {
        "class": type(tok).__name__,
        "is_fast": bool(getattr(tok, "is_fast", False)),
        "vocab_size": len(tok),
        "unk_token": tok.unk_token,
        "unk_token_id": tok.unk_token_id,
        "num_special_tokens_added": tok.num_special_tokens_to_add(pair=False),
        "do_lower_case": getattr(tok, "do_lower_case", None),
    }
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None:
        info["normalizer"] = str(backend.normalizer)[:300]
        info["pre_tokenizer"] = str(backend.pre_tokenizer)[:300]
        info["model_type"] = type(backend.model).__name__
        info["decoder"] = str(backend.decoder)[:200]
        info["decoder_missing"] = backend.decoder is None
    return info


def _nospace(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def _undecoded_prefix(tok) -> str | None:
    """WordPiece continuation prefix ('##') if the tokenizer has no decoder to strip it."""
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is None or backend.decoder is not None:
        return None
    return getattr(backend.model, "continuing_subword_prefix", None)


def tokenizer_stats(tok, sl: Slice) -> dict:
    unk = tok.unk_token_id
    if unk is None:
        raise RuntimeError("tokenizer has no unk_token_id")
    budget = MAX_LEN - tok.num_special_tokens_to_add(pair=False)
    # A missing decoder leaves '##' in decode() output. That is a decode artifact,
    # not lost input information, so strip it before comparing (recorded in the info).
    prefix = _undecoded_prefix(tok)

    sent_ids = tok(sl.sentences, add_special_tokens=False)["input_ids"]
    n_words = n_tokens = n_unk = n_over = 0
    per_sent_fert: list[float] = []
    lossless = lossy_no_unk = 0
    lost_chars: Counter = Counter()
    lossy_examples: list[dict] = []
    for text, ids in zip(sl.sentences, sent_ids):
        w = len(text.split())
        n_words += w
        n_tokens += len(ids)
        n_unk += sum(1 for t in ids if t == unk)
        n_over += int(len(ids) > budget)
        per_sent_fert.append(len(ids) / w)
        decoded = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if prefix and prefix not in text:
            decoded = decoded.replace(prefix, "")
        a, b = _nospace(text), _nospace(decoded)
        if a == b:
            lossless += 1
        else:
            diff = Counter(a) - Counter(b)
            lost_chars.update(diff)
            if unk not in ids:
                lossy_no_unk += 1
            if len(lossy_examples) < 2:
                lossy_examples.append({"original": text[:160], "decoded": decoded[:160]})

    words = [w for s in sl.sentences for w in s.split()]
    word_ids = tok(words, add_special_tokens=False)["input_ids"]
    words_with_unk = sum(1 for ids in word_ids if unk in ids)
    multi_piece = sum(1 for ids in word_ids if len(ids) > 1)

    top_lost = [
        {"char": c, "codepoint": f"U+{ord(c):04X}", "name": unicodedata.name(c, "?"), "count": n}
        for c, n in lost_chars.most_common(5)
    ]
    n = len(sl.sentences)
    return {
        "slice": sl.name, "synthetic": sl.synthetic,
        "n_sentences": n, "n_words": n_words, "n_tokens": n_tokens,
        "fertility_corpus": n_tokens / n_words,
        "fertility_sentence_mean": statistics.fmean(per_sent_fert),
        "unk_token_rate": n_unk / n_tokens if n_tokens else 0.0,
        "words_with_unk_rate": words_with_unk / len(words),
        "multi_piece_word_rate": multi_piece / len(words),
        "sentences_over_max_len_rate": n_over / n,
        "token_budget": budget,
        "roundtrip_lossless_rate": lossless / n,
        "roundtrip_lossy_without_unk": lossy_no_unk,
        "top_lost_chars": top_lost,
        "lossy_examples": lossy_examples,
    }


# --------------------------------------------------------------------------- model
def param_counts(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    emb = model.get_input_embeddings().weight.numel()
    cfg = model.config
    return {
        "total": total, "input_embeddings": emb, "non_embedding": total - emb,
        "embedding_share": emb / total,
        "vocab_size_config": getattr(cfg, "vocab_size", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "model_class": type(model).__name__,
        "attn_implementation": getattr(cfg, "_attn_implementation", None),
    }


def vram_and_throughput(model, tok, sentences: list[str], device: torch.device) -> list[dict]:
    """Forward-only. Inputs padded to MAX_LEN (worst-case fixed shape)."""
    results = []
    weights_bytes = torch.cuda.memory_allocated(device)
    for bs in BATCH_SIZES:
        batches = []
        for start in range(0, len(sentences), bs):
            chunk = sentences[start:start + bs]
            if len(chunk) < bs:  # keep shapes fixed; wrap around
                chunk = chunk + sentences[: bs - len(chunk)]
            enc = tok(chunk, padding="max_length", truncation=True, max_length=MAX_LEN,
                      return_tensors="pt")
            batches.append({k: v.to(device) for k, v in enc.items()})
        n_sent = len(batches) * bs

        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)

        times = []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(WARMUP_STEPS):
                out = model(**batches[i % len(batches)])
                del out
            torch.cuda.synchronize(device)
            for _ in range(TIMED_REPEATS):
                t0 = time.perf_counter()
                for b in batches:
                    out = model(**b)
                    del out
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - t0)

        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        throughputs = [n_sent / t for t in times]
        results.append({
            "batch_size": bs, "max_len": MAX_LEN, "n_sentences_per_repeat": n_sent,
            "weights_mib": weights_bytes / MIB,
            "allocated_before_mib": base_alloc / MIB,
            "peak_allocated_mib": peak / MIB,
            "forward_delta_mib": (peak - base_alloc) / MIB,
            "peak_reserved_mib": reserved / MIB,
            "throughput_median": statistics.median(throughputs),
            "throughput_min": min(throughputs),
            "throughput_max": max(throughputs),
        })
        del batches
    return results


def training_estimate(params: dict) -> dict:
    """ESTIMATE ONLY, not measured. Mixed-precision AdamW static memory:
    fp32 weights (4) + fp32 gradients (4) + two fp32 moments (8) = 16 bytes/param.
    Activations saved for the backward pass are NOT included."""
    p, e = params["total"], params["input_embeddings"]
    return {
        "static_full_finetune_mib_ESTIMATE": 16 * p / MIB,
        "static_frozen_input_embeddings_mib_ESTIMATE": (4 * e + 16 * (p - e)) / MIB,
        "note": "16 B/param for trainable, 4 B/param for frozen; activations excluded",
    }


# --------------------------------------------------------------------------- report
def render_markdown(res: dict) -> str:
    L: list[str] = []
    ok = [m for m in res["models"] if "error" not in m]

    L.append("### Tokenizer fit (corpus fertility = subword tokens / whitespace words, no special tokens)\n")
    L.append("| Model | Slice | n sent | n words | Fertility | Mean sent. fertility | UNK token % | Words w/ UNK % "
             "| Multi-piece words % | Sent. > budget % | Lossless round-trip % | Lossy w/o UNK |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in ok:
        for s in m["tokenizer_stats"]:
            name = s["slice"] + (" (SYNTHETIC, low-evidence)" if s["synthetic"] else "")
            L.append(
                f"| {m['short']} | {name} | {s['n_sentences']} | {s['n_words']} | {s['fertility_corpus']:.3f} "
                f"| {s['fertility_sentence_mean']:.3f} | {100*s['unk_token_rate']:.2f} "
                f"| {100*s['words_with_unk_rate']:.2f} | {100*s['multi_piece_word_rate']:.1f} "
                f"| {100*s['sentences_over_max_len_rate']:.1f} | {100*s['roundtrip_lossless_rate']:.1f} "
                f"| {s['roundtrip_lossy_without_unk']} |")
    L.append("")

    L.append("### Tokenizer configuration\n")
    L.append("| Model | Class | Fast | Backend model | Vocab | UNK | do_lower_case | Decoder missing | Normalizer |")
    L.append("|---|---|---|---|---:|---|---|---|---|")
    for m in ok:
        t = m["tokenizer_info"]
        norm = (t.get("normalizer") or "").replace("|", "/")
        L.append(f"| {m['short']} | {t['class']} | {t['is_fast']} | {t.get('model_type')} | {t['vocab_size']} "
                 f"| `{t['unk_token']}` ({t['unk_token_id']}) | {t['do_lower_case']} "
                 f"| {t.get('decoder_missing')} | `{norm[:120]}` |")
    L.append("")

    L.append("### Parameters\n")
    L.append("| Model | Total params | Input-embedding params | Non-embedding params | Embedding share | Vocab | Layers | Hidden | Attention impl |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for m in ok:
        p = m["params"]
        L.append(f"| {m['short']} | {p['total']:,} | {p['input_embeddings']:,} | {p['non_embedding']:,} "
                 f"| {100*p['embedding_share']:.1f}% | {p['vocab_size_config']:,} | {p['num_hidden_layers']} "
                 f"| {p['hidden_size']} | {p['attn_implementation']} |")
    L.append("")

    L.append(f"### Forward-only GPU memory and throughput (max_len {MAX_LEN}, padded to max_length, fp32 weights, "
             "bf16 autocast, torch.no_grad, eval)\n")
    L.append("| Model | Batch | Weights MiB | Peak allocated MiB | Forward delta MiB | Peak reserved MiB "
             "| Sentences/s median (min-max) |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for m in ok:
        for v in m.get("vram", []):
            L.append(f"| {m['short']} | {v['batch_size']} | {v['weights_mib']:.0f} | {v['peak_allocated_mib']:.0f} "
                     f"| {v['forward_delta_mib']:.0f} | {v['peak_reserved_mib']:.0f} "
                     f"| {v['throughput_median']:.0f} ({v['throughput_min']:.0f}-{v['throughput_max']:.0f}) |")
    L.append("")

    L.append("### Training memory: ESTIMATE ONLY (not measured; activations excluded)\n")
    L.append("| Model | Full fine-tune static, ESTIMATE MiB | Frozen input embeddings static, ESTIMATE MiB |")
    L.append("|---|---:|---:|")
    for m in ok:
        e = m["training_estimate"]
        L.append(f"| {m['short']} | {e['static_full_finetune_mib_ESTIMATE']:.0f} "
                 f"| {e['static_frozen_input_embeddings_mib_ESTIMATE']:.0f} |")
    L.append("")

    lossy = [(m["short"], s) for m in ok for s in m["tokenizer_stats"] if s["top_lost_chars"]]
    if lossy:
        L.append("### Characters lost in decode round-trip (top 5 per model/slice)\n")
        L.append("| Model | Slice | Lost chars (codepoint, name, count) |")
        L.append("|---|---|---|")
        for short, s in lossy:
            chars = "; ".join(f"{c['codepoint']} {c['name']} x{c['count']}" for c in s["top_lost_chars"])
            L.append(f"| {short} | {s['slice']} | {chars} |")
        L.append("")

    failed = [m for m in res["models"] if "error" in m]
    if failed:
        L.append("### Skipped models\n")
        for m in failed:
            L.append(f"- `{m['model_id']}`: {m['error']}")
        L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- main
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model ids")
    ap.add_argument("--skip-gpu", action="store_true", help="tokenizer + params only")
    args = ap.parse_args()

    seed_everything(SEED)
    if not torch.cuda.is_available() and not args.skip_gpu:
        print("CUDA not available; rerun with --skip-gpu", file=sys.stderr)
        return 2
    device = torch.device("cuda")

    env = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda, "seed": SEED,
        "nvidia_smi_at_start": nvidia_smi(),
    }
    try:
        import tokenizers
        env["tokenizers"] = tokenizers.__version__
    except ImportError:
        env["tokenizers"] = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        env.update({"gpu": torch.cuda.get_device_name(0),
                    "bf16_supported": torch.cuda.is_bf16_supported(),
                    "cuda_free_mib_at_start": free / MIB, "cuda_total_mib": total / MIB})

    native, provenance = load_native_slices()
    slices = native + synthetic_slices()
    gpu_sentences = native[0].sentences + native[1].sentences  # 600 real sentences

    selected = [m for m in MODELS if args.models is None or m[0] in args.models]
    model_results = []
    for model_id, rev in selected:
        short = model_id.split("/")[-1]
        print(f"== {model_id} @ {rev[:10]}", flush=True)
        entry: dict = {"model_id": model_id, "revision": rev, "short": short}
        try:
            tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
            entry["tokenizer_info"] = tokenizer_info(tok)
            entry["tokenizer_stats"] = [tokenizer_stats(tok, sl) for sl in slices]
            for s in entry["tokenizer_stats"]:
                print(f"   {s['slice']:<18} fert={s['fertility_corpus']:.3f} unk={s['unk_token_rate']:.4f} "
                      f"lossless={s['roundtrip_lossless_rate']:.3f}", flush=True)

            model = AutoModel.from_pretrained(model_id, revision=rev, dtype=torch.float32)
            model.eval()
            dtypes = {p.dtype for p in model.parameters()}
            if dtypes != {torch.float32}:
                raise RuntimeError(f"expected fp32 weights, got {dtypes}")
            entry["params"] = param_counts(model)
            entry["training_estimate"] = training_estimate(entry["params"])
            print(f"   params={entry['params']['total']:,} emb={entry['params']['input_embeddings']:,}", flush=True)

            if not args.skip_gpu:
                model.to(device)
                entry["vram"] = vram_and_throughput(model, tok, gpu_sentences, device)
                for v in entry["vram"]:
                    print(f"   bs={v['batch_size']:>2} peak={v['peak_allocated_mib']:.0f}MiB "
                          f"reserved={v['peak_reserved_mib']:.0f}MiB {v['throughput_median']:.0f} sent/s", flush=True)
            del model
        except Exception as exc:  # report and continue with the next model
            entry["error"] = f"{type(exc).__name__}: {exc}"[:500]
            print(f"   SKIPPED: {entry['error']}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model_results.append(entry)

    result = {"env": env, "data": provenance,
              "synthetic_slices": {k: list(v) for k, v in SYNTHETIC_ROMANIZED.items()},
              "config": {"max_len": MAX_LEN, "batch_sizes": BATCH_SIZES, "warmup_steps": WARMUP_STEPS,
                         "timed_repeats": TIMED_REPEATS, "n_per_lang": N_PER_LANG},
              "models": model_results}
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(result))
    print(f"wrote {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

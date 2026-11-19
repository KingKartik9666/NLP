"""IndicTrans2 (distilled 200M) translation: English <-> Hindi / Bengali.

Follows the official model-card example (ai4bharat/indictrans2-*-dist-200M): IndicTransToolkit's
`IndicProcessor.preprocess_batch` -> tokenizer (left padding, + </s>) -> `model.generate(num_beams,
max_length=256)` -> `batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=True)` ->
`IndicProcessor.postprocess_batch`. Model code is the repo's own remote code (trust_remote_code=True)
at a pinned commit.

Compatibility shims for transformers 5.x (the remote code targets 4.32); each is checked at load time:
1. `transformers.onnx` no longer exists; the remote config file imports it for an ONNX export class
   that inference never instantiates, so an inert stub module is registered if the import fails.
2. The remote model's `tie_weights()` override and list-style `_tied_weights_keys` break v5's loader;
   they are replaced by the v5 dict mapping (lm_head <- decoder.embed_tokens). Both tensors are in
   the checkpoint anyway, and loading must report no missing/unexpected keys.
3. v5 `generate` would pass an `EncoderDecoderCache`, but the model indexes legacy tuples; returning
   False from `_supports_default_dynamic_cache` makes generate keep the model's own tuples and
   reorder them with the model's `_reorder_cache` (verified: cached == uncached outputs).
4. v5 leaves non-persistent buffers zero after meta-device init, so the sinusoidal position tables
   come out all zeros (the model then degrades to bag-of-words output without any error). They are
   rebuilt from the module's own `get_embedding` and verified.
5. The remote tokenizer class cannot be constructed under v5 (it sets special-token attributes
   before `PreTrainedTokenizer.__init__`). `IT2Tokenizer` re-implements its inference path
   (src: [src_tag, tgt_tag] + SentencePiece pieces -> dict.SRC.json ids, unk fallback, + </s>, left
   padding; tgt: dict.TGT.json, skip special ids, join, '▁' -> space, v4 clean-up).
6. `import IndicTransToolkit` fails under v5 (its collator imports a removed symbol), so the
   compiled `processor` extension is loaded directly from the installed package.

`IndicProcessor` keeps a hidden FIFO of placeholder maps filled by `preprocess_batch` and drained by
`postprocess_batch`; an unpaired call would mis-assign placeholders (or block forever on an empty
queue). Construction costs < 1 ms, so every batch and every token count uses a fresh instance.
"""

from __future__ import annotations

import glob
import hashlib
import importlib.machinery
import importlib.util
import json
import logging
import os
import sys
import time
import types
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import yaml

log = logging.getLogger(__name__)

Direction = Literal["en-indic", "indic-en"]
DIRECTIONS: tuple[str, ...] = ("en-indic", "indic-en")
SPLIT_POLICIES = ("sentences", "over_budget")

# FLORES-200 codes used by IndicTrans2, and the short codes used in this project's data.
FLORES = {"en": "eng_Latn", "hi": "hin_Deva", "bn": "ben_Beng"}
ISO = {v: k for k, v in FLORES.items()}
SPECIAL_TOKENS = ("<s>", "<pad>", "</s>", "<unk>")
SPM_SPACE = "▁"
# transformers 4.x PreTrainedTokenizerBase.clean_up_tokenization (applied by the card's decode call).
_CLEAN_UP = ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"),
             (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"))
CACHE_SCHEMA = 1


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    revision: str


@dataclass(frozen=True)
class TranslateConfig:
    models: dict[str, ModelSpec]
    dtype: str
    num_beams: int
    max_length: int
    max_src_tokens: int
    batch_size: int
    split_policy: dict[str, str]
    cache_path: str


def load_translate_config(path: str | Path) -> TranslateConfig:
    """Load configs/translate.yaml; raise ValueError on values that would silently misbehave."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = TranslateConfig(
        models={d: ModelSpec(str(m["name"]), str(m["revision"])) for d, m in raw["models"].items()},
        dtype=str(raw["dtype"]),
        num_beams=int(raw["num_beams"]),
        max_length=int(raw["max_length"]),
        max_src_tokens=int(raw["max_src_tokens"]),
        batch_size=int(raw["batch_size"]),
        split_policy={str(k): str(v) for k, v in raw["split_policy"].items()},
        cache_path=str(raw["cache_path"]),
    )
    if set(cfg.models) != set(DIRECTIONS) or set(cfg.split_policy) != set(DIRECTIONS):
        raise ValueError(f"models and split_policy need exactly the keys {DIRECTIONS}")
    for spec in cfg.models.values():
        if len(spec.revision) != 40 or any(c not in "0123456789abcdef" for c in spec.revision):
            raise ValueError(f"{spec.name}: revision must be a pinned 40-char commit SHA, got {spec.revision!r}")
    if any(p not in SPLIT_POLICIES for p in cfg.split_policy.values()):
        raise ValueError(f"split_policy values must be in {SPLIT_POLICIES}")
    if cfg.dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"dtype must be float16, bfloat16 or float32, got {cfg.dtype!r}")
    if cfg.num_beams < 1 or cfg.batch_size < 1:
        raise ValueError("num_beams and batch_size must be >= 1")
    if not 3 < cfg.max_src_tokens <= 256 or not 1 < cfg.max_length <= 256:
        raise ValueError("max_src_tokens must be in (3, 256] and max_length in (1, 256] (model limits)")
    return cfg


def flores_code(lang: str) -> str:
    """Accept 'en'/'hi'/'bn' or the FLORES code itself; return the FLORES code."""
    if lang in ISO:
        return lang
    if lang in FLORES:
        return FLORES[lang]
    raise ValueError(f"unsupported language {lang!r}; expected one of {sorted(FLORES) + sorted(ISO)}")


def direction_of(src_lang: str, tgt_lang: str) -> str:
    """'en-indic' or 'indic-en' for a supported (src, tgt) pair; raise otherwise."""
    src, tgt = flores_code(src_lang), flores_code(tgt_lang)
    if src == "eng_Latn" and tgt != "eng_Latn":
        return "en-indic"
    if src != "eng_Latn" and tgt == "eng_Latn":
        return "indic-en"
    raise ValueError(f"unsupported pair {src}->{tgt}: exactly one side must be eng_Latn")


# --------------------------------------------------------------------------------------------
# Pure helpers: segmentation, decoding clean-up, cache keys
# --------------------------------------------------------------------------------------------


def has_content(text: str) -> bool:
    """True if the text contains a letter, mark or digit (not only punctuation/emoji/space)."""
    return any(unicodedata.category(ch)[0] in "LMN" for ch in text)


def split_sentences(text: str, flores_lang: str) -> list[str]:
    """Sentence-split like the official IndicTrans2 engine does for Indic text.

    Uses indicnlp `sentence_split(text, lang, delim_pat=DELIM_PAT_NO_DANDA)` (. ? ! danda,
    double danda). Fragments with no letter/digit (e.g. the lone '!' of '!!') are merged into the
    preceding sentence (or the following one when they come first), so they are not translated alone.
    """
    from indicnlp.tokenize.sentence_tokenize import DELIM_PAT_NO_DANDA, sentence_split

    if not text or not text.strip():
        return []
    parts = [s.strip() for s in sentence_split(text, lang=ISO[flores_lang], delim_pat=DELIM_PAT_NO_DANDA)]
    return merge_contentless([p for p in parts if p])


def merge_contentless(parts: Sequence[str]) -> list[str]:
    """Attach parts without letters/digits to a neighbour; keep order; never drop text."""
    out: list[str] = []
    pending = ""
    for part in parts:
        if not has_content(part):
            if out:
                out[-1] = f"{out[-1]} {part}"
            else:
                pending = f"{pending} {part}".strip()
            continue
        out.append(f"{pending} {part}".strip() if pending else part)
        pending = ""
    if pending:  # nothing had content: keep the text as one part
        out.append(pending)
    return out


def split_words_to_budget(text: str, n_tokens: Callable[[Sequence[str]], list[int]], budget: int) -> list[str]:
    """Cut `text` into consecutive word windows whose token count is <= budget.

    Greedy, left to right. A single word that alone exceeds the budget becomes its own window
    (the tokenizer later truncates it and flags it). Joining the windows with ' ' gives back the
    whitespace-normalised text.
    """
    words = text.split()
    windows: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and n_tokens([candidate])[0] > budget:
            windows.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        windows.append(" ".join(current))
    return windows


def plan_segments(
    text: str,
    flores_lang: str,
    policy: str,
    n_tokens: Callable[[Sequence[str]], list[int]],
    budget: int,
) -> list[str]:
    """Return the segments `text` is translated as; [] for a blank text.

    policy 'sentences': always sentence-split; 'over_budget': whole text unless it exceeds the
    budget, then sentence-split. Any segment still over budget is cut into word windows.
    """
    if policy not in SPLIT_POLICIES:
        raise ValueError(f"unknown split policy {policy!r}")
    text = (text or "").strip()
    if not text:
        return []
    if policy == "over_budget" and n_tokens([text])[0] <= budget:
        return [text]
    segments = split_sentences(text, flores_lang) or [text]
    counts = n_tokens(segments)
    out: list[str] = []
    for seg, count in zip(segments, counts):
        out.extend([seg] if count <= budget else split_words_to_budget(seg, n_tokens, budget))
    return out


def join_segments(parts: Iterable[str]) -> str:
    """Join translated segments with one space, as the official translate_paragraph does."""
    return " ".join(p.strip() for p in parts if p and p.strip())


def clean_up_tokenization(text: str) -> str:
    """transformers 4.x `clean_up_tokenization` (the card decodes with clean_up_tokenization_spaces=True)."""
    for old, new in _CLEAN_UP:
        text = text.replace(old, new)
    return text


def cache_key(text: str, src: str, tgt: str, settings: Mapping[str, Any]) -> str:
    """sha256 over (text, src, tgt, every setting that can change the output)."""
    payload = json.dumps([text, src, tgt, dict(sorted(settings.items()))], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TranslationResult:
    text: str                      # translated text ('' for blank input)
    n_segments: int = 0
    max_src_tokens: int = 0        # longest segment, in source tokens incl. tags and </s>
    hit_max_length: bool = False   # some segment's output reached max_length without </s> (likely cut)
    src_truncated: bool = False    # some segment exceeded the model's 256 source positions


class TranslationCache:
    """Append-only JSONL cache: one line per (text, src, tgt, settings) key. Later lines win."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._rows: dict[str, dict] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for n, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:  # a torn last line from an interrupted run
                        log.warning("cache %s line %d is not valid JSON; ignored", self.path, n)
                        continue
                    if row.get("schema") == CACHE_SCHEMA:
                        self._rows[row["key"]] = row

    def __len__(self) -> int:
        return len(self._rows)

    def get(self, key: str) -> TranslationResult | None:
        row = self._rows.get(key)
        return None if row is None else TranslationResult(**row["result"])

    def put_many(self, items: Sequence[tuple[str, str, str, str, TranslationResult]]) -> None:
        """Append (key, src_text, src, tgt, result) rows and flush to disk."""
        if not items:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for key, text, src, tgt, result in items:
                row = {"schema": CACHE_SCHEMA, "key": key, "src": src, "tgt": tgt, "text": text,
                       "result": asdict(result)}
                self._rows[key] = row
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


# --------------------------------------------------------------------------------------------
# IndicTransToolkit processor and the IndicTrans2 tokenizer
# --------------------------------------------------------------------------------------------


def load_indic_processor_class() -> type:
    """Return IndicTransToolkit's compiled IndicProcessor without running the package __init__."""
    mod_name = "IndicTransToolkit.processor"
    if mod_name in sys.modules:
        return sys.modules[mod_name].IndicProcessor
    spec = importlib.util.find_spec("IndicTransToolkit")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("IndicTransToolkit is not installed")
    pkg_dir = list(spec.submodule_search_locations)[0]
    candidates = sorted(glob.glob(os.path.join(pkg_dir, "processor*.pyd")) + glob.glob(os.path.join(pkg_dir, "processor*.so")))
    if not candidates:
        raise ImportError(f"no compiled processor extension in {pkg_dir}")
    loader = importlib.machinery.ExtensionFileLoader(mod_name, candidates[0])
    mod_spec = importlib.util.spec_from_file_location(mod_name, candidates[0], loader=loader)
    module = importlib.util.module_from_spec(mod_spec)
    loader.exec_module(module)
    sys.modules[mod_name] = module
    return module.IndicProcessor


class IT2Tokenizer:
    """Inference-only re-implementation of the remote `IndicTransTokenizer` (see module docstring)."""

    def __init__(self, src_vocab: Mapping[str, int], tgt_vocab: Mapping[str, int], src_spm: Any, max_positions: int):
        self.src_encoder = dict(src_vocab)
        self.tgt_decoder = {v: k for k, v in tgt_vocab.items()}
        self.spm = src_spm
        self.max_positions = max_positions
        self.unk_id = self.src_encoder["<unk>"]
        self.pad_id = self.src_encoder["<pad>"]
        self.eos_id = self.src_encoder["</s>"]
        self.special_ids = {self.src_encoder[t] for t in SPECIAL_TOKENS}
        if {tgt_vocab[t] for t in SPECIAL_TOKENS} != self.special_ids:
            raise ValueError("source and target vocabularies disagree on special-token ids")

    @classmethod
    def from_dir(cls, path: str | Path, max_positions: int) -> "IT2Tokenizer":
        from sentencepiece import SentencePieceProcessor

        path = Path(path)
        src_vocab = json.loads((path / "dict.SRC.json").read_text(encoding="utf-8"))
        tgt_vocab = json.loads((path / "dict.TGT.json").read_text(encoding="utf-8"))
        return cls(src_vocab, tgt_vocab, SentencePieceProcessor(model_file=str(path / "model.SRC")), max_positions)

    def check_tags(self, tags: Iterable[str]) -> None:
        missing = [t for t in tags if t not in self.src_encoder]
        if missing:
            raise ValueError(f"language tags not in the source vocabulary (would become <unk>): {missing}")

    def encode(self, preprocessed: str) -> list[int]:
        """'<src_tag> <tgt_tag> <text>' (IndicProcessor output) -> ids + </s>, untruncated."""
        src_tag, tgt_tag, text = preprocessed.split(" ", 2)
        pieces = [src_tag, tgt_tag] + self.spm.EncodeAsPieces(text)
        return [self.src_encoder.get(p, self.unk_id) for p in pieces] + [self.eos_id]

    def batch(self, preprocessed: Sequence[str]) -> tuple[list[list[int]], list[bool]]:
        """Encode and truncate to max_positions (keeping </s>, as HF truncation=True does)."""
        out, truncated = [], []
        for text in preprocessed:
            ids = self.encode(text)
            truncated.append(len(ids) > self.max_positions)
            if truncated[-1]:
                ids = ids[: self.max_positions - 1] + [self.eos_id]
            out.append(ids)
        return out, truncated

    def pad_left(self, ids: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[list[int]]]:
        width = max(len(r) for r in ids)
        input_ids = [[self.pad_id] * (width - len(r)) + list(r) for r in ids]
        mask = [[0] * (width - len(r)) + [1] * len(r) for r in ids]
        return input_ids, mask

    def decode(self, ids: Iterable[int]) -> str:
        tokens = [self.tgt_decoder.get(int(i), "<unk>") for i in ids if int(i) not in self.special_ids]
        return clean_up_tokenization("".join(tokens).replace(SPM_SPACE, " ").strip())


# --------------------------------------------------------------------------------------------
# Model loading (remote code at a pinned revision + the transformers-5 shims)
# --------------------------------------------------------------------------------------------


def _ensure_onnx_stub() -> None:
    try:
        import transformers.onnx  # noqa: F401
        return
    except ImportError:
        pass

    class _Unavailable:  # stand-in base class for the remote ONNX export config
        default_fixed_batch = 2
        default_fixed_sequence = 8

    def _unavailable(*_a, **_k):
        raise NotImplementedError("transformers.onnx was removed in transformers 5; ONNX export is unavailable")

    onnx = types.ModuleType("transformers.onnx")
    onnx_utils = types.ModuleType("transformers.onnx.utils")
    onnx.OnnxConfig = _Unavailable
    onnx.OnnxSeq2SeqConfigWithPast = type("OnnxSeq2SeqConfigWithPast", (_Unavailable,), {})
    onnx_utils.compute_effective_axis_dimension = _unavailable
    onnx.utils = onnx_utils
    sys.modules["transformers.onnx"] = onnx
    sys.modules["transformers.onnx.utils"] = onnx_utils


def _patch_model_class(cls: type) -> type:
    if "tie_weights" in cls.__dict__:
        delattr(cls, "tie_weights")
    cls._tied_weights_keys = {"lm_head.weight": "model.decoder.embed_tokens.weight"}
    cls._supports_default_dynamic_cache = classmethod(lambda _cls: False)
    return cls


def rebuild_position_tables(model: Any) -> int:
    """Recompute every sinusoidal position buffer in place; return how many were rebuilt."""
    n = 0
    for module in model.modules():
        if type(module).__name__ == "IndicTransSinusoidalPositionalEmbedding":
            ref = module.get_embedding(module.weights.shape[0], module.embedding_dim, module.padding_idx)
            module.weights = ref.to(dtype=module.weights.dtype, device=module.weights.device)
            n += 1
    return n


def check_position_tables(model: Any, atol: float = 1e-2) -> None:
    """Raise if any sinusoidal table differs from its reference (e.g. left zero-filled)."""
    import torch

    found = 0
    for module in model.modules():
        if type(module).__name__ == "IndicTransSinusoidalPositionalEmbedding":
            found += 1
            ref = module.get_embedding(module.weights.shape[0], module.embedding_dim, module.padding_idx)
            if not torch.allclose(module.weights.float().cpu(), ref.float(), atol=atol):
                raise RuntimeError("sinusoidal position table does not match its reference")
    if found != 2:
        raise RuntimeError(f"expected 2 position tables (encoder, decoder), found {found}")


def _snapshot_dir(spec: ModelSpec) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(spec.name, revision=spec.revision))


def load_model(spec: ModelSpec, device: str, dtype_name: str) -> Any:
    """Remote IndicTrans2 model at the pinned revision with the v5 shims; eval mode, on `device`."""
    import torch
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    _ensure_onnx_stub()
    config = AutoConfig.from_pretrained(spec.name, revision=spec.revision, trust_remote_code=True)
    cls = get_class_from_dynamic_module(
        config.auto_map["AutoModelForSeq2SeqLM"], spec.name, revision=spec.revision)
    _patch_model_class(cls)
    dtype = getattr(torch, dtype_name)
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    model, info = cls.from_pretrained(
        spec.name, revision=spec.revision, config=config, dtype=dtype, output_loading_info=True)
    problems = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if problems:
        raise RuntimeError(f"{spec.name}: checkpoint did not load cleanly: {problems}")
    rebuild_position_tables(model)
    check_position_tables(model)
    return model.to(device).eval()


# --------------------------------------------------------------------------------------------
# Translator
# --------------------------------------------------------------------------------------------


@dataclass
class Translator:
    direction: str
    spec: ModelSpec
    cfg: TranslateConfig
    model: Any
    tokenizer: IT2Tokenizer
    device: str
    stats: dict = field(default_factory=lambda: {"segments": 0, "generate_s": 0.0, "oom_retries": 0})

    @property
    def settings(self) -> dict[str, Any]:
        """Everything that can change an output; part of every cache key."""
        return {"model": self.spec.name, "revision": self.spec.revision, "dtype": str(self.model.dtype),
                "num_beams": self.cfg.num_beams, "max_length": self.cfg.max_length,
                "max_src_tokens": self.cfg.max_src_tokens, "split_policy": self.cfg.split_policy[self.direction],
                "impl": "stance.translate/1"}

    def count_tokens(self, texts: Sequence[str], src: str, tgt: str) -> list[int]:
        """Source length in model tokens (incl. 2 tags and </s>) after IndicProcessor preprocessing."""
        if not texts:
            return []
        pre = load_indic_processor_class()(inference=True).preprocess_batch(list(texts), src_lang=src, tgt_lang=tgt)
        return [len(self.tokenizer.encode(p)) for p in pre]

    def translate(self, texts: Sequence[str], src_lang: str, tgt_lang: str, batch_size: int | None = None) -> list[str]:
        """Translate texts; blank input -> ''. Output order = input order."""
        return [r.text for r in self.translate_detailed(texts, src_lang, tgt_lang, batch_size)]

    def translate_detailed(
        self, texts: Sequence[str], src_lang: str, tgt_lang: str, batch_size: int | None = None
    ) -> list[TranslationResult]:
        src, tgt = flores_code(src_lang), flores_code(tgt_lang)
        if direction_of(src, tgt) != self.direction:
            raise ValueError(f"{src}->{tgt} needs the {direction_of(src, tgt)} model, this is {self.direction}")
        if not texts:
            return []
        policy, budget = self.cfg.split_policy[self.direction], self.cfg.max_src_tokens

        def n_tokens(xs: Sequence[str]) -> list[int]:
            return self.count_tokens(xs, src, tgt)

        plans = [plan_segments(t, src, policy, n_tokens, budget) for t in texts]
        unique = sorted({s for plan in plans for s in plan})
        lengths = dict(zip(unique, n_tokens(unique)))
        order = sorted(unique, key=lambda s: (lengths[s], s))  # fixed batching order -> reproducible
        done: dict[str, tuple[str, bool, bool]] = {}
        bs = batch_size or self.cfg.batch_size
        i = 0
        while i < len(order):
            chunk = order[i:i + bs]
            try:
                done.update(zip(chunk, self._generate(chunk, src, tgt)))
            except Exception as exc:  # retry smaller batches on CUDA OOM (the GPU may be shared)
                if "out of memory" not in str(exc).lower() or bs == 1:
                    raise
                import torch

                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                self.stats["oom_retries"] += 1
                log.warning("CUDA OOM; retrying with batch_size=%d", bs)
                continue
            i += len(chunk)
        results = []
        for plan in plans:
            if not plan:
                results.append(TranslationResult(text=""))
                continue
            outs = [done[s] for s in plan]
            results.append(TranslationResult(
                text=join_segments(o[0] for o in outs), n_segments=len(plan),
                max_src_tokens=max(lengths[s] for s in plan),
                hit_max_length=any(o[1] for o in outs), src_truncated=any(o[2] for o in outs)))
        return results

    def _generate(self, segments: Sequence[str], src: str, tgt: str) -> list[tuple[str, bool, bool]]:
        """Translate one batch: [(text, hit_max_length, src_truncated)] in input order."""
        import torch

        processor = load_indic_processor_class()(inference=True)  # fresh placeholder queue per batch
        pre = processor.preprocess_batch(list(segments), src_lang=src, tgt_lang=tgt)
        ids, truncated = self.tokenizer.batch(pre)
        input_ids, mask = self.tokenizer.pad_left(ids)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=torch.tensor(input_ids, device=self.device),
                attention_mask=torch.tensor(mask, device=self.device),
                use_cache=True, min_length=0, max_length=self.cfg.max_length,
                num_beams=self.cfg.num_beams, num_return_sequences=1)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.stats["generate_s"] += time.perf_counter() - t0
        self.stats["segments"] += len(segments)
        rows = out.tolist()
        decoded = [self.tokenizer.decode(r) for r in rows]
        # Position 0 is the decoder start token (= </s>); a finished row has another </s> after it.
        hit = [self.tokenizer.eos_id not in r[1:] and len(r) >= self.cfg.max_length for r in rows]
        post = processor.postprocess_batch(decoded, lang=tgt)
        return list(zip(post, hit, truncated))


def load_translator(direction: Direction, device: str = "cuda", cfg: TranslateConfig | None = None,
                    config_path: str | Path | None = None) -> Translator:
    """Load the pinned IndicTrans2 model + tokenizer for `direction` ('en-indic' or 'indic-en')."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if cfg is None:
        root = Path(__file__).resolve().parents[2]
        cfg = load_translate_config(config_path or root / "configs" / "translate.yaml")
    spec = cfg.models[direction]
    model = load_model(spec, device, cfg.dtype)
    tokenizer = IT2Tokenizer.from_dir(_snapshot_dir(spec), max_positions=int(model.config.max_source_positions))
    tokenizer.check_tags(FLORES.values())
    return Translator(direction=direction, spec=spec, cfg=cfg, model=model, tokenizer=tokenizer, device=device)

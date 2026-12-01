"""SYNTHETIC helpers for the LLM tests: a tiny RANDOM Qwen3 causal LM and a tiny byte-level BPE
tokenizer with a Qwen-style chat template, both built in-process on CPU (nothing is downloaded).

Nothing here is real data or a real model; numbers produced with it are never results.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from stance.llm.config import LLMConfig, config_from_mapping

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
# Qwen-style ChatML. HYBRID mimics Qwen3-1.7B/8B: enable_thinking=False adds an empty think block.
INSTRUCT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
HYBRID_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)
CORPUS = [
    "You classify the stance of a social-media comment toward one claim.",
    "Claim: Climate change and global warming is a serious concern.",
    "FAVOUR AGAINST NONE comment agrees disagrees neutral unrelated Hindi Bengali English code-mixed",
    "Reply with exactly one word. Comment: warming real serious crisis act hoax scam lie fake myth",
    "cricket movie song food train the is a this very so",
    "जलवायु परिवर्तन एक गंभीर चिंता है", "জলবায়ু পরিবর্তন একটি গুরুতর উদ্বেগ",
]
VOCAB_SIZE = 420
MAX_POSITIONS = 4096
# A well-formed commit SHA for configs that point at a LOCAL model directory (transformers ignores
# revision for local paths, so nothing is pinned there and resolved_revision is None).
TINY_REVISION = "0123456789abcdef0123456789abcdef01234567"
TINY_KW = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, head_dim=8)


def make_tokenizer(template: str = HYBRID_TEMPLATE):
    """Byte-level BPE trained in-process on CORPUS, wrapped as a fast tokenizer with a chat template."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS * 5, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   chat_template=template)


def make_tiny_llm_dir(path: Path, template: str = HYBRID_TEMPLATE, *, tied: bool = True,
                      max_shard_size: str | None = None, seed: int = 0) -> Path:
    """Save a 2-layer, 32-wide RANDOM Qwen3ForCausalLM (safetensors) and its tokenizer to `path`.

    tied=False mimics Qwen3-8B (separate lm_head); max_shard_size writes a sharded checkpoint + index;
    `seed` sets the random weights (two seeds = two distinguishable snapshots).
    """
    from transformers import Qwen3Config, Qwen3ForCausalLM

    path.mkdir(parents=True, exist_ok=True)
    tok = make_tokenizer(template)
    tok.save_pretrained(path)
    config = Qwen3Config(vocab_size=len(tok), max_position_embeddings=MAX_POSITIONS, tie_word_embeddings=tied,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=None, **TINY_KW)
    torch.manual_seed(seed)
    Qwen3ForCausalLM(config).save_pretrained(path, **({"max_shard_size": max_shard_size} if max_shard_size else {}))
    return path


def base_mapping(model_dir: Path, tmp: Path, kind: str = "llm-qlora", **overrides) -> dict:
    """A CPU, full-precision config mapping writing runs and the run log under `tmp`."""
    raw = {
        "kind": kind, "model_name": str(model_dir), "revision": TINY_REVISION,
        "claim": "Climate change and global warming is a serious concern.",
        "labels": ["FAVOUR", "AGAINST", "NONE"],
        "answers": {"FAVOUR": "FAVOUR", "AGAINST": "AGAINST", "NONE": "NONE"},
        "eot_token": "<|im_end|>", "max_len_infer": 1024, "eval_batch_size": 3,
        "load_in_4bit": False, "bnb_quant_type": "nf4", "bnb_double_quant": True,
        "compute_dtype": "float32", "attn_implementation": "sdpa",
        "train_langs": ["en"], "dev_langs": ["en", "hi", "bn"],
        "few_shot_per_class": 1 if kind == "llm-fewshot" else 0, "seeds": [7],
        "device": "cpu", "runs_dir": str(tmp / "runs"), "runs_log": str(tmp / "runs.jsonl"),
    }
    if kind == "llm-qlora":
        raw.update({
            "max_len_train": 768, "batch_size": 2, "grad_accum": 2, "lr": 5e-3, "epochs": 1,
            "warmup_ratio": 0.1, "weight_decay": 0.0, "max_grad_norm": 1.0, "eval_every": 2, "patience": 2,
            "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "gradient_checkpointing": False, "kbit_prepare": False, "class_weighted": False, "oversample": False,
        })
    raw.update(overrides)
    return raw


def tiny_llm_config(model_dir: Path, tmp: Path, kind: str = "llm-qlora", **overrides) -> LLMConfig:
    return config_from_mapping(base_mapping(model_dir, tmp, kind, **overrides), "tiny", "<synthetic>")


def write_yaml(path: Path, mapping: dict) -> Path:
    path.write_text(yaml.safe_dump(mapping, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path

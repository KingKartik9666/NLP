"""SYNTHETIC helpers for the Gemma 3 tests: a tiny RANDOM Gemma 3 image-text checkpoint and a tiny byte-level
BPE tokenizer with the Gemma 3 chat template, both built in-process on CPU (nothing is downloaded).

The checkpoint mirrors google/gemma-3-4b-it's layout: config.json of model_type gemma3 (text_config +
vision_config, architectures Gemma3ForConditionalGeneration) and safetensors keys language_model.model.*,
vision_tower.*, multi_modal_projector.* with no lm_head (tied). Nothing here is real data or a real
model; numbers produced with it are never results.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from _tiny_llm import CORPUS, VOCAB_SIZE, base_mapping

from stance.llm.config import LLMConfig, config_from_mapping

GEMMA_ID = "google/gemma-3-4b-it"
GEMMA_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
GEMMA_SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
GEMMA_EOT = "<end_of_turn>"
# The chat template of google/gemma-3-4b-it @ GEMMA_REVISION, character for character (a test compares it
# with the snapshot when that is cached): no system role (the system text becomes a prefix of the first
# user turn), roles must alternate, the assistant role is rendered 'model', contents are trimmed.
GEMMA_TEMPLATE = (
    "{{ bos_token }}\n"
    "{%- if messages[0]['role'] == 'system' -%}\n"
    "    {%- if messages[0]['content'] is string -%}\n"
    "        {%- set first_user_prefix = messages[0]['content'] + '\n\n' -%}\n"
    "    {%- else -%}\n"
    "        {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' -%}\n"
    "    {%- endif -%}\n"
    "    {%- set loop_messages = messages[1:] -%}\n"
    "{%- else -%}\n"
    "    {%- set first_user_prefix = \"\" -%}\n"
    "    {%- set loop_messages = messages -%}\n"
    "{%- endif -%}\n"
    "{%- for message in loop_messages -%}\n"
    "    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}\n"
    "        {{ raise_exception(\"Conversation roles must alternate user/assistant/user/assistant/...\") }}\n"
    "    {%- endif -%}\n"
    "    {%- if (message['role'] == 'assistant') -%}\n"
    "        {%- set role = \"model\" -%}\n"
    "    {%- else -%}\n"
    "        {%- set role = message['role'] -%}\n"
    "    {%- endif -%}\n"
    "    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else \"\") }}\n"
    "    {%- if message['content'] is string -%}\n"
    "        {{ message['content'] | trim }}\n"
    "    {%- elif message['content'] is iterable -%}\n"
    "        {%- for item in message['content'] -%}\n"
    "            {%- if item['type'] == 'image' -%}\n"
    "                {{ '<start_of_image>' }}\n"
    "            {%- elif item['type'] == 'text' -%}\n"
    "                {{ item['text'] | trim }}\n"
    "            {%- endif -%}\n"
    "        {%- endfor -%}\n"
    "    {%- else -%}\n"
    "        {{ raise_exception(\"Invalid content type\") }}\n"
    "    {%- endif -%}\n"
    "    {{ '<end_of_turn>\n' }}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "    {{'<start_of_turn>model\n'}}\n"
    "{%- endif -%}\n"
)
# Tiny text model: one sliding-window layer (window 8, shorter than every prompt) and one global layer,
# like Gemma 3's 5:1 local/global pattern; GQA as in the 4B model.
TINY_TEXT_KW = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=8, sliding_window=8,
                    layer_types=["sliding_attention", "full_attention"], max_position_embeddings=4096)
TINY_VISION_KW = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      image_size=28, patch_size=14)
# transformers-5 module prefix -> key prefix in the original google/gemma-3-4b-it checkpoint
LEGACY_PREFIXES = (("model.language_model.", "language_model.model."), ("model.vision_tower.", "vision_tower."),
                   ("model.multi_modal_projector.", "multi_modal_projector."))


def make_gemma_tokenizer():
    """Byte-level BPE trained in-process on CORPUS with Gemma's special tokens and chat template.

    eos is '<eos>' while turns end with '<end_of_turn>', as in the real tokenizer, so a config that
    used the eos token as end-of-turn would supervise the wrong token.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=GEMMA_SPECIAL, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS * 5, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>",
                                   unk_token="<unk>", chat_template=GEMMA_TEMPLATE)


def _legacy_key(key: str) -> str:
    for new, old in LEGACY_PREFIXES:
        if key.startswith(new):
            return old + key[len(new):]
    return key


def make_tiny_gemma3_dir(path: Path, *, seed: int = 0) -> Path:
    """Save a RANDOM tiny Gemma3ForConditionalGeneration (text 2 layers x 32 wide + a 1-layer SigLIP tower)
    and its tokenizer to `path`, with the keys of the original google/gemma-3-4b-it checkpoint."""
    from safetensors.torch import save_file
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig

    path.mkdir(parents=True, exist_ok=True)
    tok = make_gemma_tokenizer()
    tok.save_pretrained(path)
    text = Gemma3TextConfig(vocab_size=len(tok), pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                            bos_token_id=tok.bos_token_id, **TINY_TEXT_KW)
    config = Gemma3Config(text_config=text, vision_config=SiglipVisionConfig(**TINY_VISION_KW), mm_tokens_per_image=4)
    torch.manual_seed(seed)
    model = Gemma3ForConditionalGeneration(config)
    state = {_legacy_key(k): v.detach().contiguous().clone() for k, v in model.state_dict().items()
             if k != "lm_head.weight"}  # tied to the embedding, never stored
    save_file(state, str(path / "model.safetensors"), metadata={"format": "pt"})
    raw = config.to_dict()
    raw["architectures"] = ["Gemma3ForConditionalGeneration"]
    (path / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return path


def gemma_mapping(model_dir: Path, tmp: Path, kind: str = "llm-qlora", **overrides) -> dict:
    """base_mapping for the tiny Gemma checkpoint: text_only, '<end_of_turn>' as end of turn, CPU float32."""
    return base_mapping(model_dir, tmp, kind, **{"eot_token": GEMMA_EOT, "text_only": True, **overrides})


def tiny_gemma_config(model_dir: Path, tmp: Path, kind: str = "llm-qlora", **overrides) -> LLMConfig:
    return config_from_mapping(gemma_mapping(model_dir, tmp, kind, **overrides), "tiny_gemma", "<synthetic>")

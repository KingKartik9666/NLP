"""Load a causal LM (optionally NF4 4-bit + LoRA / DoRA / PiSSA adapters) and score the label tokens.

Options from the config: load_in_4bit (bitsandbytes NF4, CUDA only), peft_method, label_head
(full LM head, or a Linear holding only the 3 label-token rows), embed_on_cpu (input embedding kept
on the CPU through an accelerate device map), text_only (only the language model of an image-text
checkpoint such as google/gemma-3-4b-it, loaded as a plain causal LM; every text weight must come
from the checkpoint). The CUDA paths run only in the VRAM probe, real runs
and the opt-in GPU test; the default test suite uses the full-precision CPU path with a tiny model.
Every Hub file (tokenizer, config, weights, checkpoint shards) is read at cfg.revision, a pinned
commit SHA; resolved_revision() reports the snapshot the files actually came from.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from stance.llm.config import LLMConfig, float16_refusal, requires_bf16
from stance.llm.verbalizer import Verbalizer, build_verbalizer
from stance.predict import resolve_device

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
NO_REENTRANT = {"use_reentrant": False}  # non-reentrant checkpointing: frozen inputs need no grad hook
# hf_device_map values that make peft re-dispatch the whole model when an adapter is loaded
OFFLOAD_DEVICES = frozenset({"cpu", "disk"})
# text_only: checkpoint-key renames (regex -> replacement, transformers' from_pretrained key_mapping) that
# load the language model of an image-text checkpoint into a plain causal LM (model.* / lm_head.*). The
# original Gemma 3 / llava layout stores it as language_model.model.* (+ language_model.lm_head.*);
# checkpoints saved by newer transformers use model.language_model.*. Vision-tower and projector tensors
# stay "unexpected" and are never loaded. Without these renames transformers 5.23 loads no text weight
# and silently initialises them all at random (measured 2026-11-30), hence check_text_only_load.
TEXT_ONLY_KEY_MAPPING = {
    r"^language_model\.model\.": "model.",
    r"^language_model\.lm_head\.": "lm_head.",
    r"^model\.language_model\.": "model.",
}
log = logging.getLogger(__name__)


def torch_dtype(name: str) -> torch.dtype:
    return _DTYPES[name]


def autocast_ctx(device: torch.device, dtype: torch.dtype):
    """Autocast to bf16/fp16 on CUDA; no-op on CPU or for float32."""
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def free_cuda_cache(device: torch.device) -> None:
    """Return cached blocks to the driver after an out-of-memory error (no-op off CUDA)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def model_device(model) -> torch.device:
    """Where the decoder layers run: inputs go there (an embedding kept on the CPU is reached by
    accelerate's hooks). Falls back to the first parameter for models without '.layers.'."""
    for name, param in model.named_parameters():
        if ".layers." in name:
            return param.device
    return next(model.parameters()).device


def resolved_revision(name_or_path: str, revision: str) -> str | None:
    """Commit SHA of the cached snapshot `name_or_path` resolves to at `revision`; None for a local directory.

    Reads the cache only (call it after loading). Raises FileNotFoundError when the Hub files are
    not cached and RuntimeError when the snapshot is not the requested commit.
    """
    from transformers.utils import cached_file
    from transformers.utils.hub import extract_commit_hash

    if Path(name_or_path).is_dir():
        return None
    path = cached_file(name_or_path, "config.json", revision=revision, local_files_only=True,
                       _raise_exceptions_for_missing_entries=False)
    if path is None:
        raise FileNotFoundError(f"{name_or_path}@{revision}: config.json is not in the local Hub cache")
    commit = extract_commit_hash(path, None)
    if commit != revision:
        raise RuntimeError(f"{name_or_path}: requested revision {revision} but the cached files are from {commit}")
    return commit


def load_tokenizer(name_or_path: str, revision: str | None = None):
    """Tokenizer (at `revision`) with LEFT padding and a pad token (eos if the tokenizer defines none)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _quantization(cfg: LLMConfig):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.bnb_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_double_quant,
        bnb_4bit_compute_dtype=torch_dtype(cfg.compute_dtype),
        # modules placed on the CPU by embed_on_cpu stay unquantised (an embedding is never quantised)
        llm_int8_enable_fp32_cpu_offload=cfg.embed_on_cpu,
    )


def device_map(cfg: LLMConfig, device: torch.device, tied: bool) -> dict | None:
    """accelerate device map: everything on the GPU, or (embed_on_cpu) the input embedding on the CPU.

    The LM head goes to the CPU with the embedding when the two are tied (tied weights share one
    device) or when label_head=label_rows will replace it by a small GPU head right after loading,
    so the full head never occupies GPU memory. Module names follow HF Qwen/Llama causal LMs.
    """
    if device.type != "cuda":
        return None
    gpu = device.index if device.index is not None else torch.cuda.current_device()
    if not cfg.embed_on_cpu:
        return {"": gpu}
    head = "cpu" if tied or cfg.label_head == "label_rows" else gpu
    return {"model.embed_tokens": "cpu", "model.layers": gpu, "model.norm": gpu, "model.rotary_emb": gpu,
            "lm_head": head}


def _is_tied(name_or_path: str, revision: str | None = None) -> bool:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(name_or_path, revision=revision)
    return bool(getattr(config, "tie_word_embeddings", False))


def checkpoint_text_config(cfg: LLMConfig):
    """Config to build the model from: None = the checkpoint's own (AutoModelForCausalLM default, e.g.
    Qwen3), or with cfg.text_only the checkpoint's text sub-config (e.g. Gemma3TextConfig).

    Reads config.json only (at cfg.revision). Refuses, before any weight is read: compute_dtype
    float16 for a bf16-only family (by model_type, so local directories are covered too); text_only
    on a checkpoint with no text sub-config; and an image-text checkpoint WITHOUT text_only, which
    AutoModelForCausalLM would load whole (vision tower included, and LoRA's q/k/v_proj targets would
    also match the vision tower).
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(cfg.model_name, revision=cfg.revision)
    text = config.get_text_config(decoder=True)
    if cfg.compute_dtype == "float16" and (requires_bf16(config.model_type) or requires_bf16(text.model_type)):
        raise ValueError(float16_refusal(f"{cfg.model_name} (model_type {text.model_type})"))
    composite = text is not config
    if cfg.text_only and not composite:
        raise ValueError(f"text_only: {cfg.model_name} (model_type {config.model_type}) has no text sub-config "
                         "to load; set text_only: false")
    if composite and not cfg.text_only:
        raise ValueError(f"{cfg.model_name} is an image-text checkpoint (model_type {config.model_type}); set "
                         f"text_only: true to load only its language model ({text.model_type})")
    return text if cfg.text_only else None


def check_text_only_load(model, info: dict, name: str) -> None:
    """RuntimeError unless every parameter of a text_only model was read from the checkpoint.

    `info` is from_pretrained's loading info. Only a TIED output head may be absent (it shares the
    input embedding and is not stored). Missing or shape-mismatched weights mean the checkpoint
    layout is not one TEXT_ONLY_KEY_MAPPING covers: transformers would have initialised them at random.
    """
    head, embed = model.get_output_embeddings(), model.get_input_embeddings()
    tied = head is not None and embed is not None and head.weight is embed.weight
    head_key = f"{_module_name(model, head)}.weight" if tied else None
    missing = sorted(k for k in info.get("missing_keys") or () if k != head_key)
    mismatched = sorted(map(str, info.get("mismatched_keys") or ()))
    errors = list(info.get("error_msgs") or ())
    if missing or mismatched or errors:
        raise RuntimeError(f"text_only: {name}: {len(missing)} weights would be newly initialised (not in the "
                           f"checkpoint after TEXT_ONLY_KEY_MAPPING) {missing[:5]}, shape mismatches {mismatched[:5]}, "
                           f"errors {errors[:2]}; refusing a partly random model")
    log.info("text_only: loaded %s from %s; %d non-text checkpoint tensors left unloaded",
             type(model).__name__, name, len(info.get("unexpected_keys") or ()))


def _base_model(cfg: LLMConfig, device: torch.device):
    from transformers import AutoModelForCausalLM

    dtype = torch_dtype(cfg.compute_dtype)
    kwargs = {"dtype": dtype, "attn_implementation": cfg.attn_implementation, "revision": cfg.revision}
    if cfg.load_in_4bit and device.type != "cuda":
        raise ValueError("load_in_4bit needs CUDA (bitsandbytes NF4)")
    text_config = checkpoint_text_config(cfg)
    if text_config is not None:
        kwargs.update(config=text_config, key_mapping=TEXT_ONLY_KEY_MAPPING, output_loading_info=True)
    dmap = device_map(cfg, device, _is_tied(cfg.model_name, cfg.revision) if cfg.embed_on_cpu else False)
    if cfg.load_in_4bit:
        kwargs["quantization_config"] = _quantization(cfg)
    if dmap is not None:
        kwargs["device_map"] = dmap
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs)
    if text_config is not None:
        model, info = model
        check_text_only_load(model, info, cfg.model_name)
    if dmap is None:
        return model.to(device)
    if cfg.embed_on_cpu:
        place_embedding_on_cpu(model, cfg.model_name, dtype, model_device(model), revision=cfg.revision)
    return model


# ------------------------------------------------------------------ embed_on_cpu: real CPU weights

def checkpoint_tensors(name_or_path: str, keys: Sequence[str], dtype: torch.dtype, *,
                       revision: str | None = None) -> dict[str, torch.Tensor]:
    """Read `keys` from the model's safetensors checkpoint (at `revision`) on the CPU, cast to `dtype`.

    Works for a local directory or a hub id already in the HF cache (local_files_only: never
    downloads). Sharded checkpoints are resolved through model.safetensors.index.json.
    """
    import json

    from safetensors import safe_open
    from transformers.utils import cached_file

    def local(filename: str) -> str | None:
        return cached_file(name_or_path, filename, revision=revision, local_files_only=True,
                           _raise_exceptions_for_missing_entries=False)

    index = local("model.safetensors.index.json")
    if index is not None:
        weight_map = json.loads(Path(index).read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = dict.fromkeys(keys, "model.safetensors")
    missing = [k for k in keys if k not in weight_map]
    if missing:
        raise KeyError(f"{name_or_path}: checkpoint has no tensors {missing}")
    out: dict[str, torch.Tensor] = {}
    for shard in sorted({weight_map[k] for k in keys}):
        path = local(shard)
        if path is None:
            raise FileNotFoundError(f"{name_or_path}: shard {shard} is not available locally")
        with safe_open(path, framework="pt", device="cpu") as handle:
            names = set(handle.keys())
            for key in (k for k in keys if weight_map[k] == shard):
                if key not in names:
                    raise KeyError(f"{name_or_path}: {key} not in {shard}")
                out[key] = handle.get_tensor(key).to(dtype)
    return out


def _module_name(model, module) -> str | None:
    return next((name for name, m in model.named_modules() if m is module), None)


def materialize_offloaded(model, name_or_path: str, dtype: torch.dtype, *, revision: str | None = None) -> list[str]:
    """Give every parameter left on the meta device (accelerate CPU offload) its real weights on the CPU.

    Weights come from the checkpoint at `revision`; the owning modules lose their accelerate hooks,
    so they run as plain CPU modules. With tie_word_embeddings the output head is never read from
    the checkpoint (a tied checkpoint does not store lm_head.weight, yet a device map can leave a
    split copy of it on meta): it is re-pointed at the materialised input embedding instead.
    Returns the parameter names read from the checkpoint.
    """
    from accelerate.hooks import remove_hook_from_module
    from accelerate.utils import set_module_tensor_to_device

    head, embed = model.get_output_embeddings(), model.get_input_embeddings()
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    head_name = _module_name(model, head) if tied and head is not None else None
    meta = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    names = [n for n in meta if head_name is None or not n.startswith(f"{head_name}.")]
    tensors = checkpoint_tensors(name_or_path, names, dtype, revision=revision) if names else {}
    for name in names:
        set_module_tensor_to_device(model, name, "cpu", value=tensors[name])
        owner = model.get_submodule(name.rsplit(".", 1)[0])
        owner.get_parameter(name.rsplit(".", 1)[1]).requires_grad_(False)
        remove_hook_from_module(owner, recurse=True)
    if head is not None and tied and head.weight is not embed.weight and embed.weight.device.type == "cpu":
        # offloading can split a tie (one side meta, the other a stale copy): share one CPU tensor again
        remove_hook_from_module(head, recurse=True)
        head.weight = embed.weight
    leftover = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if leftover:
        raise RuntimeError(f"parameters still on the meta device after materialising: {leftover}")
    return names


def bridge_to(module: torch.nn.Module, device: torch.device) -> None:
    """Run `module` where its weights are (CPU) and hand its output to `device`.

    A pre-hook moves the first positional input to the module's weight device and a forward hook
    moves the output to `device`. Hooks registered later (e.g. enable_input_require_grads) see the
    moved output.
    """
    def to_weights(mod, args):
        return (args[0].to(mod.weight.device), *args[1:]) if args else None

    def to_device(mod, args, output):
        return output.to(device)

    module.register_forward_pre_hook(to_weights)
    module.register_forward_hook(to_device)


def place_embedding_on_cpu(model, name_or_path: str, dtype: torch.dtype, device: torch.device, *,
                           revision: str | None = None) -> None:
    """embed_on_cpu after loading: real CPU weights (not accelerate's meta offload), no accelerate
    hooks, inputs moved to the CPU and hidden states handed to `device`. A CPU-resident output head
    (tied to the embedding) is bridged the same way, so logits arrive on `device` too."""
    from accelerate.hooks import remove_hook_from_module

    materialize_offloaded(model, name_or_path, dtype, revision=revision)
    seen = set()
    for module in (model.get_input_embeddings(), model.get_output_embeddings()):
        if module is None or id(module) in seen or module.weight.device.type != "cpu":
            continue
        seen.add(id(module))
        remove_hook_from_module(module, recurse=True)
        if module.weight.dtype != dtype:
            module.to(dtype)
        bridge_to(module, device)


def apply_label_head(model, first_ids: Sequence[int], *, trainable: bool) -> None:
    """Replace the LM head by a bias-free Linear holding only the label tokens' rows (in label order).

    Rows are copied from the current output embedding (the tied input embedding for tied models).
    Logits then have one column per label. The head is placed with the decoder layers; it is fp32
    when it will be trained, else in the copied rows' dtype. Untying stops a later tie_weights()
    from restoring the full head.
    """
    source = model.get_output_embeddings().weight
    if source.device.type == "meta":
        raise RuntimeError("output embedding is on the meta device; materialise it first (materialize_offloaded)")
    rows = source.detach()[torch.tensor(list(first_ids), device=source.device)]
    head = torch.nn.Linear(rows.shape[1], rows.shape[0], bias=False, device=model_device(model),
                           dtype=torch.float32 if trainable else rows.dtype)
    with torch.no_grad():
        head.weight.copy_(rows.to(head.weight.device, head.weight.dtype))
    head.weight.requires_grad_(trainable)
    model.config.tie_word_embeddings = False
    model.set_output_embeddings(head)


def _enable_checkpointing(model) -> None:
    """Non-reentrant activation checkpointing (+ input grads, harmless here and needed if reentrant)."""
    if hasattr(model, "activation_checkpointing_enable"):  # transformers >= 5.23 name
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=NO_REENTRANT)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=NO_REENTRANT)
    model.enable_input_require_grads()


def lora_config(cfg: LLMConfig):
    """peft LoraConfig for cfg.peft_method: plain LoRA, DoRA (use_dora) or PiSSA init."""
    from peft import LoraConfig

    head = cfg.label_head == "label_rows" and cfg.label_head_trainable
    return LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), bias="none", task_type="CAUSAL_LM",
        use_dora=cfg.peft_method == "dora",
        init_lora_weights=cfg.peft_method if cfg.is_pissa else True,
        modules_to_save=["lm_head"] if head else None,
        revision=cfg.revision,  # base-model commit, recorded in adapter_config.json
    )


def _add_lora(model, cfg: LLMConfig):
    """Wrap with LoRA/DoRA/PiSSA adapters; only adapter params (and a trainable label head) train.

    get_peft_model freezes the base; peft keeps adapter weights in fp32 by default, so 16-bit compute
    still updates fp32 params. cfg.kbit_prepare (default off) runs peft.prepare_model_for_kbit_training,
    which also upcasts every non-4-bit parameter (embeddings, tied lm_head, norms) to fp32.
    """
    from peft import get_peft_model, prepare_model_for_kbit_training

    for param in model.parameters():
        param.requires_grad = False
    if cfg.load_in_4bit and cfg.kbit_prepare:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing,
                                                activation_checkpointing_kwargs=NO_REENTRANT)
    elif cfg.gradient_checkpointing:
        _enable_checkpointing(model)
    model.config.use_cache = False
    return get_peft_model(model, lora_config(cfg))


def load_model(cfg: LLMConfig, for_training: bool, *, adapter_dir: Path | None = None):
    """(model, tokenizer). Training: base (+NF4) with fresh adapters (cfg.peft_method).

    Inference: base model in eval mode, plus the saved adapter from `adapter_dir` if given.
    With cfg.label_head=label_rows the LM head is replaced by the label rows BEFORE adapters are
    added or loaded (a trained head is restored from the adapter's modules_to_save).
    The tokenizer pads on the left (see score_labels).
    """
    if for_training and not cfg.is_training:
        raise ValueError(f"config kind {cfg.kind} has no training settings")
    if for_training and adapter_dir is not None:
        raise ValueError("adapter_dir is for inference; training always starts from fresh adapters")
    device = resolve_device(cfg.device)
    tokenizer = load_tokenizer(cfg.model_name, cfg.revision)
    model = _base_model(cfg, device)
    resolved_revision(cfg.model_name, cfg.revision)  # raises unless the cached files are that commit
    if cfg.label_head == "label_rows":
        verbalizer = build_verbalizer(tokenizer, cfg.answers, labels=cfg.labels, eot_token=cfg.eot_token)
        apply_label_head(model, verbalizer.first_ids, trainable=for_training and cfg.label_head_trainable)
    if for_training:
        return _add_lora(model, cfg), tokenizer
    if adapter_dir is not None:
        model = load_adapter(model, Path(adapter_dir), embed_on_cpu=cfg.embed_on_cpu)
    model.eval()
    return model, tokenizer


def _hide_offload_map(model) -> dict | None:
    """Remove model.hf_device_map if it names the CPU or disk and return it; else None (attribute kept)."""
    dmap = getattr(model, "hf_device_map", None)
    if dmap is None or not OFFLOAD_DEVICES & set(dmap.values()):
        return None
    del model.hf_device_map
    return dmap


def load_adapter(model, adapter_dir: Path, *, embed_on_cpu: bool):
    """PeftModel.from_pretrained WITHOUT peft's re-dispatch of a model that has CPU-placed modules.

    peft 0.22 strips accelerate hooks and runs infer_auto_device_map + dispatch_model on the whole
    model whenever hf_device_map holds 'cpu'/'disk' (embed_on_cpu does): the CPU embedding (and a
    tied head) would silently move to the GPU, or 4-bit layers would be offloaded. The map is hidden
    during the load and restored after it; every base parameter must then sit where it was before.
    """
    from peft import PeftModel

    before = {name: p.device for name, p in model.named_parameters()}
    hidden = _hide_offload_map(model)
    try:
        peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    finally:
        if hidden is not None:
            model.hf_device_map = hidden
    moved = [f"{n}: {before[n]} -> {p.device}" for n, p in peft_model.get_base_model().named_parameters()
             if n in before and p.device != before[n]]
    if moved:
        raise RuntimeError(f"loading the adapter moved base parameters: {moved[:5]}")
    if embed_on_cpu and peft_model.get_input_embeddings().weight.device.type != "cpu":
        raise RuntimeError("embed_on_cpu: the input embedding left the CPU while the adapter loaded")
    return peft_model


def left_pad(rows: Sequence[Sequence[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """input_ids / attention_mask / position_ids for left-padded rows (every row ends at -1)."""
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, width - len(row):] = torch.tensor(list(row), dtype=torch.long)
        mask[i, width - len(row):] = 1
    return {"input_ids": ids, "attention_mask": mask, "position_ids": (mask.cumsum(dim=1) - 1).clamp(min=0)}


def _label_logp(model, rows: Sequence[Sequence[int]], pad_id: int, device: torch.device,
                first_ids: torch.Tensor, n_labels: int) -> np.ndarray:
    """(len(rows), n_labels) first-answer-token log-probs for one left-padded batch."""
    batch = {k: v.to(device) for k, v in left_pad(rows, pad_id).items()}
    with autocast_ctx(device, compute_dtype_of(model)):
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]
    logp = torch.log_softmax(logits.float(), dim=-1)
    if logp.size(-1) != n_labels:  # full vocabulary head: pick the label tokens' columns
        logp = logp[:, first_ids.to(logp.device)]
    return logp.cpu().numpy()


@torch.no_grad()
def score_labels(model, tokenizer, verbalizer: Verbalizer, prompts: Sequence[str], batch_size: int,
                 max_len: int, *, min_batch: int = 1, on_oom: Callable[[int], None] | None = None) -> np.ndarray:
    """Log-probabilities (n, n_labels) of each label's FIRST answer token, columns in verbalizer.labels
    order (= cfg.labels), rows in input order.

    Prompts are rendered and already fitted (stance.llm.prompt.fit_prompt); one longer than
    `max_len` tokens raises instead of being cut silently. Rows are sorted LONGEST FIRST (so an
    out-of-memory error shows on the first batch, not after most of the slice) and LEFT-padded so
    the last non-pad position is the final column for every row; only that position's logits are
    computed (logits_to_keep=1). With the full LM head, values are full-vocabulary log-softmax, so
    exp().sum(1) is the probability mass the model puts on the answers; with a label-rows head
    (apply_label_head) the logits ARE the label columns and the log-softmax runs over them (mass 1).

    A torch.cuda.OutOfMemoryError halves the batch size (never below `min_batch`) and retries the
    same rows; the smaller size is kept for the rest (later rows are no longer). `on_oom(new_size)`
    is called on each halving. At `min_batch` the error is raised. The model runs in eval mode and
    its previous mode is restored on return or error.
    """
    n_labels = len(verbalizer.labels)
    if len(prompts) == 0:
        return np.zeros((0, n_labels), dtype=np.float32)
    if not 1 <= min_batch <= batch_size:
        raise ValueError(f"need 1 <= min_batch <= batch_size, got min_batch={min_batch}, batch_size={batch_size}")
    rows = [list(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    longest = max(len(r) for r in rows)
    if longest > max_len:
        raise ValueError(f"a prompt has {longest} tokens > max_len={max_len}; fit prompts first")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    device = model_device(model)
    first_ids = torch.tensor(verbalizer.first_ids, dtype=torch.long)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]), reverse=True)  # stable: ties keep input order
    out = np.zeros((len(rows), n_labels), dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        start, size = 0, batch_size
        while start < len(order):
            idx = order[start:start + size]
            try:
                out[idx] = _label_logp(model, [rows[i] for i in idx], pad_id, device, first_ids, n_labels)
            except torch.cuda.OutOfMemoryError:
                if size <= min_batch:
                    raise
                oom = True
            else:
                oom = False
            if oom:  # outside the except block: the failed batch's tensors are released first
                size = max(min_batch, size // 2)
                free_cuda_cache(device)
                log.warning("out of memory scoring %d rows of up to %d tokens; retrying at batch size %d",
                            len(idx), len(rows[idx[0]]), size)
                if on_oom is not None:
                    on_oom(size)
                continue
            start += len(idx)
    finally:
        model.train(was_training)
    return out


@torch.no_grad()
def generate_answers(model, tokenizer, prompts: Sequence[str], *, max_new_tokens: int, batch_size: int,
                     eos_token_id: int) -> list[str]:
    """Greedy continuations of rendered prompts (decoded, special tokens skipped), in input order.

    Left-padded batches in eval mode (the previous mode is restored); positions come from the
    attention mask inside generate. Used only for diagnostics, never for predictions.
    """
    from transformers import GenerationConfig

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    gen_cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=pad_id,
                               eos_token_id=eos_token_id)
    device = model_device(model)
    texts: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(prompts), batch_size):
            rows = [list(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts[start:start + batch_size]]
            batch = left_pad(rows, pad_id)
            ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
            with autocast_ctx(device, compute_dtype_of(model)):
                out = model.generate(input_ids=ids, attention_mask=mask, generation_config=gen_cfg)
            texts.extend(tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True))
    finally:
        model.train(was_training)
    return texts


def compute_dtype_of(model) -> torch.dtype:
    """bnb compute dtype of a 4-bit model (its fp32-upcast norms must not switch autocast off),
    else the dtype of the model's first floating-point parameter."""
    qcfg = getattr(model.config, "quantization_config", None)
    value = qcfg.get("bnb_4bit_compute_dtype") if isinstance(qcfg, dict) else getattr(qcfg, "bnb_4bit_compute_dtype", None)
    if isinstance(value, torch.dtype):
        return value
    if value is not None:
        return _DTYPES[str(value).replace("torch.", "")]
    return next(p.dtype for p in model.parameters() if p.is_floating_point())


def probabilities(logp: np.ndarray) -> np.ndarray:
    """Renormalise label log-probs to a distribution over the labels only (rows sum to 1)."""
    shifted = logp - logp.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def predictions_table(df: pd.DataFrame, logp: np.ndarray, labels: Sequence[str],
                      truncated: Sequence[bool]) -> pd.DataFrame:
    """id, lang, [label], pred, p_<label> (over labels), label_mass, truncated; rows as in `df`."""
    cols = [c for c in ("id", "lang", "label") if c in df.columns]
    table = df[cols].reset_index(drop=True).copy()
    table["pred"] = [labels[i] for i in logp.argmax(axis=1)]
    table[[f"p_{lab}" for lab in labels]] = probabilities(logp)
    table["label_mass"] = np.exp(logp).sum(axis=1)
    table["truncated"] = list(truncated)
    return table

# Step 7: IndicTrans2 translation (2026-11-18)

Scope: en -> hi/bn copies of train/dev/holdout (translate-train and translated dev), and hi/bn -> en of the
1,000 AISoMe test INPUTS (translate-test). No training, no labels, no tuning on test comments.

## What was built
- `src/stance/translate.py`: `load_translator(direction, device)` -> `Translator.translate(texts, src_lang, tgt_lang, batch_size)`
  (+ `translate_detailed` with per-row flags). Config in `configs/translate.yaml`.
- `scripts/translate_all.py`: deterministic, resumable; cache `data/cache/translations.jsonl`.
- `tests/test_translate.py`: 22 fast tests (synthetic fixtures) + 1 `@pytest.mark.slow` real-model smoke test
  (`pytest -m slow`). `slow` marker registered in `pyproject.toml`; the default run deselects it.

## Models (pinned)
| direction | repo | revision |
|---|---|---|
| en-indic | ai4bharat/indictrans2-en-indic-dist-200M | 2cfd0a20057756d756bf3e53528f492afc52f91a |
| indic-en | ai4bharat/indictrans2-indic-en-dist-200M | d66a2122ad6d28184f3dc3797b652bd80ae3f65f |

Pipeline = the model-card example: `IndicProcessor.preprocess_batch` -> tokenizer (left pad, `</s>`) ->
`generate(num_beams=4, max_length=256, min_length=0, use_cache=True)` -> decode (skip specials, v4 clean-up) ->
`IndicProcessor.postprocess_batch`. fp16 on GPU (as in the card). Language codes eng_Latn / hin_Deva / ben_Beng.
The card uses num_beams=5; we use 4 (task default). Runs read the local HF cache only (`HF_HUB_OFFLINE=1`).

## transformers 5.23 incompatibilities found and how they are handled
The IndicTrans2 remote code targets transformers 4.32. Loading it as-is under 5.23 fails, and one failure is
SILENT. Every fix is applied in `translate.py` (the pinned remote files are not edited) and checked at load:
1. `configuration_indictrans.py` imports `transformers.onnx` (removed in v5) for an ONNX export class that
   inference never uses -> an inert stub module is registered only if the import fails.
2. The remote `tie_weights()` override / list `_tied_weights_keys` crash v5's loader -> replaced with the v5
   dict mapping. All 767 checkpoint tensors load (no missing/unexpected keys; asserted on every load; values
   compared tensor-by-tensor against `model.safetensors` once during development: 0 mismatches, both models).
3. v5 `generate` passes an `EncoderDecoderCache`; the model indexes legacy tuples (TypeError) ->
   `_supports_default_dynamic_cache = False`, so generate keeps the model's tuple cache and its own
   `_reorder_cache`. Check: cached vs uncached outputs identical for greedy and beam-4 in all four directions
   (en->hi, en->bn on 10 dev sentences; hi->en, bn->en on 5 / 3 synthetic sentences) in fp32 and bf16; in fp16
   one greedy hi->en case differed ("must" vs "should"), which disappears in fp32/bf16 -> fp16 near-tie
   numerics, not a cache bug.
4. **Silent bug**: v5 leaves the non-persistent sinusoidal position tables zero-filled after meta-device init.
   The model still produces fluent-looking but scrambled output (it loses word order; e.g. "Air travel produces
   far more carbon emissions than train travel." came out with the comparison reversed). The tables are
   rebuilt from the module's own `get_embedding` after loading and verified (`check_position_tables`).
5. The remote tokenizer cannot be constructed under v5 (sets special-token attributes before
   `PreTrainedTokenizer.__init__`) -> `IT2Tokenizer` re-implements its inference path. Parity check against a
   v5-patched copy of the original class: encoding identical on all 2,602 English rows (x2 target tags) and all
   1,000 test inputs; decoding identical on 3,000 random id sequences per model.
6. `import IndicTransToolkit` fails under v5 (its collator imports a removed symbol) -> the compiled
   `processor` extension is loaded directly. `IndicProcessor` keeps a hidden FIFO of placeholder maps
   (preprocess pushes, postprocess pops); unpaired calls block forever or mis-assign placeholders, so every batch
   uses a fresh instance (construction < 1 ms).

## Length handling
Model limits: 256 source positions and 256 target positions. Source budget per segment: 200 tokens (incl. 2
language tags and `</s>`).
- en -> indic: whole row (as in the model card); split into sentences only if over budget.
- indic -> en: always sentence-split with indicnlp `sentence_split(..., delim_pat=DELIM_PAT_NO_DANDA)`, which is what
  the official IndicTrans2 engine's `translate_paragraph` does (github.com/AI4Bharat/IndicTrans2,
  `inference/engine.py`); translated sentences are joined with one space. Fragments without letters/digits
  (e.g. the second '!' of '!!') are merged into the neighbouring sentence.
- Any segment still over budget is cut into word windows that fit. Outputs that reach max_length without `</s>`
  are flagged `hit_max_length`; sources over 256 tokens are flagged `src_truncated`.

RUN_RESULTS_PLACEHOLDER

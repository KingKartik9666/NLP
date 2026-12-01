# Gate C runbook: one prediction of the 1,000 AISoMe test comments

Prepared 2026-12-01 (about 07:15 IST) on the CPU. **Nothing in this runbook has been run on the test
set.** Gate C is still not approved. Run the GPU step only after the user has said yes explicitly and
the PIPELINE.md line in section 3 has been added.

Scope: the deployed model predicts `data/processed/test_inputs.csv` (500 hi + 500 bn) once, on the local
RTX 4050, and the output files are checked. The step that re-scores the English holdout is not in this
runbook (see section 8).

## 1. Facts this runbook relies on (verified 2026-12-01)

| Item | Value | Source |
|---|---|---|
| Run | `qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061` (Qwen/Qwen3-8B, QLoRA NF4, Colab T4 fp16), raw argmax | CLAUDE.md, `runs/<run>/run.json` |
| Model revision | `b968826d9c46dd6066d109eabc6255188de91218` (snapshot present in `K:\hf_cache`) | `llm_config.yaml`, `run.json` |
| prompt_sha | `4aceea7dc449` (current code gives the same value) | `run.json`, `stance.llm.prompt.prompt_sha()` |
| Adapter sha256 | `248fbfd28268f4b5c8dc866f5104203e255759e7fea632e77f1544c698f24055` (= `deploy/config.yaml`) | `sha256sum` |
| Dev result | Macro-F1 0.7591, weighted-F1 0.7766 (555 rows); hi+bn pooled 0.7246 | `run.json`, PIPELINE.md |
| Local stack check | RTX 4050 + `configs/local_rtx4050.yaml`: 555/555 dev labels agree with the Colab run; 151.2 s for 99,408 prompt tokens (657.3 tok/s); model load 27.5 s; peak 3,743 MiB | `runs/<run>/rescore_local/rescore.json`, `logs/rescore8b_full.log` |
| Pre-load checks | `rescore_llm_dev.py --check-only` passed today: overrides accepted, dev fingerprints and saved predictions match; no model loaded, nothing written | run 2026-12-01 |
| Test inputs | `data/processed/test_inputs.csv`, sha256 `c91073bcf7ec6a20159bced3d716c778833e6a933f25c115078f55a49ee0b0c4`; columns `id,raw_id,lang,text,is_blank`; 1,000 rows, hi 500 / bn 500; raw ids 1..500 in each language | `ml_pipeline/test_input_profile.json` |

### Input profile (inputs only, no labels exist; CPU, run's own tokenizer and prompt builder)

Made with `scripts/profile_prediction_inputs.py`. A second run today gave the same JSON as
`ml_pipeline/test_input_profile.json`.

| | hi | bn | all |
|---|---|---|---|
| rows | 500 | 500 | 1,000 |
| script (after cleaning) | Devanagari 462, mixed 38 | Bengali 475, mixed 25 | Latin-only (Romanized) 0 |
| empty text | 0 | 0 | 0 |
| prompt tokens total | 157,350 | 172,337 | 329,687 |
| mean / p50 / p95 / max | 314.7 / 235 / 797.15 / 1,137 | 344.7 / 252 / 831.15 / 1,280 | 329.7 / 244 / 820.15 / 1,280 |
| prompts over 512 / over 1,024 tokens | 82 / 2 | 96 / 6 | 178 / 8 |
| prompts cut at max_len_infer 1,280 | 0 | 1 (312 tokens dropped; 1,592 uncut) | 1 |

Tokenizer check (CPU): `predict_llm.py` loads the tokenizer from the pinned HF snapshot, and the profiler
loads the copy saved in the run directory. The two `tokenizer.json` files differ byte for byte. Even so,
they produce identical rendered prompts and identical token ids on all 1,000 test prompts.

### Runtime estimate (local RTX 4050, `configs/local_rtx4050.yaml`)

- Token-based (main estimate): 27.5 s load + 329,687 / 657.3 tok/s = **529 s, about 9 min**.
- Row-based (cross-check): 27.5 + 1,000 x 0.2725 s = 300 s. This is too low, because test prompts are
  1.84 times longer on average than dev prompts (329.7 vs 179.1 tokens).
- Caveats: the speed was measured on dev prompts of at most 419 tokens, and per-token cost can rise with
  length. The 27.5 s load came minutes after a 24-row smoke run of the same model, so the OS file cache
  was probably warm; a cold load has not been measured. **Plan for 10-20 min.**
- VRAM: the measured peak was 3,743 MiB for prompts of at most 419 tokens. A 1,280-token prompt at
  batch 1 has **not been measured** on the 4050 (6,141 MiB total). Scoring starts with the longest
  prompt, so an out-of-memory error would appear on the first row, before any file is written.

## 2. Preconditions (all must hold)

1. **The deployed model is final.** The LoRA+ s42 retry holds the GPU until about 07:30 IST. Under the
   approved switch rule, a 4B-class run replaces the 8B only if dev Macro-F1 >= 0.7451 and hi+bn >= 0.7106.
   Wait for the grader's LoRA+ verdict. If the deployed run changes, every `RUN` below changes too, and
   the CPU profile and checks must be redone.
2. **The user said yes** to the single test prediction, and the line in section 3 is in PIPELINE.md.
3. **The GPU is free.** Only one GPU process may run at a time (no training, no rescore).
4. `K:\hf_cache` holds the Qwen3-8B snapshot (checked 2026-12-01: `models--Qwen--Qwen3-8B/snapshots/b968826d...`).

## 3. PIPELINE.md lines (the user approves; the orchestrator adds them, ASCII only)

Required. This is the line CLAUDE.md and PIPELINE.md ask for. Replace `<YYYY-MM-DD>` with the approval date:

```
- Override: final test - user approved predicting the 1,000 AISoMe test inputs once with qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061 (raw argmax, local RTX 4050, configs/local_rtx4050.yaml) on <YYYY-MM-DD> - reason: test prediction for the 3 Dec deliverable; the English holdout re-score is a separate decision
```

Notes on that line:
- `ml_pipeline/guard.py` (`_override_allows`) and the ml-pipeline hook (`OVERRIDE_C_LINE`) accept a line
  that has "override" plus "final test" and none of the words not / pending / awaiting / waiting / todo /
  unapproved / blocked / in progress. The line above has none of them; keep it that way if you edit it.
- The same line also lets `guard.final_test` run a second time on the English holdout (it was touched
  once on 2026-11-19). No LLM holdout scorer exists, though: `scripts/final_test.py` is encoder-only.
- Optional, for the ml-pipeline ledger: `- LLM Gate C: approved <YYYY-MM-DD> by user (test inputs predicted once with the run above)`.
  If the ml-pipeline hook is active, it refuses to record a Gate C approval while any figure in
  `ml_pipeline/figures/` lacks a `- Figure <name>.png: ...` line. Eleven figures lack one today:
  `12_dev_macro_f1.png` and the ten `13_*.png` (`13_8b_vs_4b`, `13_confidence`, `13_confusions`,
  `13_cross_lingual`, `13_dhoroni`, `13_error_types`, `13_f1_by_lang_class`, `13_length_bins`,
  `13_roundtrip_chrf`, `13_seed_flips`). Write those ledger lines first. `predict_llm.py` does not depend
  on this optional line: its gate is the `--i-have-gate-c` flag.

## 4. Commands (Git Bash, from `/k/NLP`)

```bash
cd /k/NLP
export HF_HOME='K:\hf_cache' HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
PY=/k/NLP/.venv/Scripts/python.exe
RUN=qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061
set -o pipefail
```

### A. CPU pre-checks (safe at any time; nothing written, no test text read)

```bash
CUDA_VISIBLE_DEVICES= $PY -X utf8 scripts/rescore_llm_dev.py --run-dir runs/$RUN \
    --overrides configs/local_rtx4050.yaml --tag gatec-precheck --check-only
sha256sum data/processed/test_inputs.csv runs/$RUN/adapter/adapter_model.safetensors
```

Expect `checks passed (no model loaded, nothing written)` and the two sha256 values from section 1. If
either differs, stop and ask.

### B. GPU is free

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
tasklist //FI "IMAGENAME eq python.exe"
```

PowerShell (shows the command lines; no `train_qlora.py`, `llm_eval.py` or `rescore_llm_dev.py` may be running):

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, CommandLine
```

### C. The single test prediction (one GPU process, about 10 min)

```bash
unset CUDA_VISIBLE_DEVICES
$PY -X utf8 scripts/predict_llm.py --run-dir runs/$RUN \
    --inputs data/processed/test_inputs.csv --out-dir predictions --out-name test \
    --overrides configs/local_rtx4050.yaml --i-have-gate-c 2>&1 | tee logs/predict_test_8b.log
```

Run it once. The overrides (`embed_on_cpu: true`, `label_head: label_rows`, `eval_batch_size: 1`) change
only memory placement and batch size; `compute_dtype` stays float16, like the Colab run. The prompt,
verbalizer, revision, adapter and max_len_infer 1,280 are the run's own settings. On success it prints
four paths:

| File | Content |
|---|---|
| `predictions/${RUN}_test.csv` | `id,raw_id,lang,lang_source,label,p_FAVOUR,p_AGAINST,p_NONE,label_mass,truncated` (1,000 rows) |
| `predictions/${RUN}_submission_hi.csv` | header `ID,Label`, raw ids 1..500, input order |
| `predictions/${RUN}_submission_bn.csv` | header `ID,Label`, raw ids 1..500, input order |
| `predictions/${RUN}_test_meta.json` | revision, prompt_sha, fingerprints, input sha256, overrides, truncation, label counts |

`predict_llm.py` writes nothing to `ml_pipeline/runs.jsonl`.

### D. Validate (CPU; no gold involved)

```bash
for L in hi bn; do
  CUDA_VISIBLE_DEVICES= $PY -X utf8 scripts/validate_submission.py \
      --inputs data/processed/test_inputs.csv --output predictions/${RUN}_submission_$L.csv \
      --profile local --lang $L --expect-rows $L=500 --predictions predictions/${RUN}_test.csv \
      --report predictions/${RUN}_submission_$L.validation.json || echo "INVALID: $L"
done
```

Both must print `OK` and exit 0 (warnings are allowed; read them). The validator checks the following:
UTF-8 without BOM, the exact header `ID,Label`, 500 unique unpadded ids equal to the input raw ids in
input order, and labels exactly FAVOUR / AGAINST / NONE. It also checks that every label equals the
prediction table's label for that language. That last check is the only one that catches a swapped hi/bn
file, because both files use the raw ids 1..500. The report prints rows per language and the label
distribution. Because the language column is given, it reads only `id`, `raw_id` and `lang` from the
input, never the text.

### E. Meta check (CPU)

```bash
CUDA_VISIBLE_DEVICES= $PY -X utf8 -c "import json,sys; m=json.load(open(sys.argv[1],encoding='utf-8')); print({k: m[k] for k in ('n_rows','truncated','oom_batch_sizes','prompt_sha','resolved_revision','overrides')}); print(m['fingerprints']['inputs_file_sha256'])" predictions/${RUN}_test_meta.json
```

Expect: `n_rows` 1000, `truncated` {'bn': 1, 'hi': 0}, `oom_batch_sizes` [], `prompt_sha` 4aceea7dc449,
`resolved_revision` b968826d9c46dd6066d109eabc6255188de91218, three overrides (embed_on_cpu, label_head,
eval_batch_size), and the input sha256 `c91073bc...` from section 1.

## 5. What to hand in

- **The graded deliverable is the hosted app**, plus the paper (CLAUDE.md). The teacher uploads their
  hidden gold CSV (hi 500 + bn 500) to our app, downloads `id,label` and computes F1. We never see that
  gold, so this Gate C run produces **no test score**.
- From this run, keep `predictions/${RUN}_submission_{hi,bn}.csv`, `_test.csv`, `_test_meta.json`, the
  two `.validation.json` reports and `logs/predict_test_8b.log`. Use them as follows:
  1. In the paper, give only prediction statistics: label distribution per language and the 1 truncated
     prompt. Give no F1, because no labels exist for us.
  2. As a fallback if the app is down at grading time, give the teacher the two validated per-language
     files. They only work if the teacher's gold uses the AISoMe ids (1..500 per language) and accepts
     the header `ID,Label` (`configs/default.yaml`; the app writes `id,label`). Ask the teacher before
     relying on this.
- Commits and pushes are the user's decision. `predictions/` is tracked and the repo has a GitHub remote.

## 6. The same validated path for the teacher's gold (hosted app)

The app reproduces this run's decision path step by step:

| Step | Local Gate C run | Hosted app (teacher's upload) |
|---|---|---|
| Input parsing | `stance.prediction_inputs` (processed table: lang and raw_id given, text already cleaned) | `stance.serve.parse_upload`: reads only the id and text columns (any gold `label` column is ignored), then the same `prepare_prediction_inputs` with `clean_text` on and the language detected from the script |
| Prompt, verbalizer, model | the run's `llm_config.yaml`, prompt_sha 4aceea7dc449, adapter sha256 above, raw argmax | the same run files on the Modal Volume (`deploy/config.yaml` pins the adapter sha256), raw argmax |
| Execution | RTX 4050 overrides (CPU embedding, 3-row label head, batch 1) | the run's own T4 settings (full LM head, batch 4, fp16), like Colab |
| Output | `stance.submission.write_submission`, header `ID,Label`, ids = raw ids | the same writer, header `id,label`, ids = uploaded ids (an id starting with = + - @ that is not a number gets a leading `'`) |
| Check | `validate_submission.py --profile local` | `validate_submission.py --profile app` (the same checks; the input is read like the app reads it; the app's own `stance.serve.output_ids` gives the expected ids) |

Evidence that the two paths agree (aggregates only, CPU, 2026-12-01):
- `clean_text` is idempotent on all 1,000 processed test texts. The app path yields text identical to
  the local run's text on all 1,000 rows. So if the teacher's file holds these comments, raw or cleaned,
  the app builds the same prompts.
- Language detection agrees with the given language on 999/1,000 rows; 1 bn row is tagged `und`. The
  language only groups rows in reports; the prompt never sees it.
- Empty texts: the app labels them NONE without scoring them. The test inputs have 0 empty texts after
  cleaning, so this rule cannot make the two paths differ on them.
- The serving numerics differ from the local overrides. The local dev re-score agreed on 555/555 rows.
  The Modal T4 still needs its own check before the URL is shared: `deploy/rescore_remote.py`, which sends
  only our dev rows and requires label agreement >= 0.99 and |dev Macro-F1 delta| <= 0.01
  (`configs/rescore.yaml`; deploy/README.md step 6).

Checking the app's output without the gold:
- Before sharing the URL, upload the public `deploy/examples/smoke_dev.csv` (our dev rows plus one
  synthetic empty row), download the labels and run both checks:
  ```bash
  CUDA_VISIBLE_DEVICES= $PY -X utf8 scripts/validate_submission.py --inputs deploy/examples/smoke_dev.csv \
      --output ~/Downloads/smoke_dev_labels.csv --profile app --expect-rows hi=4 --expect-rows bn=4
  CUDA_VISIBLE_DEVICES= $PY -X utf8 deploy/check_smoke.py ~/Downloads/smoke_dev_labels.csv
  ```
  A simulated labels file built from `smoke_dev_expected.csv` passed the validator (13 rows: hi 4, bn 4,
  und 5).
- The teacher's file reaches the app only when the teacher uploads it. Never upload the test comments or
  any gold to Modal or another service yourself (CLAUDE.md). If the teacher shares their input file and
  the labels file the app returned, the same command applies with `--profile app`. It reads only the id
  and text columns; a label column is never loaded, and a file whose name contains "gold" or "holdout"
  is refused unopened. To also check the labels against the app's details file, add `--predictions <details file>`.

## 7. If something goes wrong

| Symptom | Meaning | Action |
|---|---|---|
| `refusing: pass --i-have-gate-c ...` (exit 2) | the flag is missing | nothing was read; add the flag only if the user approved Gate C |
| SystemExit about prompt_sha, revision, smoke run or snapshot | the code or model files changed since the run | stop; do not patch around it; ask |
| CUDA out of memory on the first row | the 1,280-token bn prompt does not fit | no file was written. Close other GPU users (browsers, other Python processes) and retry once. Do not lower `--max-len` or change the device without the user's decision: that changes prompts (it is logged in the meta). Never move the test comments to Modal |
| Process dies without a traceback | NVIDIA driver reset (nvlddmkm event 153 happened twice, 2026-11-30 and 2026-12-01) | if no output files exist, nothing was predicted; re-run once |
| Validator exit 1 | a file is malformed or does not match the prediction table | do not hand it in. Read the ERROR lines. Rebuild the per-language files from `predictions/${RUN}_test.csv` (no re-prediction) only after asking |
| Validator exit 2 | wrong path or column, or a gold-like file name | fix the command; nothing was judged |

A run that wrote its output files is final. Do not predict the test inputs a second time.

## 8. Not covered here

- English holdout re-score of the 8B (TRD section 12): needs its own decision and code (`scripts/final_test.py` is encoder-only).
- Hosted-app deployment steps: `deploy/README.md`.

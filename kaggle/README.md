# Kaggle runner: QLoRA on Qwen3-8B (cloud GPU)

`train_qlora_kaggle.py` trains LoRA adapters for `Qwen/Qwen3-8B` (NF4 4-bit base, fp16 compute) on a
Kaggle T4 with the same code as `scripts/train_qlora.py`, using `configs/llm/qwen3_8b_qlora_en_hi_bn.yaml`.
It writes the best adapter and one `runs.jsonl` record per seed to `/kaggle/working`.

Status: the runner is tested end to end on CPU with a tiny random model only. Nothing below has been
run on Kaggle yet. Memory, speed, the Kaggle image and quota are UNVERIFIED; run a smoke job first.

## Data rule

Upload ONLY English training rows, their IndicTrans2 copies, and the dev files. Never upload
`holdout*.csv`, `test*.csv`, `test_inputs.csv` or anything from `data/external/aisome2026_test/`.

The runner checks every file in the dataset against a strict allowlist and refuses to start on
anything else:

| Allowed path (relative to the dataset root) | What it is |
|---|---|
| `src/**/*.py` | the project package (no `__pycache__`, no other file types) |
| `configs/default.yaml`, `configs/llm/*.yaml` | base config and LLM configs |
| `kaggle/train_qlora_kaggle.py`, `kaggle/README.md` | this runner and this file |
| `data/processed/train*.csv`, `data/processed/dev*.csv` | train/dev splits (and `dev_dhoroni_bn.csv`) |

On top of that, any path containing `holdout` or `aisome`, or any file name starting with `test`
(any case, any suffix), is refused even where the allowlist would match it. Nothing else is
accepted (no `pyproject.toml`, notebooks, zips or `dataset-metadata.json`).

The config pins the model by commit (`revision:`), so the download is the same snapshot as locally.

## 1. Build the upload folder (local, PowerShell)

```powershell
$up = "K:\kaggle_upload\stance-qlora"
New-Item -ItemType Directory -Force "$up\data\processed", "$up\configs\llm", "$up\kaggle" | Out-Null
robocopy K:\NLP\src\stance "$up\src\stance" /E /XD __pycache__ | Out-Null
Copy-Item K:\NLP\configs\default.yaml "$up\configs\"
Copy-Item K:\NLP\configs\llm\qwen3_8b_qlora_en_hi_bn.yaml "$up\configs\llm\"
Copy-Item K:\NLP\kaggle\train_qlora_kaggle.py, K:\NLP\kaggle\README.md "$up\kaggle\"
foreach ($f in "train.csv","train_hi.csv","train_bn.csv","dev.csv","dev_hi.csv","dev_bn.csv","dev_dhoroni_bn.csv") {
    Copy-Item "K:\NLP\data\processed\$f" "$up\data\processed\"
}
Get-ChildItem -Recurse -File $up | Select-Object FullName   # check: only the allowlisted files above
```

`dev_dhoroni_bn.csv` is optional (without it the Dhoroni slice is skipped with a warning).

## 2. Upload as a private Kaggle dataset

kaggle.com > Datasets > New Dataset > drag the `stance-qlora` folder in, keep it Private, Create.
Note the slug, e.g. `<user>/stance-qlora`. (The Kaggle CLI `kaggle datasets create -p <folder>` also
works but needs a `dataset-metadata.json`; not tested here.)
When the code changes, upload a new dataset version.

## 3. Notebook settings

New Notebook > Add Input > your dataset. Settings: Accelerator = GPU T4 (a single T4 is used even
with "T4 x2"), Internet = On (needed for pip and the model download; requires a phone-verified account).
The P100 also works for fp16; any GPU without bf16 needs `compute_dtype: float16`, which this config has.

## 4. Cells

```python
!pip install -q "transformers==5.23.0" "peft==0.22.0" "bitsandbytes==0.50.2" "accelerate==1.16.0"
import torch; print(torch.__version__, torch.cuda.get_device_name(0))
```

The local runs used torch 2.6 (cu124). The Kaggle image ships its own torch; if the pins above fail to
install against it, record the versions you used (they are logged in each record's `versions`).

Find where Kaggle mounted the dataset (the folder name may be nested once more than shown below) and
use that path in the commands that follow; the runner itself finds the dataset root on its own:

```python
!find /kaggle/input -maxdepth 4 -name train_qlora_kaggle.py
```

Smoke run first (64 train rows, 64 rows per dev slice; logs to `runs_smoke.jsonl`, not a result):

```python
!python /kaggle/input/stance-qlora/kaggle/train_qlora_kaggle.py --seeds 42 --limit 64
```

Then one seed per session (a session is limited to about 12 hours; speed on a T4 is unmeasured):

```python
!python /kaggle/input/stance-qlora/kaggle/train_qlora_kaggle.py --seeds 42
```

Repeat in later sessions with `--seeds 43` and `--seeds 44`. The model (~16 GB of bf16 safetensors)
downloads to `HF_HOME` (default `/tmp/hf_cache`, kept out of `/kaggle/working`, whose contents are the
saved output). The runner pins training to GPU 0 and refuses bf16 on a GPU without native bf16 (compute capability
below 8.0, e.g. the T4). Each record logs skipped_updates (optimizer steps the fp16 GradScaler or a
non-finite gradient skipped); a run that skips more than max_skipped_update_frac (default 0.1) of its
steps is aborted as invalid (run_invalid.json, no runs.jsonl record).

## 5. Download the outputs

`/kaggle/working` holds `runs/<run_id>/` (adapter/, llm_config.yaml, tokenizer/, dev_predictions.csv,
dev_dhoroni_bn_predictions.csv, run.json), `runs.zip` (the same folder zipped) and `runs.jsonl`.
Use "Save Version" (Save & Run All) so the output persists, then download from the Output tab:
`runs.zip` and `runs.jsonl`.

Locally (PowerShell, from `K:\NLP`):

```powershell
Expand-Archive .\downloads\runs.zip -DestinationPath . -Force          # -> runs\<run_id>\
$have = Get-Content ml_pipeline\runs.jsonl | ForEach-Object { ($_ | ConvertFrom-Json).run_id }
Get-Content .\downloads\runs.jsonl | Where-Object { ($_ | ConvertFrom-Json).run_id -notin $have } |
    Add-Content -Encoding utf8 ml_pipeline\runs.jsonl
```

Each record's `run_dir` still says `/kaggle/working/runs/<run_id>`; the folder name is the `run_id`,
so `runs/<run_id>/` locally is the same run. Records carry `config.platform = "kaggle"`.

## What the runner does

1. Finds the dataset under `/kaggle/input` (the directory holding `src/stance/__init__.py`) and
   checks every file against the allowlist in "Data rule" (no holdout/test/AISoMe files, nothing else).
2. Loads `configs/default.yaml` and the 8B config; points `runs_dir`/`runs_log` at `/kaggle/working`.
3. Loads train (en + hi + bn, all required) and the 555-row selection dev (required), plus the
   Dhoroni slice if uploaded.
4. For each seed calls `stance.llm.train.train_qlora`: NF4 base, LoRA r16 on all linear projections,
   fp16 autocast with loss scaling, early stopping on selection-dev Macro-F1, best adapter only;
   Dhoroni is scored once after training with the best adapter. `peft_method: dora` and
   `label_head: label_rows` in the config work here too; `pissa` does not (it needs a 16-bit base).
5. Zips `runs/` to `runs.zip`.

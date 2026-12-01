# Colab runner: QLoRA on Qwen3-8B (free T4 GPU)

`train_qlora_colab.py` trains LoRA adapters for `Qwen/Qwen3-8B` (NF4 4-bit base, fp16 compute) on a
Colab T4, with the same training code as `scripts/train_qlora.py` (`stance.llm.train.train_qlora`) and
`configs/llm/qwen3_8b_qlora_en_hi_bn.yaml` (model pinned to revision
`b968826d9c46dd6066d109eabc6255188de91218`). One invocation trains ONE seed and copies the finished run
to Google Drive. `train_qlora_8b.ipynb` is the notebook that calls it.

Round L3 (2026-11-30) uses `configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml`: the same config plus the
600 synthetic Hindi/Bengali comments in `data/synthetic/` as TRAIN-only rows (never dev, early stopping
or selection), seed 42 only. Run it only after the local Qwen3-4B twin
(`configs/llm/qwen3_4b_qlora_en_hi_bn_synth.yaml`) has been accepted on dev.

**Status:** tested end to end on CPU with a tiny random model only (`tests/test_cloud_colab.py`).
The L1 config `qwen3_8b_qlora_en_hi_bn.yaml` ran once on a Colab T4 (seed 42, 2026-11-30; record in
`ml_pipeline/runs.jsonl`: 237 train tokens/s, peak 7,143 MiB, 1.8 h wall time). The L3 synth config
has not run on Colab; its memory and time are **unverified** (its longest training example is 511
tokens vs 483 in L1, both under `max_len_train` 512).

| File | Where it runs | What it does |
|---|---|---|
| `scripts/make_cloud_bundle.py` | your PC | builds `dist/cloud_bundle_<YYYYMMDD>.zip` (allowlisted files + `MANIFEST.json`) |
| `colab/train_qlora_8b.ipynb` | Colab | GPU check, Drive, pinned installs, one seed, result |
| `colab/train_qlora_colab.py` | Colab (inside the zip) | verifies the bundle, checks the GPU, trains, copies to Drive |
| `scripts/merge_cloud_runs.py` | your PC | checks downloaded runs and merges them into `ml_pipeline/runs.jsonl` and `runs/` |

## What never goes to Drive

- `holdout*.csv`, `test*.csv` (including `test_inputs.csv` and `test_en.csv`), anything in
  `data/external/` (the AISoMe test comments, raw GWSD and SemEval files, gold labels), `predictions/`,
  `runs/` and `ml_pipeline/`.
- Any token, password or API key. Qwen3-8B is not gated, so no Hugging Face token is needed.
- Upload only the zip that the builder writes, and add nothing to the Drive folder by hand.

The builder refuses to write a zip if any file breaks these rules. On Colab, the runner checks every
entry again before it extracts anything. A bundle is refused if it holds any of these:
- a file outside the allowlist;
- a path containing `holdout`, `held_out`, `heldout`, `aisome`, `test_inputs` or `gold`;
- any path part starting with `test`;
- an unsafe path (`..`, absolute, backslash) or a symlink;
- a file whose sha256 differs from `MANIFEST.json`, or a file that is missing from it or not listed in it.

Keep the Drive folder private: `train*.csv` are excluded from the public repository at your request.

Allowed bundle contents: `src/stance/**/*.py`, `configs/default.yaml`, `configs/llm/*.yaml`,
`data/processed/{train,train_hi,train_bn,dev,dev_hi,dev_bn}.csv`, optionally
`data/processed/dev_dhoroni_bn.csv` (`--with-dhoroni`) and `data/synthetic/synth_{hi,bn}.csv`, and
`colab/train_qlora_colab.py`. The two synthetic files are our own LLM-written TRAIN-only rows
(`data/synthetic/README.md`); they are bundled automatically when a bundled config lists them in
`synthetic_files` (the L3 synth configs do), or with `--with-synthetic`. A config that lists any other
file in `synthetic_files` makes the build fail.

## 1. Build the bundle (your PC, PowerShell)

```powershell
cd K:\NLP
k:\NLP\.venv\Scripts\python.exe -X utf8 scripts\make_cloud_bundle.py --with-dhoroni
```

The command prints the zip path, its size and sha256, the git commit, how many bundled files differ
from that commit, and every file with its size and hash. A preview built on 2026-11-30 was about
1.1 MiB with 41 files. The zip goes to `dist\`, which gets its own `.gitignore` so the bundle (it holds
gitignored train data) is never committed.

- `--with-dhoroni`: the 8B config scores the Dhoroni Bengali news slice (473 rows) once after
  training. Without this flag, that slice is skipped with a warning.
- Synthetic files: no flag needed. The builder prints `synthetic TRAIN-only file ... is listed by
  [...]` for each one it bundled because a config lists it. On Colab the runner refuses a config whose
  `synthetic_files` are missing from the bundle, before the GPU check and the model download.
- `--with-synthetic`: bundles both synthetic files even if no config lists them (rarely needed).
- Rebuild after every code or config change. If a zip with the same name exists, pass
  `--overwrite` or `--name`.

## 2. Upload

1. drive.google.com > New > Folder > `nlp_stance`. Upload the zip into it.
2. colab.research.google.com > File > Upload notebook > `K:\NLP\colab\train_qlora_8b.ipynb`. You can
   also put the notebook on Drive and open it with Colab.

## 3. Choose the T4 runtime

Runtime > Change runtime type > Hardware accelerator **T4 GPU** > Save. The notebook's metadata already
requests a T4, but check this setting anyway.

## 4. Run the cells, one seed per session

In cell 3, set `BUNDLE` to the uploaded file name, then check `CONFIG`, `SEED` and `SMOKE_LIMIT`. Run
the cells in order: GPU check, mount Drive (approve the pop-up), settings, install, run one seed, show
the result, flush Drive.

Since 2026-11-30 every config runs ONE seed (42; user decision). Seeds 43/44 of the L1 config were
cancelled.

| Session | `CONFIG` | `SEED` | `SMOKE_LIMIT` | Purpose |
|---|---|---|---|---|
| done | `configs/llm/qwen3_8b_qlora_en_hi_bn.yaml` | 42 | `None` | Round L1 (dev Macro-F1 in `ml_pipeline/runs.jsonl`). |
| 1 (optional) | `configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml` | 42 | 64 | Smoke run of L3 (longer synthetic rows). The record goes to `DRIVE_OUT/smoke/runs_smoke.jsonl` and is never a result. |
| 2 | `configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml` | 42 | `None` | Round L3 real run, only after the local 4B synth run was accepted. |

Colab FAQ (research.google.com/colaboratory/faq.html):
- "In general, notebooks can run for at most 12 hours, depending on availability and your usage patterns."
- "Runtimes will time out if you are idle."

Keep the tab open while a seed trains. Every new VM downloads the ~16 GB checkpoint again into
`/content/hf_cache`. It never goes to Drive: a free Drive would fill up, and the runner refuses
`--hf-home` paths on Drive.

### Disconnects and `--resume`

`stance.llm.train.train_qlora` has no hook for periodic saving. **A disconnect, an idle timeout or the
session limit loses the seed in progress.** Nothing reaches Drive until the seed finishes, so train
only one seed per session.

The notebook always passes `--resume`. It does three things:
- A seed that already has a record on Drive is skipped; nothing is trained.
- A seed that finished in this VM but was never copied (for example, the copy was interrupted) is
  copied to Drive instead of trained again.
- Any other seed starts from step 0.

Without `--resume`, the runner refuses to train a seed that is already on Drive.

After a seed finishes, its folder is copied to `DRIVE_OUT/<run_id>/` and every file's sha256 is
checked. Only then is the run's record appended to `DRIVE_OUT/runs.jsonl`. If a run fails after its
folder was created, the folder is copied to `DRIVE_OUT/failed/<run_id>/` for diagnosis and is never
merged. Two examples of failures are `run_invalid.json` (more than 10 % of fp16 updates were skipped)
and running out of GPU memory. A run whose selection record was logged before the failure (that is,
it crashed while scoring the Dhoroni slice) is published normally.

## Expected time (unmeasured)

| Item | Value | Source |
|---|---|---|
| Training tokens | ~1.35M per epoch (1 epoch, 419 optimizer steps) | project estimate for this config; not re-measured here |
| T4 training speed (Qwen3-8B NF4, LoRA r16, gradient checkpointing, fp16) | **unmeasured** | none yet |
| Selection-dev scoring | 4 times (every 105 steps), 555 rows each, prompts up to 1,280 tokens | config |
| Dhoroni scoring | once after training, 473 long news rows, cut to 1,280 tokens | config |
| Model download | ~16 GB in every new VM | Hub checkpoint size; download speed unmeasured |

Training time is about `1,350,000 / tokens_per_s`. For example, 150 tokens/s would take 2.5 h, 300
tokens/s 1.25 h and 600 tokens/s about 38 min. These figures are arithmetic, not measurements. Scoring
and the download come on top.

Measured since then: the L1 seed 42 run trained at 237 tokens/s (5,148 s of training, 6,457 s wall time
including 4 selection-dev evaluations and the Dhoroni slice). The L3 synth config trains on 1,359,518
prompt + answer tokens (1,221,398 for the L1 rows + 138,120 for the 600 synthetic rows; counted on CPU
with the pinned Qwen3-8B tokenizer) in 457 optimizer steps, with 5 selection-dev evaluations. At the
L1 speed that is about 5,730 s (1.6 h) of training, roughly 2 h wall time: arithmetic, not a measurement.

The smoke session logs `tokens_per_s` and `peak_gpu_mib`. Use those values to replace this estimate
before starting a real seed. If the estimate comes close to the session limit, do not start the seed.
Use Kaggle instead, or ask before changing the config: changes go through the improvement loop in
`CLAUDE.md`.

## No GPU available

The Colab FAQ says: "In the version of Colab that is free of charge, access to expensive resources like
GPUs is heavily restricted." If Colab cannot connect to a GPU backend, or the T4 option is missing:

- Wait and try later. The FAQ gives no fixed quota or reset time.
- Use the Kaggle runner instead (`kaggle/README.md`). It runs the same config and code, but its records
  carry `platform: kaggle`. See "Records" below.
- Paid Colab tiers might work but are not tested here.
- Never train the 8B model on CPU (the runner refuses without CUDA), and do not switch to another
  config just to make it fit.

If a paid tier gives you another GPU (L4, A100), the float16 config still runs. The runner refuses
`bfloat16` only on GPUs without native bf16 (compute capability below 8.0, like the T4). Keep float16
so the seeds stay comparable.

## Library versions

The notebook installs `transformers==5.23.0`, `peft==0.22.0`, `bitsandbytes==0.50.2` and
`accelerate==1.16.0`, the versions used locally. It keeps Colab's preinstalled torch by passing pip a
constraint file pinned to that torch version.

To check the versions:
- Cell 1 prints the torch and CUDA versions.
- Cell 4 prints all five versions after the install. A clean `import bitsandbytes` there means
  bitsandbytes found a CUDA build of torch.

If the pip line fails with a resolution error that mentions torch, the pinned libraries need a
different torch:
1. Remove `-c /content/torch_constraint.txt` from the pip line. pip then replaces torch, which is a
   large download.
2. Click Runtime > Restart session.
3. Run the notebook again from cell 1.

Every record logs the versions it ran with (`versions`). Local runs used torch 2.6.0+cu124, so mention
any difference when you compare cloud and local runs.

## 5. Download and merge (your PC)

1. In drive.google.com, right-click `nlp_stance/runs` and choose Download. Drive zips the folder and may
   split a large one into several zips.
2. Extract every zip into the same folder **outside the repository**, for example `K:\colab_downloads`.
   You should end up with `K:\colab_downloads\runs\runs.jsonl` and `K:\colab_downloads\runs\<run_id>\`.
3. Run a dry run first, then the merge:

```powershell
cd K:\NLP
k:\NLP\.venv\Scripts\python.exe -X utf8 scripts\merge_cloud_runs.py --cloud-dir K:\colab_downloads\runs --dry-run
k:\NLP\.venv\Scripts\python.exe -X utf8 scripts\merge_cloud_runs.py --cloud-dir K:\colab_downloads\runs
```

The merge script checks every run first. If any run is refused, it writes nothing. A run is refused if:
- it is a smoke run, or the folder holds only `runs_smoke.jsonl`;
- it is not an `llm-qlora` run;
- its record lines are malformed or out of order;
- it is a duplicate `run_id` (a run merged before with identical lines is skipped instead);
- its folder is incomplete or holds `run_invalid.json`;
- its config differs from what `configs/llm/qwen3_8b_qlora_en_hi_bn.yaml` would log, including the
  revision (pass other configs with `--config`; for round L3:
  `--config configs/llm/qwen3_8b_qlora_en_hi_bn_synth.yaml`);
- its `prompt_sha` differs from your local prompt code;
- the sha256 of any train or dev file it used differs from your local copy.

Run folders go to `runs\<run_id>\`, and their lines are appended unchanged to `ml_pipeline\runs.jsonl`.

Each adapter is about 175 MB. This is an estimate: 43.6M LoRA parameters in fp32; the local Qwen3-4B
adapter is 132 MB on disk. GitHub rejects files over 100 MB, and `.gitignore` only excludes
`runs/**/model.safetensors`, so never commit `runs/<run_id>/adapter/adapter_model.safetensors`.

## Records

- Each record has `config.platform = "colab"`, so its `config_id` differs from local and Kaggle runs of
  the same YAML. Run all seeds of one config on one platform so they group together.
- `run_dir` in a record still names `/content/work/runs/<run_id>`. The folder name is the `run_id`.
- Each run folder also holds `cloud_provenance.json` with:
  - the bundle name and sha256;
  - the git commit and the bundled files that differ from it;
  - the GPU name, compute capability and memory;
  - the torch and CUDA versions and the Python version;
  - the start and finish times.
- Model selection uses the 555-row selection dev only. The AISoMe test comments are never in the
  bundle. Test prediction stays local and gated (Gate C, `scripts/predict_llm.py`).

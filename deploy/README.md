# Hosted app: Vercel front-end + Modal GPU backend

The graded artefact is the **labels file** this app returns for the teacher's `id,text` CSV
(about 1,000 rows, Hindi + Bengali). The app serves the deployed run
`qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061` (Qwen3-8B QLoRA, raw argmax, dev Macro-F1 0.7591)
with the run's own scoring stack on a Modal T4: the same prompt, `clean_text`, script language tagging,
truncation at 1,280 prompt tokens, first-token verbalizer, NF4 + float16 compute, batch 4, raw argmax.

**What is live** (deploy log: `ml_pipeline/PIPELINE.md`, entries of 1 and 2 Dec 2026):

| Part | State |
|---|---|
| Front-end | Vercel project `indic-climate-stance` (root `deploy/web`), https://indic-climate-stance.vercel.app, redeployed on every push to `main` (live since 2026-12-01) |
| Back-end | Modal app `indic-climate-stance`: **one** CPU API container + **one** T4 GPU container at most, scale to zero when idle (deployed 2026-12-01; redeployed 2026-12-02 with `POST /demo`). Its URL is in `deploy/web/config.js` |
| Reproduction | the deployed T4 re-scored our 555 dev rows through the upload path: 555/555 labels equal the run's saved predictions, Macro-F1 0.7591, delta 0 (step 6; `runs/<run_id>/rescore_modal/`) |
| Smoke test | `deploy/examples/smoke_dev.csv` through the public API: `check_smoke.py` OK on 2026-12-01 and again after the 2026-12-02 redeploy |
| "Try one sentence" | `POST /demo` is live on Modal since 2026-12-02. The page's box reaches the Vercel site only when the commit that adds it is on `main`; by the local git refs on 2026-12-02 it was not yet (`git log origin/main`), and pushing needs your yes |
| Access key | **off** (your decision, 2026-12-01): `/info` shows `"requires_key": false`. Optional; see step 9 for the risk |
| Render | **not used**. `deploy/render.yaml` and `deploy/web/build.sh` are left from the Render plan and wait for your prune decision (see "Unused: the Render alternative") |

The numbered steps below record how it was set up and what to re-run after a change. Every upload, `modal
deploy` and push to `main` (= a Vercel production deploy) still needs your explicit yes.

```
browser (Vercel static site: deploy/web)          Modal app "indic-climate-stance" (deploy/modal_app.py)
  index.html + app.js --POST /jobs (CSV)-->  api (CPU, 1 container): validate CSV, rate limit, spawn job
                      --POST /demo (JSON)->  one sentence -> a one-row CSV -> the same checks and GPU job,
                                             own rate limit (demo.max_per_*), result kept 1 h
                      <--202 {job_id}-----        job id = 256-bit random token (not Modal's call id)
                      --GET /jobs/<id>--->   status from the jobs Dict + FunctionCall.get(timeout=0)
                      --GET .../labels.csv   result read from the jobs Dict (deleted after 24 h)
                      --DELETE /jobs/<id>    delete now (cancels a running job)
                                             Scorer (T4, max 1 container): base model (HF Volume) +
                                             adapter (run Volume), loaded once per container; writes
                                             progress + result to the Dict; scales to zero when idle
                                             sweep_jobs (CPU, hourly): deletes expired Dict entries
```

## Files

| File | What it is |
|---|---|
| `deploy/config.yaml` | every setting: run id + adapter sha256, GPU, timeouts, caps, retention, CORS origins, prices |
| `deploy/modal_app.py` | Modal glue: images, Volumes, `download_base`, `Scorer` (GPU), `api` (HTTP), `sweep_jobs` |
| `deploy/engine.py` | model side: run checks, loading, scoring, `rescore_dev` (reuses `scripts/predict_llm.py`, `scripts/rescore_llm_dev.py`, `stance.llm.*`) |
| `src/stance/serve.py`, `serve_api.py`, `serve_config.py` | upload validation, output files, job ids and retention, HTTP routes, settings (CPU-tested) |
| `deploy/web/` | the static page Vercel serves (`index.html` with the CSP meta tag, `app.js`, `style.css`, `config.js` = the Modal api URL) |
| `deploy/web/vercel.json` | Vercel settings: response headers (`nosniff`, `no-referrer`, `X-Frame-Options: DENY`, a Permissions-Policy) and `no-cache` for `config.js` |
| `deploy/web/.vercelignore` | keeps `build.sh`, `public/`, `.vercel` and `.env*` out of the Vercel upload |
| `deploy/requirements-modal.txt` | pinned packages of the Modal GPU image (`Scorer`, `download_base`; not the project venv) |
| `deploy/requirements-web.txt` | pinned packages of the Modal **CPU** image of the live `api` and `sweep_jobs` functions (`web_image` in `modal_app.py`). **In use**: despite the name it is not a Render file, and `modal deploy` fails without it |
| `deploy/render.yaml`, `deploy/web/build.sh` | **unused** Render Blueprint and Render build step from before the switch to Vercel; kept until you decide on the prune (`tests/test_deploy_files.py` still checks them) |
| `deploy/requirements-cli.txt` | your separate local venv for the `modal` CLI |
| `deploy/preflight.py` | CPU checks of the local run + cost estimate (project venv) |
| `deploy/rescore_remote.py` | runs `rescore_dev` on the deployed app; judges reproduction in the cloud AND locally |
| `deploy/make_smoke_csv.py` | builds `deploy/examples/smoke_dev*.csv` from OUR dev rows (never test or gold data) |
| `deploy/examples/smoke_dev.csv` | public smoke file: 12 of our dev rows (4 sentences x en/hi/bn) + 1 synthetic empty row |
| `deploy/check_smoke.py` | checks the labels file the app returns for the smoke file |

## What the app does with a file

- **Format.** A UTF-8 CSV; a byte-order mark is fine (Excel's "CSV UTF-8"), CRLF line ends are fine,
  blank lines are skipped. UTF-16, other encodings and files with NUL bytes (e.g. an `.xlsx`) are refused
  with a hint. The `id` and `text` columns are found case-insensitively; **all other columns are ignored**
  (a gold `label` column is dropped before anything else happens).
- **Strict rows.** Every row must have as many fields as the header. A text with an unquoted comma or line
  break is refused with its line number, instead of silently shifting text into the id column (plain
  `pandas.read_csv` does that shift; see `tests/test_serve.py::test_misaligned_row_never_reaches_the_id_column`).
- **Caps** (`limits` in `config.yaml`): 1,500 rows and 8 MiB per file; 4 new files per hour and 12 per
  24 hours for all users together. Bad files cost no GPU time: they are refused before a job starts.
- **Ids** must be non-blank after stripping spaces (else refused, naming the row). **Ids may repeat**
  (`input.on_duplicate_ids: warn`, the default): the teacher's file can hold the Hindi and the Bengali
  comments in one upload, both numbered 1..500, and it is never refused for that. Every output then keeps
  the input row order (labels row k = input row k), and the upload reply, the page and the finished job's
  summary say "N ids repeat; output keeps your row order" plus how many rows share an id. Scores are
  placed back by position, never by id, so repeated ids cannot mix up rows. A `lang` column is still not
  read (the language is detected from the script). `input.on_duplicate_ids: refuse` restores the old
  behaviour (400 with how to make the ids unique: two files, or `hi_1` / `bn_1`); the page text follows
  the setting via `/info`.
- **Cleaning and language.** Each text is cleaned with `stance.normalize.clean_text` and tagged by script
  (Devanagari -> hi, Bengali -> bn, else `und`), exactly as `scripts/predict_llm.py` does for an id,text
  file. The language is for reporting only; the prompt never sees it.
- **Empty text** (empty after cleaning): not scored, labelled `NONE` (`input.empty_text_label`: an empty
  comment states no stance), flagged `empty_text=True` in the details file and counted on the page.
- **Scoring.** Every other row with the run's prompt and settings; a comment longer than the 1,280-token
  prompt budget is cut from the end and flagged `truncated=True`.
- **Outputs.** `labels.csv` = `id,label` (`output.header`), one row per input row in the input order, and
  `details.csv` with `row, id, label, lang, lang_source, p_FAVOUR, p_AGAINST, p_NONE, label_mass, truncated,
  empty_text`, also one row per input row in input order (`row` = 1-based position of the comment among
  the file's data rows; header and blank lines not counted). To check a downloaded labels file against the
  uploaded file (by id, or by row order when ids repeat; never reads a label column of the upload):

  ```powershell
  k:\NLP\.venv\Scripts\python.exe -X utf8 scripts\validate_submission.py --profile app `
      --inputs <uploaded file>.csv --output <downloaded labels>.csv --predictions <downloaded details>.csv
  ```

  With repeated ids it prints `rows matched by: row order`; `--predictions` (the details file) is the check
  that catches the Hindi and Bengali halves swapped, since their ids are the same.
- **CSV injection.** An id that starts with `=`, `+`, `-`, `@`, tab or CR and is not a plain number is
  written as `'<id>` (OWASP), so a spreadsheet shows it as text. The page shows how many ids this changed
  (normally 0); `output.escape_formula_ids: false` turns it off if the teacher's ids need it.
- **Retention.** Results live in the `stance-jobs` Modal Dict for `jobs.retention_hours` (24 h), then they
  are deleted (on the next read, and by the hourly `sweep_jobs`). The page has a "Delete this job and its
  results now" button (it also cancels a job that is still running).

## The "Try one sentence" box (POST /demo)

The page's first card checks a single comment and shows the result in the card itself: the label with its
plain meaning (FAVOUR = agrees that climate change is a serious concern; AGAINST = disagrees with the claim
or dismisses the concern; NONE = unrelated to the claim, or neutral), the detected script language, and the
three label probabilities as bars with percentages. Ctrl+Enter (Cmd+Enter on a Mac) also submits.

- **Same method as a file.** The sentence becomes a one-row `id,text` CSV (`stance.serve.demo_upload`) and goes
  through `parse_upload` (the same `clean_text`, script language tagging and caps) and the same GPU job
  (`Scorer.predict`: same prompt, verbalizer, raw argmax, float16 on the T4). There is no second scoring path.
  A sentence that is empty after cleaning is not scored and gets `NONE`, as in a file. That is rare, because
  links and mentions become `<url>` / `<user>` and are scored; an example is a text made only of spreadsheet
  escapes of control characters such as `_x000D_`.
- **Input.** `{"text": "<sentence>"}` as `application/json` only (the page sends this; `text/plain` is refused
  with 415 because browsers send it from any site without a CORS preflight); UTF-8; at most `demo.max_chars` (1,000) characters (Unicode code points) after stripping
  surrounding spaces. Empty text, invalid JSON or UTF-8, a NUL character or a broken `\u` escape: 400; too
  long: 413; any other Content-Type: 415. Nothing is spawned for a refused sentence. The stripping is only for
  these checks: the page and the API pass the sentence on as typed, so `clean_text` sees exactly what it would
  see in a file cell (its mojibake repair needs a trailing NBSP or U+0085 that stripping would remove).
- **Its own caps.** `demo.max_per_hour` / `demo.max_per_day` (12 / 60, all users together) count checks in
  their own store entry (`demo_submissions`), so checks never use up the 4 / 12 file uploads, and file uploads
  never use up the checks.
- **Like a file job underneath.** `POST /demo` answers 202 with a job id at once and the page polls
  `GET /jobs/<id>` every `demo.poll_interval_s` (1.5 s), so a GPU cold start (the first check after a quiet
  period can take 1-3 minutes, maybe more) never hits a web request timeout. A check queues behind a file that
  is being labelled (one GPU container, one job at a time).
- **Retention.** A check's result (label, probabilities, language; never the sentence) is deleted after
  `demo.retention_hours` (1 h): on the next read, and by the hourly `sweep_jobs`. Our code never logs or stores
  the sentence; like a file, Modal's job system holds the job's input while it runs. A check that still has no
  result when its hour is up (for example, queued behind long files) is cancelled before it is deleted, and the
  page says so; the GPU worker also skips a job that is already past its retention when its turn comes.

## HTTP API (`src/stance/serve_api.py`)

Errors are JSON `{"error": "<plain-language message>"}`. No access key is configured on the live app
(`"requires_key": false`), so every route is open. If one is configured (step 9), every route except
`/health` and `/info` needs the `X-Access-Key` header (401 otherwise). CORS allows only `web.allowed_origins`
(live: `https://indic-climate-stance.vercel.app`).

| Route | What it does |
|---|---|
| `GET /health` | `{"ok": true}` |
| `GET /info` | `run_id`, `run_ready`, claim, labels, file caps (`max_rows`, `max_bytes`), `id_column`, `text_column`, `output_header`, `on_duplicate_ids`, `empty_text_label`, `retention_hours`, `poll_interval_s`, `startup_timeout_s`, `requires_key`, `access_key_header`, and the check settings `demo_max_chars`, `demo_max_per_hour`, `demo_max_per_day`, `demo_retention_hours`, `demo_poll_interval_s` |
| `POST /jobs` | body = the CSV (`text/csv`); 202 `{job_id, n_rows, lang_counts, warnings, ...}`; 400 bad file, 413 too large, 429 file limit, 503 the job system did not take the job (nothing counted) |
| `POST /demo` | body = `{"text": "<sentence>"}` (`application/json` only); 202 `{job_id, lang, retention_hours}`; 400 empty / bad JSON / not UTF-8, 413 over `demo.max_chars`, 415 other Content-Type, 429 check limit |
| `GET /jobs/<id>` | 202 `{"state": "queued"}` or `{"state": "scoring", done, total}`; 200 `{"state": "done", "summary": {...}}` for a file, `{"state": "done", "demo_result": {label, p_FAVOUR, p_AGAINST, p_NONE, lang, empty_text, truncated}}` for a check (probabilities are `null` when the text was empty after cleaning); 200 `failed` + `error`; 410 expired; 404 unknown |
| `GET /jobs/<id>/labels.csv`, `/details.csv` | the result files once done (409 before); a check has them too (one row) |
| `DELETE /jobs/<id>` | deletes the results now and cancels the job if it still runs |

Example (PowerShell, against your own deployment; the sentence is one of ours, not test data):

```powershell
$api = "<api URL>"
$job = Invoke-RestMethod -Method Post -Uri "$api/demo" -ContentType "application/json" -Body '{"text": "climate change is a hoax"}'
Invoke-RestMethod "$api/jobs/$($job.job_id)"   # repeat until state is done; then .demo_result
```

## Before you start

- **Test-set rule.** Never upload `data/processed/test_inputs.csv`, the AISoMe test comments or any gold
  file to the app yourselves: predicting them is the single Gate C test prediction and needs your explicit
  yes plus the `Override: final test` line in PIPELINE.md. The teacher's file reaches the app only when the
  teacher uploads it. Smoke-test only with `deploy/examples/smoke_dev.csv`.
- **Uploads need your explicit yes** (project rule): step 3 uploads our adapter (our own artefact,
  174.7 MB, no data) and step 4 makes Modal download the public base model.
- **No keys in chat or files.** Log in with Modal's own browser flow (`modal setup`) and Vercel's own
  login (the project is linked to GitHub through the Vercel GitHub app). Never paste a Modal or Vercel token
  or an access key into Claude or into a committed file; `deploy/web/.env.local` (written by the Vercel CLI)
  is gitignored and kept out of the Vercel upload by `.vercelignore`.
- Run the CPU preflight first (project venv, no GPU, no network):

  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""; $env:HF_HUB_OFFLINE="1"
  k:\NLP\.venv\Scripts\python.exe -X utf8 deploy\preflight.py
  ```

  It checks the run files, the adapter sha256, prompt_sha, model revision, dev fingerprint and that the
  saved dev predictions reproduce 0.7591, then prints the cost estimate and the upload commands.

## Step by step

Use **PowerShell** from `k:\NLP` for the `modal` commands (Git Bash rewrites arguments that start with `/`,
such as the Volume paths below).

1. **Modal account.** Sign up at https://modal.com (Starter plan: $30 of free credits per month).
2. **Modal CLI in a separate venv** (outside the repo, never the project venv):

   ```powershell
   py -3.11 -m venv $env:USERPROFILE\modal-venv
   & $env:USERPROFILE\modal-venv\Scripts\Activate.ps1
   pip install -r deploy\requirements-cli.txt
   modal setup        # opens Modal's login in the browser; if it fails: python -m modal setup
   modal --version    # note the version for PIPELINE.md
   ```

3. **Create the Volumes and upload the run files** (only after your explicit yes):

   ```powershell
   modal volume create stance-run
   modal volume create stance-hf-cache
   ```

   Then run the five `modal volume put stance-run runs/<run_id>/<file> /<run_id>/<file>` lines that
   `deploy\preflight.py` prints (adapter config + weights, `llm_config.yaml`, `run.json`,
   `dev_predictions.csv`; usage `modal volume put VOLUME_NAME LOCAL_PATH [REMOTE_PATH]`). Check with
   `modal volume ls stance-run /qwen3_8b_qlora_en_hi_bn_s42_20261129-234205_53e061`.
   The GPU container refuses to start if a file is missing or the adapter's sha256 differs from `config.yaml`.
4. **Cache the base model** (only after your explicit yes): Modal downloads Qwen/Qwen3-8B at the run's pinned
   revision `b968826d...` from the Hugging Face Hub into the `stance-hf-cache` Volume (about 16 GB: 8.2B BF16
   parameters per https://huggingface.co/Qwen/Qwen3-8B; the function prints the exact byte count; CPU only,
   up to 60 min):

   ```powershell
   modal run deploy/modal_app.py::download_base
   ```

5. **Deploy** (the first build installs the pinned torch 2.14.1+cu130 stack and takes several minutes):

   ```powershell
   modal deploy deploy/modal_app.py
   ```

   Note the URL of the `api` web function (form `https://<workspace>--indic-climate-stance-api.modal.run`;
   copy the one `modal deploy` prints). Check it: open `<api URL>/info` in a browser (`"run_ready": true`).
6. **Reproduction check before sharing anything** (uses only OUR dev rows, already inside the image):

   ```powershell
   python deploy\rescore_remote.py
   ```

   It scores the 555 dev rows (en + IndicTrans2 hi/bn) **through the same upload path the teacher's file
   takes** on the deployed T4 and compares with the run's saved `dev_predictions.csv`. Criteria
   (`configs/rescore.yaml`): label agreement >= 0.99 and |dev Macro-F1 delta| <= 0.01, judged twice: in the
   container and again locally from the returned rows. Expect `REPRODUCED` and exit code 0. Four dev rows
   (2 hi, 2 bn: an untranslated `@mention`) are changed by `clean_text` on this path, so a tiny difference
   is possible. Exit code 1 = not reproduced: **do not share the URL**. The report lands in
   `runs/<run_id>/rescore_modal/`; it also gives `model_load_s` (cold start) and the measured tokens/s, which
   replace the estimates below. To log it as a `kind='rescore'` record, re-run with `--append-log` **after the
   local GPU queue has finished** (it appends one line to `ml_pipeline/runs.jsonl`).
   **Done 2026-12-01:** `REPRODUCED`: 555/555 labels agree, Macro-F1 0.7591 (delta 0.0000 overall and for
   en, hi, bn); `model_load_s` 24.1 s; 1,021.6 prompt tokens/s (`runs/<run_id>/rescore_modal/rescore.json`).
   The largest probability change, 0.173, comes from those four re-cleaned rows (the `@mention` becomes
   `<user>`); no label changed. The `--append-log` re-run has not been done, so
   `runs.jsonl` has no `rescore-modal` record yet. Re-run this step after any redeploy that touches scoring.
7. **Vercel static site (live).** Project `indic-climate-stance`: root directory `deploy/web`, settings in
   `deploy/web/vercel.json`; the repo gives Vercel no build step (no `package.json`, and `build.sh` is
   excluded by `.vercelignore`), so the files are served as committed. Vercel Authentication is off so
   the teacher can open the page without a Vercel login. It is linked to the GitHub repo
   (`KingKartik9666/NLP`), so **every push to `main` is a production deploy**; a push to another branch
   does not change the live site. Live URL: https://indic-climate-stance.vercel.app .
   - `deploy/web/config.js` holds the Modal api URL (`window.STANCE_API_URL = "<api URL>";`, no trailing
     slash). The page says "not connected to a model server" when it is empty.
   - Manual deploy, only if the GitHub link fails: `cd deploy/web; npx vercel@latest deploy --prod` (Vercel's
     own login; never paste tokens).
   - The Content-Security-Policy is the `<meta>` tag in `index.html` (scripts and styles from the site only,
     network calls only to `https://*.modal.run`); `vercel.json` adds the other headers. A meta CSP cannot
     set `frame-ancestors`, so `X-Frame-Options: DENY` is what blocks framing.

   The live site serves the api URL in `/config.js` to every visitor, and the file is in the public repo:
   the URL is not a secret. Only the optional access key (step 9) keeps strangers out.
8. **Allow the site's origin (done).** `web.allowed_origins` in `deploy/config.yaml` is
   `["https://indic-climate-stance.vercel.app"]`, the exact site URL without a trailing slash. Change it only
   if the site moves (for example to a custom domain), then `modal deploy deploy/modal_app.py` again.
   Without a matching origin the browser blocks every call (CORS).
9. **Optional: a shared access key (currently OFF, your decision of 2026-12-01).** `modal.access_key_secret`
   is `null`, so the API is an open, rate-limited endpoint and `deploy\preflight.py` prints a WARNING about
   it. **The risk while it is off:** the caps count all users together, and anyone who finds the api URL
   (in the site's `/config.js` and in the repo; CORS does not stop scripts such as curl) can use them up:
   12 file uploads per 24 hours (4 per hour) with tiny files, after which the teacher gets 429 for up to 24
   hours, and 60 sentence checks per 24 hours (12 per hour), which then fail but leave file uploads working.
   They can also spend GPU credit up to the worst case in the cost section. Watch the Modal dashboard on
   grading day; "Locked out?" below is the fix if it happens. To turn the key on:
   - Generate a key locally: `python -c "import secrets; print(secrets.token_urlsafe(24))"`.
   - Modal dashboard > Secrets > new custom secret, name `stance-access-key`, key `STANCE_ACCESS_KEY`, value
     = the key (the dashboard keeps it out of shell history). Never commit it or paste it into chat.
   - Set `modal.access_key_secret: stance-access-key` in `deploy/config.yaml`, then
     `modal deploy deploy/modal_app.py` again (your yes first). `<api URL>/info` then shows
     `"requires_key": true`, the page shows an access-key field, and uploads, sentence checks and job calls
     without the key get 401. The teacher then needs the key too (step 11).
10. **Smoke test end to end** (done with this file through the public API on 2026-12-01 and again after the
   2026-12-02 redeploy, `check_smoke.py` OK both times; repeat after any redeploy). Open the site, upload `deploy/examples/smoke_dev.csv`, wait for "Done", download the labels,
   then:

   ```powershell
   k:\NLP\.venv\Scripts\python.exe -X utf8 deploy\check_smoke.py $env:USERPROFILE\Downloads\smoke_dev_labels.csv
   ```

   Expect `smoke check: OK` (header `id,label`, same ids in the same order, each label equal to the run's
   saved dev prediction, the empty row `NONE`). Also upload a broken file (rename the `text` column) and check
   the page shows a readable error, and try the delete button. Then type one of the smoke file's sentences
   into "Try one sentence": its label must equal that row's label in the downloaded labels file.
11. **Share** the site URL with the teacher (and, only if you turned the key on in step 9, the key in a
    separate message). Before you send the text below, open the live site and check that the "Try one
    sentence" box is there (it needs the commit that adds it on `main`, step 7); if it is not, leave out the
    sentences about the box. Tell the teacher:
    "Upload one CSV (UTF-8) with an `id` and a `text` column (other columns, e.g. your gold labels, are
    ignored); up to 1,500 rows and 8 MiB per file. Hindi and Bengali comments may be in the same file even
    if both are numbered 1..500; the page then says how many ids repeat. The labels file (`id,label`) keeps
    your row order: its row k is the label of your row k, so compare by position and do not sort either
    file first. The details file adds `row` and the detected `lang`. The app takes 4 files per hour and 12
    per 24 hours from all users together, and the first file after a quiet period waits a few minutes while
    the model loads. To see how the model reads one comment, type it into the 'Try one sentence' box at the
    top of the page: it shows the label, what the label means and the model's probability for each label.
    These checks have their own limit and do not use up your file uploads. The first check after a quiet
    period can take 1-3 minutes while the model loads."
    Before a grading session you can warm the GPU by checking one sentence (it uses the separate check
    quota) or uploading the smoke file (it uses one of the 12 file uploads) a few minutes earlier (the
    container stays up 5 minutes after the last job).
    **Your uploads count too:** smoke tests, warm-ups and the teacher's files share the same 4 per hour and
    12 per 24 hours (refused files do not count). Keep your own uploads well under the caps on grading day,
    so the teacher has room for several submissions.

**Locked out (429 on file uploads, e.g. after many smoke tests or a stranger's uploads while the key is
off)?** Either clear only the rate-limit history, from the Modal CLI venv under your own Modal login (job
results are kept):

```powershell
python -c "import modal; modal.Dict.from_name('stance-jobs').pop('submissions', None)"
```

or raise `limits.max_jobs_per_day` / `max_jobs_per_hour` in `deploy/config.yaml` (check the worst-case cost
that `deploy\preflight.py` prints) and `modal deploy deploy/modal_app.py` again. Do not clear the whole
Dict: that also deletes job results. The sentence checks have their own history under the key
`demo_submissions` (pop that key instead to clear only the check limit); clearing one never touches the other.

To stop everything: `modal app stop indic-climate-stance`. Logs: `modal app logs indic-climate-stance`
(our code logs counts only).

## Cost estimate (Modal T4)

Prices: https://modal.com/pricing, checked 2026-12-01: T4 $0.000164/s, CPU $0.0000131 per physical core
(= 2 vCPU) per second, memory $0.00000222 per GiB-second; Starter credit $30/month. The GPU container
requests 2 cores and 16 GiB, so a running container costs $0.000226/s ($0.81/hour); `max_gpu_containers: 1`
caps it there.

Throughput, a LOWER BOUND from the deployed run's own Colab T4 log (`runs/<run_id>/run.json`): scoring time
= `wall_time_s` 6,456.78 - `train_time_s` 5,147.66 = 1,309.12 s (this also contains model loading and adapter
saves); prompt tokens scored in that time = `evals` 4 x 99,408 (dev) + 595,930 (`dev_slices.dhoroni_bn`),
counted with the run's saved tokenizer by `deploy/preflight.py`. Rate >= 759.0 prompt tokens/s. (For
reference only: the local RTX 4050 re-score measured 657.3 tokens/s, `runs.jsonl` kind='rescore', with
different memory settings; it is not used here.)

| 1,000-row job (all from `deploy/preflight.py`) | scoring | billed incl. 300 s idle window | cost |
|---|---|---|---|
| dev-like comments (179.1 prompt tokens/row incl. the instruction), warm | <= 236 s | ~536 s | ~$0.12 |
| same, cold start (300 s load: **assumed, not measured**) | <= 236 s | ~836 s | ~$0.19 |
| worst case: every comment cut at 1,280 tokens, cold | <= 1,687 s | ~2,287 s | ~$0.52 |

So the $30 monthly credit covers roughly 58 (worst case) to 248 (warm, dev-like) such jobs, plus the one-off
image build, the base-model download and the dev re-score (555 rows, 99,408 prompt tokens, <= 131 s of
scoring + one model load). Replace the assumed 300 s load with `model_load_s` from step 6 and the rate with
its measured tokens/s before quoting a number. Volume storage is not included here (see the pricing page).

Measured on the deployed T4 (step 6, 2026-12-01): `model_load_s` 24.1 s and 1,021.6 prompt tokens/s on the
555 dev rows (99,398 prompt tokens in 97.3 s). Both are better than the assumptions above (300 s, 759.0
tokens/s), and `deploy/config.yaml` (`cost.assumed_cold_start_s`) still holds the 300 s placeholder, so the
table and the worst cases below are conservative. `model_load_s` does not include the container's own start:
one sentence check from an idle app took 38.6 s end to end on 2026-12-02 (a single sanity check, not a
measurement series).

**Worst case under the caps** (`deploy/preflight.py`): 12 jobs/day, each 1,500 rows x 1,280 tokens plus a
cold start, keeps the T4 busy <= 9.5 h/day = <= $7.73/day, so sustained abuse could use the $30 credit in
about 3.9 days. Watch the Modal dashboard; `modal app stop indic-climate-stance` ends it at once.

**Sentence checks have their own, larger worst case** (`deploy/preflight.py`, same prices and rate). A check
is tiny (one prompt, about 1-2 s of scoring), but every check that arrives after the container has scaled
to zero pays a cold start and then keeps the T4 up for the 300 s idle window: about 602 s per check when
they are spaced out. One check every 5 minutes (288 a day) is enough to keep the T4 awake all day, and
the earlier `demo.max_per_day: 300` allowed that (GPU busy <= 24 h/day = <= $19.50/day, the $30 credit gone
in about 1.5 days of deliberate abuse). Without an access key the only bound is `demo.max_per_day`: each allowed
check adds about 602 s (about $0.14) to the daily worst case, so the current 60 checks/day (12/hour) bound it at
about 10 h = about $8.2/day (`python deploy/preflight.py` prints the exact figure). Files and checks together:
<= 19.5 GPU hours = <= $15.88/day under today's caps (preflight, 2026-12-02), and never more than 24 h/day,
because there is a single GPU container. With the access key off this is what a stranger could spend.

## Abuse and privacy

- The API is a **public URL**, and the access key is off (your decision, 2026-12-01; step 9), so anyone who
  finds it can submit files and sentence checks. What bounds the damage: 1,500 rows and
  8 MiB per file, 4 files per hour and 12 per day across all users (`limits`), exact even under concurrent
  uploads (one API container + a lock), one GPU container at a time, one job at a time per GPU container,
  90-minute job timeout, scale to zero after 5 idle minutes, and the delete button cancels a running job.
  Sentence checks: 1,000 characters each, 12 per hour and 60 per day across all users (`demo`), a separate
  counter with its own lock (also exact), so a flood of checks cannot lock the teacher out of file uploads;
  see the cost estimate above for what spaced-out checks can cost.
- CORS allows only the Vercel origin (`https://indic-climate-stance.vercel.app`), which stops other websites
  from using a visitor's browser against the API. It does **not** stop scripts (curl) from calling the API
  directly. `POST /demo` accepts only `application/json`, which browsers never send cross-site without a CORS
  preflight, so other sites cannot spend the check quota through visitors' browsers either.
- **Shared access key: optional, currently OFF** (your decision, 2026-12-01; step 9). The caps above count
  all users together, so while it is off a stranger with the URL can use up the day's file uploads and lock
  the teacher out of uploads for up to 24 hours ("Locked out?" after step 11 is the fix), or use up the
  sentence checks. If you turn it on (`modal.access_key_secret: stance-access-key`), uploading, sentence
  checks, job status, downloads and delete need the `X-Access-Key` header (compared in constant time;
  otherwise 401); `/info` and the health check stay open, and the page shows an access-key field. Then give
  the key to the teacher separately from the URL. Never commit it or paste it into chat.
- **Job ids** are 256-bit random tokens from Python's `secrets` (43 URL-safe characters), not Modal's call
  ids, so results cannot be found by guessing or counting. The id is in the page address (`#job=...`, a
  fragment browsers do not send to servers; the page sends no Referer). Anyone given that link can download
  the results until they are deleted.
- **What is stored where.** Results (ids, labels, probabilities; no comment text) and progress: the
  `stance-jobs` Modal Dict, deleted after 24 h, or after 1 h for a sentence check (Dict entries also expire
  after 7 days without use). A checked sentence is stored nowhere by our code: the Dict gets only its
  label, probabilities and language. The
  job's input (ids + cleaned comments) is passed to the GPU job by Modal's job system; how long Modal keeps
  function inputs after a job ends is not documented on the pages checked, so treat it as held by Modal.
  The job's own return value holds counts only (Modal keeps it up to 7 days). Our code writes no comment
  text to a Volume or a log; a failing job reports only the exception type to the page (the traceback stays
  in the Modal logs, kept 1 day on Starter).
- The files the page downloads come from `fetch` + `Blob`; nothing from the server is inserted as HTML
  (`textContent` only). The page loads no third-party scripts, styles or fonts; the CSP allows scripts only
  from the site itself and network calls only to `*.modal.run`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| page says "not connected to a model server" | `config.js` has no URL: step 7 |
| browser console shows a CORS error | `web.allowed_origins` does not equal the site URL exactly: step 8, redeploy |
| "Waiting for the GPU" for several minutes | cold start (model load); later jobs within 5 minutes start at once |
| job failed: run files missing / sha256 | step 3 incomplete or a different adapter uploaded |
| job failed: time limit | file too long for 90 minutes; split it |
| 429 | rate limit (`limits` in `config.yaml`, all users together); "Locked out" after step 11 clears it; raise caps only with care for credits |
| 429 "... sentence checks in the last hour" | the separate check limit (`demo` in `config.yaml`); file uploads still work; pop `demo_submissions` to clear only it |
| "Try one sentence" waits 1-3 minutes | cold start, or a file is being labelled (one GPU job at a time); later checks within 5 minutes take a few seconds |
| the live page has no "Try one sentence" box | the commit that adds it is not on `main` yet, so Vercel still serves the older page (`POST /demo` itself is live): push it to `main` (your yes), then reload |
| "N ids repeat; output keeps your row order" | not an error: ids repeat in one file (e.g. Hindi and Bengali both numbered 1..500). Match labels to comments by row position, not by id; `details.csv` has `row` and `lang` |
| "N duplicate ids" (400) | only with `input.on_duplicate_ids: refuse`: upload two files, prefix the ids (`hi_1`, `bn_1`), or set it back to `warn` and redeploy |
| 410 / "results were deleted" | older than `jobs.retention_hours`, or deleted with the button: upload again |
| "Line N has K fields" | a text with a comma or line break is not quoted: re-save from a spreadsheet as CSV UTF-8 |
| the teacher's columns are named differently | change `input.id_column` / `input.text_column`, redeploy |
| the teacher needs another header | change `output.header`, redeploy |
| `modal` warns that the local Python differs from the image's 3.13 | harmless here (calls pass only strings, dicts and lists); or make the CLI venv with Python 3.13 |

## Unused: the Render alternative

The first plan hosted the page on a free Render Static Site; on 2026-12-01 the front-end moved to Vercel
(your decision), and `ml_pipeline/PIPELINE.md` records no Render site. Two files are left from that plan
and are **not used** by the live app: `deploy/render.yaml` (Render Blueprint: `rootDir: deploy/web`,
`buildCommand: sh build.sh`, `staticPublishPath: public`, and a CSP **header** with `frame-ancestors
'none'`) and `deploy/web/build.sh` (copies the page into `public/`; with a `STANCE_API_URL` build variable
it writes `config.js` from it, refusing anything that is not `https://...modal.run`, else it ships the
committed `config.js`). Vercel never runs `build.sh` (`.vercelignore`). Both stay until you decide on the
prune (your answer of 2026-12-01: after everything is finished). `tests/test_deploy_files.py` still checks
them (`test_render_blueprint_matches_the_web_folder`, `test_build_script_writes_config_js`), so those tests
go with them. Not part of this set: `deploy/requirements-web.txt` is the live Modal API image (see Files).

If you ever host on Render instead: push the repo, then **New > Blueprint** with Blueprint Path
`deploy/render.yaml` (or **New > Static Site** with Root Directory `deploy/web`, Build Command `sh build.sh`,
Publish Directory `public`, and the headers from `render.yaml`), set `STANCE_API_URL` on the site, put the
Render URL into `web.allowed_origins`, and `modal deploy deploy/modal_app.py` again.

## Official documentation behind each API used (checked 2026-12-01)

Modal:
- Job queue pattern (`Function.spawn` + `call.object_id`, `modal.FunctionCall.from_id(...).get(timeout=0)`
  raising `TimeoutError` while running, results kept up to 7 days, then `OutputExpiredError`; served with
  `@modal.asgi_app`): https://modal.com/docs/guide/job-queue
- `FunctionCall.from_id`, `get(timeout=...)`, `cancel(terminate_containers=False)`:
  https://modal.com/docs/reference/modal.FunctionCall
- Exceptions (`modal.exception.TimeoutError` is not the builtin; `FunctionTimeoutError` and
  `OutputExpiredError` subclass it; `NotFoundError`, `Error`): https://modal.com/docs/sdk/py/latest/exception.md
- `App.function` / `App.cls` keywords (`gpu`, `volumes`, `secrets`, `cpu`, `memory`, `timeout`,
  `startup_timeout`, `scaledown_window`, `max_containers`, `min_containers`, `schedule` on functions only):
  https://modal.com/docs/sdk/py/latest/App.md
- `Image.debian_slim(python_version=...)`, `pip_install(..., index_url=...)`, `pip_install_from_requirements`,
  `add_local_dir(..., ignore=...)`, `add_local_file` (copy=False: added at container start), `env`:
  https://modal.com/docs/sdk/py/latest/Image.md and https://modal.com/docs/guide/images
- `@modal.asgi_app()` under `@app.function()`, with `@modal.concurrent(max_inputs=...)` between them; request
  bodies up to 4 GiB: https://modal.com/docs/guide/webhooks, https://modal.com/docs/sdk/py/latest/asgi_app.md,
  https://modal.com/docs/sdk/py/latest/concurrent.md
- Web request limit 150 s, then a 303 redirect that does not work with CORS (hence the job API):
  https://modal.com/docs/guide/webhook-timeouts.md
- `modal.Cls.from_name(app, "Scorer")` then `Scorer().method.remote(...)`: https://modal.com/docs/sdk/py/latest/Cls.md
- `modal.current_function_call_id()` (not used now; job ids are ours): https://modal.com/docs/sdk/py/latest/current_function_call_id.md
- `modal.Dict.from_name(..., create_if_missing=True)`, `get` / `put` / `pop(key, default)` / `items`, `.aio`
  variants, 100 MiB per object, entries expire after 7 days without reads or writes:
  https://modal.com/docs/reference/modal.Dict and https://modal.com/docs/guide/dicts.md
- `modal.Period(minutes=...)` schedules (active once deployed): https://modal.com/docs/sdk/py/latest/Period.md,
  https://modal.com/docs/guide/cron.md
- `gpu="T4"` is a supported type: https://modal.com/docs/guide/gpu.md; host driver 610.57.04 with CUDA 13.3
  (so the cu130 torch wheel runs): https://modal.com/docs/guide/cuda.md
- Timeouts (default 300 s, 1 s .. 24 h, `startup_timeout`, `FunctionTimeoutError`):
  https://modal.com/docs/guide/timeouts.md; `scaledown_window` 2 s .. 20 min, default 60 s:
  https://modal.com/docs/guide/cold-start
- Volumes (`Volume.from_name`, mounting, `commit()`): https://modal.com/docs/guide/volumes.md;
  CLI `modal volume create NAME`, `modal volume put VOLUME_NAME LOCAL_PATH [REMOTE_PATH]`, `modal volume ls`:
  https://modal.com/docs/reference/cli/volume.md
- Prices and Starter limits ($30/month, 10 GPU concurrency, 5 deployed crons, 1-day logs):
  https://modal.com/pricing

Render (the unused alternative above):
- Static sites are free: https://render.com/docs/static-sites
- Blueprint fields `type: web` + `runtime: static`, `rootDir`, `buildCommand`, `staticPublishPath` (relative to
  `rootDir`), `headers` (`path`/`name`/`value`), `envVars` with `sync: false`: https://render.com/docs/blueprint-spec
- New > Blueprint with a custom **Blueprint Path**: https://render.com/docs/infrastructure-as-code
- Header path patterns (`/*`): https://render.com/docs/static-site-headers
- Environment variables are available to a static site's build: https://render.com/docs/deploy-create-react-app

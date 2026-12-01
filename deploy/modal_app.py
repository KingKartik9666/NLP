"""Modal backend of the hosted app: the deployed Qwen3-8B QLoRA run on a T4, behind an async job API.

Run from k:\\NLP in the SEPARATE Modal venv (deploy/README.md; nothing here goes into the project venv):

    modal run deploy/modal_app.py::download_base   # once: Qwen/Qwen3-8B at the run's pinned revision -> HF Volume
    modal deploy deploy/modal_app.py               # the HTTP API (CPU) + the GPU worker (T4) + the sweep
    python deploy/rescore_remote.py                # dev reproduction check on the deployed stack

Pieces (all settings from deploy/config.yaml via stance.serve_config):
  - Volumes: run_volume holds runs/<run_id>/{adapter/, llm_config.yaml, run.json, dev_predictions.csv}
    (uploaded once by the user with `modal volume put`); hf_volume is HF_HOME (base weights, written once by
    download_base). The GPU container runs with HF_HUB_OFFLINE=1, so it never downloads at serve time and
    stance.llm.model.resolved_revision checks the cached snapshot.
  - Images: our code (src/stance, deploy/engine.py, scripts/predict_llm.py, scripts/rescore_llm_dev.py,
    configs/default.yaml, configs/rescore.yaml) and our dev files (data/processed/dev*.csv, public-derived)
    are added as local files (added at container start, so they come last in each image); package versions
    are pinned in deploy/requirements-*.txt.
  - Scorer (GPU class, T4): loads the run once per container (@modal.enter) with the run's own scoring
    settings (float16, NF4, full head, batch 4, max_len 1280); `predict` scores one upload and writes progress
    and the result into the jobs Dict (a single-sentence check from POST /demo arrives here as a one-row
    upload: same method, same scoring); `rescore_dev` re-scores our dev slice. One input at a time per
    container, max_containers caps spend, and it scales to zero after scaledown_window (no min_containers).
  - api (CPU, ASGI, ONE container): stance.serve_api with ModalRunner (Function.spawn, FunctionCall polling and
    cancel) and ModalStore (the jobs Dict). Job ids are our own random tokens, never Modal call ids.
  - sweep_jobs (CPU, schedule): deletes jobs-Dict entries older than jobs.retention_hours (checks:
    demo.retention_hours), cancelling first any such job that has no result yet.
Uploaded text and checked sentences are never written to a Volume or logged; logs carry counts only.

Modal APIs used, checked against the official docs on 2026-12-01 (URLs in deploy/README.md).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL_ROOT = HERE.parent
if (LOCAL_ROOT / "src" / "stance").is_dir() and str(LOCAL_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(LOCAL_ROOT / "src"))  # on the user's machine; containers use PYTHONPATH
import stance  # noqa: E402
from stance.serve_config import load_deploy_settings  # noqa: E402  (yaml only)

PROJECT = Path(stance.__file__).resolve().parents[2]  # LOCAL_ROOT here, project_root in a container
SETTINGS = load_deploy_settings(PROJECT / "deploy" / "config.yaml")
M, J = SETTINGS.modal, SETTINGS.jobs
RUN_ID = SETTINGS.run.run_id
REMOTE = M.project_root
IGNORE = ["**/__pycache__/**", "**/*.pyc"]
# Our own files placed in the GPU image (local path relative to the repo = remote path under REMOTE).
GPU_FILES = ("deploy/engine.py", "scripts/predict_llm.py", "scripts/rescore_llm_dev.py", "configs/default.yaml",
             "configs/rescore.yaml", "data/processed/dev.csv", "data/processed/dev_hi.csv",
             "data/processed/dev_bn.csv")


# ------------------------------------------------------------------------------- images

def _with_project(image: modal.Image, files: tuple[str, ...] = ()) -> modal.Image:
    """Our package + deploy config (+ extra repo files); added last, at container start (copy=False)."""
    image = image.add_local_dir(LOCAL_ROOT / "src" / "stance", f"{REMOTE}/src/stance", ignore=IGNORE)
    image = image.add_local_file(LOCAL_ROOT / "deploy" / "config.yaml", f"{REMOTE}/deploy/config.yaml")
    for rel in files:
        image = image.add_local_file(LOCAL_ROOT / rel, f"{REMOTE}/{rel}")
    return image


PYTHONPATH = {"PYTHONPATH": f"{REMOTE}/src:{REMOTE}/deploy"}
torch_image = (
    modal.Image.debian_slim(python_version=M.python_version)
    .pip_install(f"torch=={M.torch_version}", index_url=M.torch_index_url)
    .pip_install_from_requirements(str(HERE / "requirements-modal.txt"))
)
gpu_image = _with_project(torch_image.env({**PYTHONPATH, "HF_HOME": M.hf_mount, "HF_HUB_OFFLINE": "1",
                                           "TOKENIZERS_PARALLELISM": "false"}), GPU_FILES)
download_image = _with_project(torch_image.env({**PYTHONPATH, "HF_HOME": M.hf_mount, "HF_XET_HIGH_PERFORMANCE": "1"}))
web_image = _with_project(
    modal.Image.debian_slim(python_version=M.python_version)
    .pip_install_from_requirements(str(HERE / "requirements-web.txt"))
    .env(PYTHONPATH))

app = modal.App(M.app_name)
run_volume = modal.Volume.from_name(M.run_volume, create_if_missing=True)
hf_volume = modal.Volume.from_name(M.hf_volume, create_if_missing=True)
SECRETS = [modal.Secret.from_name(M.access_key_secret)] if M.access_key_secret else []


def _run_dir() -> Path:
    return Path(M.run_mount) / RUN_ID


def _jobs_dict() -> modal.Dict:
    return modal.Dict.from_name(M.jobs_dict, create_if_missing=True)


# ------------------------------------------------------------------------------- one-off download

@app.function(image=download_image, volumes={M.hf_mount: hf_volume, M.run_mount: run_volume},
              timeout=M.download_timeout_s)
def download_base() -> dict:
    """Cache the run's base model (model_name at its pinned revision, from llm_config.yaml) in the HF Volume."""
    from huggingface_hub import snapshot_download

    from stance.llm.config import load_saved_config

    cfg = load_saved_config(_run_dir() / "llm_config.yaml")
    path = Path(snapshot_download(repo_id=cfg.model_name, revision=cfg.revision,
                                  allow_patterns=list(M.download_allow_patterns)))
    files = [p for p in path.rglob("*") if p.is_file()]
    hf_volume.commit()
    out = {"model": cfg.model_name, "revision": cfg.revision, "snapshot": str(path), "n_files": len(files),
           "bytes": sum(p.stat().st_size for p in files)}
    print(json.dumps(out))
    return out


# ------------------------------------------------------------------------------- GPU worker

@app.cls(image=gpu_image, gpu=M.gpu, volumes={M.run_mount: run_volume, M.hf_mount: hf_volume},
         timeout=M.job_timeout_s, startup_timeout=M.startup_timeout_s, scaledown_window=M.scaledown_window_s,
         max_containers=M.max_gpu_containers, cpu=M.gpu_cpu_cores, memory=M.gpu_memory_mib)
class Scorer:
    @modal.enter()
    def load(self) -> None:
        import engine
        from stance.config import load_config

        self.base = load_config(Path(REMOTE) / "configs" / "default.yaml")
        run = engine.check_serving_run(_run_dir(), SETTINGS)
        self.engine = engine.load_engine(run, self.base, Path(REMOTE) / "data" / "processed")
        print(json.dumps({"loaded": RUN_ID, "load_s": round(self.engine.load_s, 1),
                          "resolved_revision": self.engine.resolved_revision}))

    @modal.method()
    def predict(self, job_id: str, records: list[dict], info: dict, created: float) -> dict:
        """Score one parsed upload (stance.serve.parse_upload rows); progress + result go to the jobs Dict.

        Returns counts only (Modal keeps a call's return value for up to 7 days; the labels live in the Dict,
        where the retention applies).
        """
        import engine
        import pandas as pd

        from stance import serve

        jobs = _jobs_dict()
        # A job that waited in the queue past its retention (e.g. a check behind long files) is neither scored nor
        # written. A MISSING meta is not a reason to skip: the API writes it just after the spawn.
        if serve.past_retention(jobs.get(serve.job_key(serve.META, job_id)), time.time(), SETTINGS):
            print(json.dumps({"skipped": "past retention"}))
            return {"skipped": "past retention"}
        frame = pd.DataFrame.from_records(records, columns=list(serve.FRAME_COLUMNS))
        total = int((~serve.empty_text_mask(frame)).sum())
        throttle = serve.ProgressThrottle(total=total, min_interval_s=SETTINGS.web.progress_update_s)
        progress_key = serve.job_key(serve.PROGRESS, job_id)
        jobs.put(progress_key, {"state": serve.SCORING, "done": 0, "total": total, "created": created})

        def on_rows(n_rows: int) -> None:
            progress = throttle.add(n_rows)
            if progress is not None:
                jobs.put(progress_key, {**progress, "created": created})

        out = engine.predict_upload(self.engine, frame, info, SETTINGS, self.base, on_rows=on_rows)
        jobs.put(serve.job_key(serve.RESULT, job_id), {**out.payload(), "created": created})
        counts = {"n_rows": out.summary["n_rows"], "labels": out.summary["label_counts"],
                  "langs": out.summary["lang_counts"], "seconds": out.summary["seconds"]}
        print(json.dumps(counts))
        return counts

    @modal.method()
    def rescore_dev(self, local_out_dir: str) -> dict:
        """Dev reproduction check on this serving stack (see engine.rescore_dev); JSON text + predictions CSV."""
        import engine
        from stance.llm.rescore import load_rescore_settings

        settings = load_rescore_settings(Path(REMOTE) / "configs" / "rescore.yaml")
        report = engine.rescore_dev(self.engine, SETTINGS, self.base, Path(REMOTE) / "data" / "processed",
                                    settings, local_out_dir=local_out_dir)
        predictions = report.pop("predictions_csv")
        return {"report_json": engine.to_json(report), "predictions_csv": predictions}


# ------------------------------------------------------------------------------- HTTP API

class ModalStore:
    """stance.serve_api.JobStore on a modal.Dict (async calls via .aio)."""

    def __init__(self, jobs: modal.Dict) -> None:
        self.jobs = jobs

    async def get(self, key: str):
        return await self.jobs.get.aio(key)

    async def put(self, key: str, value) -> None:
        await self.jobs.put.aio(key, value)

    async def pop(self, key: str) -> None:
        await self.jobs.pop.aio(key, None)


class ModalRunner:
    """stance.serve_api.JobRunner: Scorer.predict.spawn, FunctionCall.get(timeout=0), FunctionCall.cancel."""

    async def spawn(self, job_id: str, records: list[dict], info: dict, created: float) -> str:
        call = await Scorer().predict.spawn.aio(job_id, records, info, created)
        return call.object_id

    async def state(self, call_id: str):
        from stance.serve_api import CALL_FAILED, FINISHED, GONE, RUNNING, CallState

        try:
            await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except (modal.exception.NotFoundError, modal.exception.OutputExpiredError):
            return CallState(GONE)
        except modal.exception.FunctionTimeoutError:
            return CallState(CALL_FAILED, "The job ran longer than the time limit. Try a smaller file.")
        except (TimeoutError, modal.exception.TimeoutError):  # get(timeout=0) on a call that has not finished
            return CallState(RUNNING)
        except Exception as err:  # the worker raised; its message may quote data, so only the type is shown
            print(json.dumps({"job_failed": type(err).__name__}))
            return CallState(CALL_FAILED, f"The job failed ({type(err).__name__}). The service owner can see "
                                          "the details in the Modal logs.")
        return CallState(FINISHED)

    async def cancel(self, call_id: str) -> None:
        try:
            await modal.FunctionCall.from_id(call_id).cancel.aio()
        except modal.exception.Error as err:  # already finished or gone: nothing left to stop
            print(json.dumps({"cancel_skipped": type(err).__name__}))


def _run_info() -> dict:
    """run id, claim and labels from the run's own llm_config.yaml (run Volume), for GET /info."""
    from stance.llm.config import load_saved_config

    try:
        cfg = load_saved_config(_run_dir() / "llm_config.yaml")
    except (OSError, KeyError, ValueError) as err:
        return {"run_id": RUN_ID, "run_ready": False, "problem": type(err).__name__}
    return {"run_id": RUN_ID, "run_ready": True, "claim": cfg.claim, "labels": list(cfg.labels)}


@app.function(image=web_image, volumes={M.run_mount: run_volume}, max_containers=M.web_max_containers,
              secrets=SECRETS)
@modal.concurrent(max_inputs=M.web_max_concurrent_inputs)
@modal.asgi_app()
def api():
    import os

    from stance.serve_api import build_api

    expected = os.environ.get(M.access_key_env) if M.access_key_secret else None
    return build_api(SETTINGS, ModalRunner(), ModalStore(_jobs_dict()), _run_info(), expected_key=expected,
                     clock=time.time)


# ------------------------------------------------------------------------------- retention

@app.function(image=web_image, schedule=modal.Period(minutes=J.sweep_every_minutes))
def sweep_jobs() -> dict:
    """Delete jobs-Dict entries (meta / progress / result) older than jobs.retention_hours, or
    demo.retention_hours for a single-sentence check. A stale job with no result (still queued or scoring) is
    cancelled first, so it never writes entries after its meta is gone."""
    from stance.serve import SECONDS_PER_HOUR, stale_keys, unfinished_calls

    jobs = _jobs_dict()
    items = list(jobs.items())
    stale = stale_keys(items, time.time(), J.retention_hours * SECONDS_PER_HOUR,
                       demo_retention_s=SETTINGS.demo.retention_hours * SECONDS_PER_HOUR)
    calls = unfinished_calls(items, stale)
    for call_id in calls:
        try:
            modal.FunctionCall.from_id(call_id).cancel()
        except Exception as err:  # already finished or gone; a failed cancel must never stop the deletion
            print(json.dumps({"cancel_skipped": type(err).__name__}))
    for key in stale:
        jobs.pop(key, None)
    out = {"deleted_entries": len(stale), "cancelled_calls": len(calls)}
    print(json.dumps(out))
    return out

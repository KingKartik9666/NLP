"""HTTP API of the hosted app: an ASGI (Starlette) app that Modal serves with @modal.asgi_app.

Routes (JSON errors are {"error": "<plain-language message>"}):
  GET    /health                     {"ok": true}
  GET    /info                       run id, claim, labels, caps, retention, whether a key is required
  POST   /jobs                       body = the CSV file (Content-Type text/csv); 202 {"job_id", counts...,
                                     "warnings": [...]} (e.g. "N ids repeat; output keeps your row order")
                                     400 bad file, 413 too large / too many rows, 429 rate limit, 401 key
  GET    /jobs/{job_id}              {"state": queued|scoring|done|failed|expired, ...}
  GET    /jobs/{job_id}/labels.csv   the labels file (id,label) once done; 409 before
  GET    /jobs/{job_id}/details.csv  the details file (probabilities, lang, flags) once done
  DELETE /jobs/{job_id}              delete the job's results now (and cancel it if it still runs)
  Expired jobs (older than jobs.retention_hours) answer 410 and are deleted on that read.

Two small interfaces stand for Modal (deploy/modal_app.py implements them; tests use fakes):
  JobStore   get / put / pop of the jobs store (a modal.Dict): '<kind>:<job id>' entries + submission times;
  JobRunner  spawn a GPU job (Function.spawn), ask its state (FunctionCall.get(timeout=0)), cancel it.
The GPU worker writes progress and the result into the store itself; the job's own return value holds
counts only. Validation happens here, BEFORE a GPU job is spawned, so a bad file costs no GPU time.
Admission (rate limit) + spawn run under one asyncio.Lock: with one API container
(modal.web_max_containers = 1, enforced by stance.serve_config) the caps are exact.
CORS allows only the configured front-end origins. No request body or text is logged.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from stance.serve import (
    DONE, EXPIRED, FAILED, META, PROGRESS, QUEUED, RESULT, SCORING, SUBMISSIONS_KEY, InputError, access_allowed,
    admit_job, check_declared_size, is_expired, job_key, new_job_id, parse_upload, size_error, status_payload,
    valid_job_id,
)
from stance.serve_config import DeploySettings

RESULT_FILES = {"labels.csv": "labels_csv", "details.csv": "details_csv"}
NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
# What JobRunner.state reports about the spawned call.
RUNNING, FINISHED, CALL_FAILED, GONE = "running", "finished", "failed", "gone"
EXPIRED_MESSAGE = "This job's results were deleted (they are kept for {hours:g} hours). Upload the file again."
UNKNOWN_JOB = "Unknown job. Results are deleted after a while; upload the file again."
NEEDS_KEY = "This service needs the access key you were given."


@dataclass(frozen=True)
class CallState:
    """RUNNING (queued or scoring), FINISHED (returned), CALL_FAILED (+ error), GONE (Modal no longer has it)."""

    state: str
    error: str | None = None


class JobStore(Protocol):
    async def get(self, key: str) -> Any:
        """The value or None."""

    async def put(self, key: str, value: Any) -> None:
        ...

    async def pop(self, key: str) -> None:
        """Delete the key if present."""


class JobRunner(Protocol):
    async def spawn(self, job_id: str, records: list[dict], info: dict, created: float) -> str:
        """Start the GPU job for the parsed rows; return the runner's own call id (never shown to users)."""

    async def state(self, call_id: str) -> CallState:
        ...

    async def cancel(self, call_id: str) -> None:
        ...


def _json(body: Mapping, status: int = 200) -> JSONResponse:
    return JSONResponse(dict(body), status_code=status, headers=NO_STORE)


def _error(status: int, message: str) -> JSONResponse:
    return _json({"error": message}, status)


async def read_body(request: Request, max_bytes: int) -> bytes:
    """The request body, refusing (InputError 413) as soon as it grows past `max_bytes`."""
    check_declared_size(request.headers.get("content-length"), max_bytes)
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > max_bytes:
            raise size_error(max_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


async def delete_job(store: JobStore, job_id: str) -> None:
    for kind in (META, PROGRESS, RESULT):
        await store.pop(job_key(kind, job_id))


def build_api(settings: DeploySettings, runner: JobRunner, store: JobStore, info: Mapping, *,
              expected_key: str | None, clock: Callable[[], float] = time.time) -> Starlette:
    """The ASGI app. `info` = run_id, claim, labels (from the run's llm_config.yaml).

    expected_key: the shared access key when settings.modal.access_key_secret is set (None = open).
    A configured secret without a key value fails closed (every protected route answers 401).
    """
    required = settings.modal.access_key_secret is not None
    header = settings.web.access_key_header
    limits, jobs = settings.limits, settings.jobs
    retention_s = jobs.retention_hours * 3600.0
    admission = asyncio.Lock()

    def authorised(request: Request) -> bool:
        return access_allowed(required, expected_key, request.headers.get(header))

    async def health(request: Request) -> JSONResponse:
        return _json({"ok": True})

    async def api_info(request: Request) -> JSONResponse:
        return _json({**dict(info), "max_rows": limits.max_rows, "max_bytes": limits.max_bytes,
                      "id_column": settings.input.id_column, "text_column": settings.input.text_column,
                      "output_header": list(settings.output.header), "requires_key": required,
                      "access_key_header": header, "poll_interval_s": settings.web.poll_interval_s,
                      "startup_timeout_s": settings.modal.startup_timeout_s,
                      "retention_hours": jobs.retention_hours, "empty_text_label": settings.input.empty_text_label,
                      "on_duplicate_ids": settings.input.on_duplicate_ids})

    async def submit(request: Request) -> Response:
        if not authorised(request):
            return _error(401, NEEDS_KEY)
        try:
            parsed = parse_upload(await read_body(request, limits.max_bytes), settings)
        except InputError as err:
            return _error(err.status, str(err))
        async with admission:
            now = clock()
            ok, reason, times = admit_job(await store.get(SUBMISSIONS_KEY) or [], now, limits.max_jobs_per_hour,
                                          limits.max_jobs_per_day)
            if not ok:
                return _error(429, reason or "Too many files right now. Try again later.")
            job_id = new_job_id(jobs.id_bytes)
            try:
                call_id = await runner.spawn(job_id, parsed.frame.to_dict("records"), parsed.info, now)
            except Exception as err:  # the job system did not take the job: nothing runs, nothing is counted
                print(f"spawn failed: {type(err).__name__}")
                return _error(503, "The model server could not start the job. Try again in a minute.")
            await store.put(job_key(META, job_id), {"call_id": call_id, "created": now,
                                                    "n_rows": int(parsed.info["n_rows"])})
            await store.put(SUBMISSIONS_KEY, times)
        keys = ("n_rows", "lang_counts", "n_empty_text", "n_text_changed_by_cleaning", "n_columns_ignored",
                "n_ids_formula_escaped", "n_repeated_ids", "warnings")
        return _json({"job_id": job_id, **{k: parsed.info[k] for k in keys},
                      "retention_hours": jobs.retention_hours}, 202)

    async def find_job(request: Request) -> tuple[str, Mapping] | Response:
        """(job id, meta) of a live job, or the error response (401 / 404 / 410 after deleting it)."""
        job_id = request.path_params["job_id"]
        if not authorised(request):
            return _error(401, NEEDS_KEY)
        if not valid_job_id(job_id, jobs.id_bytes):
            return _error(404, UNKNOWN_JOB)
        meta = await store.get(job_key(META, job_id))
        if not isinstance(meta, Mapping) or "created" not in meta:
            return _error(404, UNKNOWN_JOB)
        if is_expired(meta["created"], clock(), retention_s):
            await delete_job(store, job_id)
            return _json(status_payload(EXPIRED, error=EXPIRED_MESSAGE.format(hours=jobs.retention_hours)), 410)
        return job_id, meta

    async def job_status(request: Request) -> Response:
        found = await find_job(request)
        if isinstance(found, Response):
            return found
        job_id, meta = found
        result = await store.get(job_key(RESULT, job_id))
        if isinstance(result, Mapping):
            return _json(status_payload(DONE, summary=result.get("summary", {})))
        call = await runner.state(str(meta["call_id"]))
        if call.state == RUNNING:
            progress = await store.get(job_key(PROGRESS, job_id))
            scoring = isinstance(progress, Mapping) and progress.get("state") == SCORING
            return _json(status_payload(SCORING if scoring else QUEUED, progress=progress if scoring else None), 202)
        if call.state == GONE:
            await delete_job(store, job_id)
            return _json(status_payload(EXPIRED, error=EXPIRED_MESSAGE.format(hours=jobs.retention_hours)), 410)
        if call.state == FINISHED:  # returned, but its result entry is missing (deleted meanwhile)
            return _json(status_payload(FAILED, error="The job finished but its results are gone. Upload the file again."))
        return _json(status_payload(FAILED, error=call.error or "The job failed."))

    async def job_file(request: Request, name: str) -> Response:
        found = await find_job(request)
        if isinstance(found, Response):
            return found
        job_id, _ = found
        result = await store.get(job_key(RESULT, job_id))
        if not isinstance(result, Mapping):
            return _error(409, "The job has no results (yet). Check its status first.")
        body = result.get(RESULT_FILES[name])
        if not isinstance(body, str):
            return _error(500, "The finished job has no such file.")
        headers = {**NO_STORE, "Content-Disposition": f'attachment; filename="{name}"'}
        return Response(body, media_type="text/csv; charset=utf-8", headers=headers)

    async def job_delete(request: Request) -> Response:
        found = await find_job(request)
        if isinstance(found, Response):
            return found
        job_id, meta = found
        if await store.get(job_key(RESULT, job_id)) is None:
            await runner.cancel(str(meta["call_id"]))  # still queued or scoring: stop spending GPU time
        await delete_job(store, job_id)
        return _json({"deleted": True})

    def file_route(name: str) -> Route:
        async def endpoint(request: Request) -> Response:
            return await job_file(request, name)
        return Route(f"/jobs/{{job_id}}/{name}", endpoint, methods=["GET"])

    routes = [Route("/health", health, methods=["GET"]), Route("/info", api_info, methods=["GET"]),
              Route("/jobs", submit, methods=["POST"]), Route("/jobs/{job_id}", job_status, methods=["GET"]),
              Route("/jobs/{job_id}", job_delete, methods=["DELETE"]),
              *(file_route(name) for name in RESULT_FILES)]
    cors = Middleware(CORSMiddleware, allow_origins=list(settings.web.allowed_origins),
                      allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", header],
                      expose_headers=["Content-Disposition"], max_age=settings.web.cors_max_age_s)
    return Starlette(routes=routes, middleware=[cors])

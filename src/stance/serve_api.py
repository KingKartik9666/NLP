"""HTTP API of the hosted app: an ASGI (Starlette) app that Modal serves with @modal.asgi_app.

Routes (JSON errors are {"error": "<plain-language message>"}):
  GET    /health                     {"ok": true}
  GET    /info                       run id, claim, labels, caps, retention, whether a key is required
  POST   /jobs                       body = the CSV file (Content-Type text/csv); 202 {"job_id", counts...,
                                     "warnings": [...]} (e.g. "N ids repeat; output keeps your row order")
                                     400 bad file, 413 too large / too many rows, 429 rate limit, 401 key
  POST   /demo                       body = {"text": "<one sentence>"} (application/json only; text/plain is
                                     refused, it skips the CORS preflight); 202 {"job_id", "lang", "retention_hours"}. The sentence is a
                                     one-row upload on the file path; own caps (demo.max_per_*), never the file
                                     caps. 400 empty / not UTF-8 / bad JSON, 413 over demo.max_chars, 415 other
                                     Content-Type, 429 check limit, 401 key
  GET    /jobs/{job_id}              {"state": queued|scoring|done|failed|expired, ...}; a done file job adds
                                     "summary", a done check adds "demo_result" {label, p_<label>..., lang,
                                     empty_text, truncated}
  GET    /jobs/{job_id}/labels.csv   the labels file (id,label) once done; 409 before
  GET    /jobs/{job_id}/details.csv  the details file (probabilities, lang, flags) once done
  DELETE /jobs/{job_id}              delete the job's results now (and cancel it if it still runs)
  Expired jobs (older than jobs.retention_hours, or demo.retention_hours for a check) answer 410 and are
  deleted on that read; one that still has no result (e.g. a check queued behind long files) is cancelled first.

Two small interfaces stand for Modal (deploy/modal_app.py implements them; tests use fakes):
  JobStore   get / put / pop of the jobs store (a modal.Dict): '<kind>:<job id>' entries + submission times;
  JobRunner  spawn a GPU job (Function.spawn), ask its state (FunctionCall.get(timeout=0)), cancel it.
The GPU worker writes progress and the result into the store itself; the job's own return value holds
counts only. Validation happens here, BEFORE a GPU job is spawned, so a bad file costs no GPU time.
Admission (rate limit) + spawn run under one asyncio.Lock per quota (files, checks): with one API container
(modal.web_max_containers = 1, enforced by stance.serve_config) the caps are exact.
CORS allows only the configured front-end origins. No request body, sentence or text is logged.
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
    DEMO_JOB, DEMO_SUBMISSIONS_KEY, DONE, EXPIRED, FAILED, FILE_JOB, META, PROGRESS, QUEUED, RESULT, SCORING,
    SUBMISSIONS_KEY, InputError, ParsedUpload, access_allowed, admit_job, check_declared_size, demo_result,
    demo_too_long, job_key, job_type, new_job_id, parse_demo, parse_upload, past_retention, retention_hours,
    size_error, status_payload, valid_job_id,
)
from stance.serve_config import DeploySettings

RESULT_FILES = {"labels.csv": "labels_csv", "details.csv": "details_csv"}
NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
# What JobRunner.state reports about the spawned call.
RUNNING, FINISHED, CALL_FAILED, GONE = "running", "finished", "failed", "gone"
EXPIRED_MESSAGE = "This job's results were deleted (they are kept for {hours}). Upload the file again."
DEMO_EXPIRED_MESSAGE = "This check's result was deleted (it is kept for {hours}). Check the sentence again."
# A job that reached its retention WITHOUT a result (e.g. a check queued behind long files): cancelled, then deleted.
UNFINISHED_MESSAGE = "This {what} had no result after {hours}, so it was stopped and deleted. {again}"
UNKNOWN_JOB = "Unknown job. Results are deleted after a while; upload the file again."
NEEDS_KEY = "This service needs the access key you were given."
# What to do again when a job's results are gone, by job type.
AGAIN = {FILE_JOB: "Upload the file again.", DEMO_JOB: "Check the sentence again."}
WHAT = {FILE_JOB: "job", DEMO_JOB: "check"}


@dataclass(frozen=True)
class Quota:
    """One admission counter: the store key of its submission times, its caps and what it counts."""

    store_key: str
    max_per_hour: int
    max_per_day: int
    noun: str  # in the 429 message: "files", "sentence checks"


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


def hours_text(hours: float) -> str:
    """A retention for people: '1 hour', '0.5 hours', '24 hours'."""
    return f"{hours:g} hour" + ("" if hours == 1 else "s")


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


async def discard_job(store: JobStore, runner: JobRunner, job_id: str, meta: Mapping) -> bool:
    """Delete a job's entries; True when it had finished (it had a result entry).

    A job without a result (still queued or scoring) is cancelled first, so its GPU call never runs, or writes
    entries that no meta points to, after the delete.
    """
    finished = await store.get(job_key(RESULT, job_id)) is not None
    if not finished and meta.get("call_id") is not None:
        await runner.cancel(str(meta["call_id"]))
    await delete_job(store, job_id)
    return finished


def build_api(settings: DeploySettings, runner: JobRunner, store: JobStore, info: Mapping, *,
              expected_key: str | None, clock: Callable[[], float] = time.time) -> Starlette:
    """The ASGI app. `info` = run_id, claim, labels (from the run's llm_config.yaml).

    expected_key: the shared access key when settings.modal.access_key_secret is set (None = open).
    A configured secret without a key value fails closed (every protected route answers 401).
    """
    required = settings.modal.access_key_secret is not None
    header = settings.web.access_key_header
    limits, jobs, demo = settings.limits, settings.jobs, settings.demo
    file_quota = Quota(SUBMISSIONS_KEY, limits.max_jobs_per_hour, limits.max_jobs_per_day, "files")
    demo_quota = Quota(DEMO_SUBMISSIONS_KEY, demo.max_per_hour, demo.max_per_day, "sentence checks")
    # One lock per quota: a check never waits for a file's admission, and each counter stays exact.
    locks = {file_quota.store_key: asyncio.Lock(), demo_quota.store_key: asyncio.Lock()}

    def authorised(request: Request) -> bool:
        return access_allowed(required, expected_key, request.headers.get(header))

    def expired(kind: str, finished: bool = True) -> JSONResponse:
        hours = hours_text(retention_hours(settings, kind))
        if finished:
            message = (DEMO_EXPIRED_MESSAGE if kind == DEMO_JOB else EXPIRED_MESSAGE).format(hours=hours)
        else:
            message = UNFINISHED_MESSAGE.format(what=WHAT[kind], hours=hours, again=AGAIN[kind])
        return _json(status_payload(EXPIRED, error=message), 410)

    async def health(request: Request) -> JSONResponse:
        return _json({"ok": True})

    async def api_info(request: Request) -> JSONResponse:
        return _json({**dict(info), "max_rows": limits.max_rows, "max_bytes": limits.max_bytes,
                      "id_column": settings.input.id_column, "text_column": settings.input.text_column,
                      "output_header": list(settings.output.header), "requires_key": required,
                      "access_key_header": header, "poll_interval_s": settings.web.poll_interval_s,
                      "startup_timeout_s": settings.modal.startup_timeout_s,
                      "retention_hours": jobs.retention_hours, "empty_text_label": settings.input.empty_text_label,
                      "on_duplicate_ids": settings.input.on_duplicate_ids,
                      "demo_max_chars": demo.max_chars, "demo_max_per_hour": demo.max_per_hour,
                      "demo_max_per_day": demo.max_per_day, "demo_retention_hours": demo.retention_hours,
                      "demo_poll_interval_s": demo.poll_interval_s})

    async def start_job(parsed: ParsedUpload, quota: Quota, meta_extra: Mapping) -> str | Response:
        """Admit against `quota`, spawn the GPU job, record it; the job id, or the 429 / 503 response."""
        async with locks[quota.store_key]:
            now = clock()
            ok, reason, times = admit_job(await store.get(quota.store_key) or [], now, quota.max_per_hour,
                                          quota.max_per_day, noun=quota.noun)
            if not ok:
                return _error(429, reason or "Too many requests right now. Try again later.")
            job_id = new_job_id(jobs.id_bytes)
            try:
                call_id = await runner.spawn(job_id, parsed.frame.to_dict("records"), parsed.info, now)
            except Exception as err:  # the job system did not take the job: nothing runs, nothing is counted
                print(f"spawn failed: {type(err).__name__}")
                return _error(503, "The model server could not start the job. Try again in a minute.")
            await store.put(job_key(META, job_id), {"call_id": call_id, "created": now,
                                                    "n_rows": int(parsed.info["n_rows"]), **meta_extra})
            await store.put(quota.store_key, times)
        return job_id

    async def submit(request: Request) -> Response:
        if not authorised(request):
            return _error(401, NEEDS_KEY)
        try:
            parsed = parse_upload(await read_body(request, limits.max_bytes), settings)
        except InputError as err:
            return _error(err.status, str(err))
        job_id = await start_job(parsed, file_quota, {})
        if isinstance(job_id, Response):
            return job_id
        keys = ("n_rows", "lang_counts", "n_empty_text", "n_text_changed_by_cleaning", "n_columns_ignored",
                "n_ids_formula_escaped", "n_repeated_ids", "warnings")
        return _json({"job_id": job_id, **{k: parsed.info[k] for k in keys},
                      "retention_hours": jobs.retention_hours}, 202)

    async def submit_demo(request: Request) -> Response:
        """One sentence as a one-row upload (stance.serve.parse_demo) on the file path, with its own quota."""
        if not authorised(request):
            return _error(401, NEEDS_KEY)
        try:
            body = await read_body(request, demo.max_body_bytes)
        except InputError:  # read_body refuses only an over-long body
            return _error(413, str(demo_too_long(demo.max_chars)))
        try:
            parsed = parse_demo(body, request.headers.get("content-type"), settings)
        except InputError as err:
            return _error(err.status, str(err))
        job_id = await start_job(parsed, demo_quota, {"type": DEMO_JOB})
        if isinstance(job_id, Response):
            return job_id
        return _json({"job_id": job_id, "lang": str(parsed.frame["lang"].iat[0]),
                      "retention_hours": demo.retention_hours}, 202)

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
        if past_retention(meta, clock(), settings):
            finished = await discard_job(store, runner, job_id, meta)  # cancels a job that is still waiting
            return expired(job_type(meta), finished)
        return job_id, meta

    def done(kind: str, result: Mapping) -> JSONResponse:
        """The status reply of a finished job: its summary, or a check's demo_result."""
        if kind != DEMO_JOB:
            return _json(status_payload(DONE, summary=result.get("summary", {})))
        try:
            return _json(status_payload(DONE, demo=demo_result(result.get("details_csv"))))
        except ValueError as err:
            print(f"demo result unreadable: {type(err).__name__}")
            return _json(status_payload(FAILED, error="The check finished but its result could not be read. "
                                                      "Check the sentence again."))

    async def job_status(request: Request) -> Response:
        found = await find_job(request)
        if isinstance(found, Response):
            return found
        job_id, meta = found
        kind = job_type(meta)
        result = await store.get(job_key(RESULT, job_id))
        if isinstance(result, Mapping):
            return done(kind, result)
        call = await runner.state(str(meta["call_id"]))
        if call.state == RUNNING:
            progress = await store.get(job_key(PROGRESS, job_id))
            scoring = isinstance(progress, Mapping) and progress.get("state") == SCORING
            return _json(status_payload(SCORING if scoring else QUEUED, progress=progress if scoring else None), 202)
        if call.state == GONE:
            await delete_job(store, job_id)
            return expired(kind)
        if call.state == FINISHED:  # returned, but its result entry is missing (deleted meanwhile)
            return _json(status_payload(FAILED, error=f"The job finished but its results are gone. {AGAIN[kind]}"))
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
        await discard_job(store, runner, job_id, meta)  # still queued or scoring: stop spending GPU time
        return _json({"deleted": True})

    def file_route(name: str) -> Route:
        async def endpoint(request: Request) -> Response:
            return await job_file(request, name)
        return Route(f"/jobs/{{job_id}}/{name}", endpoint, methods=["GET"])

    routes = [Route("/health", health, methods=["GET"]), Route("/info", api_info, methods=["GET"]),
              Route("/jobs", submit, methods=["POST"]), Route("/demo", submit_demo, methods=["POST"]),
              Route("/jobs/{job_id}", job_status, methods=["GET"]),
              Route("/jobs/{job_id}", job_delete, methods=["DELETE"]),
              *(file_route(name) for name in RESULT_FILES)]
    cors = Middleware(CORSMiddleware, allow_origins=list(settings.web.allowed_origins),
                      allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type", header],
                      expose_headers=["Content-Disposition"], max_age=settings.web.cors_max_age_s)
    return Starlette(routes=routes, middleware=[cors])

"""stance.serve_api: the hosted app's HTTP layer, driven through ASGI with a FAKE runner and store.

No Modal, no model, no network: requests are ASGI messages sent straight to the Starlette app. Every
CSV is SYNTHETIC. FakeRunner stands in for Modal spawn / FunctionCall, FakeStore for the jobs modal.Dict.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("starlette")

from stance.serve import DONE, EXPIRED, META, PROGRESS, QUEUED, RESULT, SCORING, SUBMISSIONS_KEY, job_key  # noqa: E402
from stance.serve_api import CALL_FAILED, FINISHED, GONE, RUNNING, CallState, build_api  # noqa: E402
from stance.serve_config import deploy_settings_from_mapping  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://stance-test.onrender.com"
INFO = {"run_id": "run-x", "claim": "Climate change and global warming is a serious concern.",
        "labels": ["FAVOUR", "AGAINST", "NONE"]}
GOOD_CSV = "id,text,label\n1,जलवायु परिवर्तन गंभीर है,FAVOUR\n2,climate hoax,AGAINST\n".encode("utf-8")
NOW = 1_000_000.0


class FakeStore:
    """In-memory JobStore (the jobs modal.Dict)."""

    def __init__(self) -> None:
        self.data: dict = {}

    async def get(self, key):
        return self.data.get(key)

    async def put(self, key, value):
        self.data[key] = value

    async def pop(self, key):
        self.data.pop(key, None)


class FakeRunner:
    """In-memory JobRunner: spawn records the call; tests set each call's state."""

    def __init__(self) -> None:
        self.spawned: list[tuple[str, list[dict], dict, float]] = []
        self.states: dict[str, CallState] = {}
        self.cancelled: list[str] = []

    async def spawn(self, job_id, records, info, created):
        await asyncio.sleep(0)  # a real spawn awaits the network: lets concurrent requests interleave
        self.spawned.append((job_id, records, info, created))
        call_id = f"fc-call{len(self.spawned)}"
        self.states[call_id] = CallState(RUNNING)
        return call_id

    async def state(self, call_id):
        return self.states.get(call_id, CallState(GONE))

    async def cancel(self, call_id):
        self.cancelled.append(call_id)


def make_settings(**changes):
    raw = copy.deepcopy(yaml.safe_load((ROOT / "deploy" / "config.yaml").read_text(encoding="utf-8")))
    raw["web"]["allowed_origins"] = [ORIGIN]
    for dotted, value in changes.items():
        section, key = dotted.split("__")
        raw[section][key] = value
    return deploy_settings_from_mapping(raw, "<test>")


def _scope(method: str, path: str, headers: dict | None) -> dict:
    return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
            "scheme": "https", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
            "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
            "client": ("203.0.113.5", 5000), "server": ("api.test", 443)}


async def send_request(app, method: str, path: str, body: bytes = b"", headers: dict | None = None):
    """(status, headers, body) of one HTTP request sent as ASGI messages."""
    sent = []
    queue = [body[i:i + 1000] for i in range(0, len(body), 1000)] or [b""]

    async def receive():
        if queue:
            chunk = queue.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(queue)}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(_scope(method, path, headers), receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    out_headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return start["status"], out_headers, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


def call(app, method: str, path: str, body: bytes = b"", headers: dict | None = None):
    return asyncio.run(send_request(app, method, path, body, headers))


class Clock:
    def __init__(self, now: float = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def api(*, key=None, clock=None, **changes):
    runner, store, clock = FakeRunner(), FakeStore(), clock or Clock()
    app = build_api(make_settings(**changes), runner, store, INFO, expected_key=key, clock=clock)
    return app, runner, store, clock


def submit(app, body=GOOD_CSV, headers=None) -> str:
    status, _, reply = call(app, "POST", "/jobs", body, headers)
    assert status == 202, reply
    return json.loads(reply)["job_id"]


def finish(runner, store, job_id: str, summary=None, labels="id,label\n1,FAVOUR\n2,AGAINST\n") -> dict:
    """What the GPU worker does at the end: write the result entry, then return."""
    created = store.data[job_key(META, job_id)]["created"]
    result = {"labels_csv": labels, "details_csv": "id,label,p_FAVOUR\n", "summary": summary or {"n_rows": 2},
              "created": created}
    store.data[job_key(RESULT, job_id)] = result
    runner.states[store.data[job_key(META, job_id)]["call_id"]] = CallState(FINISHED)
    return result


def test_health_and_info() -> None:
    app, *_ = api()
    assert call(app, "GET", "/health")[0] == 200
    status, _, body = call(app, "GET", "/info")
    info = json.loads(body)
    assert status == 200 and info["run_id"] == "run-x" and info["labels"] == INFO["labels"]
    assert info["max_rows"] == 1500 and info["requires_key"] is False and info["output_header"] == ["id", "label"]
    assert info["retention_hours"] == 24 and info["empty_text_label"] == "NONE"
    assert info["on_duplicate_ids"] == "warn"


def test_submit_validates_before_spawning_and_drops_extra_columns() -> None:
    app, runner, store, _ = api()
    status, headers, body = call(app, "POST", "/jobs", GOOD_CSV, {"content-type": "text/csv"})
    reply = json.loads(body)
    assert status == 202 and reply["n_rows"] == 2 and reply["retention_hours"] == 24
    assert reply["lang_counts"] == {"hi": 1, "und": 1} and reply["n_columns_ignored"] == 1
    assert reply["n_ids_formula_escaped"] == 0 and reply["n_repeated_ids"] == 0 and reply["warnings"] == []
    assert headers["cache-control"] == "no-store"
    job_id, records, info, created = runner.spawned[0]
    assert job_id == reply["job_id"] and created == NOW
    assert [sorted(r) for r in records] == [["id", "lang", "lang_source", "row", "text"]] * 2  # no gold label passed on
    assert [r["row"] for r in records] == [1, 2]
    assert records[1]["text"] == "climate hoax" and info["n_rows"] == 2
    assert store.data[SUBMISSIONS_KEY] == [NOW]
    meta = store.data[job_key(META, job_id)]
    assert meta == {"call_id": "fc-call1", "created": NOW, "n_rows": 2}
    assert "fc-call1" not in body.decode()  # Modal's call id is never shown


def test_job_ids_are_ours_random_and_distinct() -> None:
    app, runner, *_ = api(limits__max_jobs_per_hour=4)
    ids = [submit(app) for _ in range(3)]
    assert len(set(ids)) == 3 and all(len(i) == 43 and not i.startswith("fc-") for i in ids)
    # a guessed id that looks right but was never issued is just unknown
    guess = ids[0][:-1] + ("A" if ids[0][-1] != "A" else "B")
    assert call(app, "GET", f"/jobs/{guess}")[0] == 404


@pytest.mark.parametrize("body,status,match", [
    (b"id,comment\n1,x\n", 400, "no 'text' column"),
    (b"", 400, "empty"),
    ("id,text\n1,hello, world\n".encode(), 400, "fields"),
    ("id,text\n1,a\n1,b\n,c\n".encode(), 400, "no id"),  # repeated ids are fine, a blank id is not
    ("id,text\n1,a\n1,b\n".encode("utf-16"), 400, "UTF-16"),
])
def test_bad_files_are_refused_without_a_job(body, status, match) -> None:
    app, runner, store, _ = api()
    got, _, reply = call(app, "POST", "/jobs", body)
    assert got == status and match in json.loads(reply)["error"]
    assert runner.spawned == [] and store.data == {}


HI_BN_REPEATED = "id,text\n1,जलवायु परिवर्तन गंभीर है\n2,ग्लोबल वार्मिंग\n1,জলবায়ু পরিবর্তন\n2,বিশ্ব উষ্ণায়ন\n".encode()


def test_repeated_ids_are_accepted_with_a_warning_and_input_order() -> None:
    """The teacher's file (hi and bn both numbered 1..n, one upload) is never refused for its ids."""
    app, runner, store, _ = api()
    status, _, body = call(app, "POST", "/jobs", HI_BN_REPEATED, {"content-type": "text/csv"})
    reply = json.loads(body)
    assert status == 202 and reply["n_rows"] == 4 and reply["n_repeated_ids"] == 2
    assert reply["warnings"] and reply["warnings"][0].startswith("2 ids repeat; output keeps your row order.")
    _, records, info, _ = runner.spawned[0]
    assert [(r["row"], r["id"], r["lang"]) for r in records] == [(1, "1", "hi"), (2, "2", "hi"), (3, "1", "bn"),
                                                                (4, "2", "bn")]
    assert info["warnings"] == reply["warnings"]  # carried to the GPU job, so the finished summary repeats it


@pytest.mark.parametrize("body,match", [
    (HI_BN_REPEATED, "duplicate ids"),
    ("id,text\n1,a\n1,b\n".encode(), "upload them as two separate files"),  # says how to fix it
    ("id,lang,text\n1,hi,a\n1,bn,b\n".encode(), "(for example hi_1 and bn_1)"),  # lang does not separate ids
])
def test_refuse_mode_still_refuses_repeated_ids_without_a_job(body, match) -> None:
    app, runner, store, _ = api(input__on_duplicate_ids="refuse")
    got, _, reply = call(app, "POST", "/jobs", body)
    assert got == 400 and match in json.loads(reply)["error"]
    assert runner.spawned == [] and store.data == {}
    assert json.loads(call(app, "GET", "/info")[2])["on_duplicate_ids"] == "refuse"


def test_size_caps_stop_reading_early() -> None:
    app, runner, *_ = api(limits__max_bytes=50)
    status, _, reply = call(app, "POST", "/jobs", b"x" * 10, {"content-length": "51"})
    assert status == 413 and "limit" in json.loads(reply)["error"]
    status, _, _ = call(app, "POST", "/jobs", b"id,text\n" + b"1," + b"y" * 60 + b"\n")  # no Content-Length
    assert status == 413 and runner.spawned == []


def test_rate_limit_returns_429() -> None:
    app, runner, store, _ = api()
    store.data[SUBMISSIONS_KEY] = [NOW - 60.0] * 4
    status, _, reply = call(app, "POST", "/jobs", GOOD_CSV)
    assert status == 429 and "last hour" in json.loads(reply)["error"] and runner.spawned == []


def test_rate_limit_is_exact_under_concurrent_uploads() -> None:
    """Ten uploads at the same moment against a cap of 4 per hour: exactly 4 jobs start (the lock)."""
    app, runner, store, _ = api()

    async def burst():
        return await asyncio.gather(*(send_request(app, "POST", "/jobs", GOOD_CSV) for _ in range(10)))

    statuses = sorted(r[0] for r in asyncio.run(burst()))
    assert statuses == [202] * 4 + [429] * 6
    assert len(runner.spawned) == 4 and len(store.data[SUBMISSIONS_KEY]) == 4


def test_a_failed_spawn_answers_503_and_is_not_counted() -> None:
    app, runner, store, _ = api()

    async def broken(*args):
        raise ConnectionError("modal unreachable")

    runner.spawn = broken
    status, headers, reply = call(app, "POST", "/jobs", GOOD_CSV, {"origin": ORIGIN})
    assert status == 503 and "try again" in json.loads(reply)["error"].lower()
    assert headers["access-control-allow-origin"] == ORIGIN  # a JSON error the page can read, not a CORS failure
    assert SUBMISSIONS_KEY not in store.data and not any(k.startswith(META) for k in store.data)


def test_access_key_is_required_when_configured() -> None:
    app, runner, store, _ = api(key="s3cret", modal__access_key_secret="stance-access-key")
    assert call(app, "POST", "/jobs", GOOD_CSV)[0] == 401
    assert call(app, "POST", "/jobs", GOOD_CSV, {"x-access-key": "wrong"})[0] == 401
    job = submit(app, headers={"x-access-key": "s3cret"})
    for method, path in (("GET", f"/jobs/{job}"), ("GET", f"/jobs/{job}/labels.csv"), ("DELETE", f"/jobs/{job}")):
        assert call(app, method, path)[0] == 401
    assert call(app, "GET", f"/jobs/{job}", headers={"x-access-key": "s3cret"})[0] == 202
    assert json.loads(call(app, "GET", "/info")[2])["requires_key"] is True
    closed, *_ = api(key=None, modal__access_key_secret="stance-access-key")  # secret set but empty
    assert call(closed, "POST", "/jobs", GOOD_CSV, {"x-access-key": ""})[0] == 401


def test_job_status_lifecycle_and_downloads() -> None:
    app, runner, store, _ = api()
    job = submit(app)
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 202 and json.loads(body) == {"state": QUEUED}
    assert call(app, "GET", f"/jobs/{job}/labels.csv")[0] == 409
    store.data[job_key(PROGRESS, job)] = {"state": SCORING, "done": 1, "total": 2, "created": NOW}
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 202 and json.loads(body) == {"state": SCORING, "done": 1, "total": 2}
    result = finish(runner, store, job)
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 200 and json.loads(body) == {"state": DONE, "summary": {"n_rows": 2}}
    status, headers, body = call(app, "GET", f"/jobs/{job}/labels.csv")
    assert status == 200 and body.decode() == result["labels_csv"]
    assert headers["content-type"].startswith("text/csv") and 'filename="labels.csv"' in headers["content-disposition"]
    assert headers["cache-control"] == "no-store"
    assert call(app, "GET", f"/jobs/{job}/details.csv")[2].decode() == result["details_csv"]


def test_failed_job_reports_the_runner_error() -> None:
    app, runner, store, _ = api()
    job = submit(app)
    runner.states["fc-call1"] = CallState(CALL_FAILED, "The job failed (ValueError).")
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 200 and json.loads(body) == {"state": "failed", "error": "The job failed (ValueError)."}
    assert call(app, "GET", f"/jobs/{job}/labels.csv")[0] == 409


def test_results_expire_after_the_retention_and_are_deleted() -> None:
    clock = Clock()
    app, runner, store, _ = api(clock=clock, jobs__retention_hours=2)
    job = submit(app)
    finish(runner, store, job)
    clock.now = NOW + 2 * 3600 - 1
    assert call(app, "GET", f"/jobs/{job}/labels.csv")[0] == 200  # still inside the retention
    clock.now = NOW + 2 * 3600
    status, _, body = call(app, "GET", f"/jobs/{job}/labels.csv")
    assert status == 410 and json.loads(body)["state"] == EXPIRED
    assert not any(k.endswith(job) for k in store.data)  # meta, progress and result are gone
    assert call(app, "GET", f"/jobs/{job}")[0] == 404


def test_a_call_modal_no_longer_knows_is_expired() -> None:
    app, runner, store, _ = api()
    job = submit(app)
    runner.states["fc-call1"] = CallState(GONE)
    status, _, body = call(app, "GET", f"/jobs/{job}")
    assert status == 410 and json.loads(body)["state"] == EXPIRED
    assert job_key(META, job) not in store.data


def test_delete_cancels_a_running_job_and_removes_everything() -> None:
    app, runner, store, _ = api(limits__max_jobs_per_hour=4)
    running = submit(app)
    store.data[job_key(PROGRESS, running)] = {"state": SCORING, "done": 0, "total": 2, "created": NOW}
    status, _, body = call(app, "DELETE", f"/jobs/{running}")
    assert status == 200 and json.loads(body) == {"deleted": True}
    assert runner.cancelled == ["fc-call1"] and not any(k.endswith(running) for k in store.data)
    done = submit(app)
    finish(runner, store, done)
    assert call(app, "DELETE", f"/jobs/{done}")[0] == 200
    assert runner.cancelled == ["fc-call1"]  # a finished job is not cancelled, only deleted
    assert call(app, "GET", f"/jobs/{done}/labels.csv")[0] == 404
    assert call(app, "DELETE", f"/jobs/{done}")[0] == 404


@pytest.mark.parametrize("path", ["/jobs/fc-unknown", "/jobs/not-a-job", "/jobs/" + "a" * 42 + "%2F",
                                  "/jobs/" + "A" * 43])
def test_unknown_or_malformed_job_ids_are_404(path) -> None:
    app, *_ = api()
    assert call(app, "GET", path)[0] == 404


def test_cors_allows_only_the_configured_origin() -> None:
    app, *_ = api()
    preflight = {"origin": ORIGIN, "access-control-request-method": "POST",
                 "access-control-request-headers": "content-type,x-access-key"}
    status, headers, _ = call(app, "OPTIONS", "/jobs", headers=preflight)
    assert status == 200 and headers["access-control-allow-origin"] == ORIGIN
    status, headers, _ = call(app, "OPTIONS", "/jobs", headers={**preflight, "access-control-request-method": "DELETE"})
    assert status == 200 and "DELETE" in headers["access-control-allow-methods"]
    status, headers, _ = call(app, "OPTIONS", "/jobs", headers={**preflight, "origin": "https://evil.example"})
    assert status == 400 and "access-control-allow-origin" not in headers
    _, headers, _ = call(app, "GET", "/info", headers={"origin": ORIGIN})
    assert headers["access-control-allow-origin"] == ORIGIN
    _, headers, _ = call(app, "GET", "/info", headers={"origin": "https://evil.example"})
    assert "access-control-allow-origin" not in headers

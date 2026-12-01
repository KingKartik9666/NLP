"""deploy/web/app.js run in Node against a minimal FAKE DOM, fed replies from the REAL HTTP layer.

The replies come from stance.serve_api with the fake runner / store of tests/test_serve_api.py, so these
tests pin the contract between server and page: an upload whose ids repeat is accepted and the page shows
the server's "N ids repeat; output keeps your row order" warning (from the upload reply, and again from the
finished job's summary after a reload), and in refuse mode the page shows the refusal and the unique-id
help. Every CSV and score is SYNTHETIC. Skipped when `node` is not on PATH. No browser, no network.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("starlette")

from test_serve_api import HI_BN_REPEATED, GOOD_CSV, api, call, finish, make_settings  # noqa: E402

from stance.serve import assemble_details, job_summary, parse_upload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "deploy" / "web"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
LABELS = ["FAVOUR", "AGAINST", "NONE"]
REPEAT_HEAD = "2 ids repeat; output keeps your row order."

# A fake document just big enough for app.js: elements by id (created on first use), createElement,
# DOMContentLoaded, fetch answered from the scenario. Timers are no-ops, so polling stops after one round.
HARNESS = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");
const [appPath, scenarioPath] = process.argv.slice(2);
const sc = JSON.parse(fs.readFileSync(scenarioPath, "utf8"));
class El {
  constructor(tag) { this.tag = tag; this.hidden = false; this.textContent = ""; this.children = [];
    this.value = ""; this.disabled = false; this.listeners = {}; this.attrs = {}; this.files = []; }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  replaceChildren(...nodes) { this.children = nodes; }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  focus() {} click() {} remove() {}
}
const els = {};
const get = (id) => {
  if (!els[id]) {
    els[id] = new El("#" + id);
    els[id].hidden = sc.hidden.includes(id);
    els[id].textContent = sc.text[id] || "";
  }
  return els[id];
};
const docListeners = {};
globalThis.document = { getElementById: get, createElement: (tag) => new El(tag),
  addEventListener: (type, fn) => { docListeners[type] = fn; }, body: new El("body") };
globalThis.window = { STANCE_API_URL: "https://ws--app.modal.run" };
globalThis.history = { replaceState() {} };
globalThis.location = { hash: sc.hash || "", pathname: "/", search: "" };
globalThis.setInterval = () => 0;
globalThis.setTimeout = () => 0;
const calls = [];
globalThis.fetch = async (url, opts) => {
  const method = (opts && opts.method) || "GET";
  const path = url.slice(window.STANCE_API_URL.length);
  calls.push(method + " " + path);
  const route = path === "/info" ? sc.info : (path === "/jobs" && method === "POST") ? sc.upload : sc.status;
  return { status: route.status, ok: route.status >= 200 && route.status < 300, json: async () => route.body };
};
vm.runInThisContext(fs.readFileSync(appPath, "utf8"), { filename: "app.js" });
const flush = () => new Promise((resolve) => setImmediate(resolve));
(async () => {
  await docListeners.DOMContentLoaded();
  if (sc.submit) {
    get("file").files = [{ name: "teacher.csv", size: 100 }];
    await get("upload-form").listeners.submit({ preventDefault() {} });
  }
  for (let i = 0; i < 10; i++) { await flush(); }
  const text = (node) => node.textContent;
  process.stdout.write(JSON.stringify({
    warningsHidden: get("warnings").hidden, warnings: get("warnings").children.map(text),
    warningTags: get("warnings").children.map((n) => n.tag), idsHelp: get("ids-help").textContent,
    summary: get("summary").children.map(text), status: get("status").textContent,
    error: get("error").hidden ? "" : get("error").textContent, calls,
  }));
})().catch((err) => { console.error(err); process.exit(1); });
"""


def _hidden_ids(html: str) -> list[str]:
    """Ids of the page's elements that start hidden (the `hidden` attribute)."""
    out = []
    for tag in re.findall(r"<[a-z]+\b[^>]*>", html):
        found = re.search(r'\sid="([^"]+)"', tag)
        if found and re.search(r"\shidden(?=[\s>])", tag):
            out.append(found.group(1))
    return out


def _initial_text(html: str, element_id: str) -> str:
    """The text of one element as the page ships it (tags stripped, whitespace collapsed)."""
    inner = re.search(rf'<(\w+) id="{element_id}"[^>]*>(.*?)</\1>', html, re.S).group(2)
    return " ".join(re.sub(r"<[^>]+>", "", inner).split())


def _reply(app, method: str, path: str, body: bytes = b"") -> dict:
    status, _, raw = call(app, method, path, body, {"content-type": "text/csv"} if body else None)
    return {"status": status, "body": json.loads(raw)}


def run_page(tmp_path: Path, scenario: dict) -> dict:
    """Run deploy/web/app.js once in Node with `scenario` (info / upload / status replies, hash, submit)."""
    scenario = {"hidden": _hidden_ids(HTML), "text": {"ids-help": _initial_text(HTML, "ids-help")}, **scenario}
    (tmp_path / "harness.js").write_text(HARNESS, encoding="utf-8")
    (tmp_path / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
    proc = subprocess.run([NODE, str(tmp_path / "harness.js"), str(WEB / "app.js"), str(tmp_path / "scenario.json")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _synthetic_summary(body: bytes) -> dict:
    """The finished-job summary the GPU worker would build for `body` (SYNTHETIC predictions)."""
    settings = make_settings()
    parsed = parse_upload(body, settings)
    frame = parsed.frame
    scored = pd.DataFrame({"id": frame["id"], "lang": frame["lang"], "pred": ["FAVOUR", "AGAINST", "NONE", "NONE"],
                           "p_FAVOUR": 0.5, "p_AGAINST": 0.3, "p_NONE": 0.2, "label_mass": 0.99, "truncated": False})
    details = assemble_details(frame, scored, LABELS, settings.input.empty_text_label)
    return job_summary(details, parsed.info, run_id="run-x", seconds=1.0, prompt_tokens=10, oom_batch_sizes=[])


needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def test_page_ships_the_warn_mode_help_and_a_hidden_warning_box() -> None:
    assert "warnings" in _hidden_ids(HTML) and 'id="warnings" class="warning" aria-live="polite"' in HTML
    assert _initial_text(HTML, "ids-help").startswith("Ids may repeat")  # deploy/config.yaml default: warn
    assert make_settings().input.on_duplicate_ids == "warn"


@needs_node
def test_upload_with_repeated_ids_is_accepted_and_the_page_shows_the_server_warning(tmp_path: Path) -> None:
    app, runner, *_ = api()
    upload = _reply(app, "POST", "/jobs", HI_BN_REPEATED)
    assert upload["status"] == 202  # the real API accepts the teacher-like file
    job_id = upload["body"]["job_id"]
    page = run_page(tmp_path, {"info": _reply(app, "GET", "/info"), "upload": upload,
                               "status": _reply(app, "GET", f"/jobs/{job_id}"), "submit": True})
    assert page["error"] == "" and page["calls"] == ["GET /info", "POST /jobs", f"GET /jobs/{job_id}"]
    # the first poll ("queued") replaces the status line; the warning has its own box, so it stays
    assert page["status"].startswith("Waiting for the GPU.")
    assert page["warningsHidden"] is False and page["warnings"] == upload["body"]["warnings"]
    assert page["warnings"][0].startswith(REPEAT_HEAD) and page["warningTags"] == ["p"]
    assert page["idsHelp"].startswith("Ids may repeat")  # warn mode keeps the page's own help


@needs_node
def test_after_a_reload_the_finished_job_shows_the_warning_and_the_repeat_count(tmp_path: Path) -> None:
    app, runner, store, _ = api()
    job_id = _reply(app, "POST", "/jobs", HI_BN_REPEATED)["body"]["job_id"]
    summary = _synthetic_summary(HI_BN_REPEATED)
    finish(runner, store, job_id, summary=summary)
    status = _reply(app, "GET", f"/jobs/{job_id}")
    assert status["status"] == 200 and status["body"]["state"] == "done"
    page = run_page(tmp_path, {"info": _reply(app, "GET", "/info"), "upload": {"status": 500, "body": {}},
                               "status": status, "hash": f"#job={job_id}"})
    assert page["calls"] == ["GET /info", f"GET /jobs/{job_id}"]  # no new upload
    assert page["warnings"] == summary["warnings"] and page["warnings"][0].startswith(REPEAT_HEAD)
    assert page["warningsHidden"] is False
    pairs = dict(zip(page["summary"][::2], page["summary"][1::2]))
    assert pairs["Ids that repeat (output keeps your row order)"] == "2" and pairs["Rows"] == "4"


@needs_node
def test_unique_ids_show_no_warning(tmp_path: Path) -> None:
    app, *_ = api()
    upload = _reply(app, "POST", "/jobs", GOOD_CSV)
    assert upload["body"]["warnings"] == []
    page = run_page(tmp_path, {"info": _reply(app, "GET", "/info"), "upload": upload,
                               "status": _reply(app, "GET", f"/jobs/{upload['body']['job_id']}"), "submit": True})
    assert page["warningsHidden"] is True and page["warnings"] == [] and page["error"] == ""


@needs_node
def test_refuse_mode_shows_the_refusal_and_the_unique_id_help(tmp_path: Path) -> None:
    app, runner, *_ = api(input__on_duplicate_ids="refuse")
    upload = _reply(app, "POST", "/jobs", HI_BN_REPEATED)
    assert upload["status"] == 400 and runner.spawned == []
    page = run_page(tmp_path, {"info": _reply(app, "GET", "/info"), "upload": upload,
                               "status": {"status": 500, "body": {}}, "submit": True})
    assert page["calls"] == ["GET /info", "POST /jobs"]  # no job to poll
    assert page["error"] == upload["body"]["error"] and "duplicate ids" in page["error"]
    assert page["idsHelp"].startswith("Ids must be unique in the file.") and "hi_1" in page["idsHelp"]
    assert page["warningsHidden"] is True


def test_warning_colours_exist_in_every_theme() -> None:
    css = (WEB / "style.css").read_text(encoding="utf-8")
    assert css.count("--warn:") == 3 and css.count("--warn-bg:") == 3  # light, auto dark, forced dark
    rule = re.search(r"\.warning\s*\{([^}]*)\}", css).group(1)
    assert "color: var(--warn)" in rule and "background: var(--warn-bg)" in rule


def test_readme_tells_the_teacher_that_repeated_ids_are_accepted() -> None:
    text = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    assert "on_duplicate_ids" in text and "N ids repeat; output keeps your row order" in text
    assert "ids must be unique in one file" not in text.lower()  # the old refusal advice is gone
    assert "--profile app" in text  # how to check a downloaded labels file (by row order when ids repeat)

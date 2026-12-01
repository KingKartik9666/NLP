"""The page's "Try one sentence" card: deploy/web/index.html, style.css and the app.js check flow.

Static checks (the card above the upload, labels, live regions, defaults equal deploy/config.yaml, no HTML
sinks, WCAG contrast of every colour pair the card uses, computed from style.css in all three theme blocks,
phone width), then app.js run in Node against a minimal FAKE DOM, fed replies from the REAL HTTP layer
(stance.serve_api with the fake runner / store of tests/test_serve_api.py), as tests/test_deploy_web.py does
for uploads. Every sentence and score is SYNTHETIC. The Node tests are skipped when `node` is not on PATH.
No browser, no network.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("starlette")

from test_serve_api import NOW, Clock, api, call, make_settings  # noqa: E402
from test_serve_demo import BN, EMPTY_AFTER_CLEANING, HI, finish_check  # noqa: E402

from stance.config import load_config  # noqa: E402
from stance.serve import DEMO_SUBMISSIONS_KEY  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "deploy" / "web"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
JS = (WEB / "app.js").read_text(encoding="utf-8")
CSS = (WEB / "style.css").read_text(encoding="utf-8")
NODE = shutil.which("node")
SETTINGS = make_settings()
LABELS = list(load_config(ROOT / "configs" / "default.yaml").labels)
MEANINGS = {"FAVOUR": "Agrees that climate change is a serious concern.",
            "AGAINST": "Disagrees with the claim or dismisses the concern.",
            "NONE": "Unrelated to the claim, or neutral about it."}

needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def _element(element_id: str) -> str:
    """The opening tag of the element with this id."""
    return re.search(rf'<[a-z]+\b[^>]*\sid="{element_id}"[^>]*>', HTML).group(0)


def _inner_text(element_id: str) -> str:
    inner = re.search(rf'<(\w+) id="{element_id}"[^>]*>(.*?)</\1>', HTML, re.S).group(2)
    return " ".join(re.sub(r"<[^>]+>", "", inner).split())


# ---- the page --------------------------------------------------------------------------------------

def test_the_check_card_is_separate_and_above_the_upload() -> None:
    card = re.search(r'<section[^>]*id="demo-card"[^>]*>(.*?)</section>', HTML, re.S)
    assert card and HTML.index('id="demo-card"') < HTML.index('id="upload-form"') < HTML.index('id="status-card"')
    assert 'class="card demo"' in card.group(0) and 'aria-labelledby="demo-title"' in card.group(0)
    body = card.group(1)
    assert '<h2 id="demo-title">Try one sentence</h2>' in body
    assert '<label for="demo-text">' in body and 'aria-describedby="demo-help"' in _element("demo-text")
    assert re.search(r'<button type="submit" id="demo-submit">Check</button>', body)
    assert "Ctrl+Enter" in _inner_text("demo-help")
    assert 'role="status" aria-live="polite"' in _element("demo-status")
    assert 'aria-live="polite"' in _element("demo-result") and 'aria-atomic="true"' in _element("demo-result")
    assert 'role="alert"' in _element("demo-error") and " hidden" in _element("demo-error")
    for element_id in ("demo-status", "demo-result", "demo-error", "demo-elapsed"):
        assert element_id in body  # every part of the check lives in its own card


def test_the_page_explains_each_label_as_the_result_does() -> None:
    """The header's legend and the result's meaning are one text: they must not drift apart."""
    legend = re.search(r'<dl class="legend"[^>]*>(.*?)</dl>', HTML, re.S).group(1)
    assert dict(re.findall(r"<dt>(\w+)</dt><dd>([^<]+)</dd>", legend)) == MEANINGS


def test_the_empty_result_frame_is_decorative_and_a_check_replaces_it() -> None:
    frame = re.search(r'<div id="demo-result"[^>]*>(.*?)</div>', HTML, re.S).group(1)
    assert '<ul class="bars" aria-hidden="true">' in frame  # placeholder bars are not read out as data
    assert "%" not in frame  # no made-up probabilities: dashes until a check answers
    check = JS.split("async function checkSentence", 1)[1].split("setDemoBusy(true)", 1)[0]
    assert 'el("demo-result").replaceChildren();' in check  # the frame goes as soon as a check starts


def test_every_input_and_textarea_has_a_label() -> None:
    controls = re.findall(r'<(?:input|textarea|select) id="([^"]+)"', HTML)
    assert "demo-text" in controls and "file" in controls
    assert all(f'<label for="{c}">' in HTML for c in controls)


def test_page_defaults_equal_the_config() -> None:
    d = SETTINGS.demo
    assert f'maxlength="{d.max_chars}"' in _element("demo-text")
    assert _inner_text("demo-max") == f"{d.max_chars:,}"
    assert _inner_text("demo-retention") == f"{d.retention_hours:g} hour" + ("" if d.retention_hours == 1 else "s")
    assert re.search(rf"const DEMO_DEFAULT_MAX_CHARS = {d.max_chars};", JS)
    assert re.search(rf"const DEMO_DEFAULT_POLL_S = {d.poll_interval_s:g};", JS)


def test_app_js_has_no_html_sinks_and_explains_every_label() -> None:
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment",
                 "DOMParser", "eval(", "new Function", 'setAttribute("style"', "setAttribute('style'"):
        assert sink not in JS, sink
    meanings = dict(re.findall(r'\["(\w+)", "([^"]+)"\]', JS.split("const LABEL_MEANINGS", 1)[1].split(");", 1)[0]))
    assert meanings == MEANINGS and sorted(meanings) == sorted(LABELS)  # one plain meaning per label of the run


def test_the_waiting_text_warns_about_the_cold_start() -> None:
    wait = re.search(r'const DEMO_WAIT = ("[^;]*);', JS, re.S).group(1)
    assert "1–3 minutes" in wait and "GPU" in wait


# ---- colours: WCAG 2.x contrast computed from style.css -------------------------------------------

THEMES = {
    "light": r"(?m)^:root\s*\{([^}]*)\}",
    "dark (system setting)": r':root:not\(\[data-theme="light"\]\)\s*\{([^}]*)\}',
    "dark (forced)": r':root\[data-theme="dark"\]\s*\{([^}]*)\}',
}
# (foreground, background, where): text must reach 4.5:1 (WCAG 1.4.3)
TEXT_PAIRS = [
    ("--text", "--demo-bg", "card text: heading, label, status, label names and percentages"),
    ("--muted", "--demo-bg", "help text in the card"),
    ("--accent-text", "--accent", "Check button and the label pill"),
    ("--accent-text", "--accent-hover", "Check button on hover"),
    ("--text", "--bg", "typed text in the textarea"),
    ("--muted", "--bg", "textarea placeholder"),
    ("--error", "--error-bg", "error message in the card"),
    # the rest of the page (the redesign): the upload and progress cards, the result panel, notices, Delete
    ("--text", "--surface", "text on the claim, upload and progress cards"),
    ("--muted", "--surface", "help text on those cards"),
    ("--text", "--raised", "result panel text and code chips"),
    ("--muted", "--raised", "help text in the result panel"),
    ("--warn", "--warn-bg", "the repeated-id warning"),
    ("--error", "--surface", "the Delete button's text"),
]
# user-interface parts and graphics must reach 3:1 (WCAG 1.4.11)
NON_TEXT_PAIRS = [
    ("--field-border", "--demo-bg", "textarea border against the card"),
    ("--field-border", "--bg", "textarea border against its own background"),
    ("--focus", "--demo-bg", "focus outline in the card"),
    ("--accent", "--demo-bg", "Check button against the card"),
    ("--accent", "--track", "the top label's bar against its track"),
    ("--bar", "--track", "the other bars against their track"),
    ("--accent", "--demo-bg", "the top label's bar against the card"),
    ("--bar", "--demo-bg", "the other bars against the card"),
    ("--accent", "--raised", "the top label's chip and bar against the result panel"),
    ("--bar", "--raised", "the other bars against the result panel"),
    ("--accent", "--surface", "Label the comments and Download buttons against their card"),
    ("--field-border", "--surface", "file field and secondary button borders against their card"),
    ("--focus", "--surface", "focus outline on the other cards"),
]


def _tokens(theme: str) -> dict[str, str]:
    block = re.search(THEMES[theme], CSS).group(1)
    return dict(re.findall(r"(--[a-z-]+):\s*(#[0-9a-fA-F]{6})\s*;", block))


def _luminance(hex_colour: str) -> float:
    def channel(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    """WCAG 2.x contrast ratio of two sRGB colours (#rrggbb)."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_the_contrast_formula() -> None:
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#777777", "#777777") == pytest.approx(1.0)
    assert contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.01)  # the well-known AA grey


def test_every_card_colour_is_defined_in_every_theme() -> None:
    names = {name for pairs in (TEXT_PAIRS, NON_TEXT_PAIRS) for pair in pairs for name in pair[:2]}
    for theme in THEMES:
        missing = names - set(_tokens(theme))
        assert not missing, (theme, missing)


@pytest.mark.parametrize("theme", list(THEMES))
def test_card_colours_meet_wcag_contrast(theme) -> None:
    t = _tokens(theme)
    low = [f"{fg} {t[fg]} on {bg} {t[bg]} ({where}): {contrast(t[fg], t[bg]):.2f}" for fg, bg, where in TEXT_PAIRS
           if contrast(t[fg], t[bg]) < 4.5]
    low += [f"{fg} {t[fg]} vs {bg} {t[bg]} ({where}): {contrast(t[fg], t[bg]):.2f}" for fg, bg, where in NON_TEXT_PAIRS
            if contrast(t[fg], t[bg]) < 3.0]
    assert not low, low


def _rule(selector: str) -> str:
    return re.search(rf"(?m)^{re.escape(selector)}\s*\{{([^}}]*)\}}", CSS).group(1)


def test_the_card_rules_use_the_checked_colours() -> None:
    """The contrast test checks tokens; these are the rules that paint with them."""
    assert "background: var(--demo-bg)" in _rule(".card.demo")
    assert "border: 1px solid var(--field-border)" in _rule("textarea")
    assert "color: var(--text)" in _rule("textarea") and "background: var(--bg)" in _rule("textarea")
    assert "color: var(--muted)" in _rule("textarea::placeholder")
    label = _rule(".demo-label")
    assert "color: var(--accent-text)" in label and "background: var(--accent)" in label
    assert "background: var(--track)" in _rule(".bar-track") and "background: var(--bar)" in _rule(".bar-fill")
    assert "background: var(--accent)" in _rule(".bar.top .bar-fill")
    # the busy Check button uses aria-disabled (keeps focus) and must look as unavailable as a disabled one
    dimmed = re.search(r'(?m)^button:disabled[^{]*button\[aria-disabled="true"\][^{]*\{([^}]*)\}', CSS)
    assert dimmed and "opacity: 0.55" in dimmed.group(1) and "cursor: not-allowed" in dimmed.group(1)


def test_bars_fit_a_360_px_phone() -> None:
    """At 360 px: 16 px page gutters, 1.25rem card padding, 1 px borders, the result panel's padding; the label
    and percentage columns plus the gaps must leave the bar at least 100 px."""
    media = re.search(r"@media \(max-width: (\d+)px\)\s*\{\s*\.bar\s*\{([^}]*)\}", CSS)
    assert media and int(media.group(1)) >= 360
    cols = re.search(r"grid-template-columns:\s*([\d.]+)rem minmax\(0, 1fr\) ([\d.]+)rem", media.group(2))
    gap = float(re.search(r"gap:\s*([\d.]+)rem", media.group(2)).group(1))
    fixed_px = (float(cols.group(1)) + float(cols.group(2)) + 2 * gap) * 16
    assert re.search(r"padding: 2rem 16px 3rem", _rule("main")) and "padding: 1.25rem" in _rule(".card")
    panel_px = float(re.search(r"padding:\s*([\d.]+)rem", _rule(".demo-result")).group(1)) * 16
    available_px = 360 - 2 * 16 - 2 * 1.25 * 16 - 2 * 1 - 2 * panel_px
    assert available_px - fixed_px >= 100
    assert "width: 100%" in _rule("textarea") and re.search(r"\*\s*\{\s*box-sizing: border-box;", CSS)


def test_on_a_phone_the_steps_drop_their_indent() -> None:
    """With the 2.75rem step indent, a 360 px phone left about 90 px of the file field for the chosen file's name."""
    phone = re.search(r"@media \(max-width: 639\.98px\)\s*\{(.*?)\n\}", CSS, re.S).group(1)
    li = re.search(r"\.steps > li\s*\{([^}]*)\}", phone).group(1)
    assert "padding: 0" in li and "grid-template-columns: auto minmax(0, 1fr)" in li


def test_the_delete_button_is_quiet_and_uses_the_checked_colours() -> None:
    """Delete is rare and cannot be undone: red text on the card (no fill, no border; the --error on --surface pair
    above), --error-bg behind it on hover, and the full button height as its touch target."""
    quiet = _rule("button.danger")
    assert "color: var(--error)" in quiet and "background: transparent" in quiet
    assert "border-color: transparent" in quiet and "min-height" not in quiet
    assert "min-height: var(--control-height)" in _rule("button")
    hover = _rule("button.danger:hover")
    assert "color: var(--error)" in hover and "background: var(--error-bg)" in hover
    assert 'id="delete" class="secondary danger"' in HTML


def test_reduced_motion_also_stops_pseudo_element_motion() -> None:
    """`*` does not match ::before or ::after, and the check's spinner and the disclosure chevron are ::before."""
    block = re.search(r"@media \(prefers-reduced-motion: reduce\)\s*\{(.*?)\n\}", CSS, re.S).group(1)
    block = re.sub(r"/\*.*?\*/", "", block, flags=re.S)
    stop = re.search(r"([^{}]*)\{\s*transition: none !important; animation: none !important;\s*\}", block)
    assert stop and {s.strip() for s in stop.group(1).split(",")} >= {"*", "*::before", "*::after"}


# ---- app.js in Node: the check flow ----------------------------------------------------------------

# A fake document just big enough for app.js. Timers are queued and run in rounds by the harness, so the
# poll loop runs as in a browser; fetch is answered from the scenario (replies of the real API).
HARNESS = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");
const [appPath, scenarioPath] = process.argv.slice(2);
const sc = JSON.parse(fs.readFileSync(scenarioPath, "utf8"));
const focused = [];
class El {
  constructor(tag) { this.tag = tag; this.hidden = false; this.textContent = ""; this.children = []; this.value = "";
    this.disabled = false; this.listeners = {}; this.attrs = {}; this.files = []; this.style = {}; this.className = ""; }
  addEventListener(type, fn) { this.listeners[type] = fn; }
  replaceChildren(...nodes) { this.children = nodes; }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  focus() { focused.push(this.tag); } click() {} remove() {}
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
globalThis.location = { hash: "", pathname: "/", search: "" };
let timers = [];
let nextTimer = 1;
const delays = [];
globalThis.setTimeout = (fn, ms) => { const id = nextTimer++; timers.push({ id, fn, ms }); return id; };
globalThis.clearTimeout = (id) => { timers = timers.filter((t) => t.id !== id); };
globalThis.setInterval = () => 0;
const calls = [];
const posted = [];
let failGets = sc.failGets || 0;
globalThis.fetch = async (url, opts) => {
  const method = (opts && opts.method) || "GET";
  const path = url.slice(window.STANCE_API_URL.length);
  calls.push(method + " " + path);
  if (method === "POST") { posted.push({ path, body: opts.body, headers: opts.headers || {} }); }
  if (method === "POST" && sc.postDown) { throw new TypeError("Failed to fetch"); }
  if (method === "GET" && path.startsWith("/jobs/") && failGets > 0) { failGets -= 1; throw new TypeError("Failed to fetch"); }
  let route;
  if (path === "/info") { route = sc.info; }
  else if (method === "POST" && path === "/demo") { route = sc.demo; }
  else { route = sc.status.length > 1 ? sc.status.shift() : sc.status[0]; }
  // route.unreadable: the body cannot be read (connection lost mid-body), so json() rejects as in a browser
  const json = route.unreadable ? async () => { throw new TypeError("network error"); } : async () => route.body;
  return { status: route.status, ok: route.status >= 200 && route.status < 300, json };
};
vm.runInThisContext(fs.readFileSync(appPath, "utf8"), { filename: "app.js" });
const flush = async () => { for (let i = 0; i < 10; i++) { await new Promise((r) => setImmediate(r)); } };
const dump = (n) => typeof n === "string" ? n : { tag: n.tag, cls: n.className, text: n.textContent,
  width: n.style.width || "", attrs: n.attrs, children: n.children.map(dump) };
const flat = (n) => typeof n === "string" ? n : n.textContent + n.children.map(flat).join("");
(async () => {
  await docListeners.DOMContentLoaded();
  get("key").value = sc.key || "";
  const box = get("demo-text");
  box.value = sc.sentence;
  box.listeners.input();
  const count = get("demo-count").textContent;
  const key = { key: "Enter", ctrlKey: false, metaKey: false, isComposing: false, prevented: false,
                preventDefault() { this.prevented = true; } };
  if (sc.action === "submit") { await get("demo-form").listeners.submit({ preventDefault() {} }); }
  else if (sc.action === "ctrl+enter") { key.ctrlKey = true; box.listeners.keydown(key); }
  else if (sc.action === "cmd+enter") { key.metaKey = true; box.listeners.keydown(key); }
  else if (sc.action === "enter") { box.listeners.keydown(key); }
  else if (sc.action === "composing ctrl+enter") { key.ctrlKey = true; key.isComposing = true; box.listeners.keydown(key); }
  else if (sc.action === "check twice") {
    // one check runs to its end, then the person presses Check again
    await get("demo-form").listeners.submit({ preventDefault() {} });
    await flush();
    await get("demo-form").listeners.submit({ preventDefault() {} });
  }
  else if (sc.action === "check again while busy") {
    // a second click while the first POST is still in flight, then Ctrl+Enter while the first check is polled
    const first = get("demo-form").listeners.submit({ preventDefault() {} });
    await get("demo-form").listeners.submit({ preventDefault() {} });
    await first;
    await flush();
    key.ctrlKey = true;
    box.listeners.keydown(key);
  }
  await flush();
  for (let round = 0; round < (sc.rounds === undefined ? 10 : sc.rounds) && timers.length; round++) {
    const due = timers;
    timers = [];
    for (const t of due) { delays.push(t.ms); await t.fn(); }
    await flush();
  }
  const err = get("demo-error");
  process.stdout.write(JSON.stringify({
    calls, posted, delays, count, keyPrevented: key.prevented, focused,
    status: get("demo-status").textContent, error: err.hidden ? "" : err.textContent, errorHidden: err.hidden,
    result: get("demo-result").children.map(dump), resultText: get("demo-result").children.map(flat).join(" | "),
    busy: get("demo-card").attrs["aria-busy"], submitDisabled: get("demo-submit").disabled,
    submitAriaDisabled: get("demo-submit").attrs["aria-disabled"] || "",
    maxlength: get("demo-text").attrs.maxlength, demoMax: get("demo-max").textContent,
    retention: get("demo-retention").textContent, elapsed: get("demo-elapsed").textContent,
    fileCardHidden: get("status-card").hidden, fileStatus: get("status").textContent,
    uploadDisabled: get("submit").disabled, pendingTimers: timers.length,
  }));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _hidden_ids() -> list[str]:
    out = []
    for tag in re.findall(r"<[a-z]+\b[^>]*>", HTML):
        found = re.search(r'\sid="([^"]+)"', tag)
        if found and re.search(r"\shidden(?=[\s>])", tag):
            out.append(found.group(1))
    return out


def run_page(tmp_path: Path, scenario: dict) -> dict:
    """Run deploy/web/app.js in Node with `scenario` (info / demo / status replies, sentence, action)."""
    texts = {i: _inner_text(i) for i in ("demo-max", "demo-retention", "demo-count")}
    scenario = {"hidden": _hidden_ids(), "text": texts, "action": "submit", **scenario}
    (tmp_path / "harness.js").write_text(HARNESS, encoding="utf-8")
    (tmp_path / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")
    proc = subprocess.run([NODE, str(tmp_path / "harness.js"), str(WEB / "app.js"), str(tmp_path / "scenario.json")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _reply(app, method: str, path: str, body: bytes = b"", ctype: str | None = None) -> dict:
    status, _, raw = call(app, method, path, body, {"content-type": ctype} if ctype else None)
    return {"status": status, "body": json.loads(raw)}


def _post_check(app, text: str) -> dict:
    return _reply(app, "POST", "/demo", json.dumps({"text": text}).encode("utf-8"), "application/json")


def _finished_check(text: str, pred: str = "AGAINST", probs: tuple = (0.25, 0.5, 0.25), **api_changes) -> dict:
    """info, the POST /demo reply, then a queued and a done status: all from the real API (SYNTHETIC scores)."""
    app, runner, store, _ = api(**api_changes)
    info, posted = _reply(app, "GET", "/info"), _post_check(app, text)  # sent as typed, like the page
    job = posted["body"]["job_id"]
    queued = _reply(app, "GET", f"/jobs/{job}")
    finish_check(runner, store, job, text, pred, probs)
    done = _reply(app, "GET", f"/jobs/{job}")
    assert posted["status"] == 202 and queued["status"] == 202 and done["status"] == 200
    return {"info": info, "demo": posted, "status": [queued, done], "job": job}


def _bars(result: list) -> list[dict]:
    (bars,) = [n for n in result if isinstance(n, dict) and n["tag"] == "ul"]
    return [{"name": li["children"][0]["text"], "pct": li["children"][2]["text"],
             "width": li["children"][1]["children"][0]["width"], "top": li["cls"] == "bar top",
             "track_hidden": li["children"][1]["attrs"].get("aria-hidden") == "true"} for li in bars["children"]]


@needs_node
def test_a_check_shows_the_label_its_meaning_the_language_and_three_bars(tmp_path: Path) -> None:
    flow = _finished_check(BN, "AGAINST", (0.25, 0.5, 0.25))
    page = run_page(tmp_path, {**flow, "sentence": f"  {BN}  "})
    job = flow["job"]
    assert page["calls"] == ["GET /info", "POST /demo", f"GET /jobs/{job}", f"GET /jobs/{job}"]
    (sent,) = page["posted"]
    # sent as typed: the server's clean_text strips it, exactly as it treats a file cell
    assert json.loads(sent["body"]) == {"text": f"  {BN}  "} and sent["headers"] == {"Content-Type": "application/json"}
    poll_ms = SETTINGS.demo.poll_interval_s * 1000
    assert page["delays"] == [poll_ms, poll_ms] and page["pendingTimers"] == 0  # polling stopped when done
    assert page["status"] == "Done." and page["error"] == "" and page["busy"] == "false"
    assert page["submitDisabled"] is False and page["submitAriaDisabled"] == "false" and page["elapsed"] == ""
    assert page["focused"] == []  # a check never moves keyboard focus; the live regions announce the result
    heading, verdict, lang, bars = page["result"]
    assert heading["tag"] == "h3" and heading["text"] == "Result"
    pill, _, meaning = verdict["children"]
    assert pill["cls"] == "demo-label" and pill["text"] == "AGAINST" and meaning["text"] == MEANINGS["AGAINST"]
    assert lang["text"] == "Detected language: Bengali (Bengali script)."
    assert bars["attrs"]["aria-label"] == "Probability of each label"
    assert _bars(page["result"]) == [
        {"name": "FAVOUR", "pct": "25.0%", "width": "25.0%", "top": False, "track_hidden": True},
        {"name": "AGAINST", "pct": "50.0%", "width": "50.0%", "top": True, "track_hidden": True},
        {"name": "NONE", "pct": "25.0%", "width": "25.0%", "top": False, "track_hidden": True}]
    # the upload flow is untouched by a check
    assert page["fileCardHidden"] is True and page["fileStatus"] == "" and page["uploadDisabled"] is False


@needs_node
def test_a_garbled_sentence_is_sent_as_typed(tmp_path: Path) -> None:
    """The page never trims what it sends: a trailing NBSP can be the last byte of a garbled character, which
    the server's clean_text repairs only when it sees the raw text (as for a file cell)."""
    typed = ("x " + "ठ").encode("utf-8").decode("latin-1") + "\n"  # SYNTHETIC mojibake ending in U+00A0, then Enter
    page = run_page(tmp_path, {**_finished_check(typed), "sentence": typed})
    (sent,) = page["posted"]
    assert json.loads(sent["body"]) == {"text": typed} and page["status"] == "Done."
    assert page["count"] == str(len(typed))  # the counter shows what was typed


@pytest.mark.parametrize("text,lang_name", [(HI, "Hindi (Devanagari script)"),
                                            ("climate change is real", "not detected")])
@needs_node
def test_the_detected_language_is_named(tmp_path: Path, text: str, lang_name: str) -> None:
    page = run_page(tmp_path, {**_finished_check(text, "FAVOUR", (0.75, 0.125, 0.125)), "sentence": text})
    assert page["result"][2]["text"].startswith(f"Detected language: {lang_name}")
    assert page["result"][1]["children"][2]["text"] == MEANINGS["FAVOUR"]


@needs_node
def test_while_waiting_the_status_says_the_first_check_can_take_minutes(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "status": flow["status"][:1], "sentence": HI, "rounds": 1})
    assert "1–3 minutes" in page["status"] and "GPU" in page["status"]
    assert page["busy"] == "true" and page["submitAriaDisabled"] == "true" and page["result"] == []
    # aria-disabled, never disabled: a disabled button can drop keyboard focus to the page body while it waits
    assert page["submitDisabled"] is False
    assert page["pendingTimers"] == 1  # still polling


@needs_node
def test_a_second_check_while_one_runs_sends_nothing(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "sentence": HI, "action": "check again while busy"})
    job = flow["job"]
    assert page["calls"] == ["GET /info", "POST /demo", f"GET /jobs/{job}", f"GET /jobs/{job}"]
    assert page["keyPrevented"] is True  # Ctrl+Enter while busy types no line break and starts nothing
    assert page["status"] == "Done." and page["submitAriaDisabled"] == "false" and page["pendingTimers"] == 0


@pytest.mark.parametrize("action,sent", [("ctrl+enter", True), ("cmd+enter", True), ("enter", False),
                                         ("composing ctrl+enter", False)])
@needs_node
def test_ctrl_enter_checks_and_plain_enter_types_a_line_break(tmp_path: Path, action: str, sent: bool) -> None:
    page = run_page(tmp_path, {**_finished_check(HI), "sentence": HI, "action": action})
    assert ("POST /demo" in page["calls"]) is sent and page["keyPrevented"] is sent
    assert (page["status"] == "Done.") is sent


@needs_node
def test_the_limits_come_from_info_and_refusals_on_the_page_send_nothing(tmp_path: Path) -> None:
    flow = _finished_check("warming is real", demo__max_chars=20, demo__retention_hours=0.5)
    too_long = "\U0001F30D" * 21  # 21 characters (42 UTF-16 units): counted like the server counts them
    page = run_page(tmp_path, {**flow, "sentence": too_long})
    assert page["maxlength"] == "20" and page["demoMax"] == "20" and page["retention"] == "0.5 hours"
    assert page["count"] == "21" and page["calls"] == ["GET /info"]
    assert page["error"] == "The sentence has 21 characters; the limit is 20." and page["focused"] == ["#demo-text"]
    page = run_page(tmp_path, {**flow, "sentence": " \n "})
    assert page["error"] == "Type a sentence first." and page["calls"] == ["GET /info"]


@needs_node
def test_the_page_defaults_hold_until_info_answers(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "info": {"status": 503, "body": {}}, "sentence": HI})
    d = SETTINGS.demo
    assert page["maxlength"] == str(d.max_chars) and page["demoMax"] == f"{d.max_chars:,}"
    assert page["delays"][0] == 1000 * d.poll_interval_s and page["status"] == "Done."


@needs_node
def test_a_full_check_quota_is_shown_and_nothing_is_polled(tmp_path: Path) -> None:
    app, runner, store, _ = api()
    store.data[DEMO_SUBMISSIONS_KEY] = [NOW - 60.0] * SETTINGS.demo.max_per_hour
    refused = _post_check(app, HI)
    assert refused["status"] == 429
    page = run_page(tmp_path, {"info": _reply(app, "GET", "/info"), "demo": refused, "status": [refused],
                               "sentence": HI})
    assert page["calls"] == ["GET /info", "POST /demo"] and page["error"] == refused["body"]["error"]
    assert "sentence checks in the last hour" in page["error"] and page["busy"] == "false"
    assert page["submitAriaDisabled"] == "false" and page["result"] == []


@needs_node
def test_the_access_key_is_asked_for_and_sent(tmp_path: Path) -> None:
    app, runner, store, _ = api(key="s3cret", modal__access_key_secret="stance-access-key")
    info = _reply(app, "GET", "/info")
    page = run_page(tmp_path, {"info": info, "demo": {"status": 500, "body": {}}, "status": [{"status": 500, "body": {}}],
                               "sentence": HI})
    assert page["calls"] == ["GET /info"] and "Enter the access key first" in page["error"]
    assert page["focused"] == ["#key"]
    page = run_page(tmp_path, {"info": info, "demo": {"status": 401, "body": {"error": "x"}},
                               "status": [{"status": 500, "body": {}}], "sentence": HI, "key": "s3cret"})
    assert page["posted"][0]["headers"] == {"Content-Type": "application/json", "X-Access-Key": "s3cret"}


@needs_node
def test_a_text_that_is_empty_after_cleaning_says_so_without_bars(tmp_path: Path) -> None:
    page = run_page(tmp_path, {**_finished_check(EMPTY_AFTER_CLEANING), "sentence": EMPTY_AFTER_CLEANING})
    assert page["status"] == "Done." and page["result"][1]["children"][0]["text"] == "NONE"
    assert "Nothing was left of the text after cleaning" in page["resultText"]
    assert not any(isinstance(n, dict) and n["tag"] == "ul" for n in page["result"])


@needs_node
def test_an_expired_check_shows_the_servers_message(tmp_path: Path) -> None:
    clock = Clock()
    app, runner, store, _ = api(clock=clock)
    info, posted = _reply(app, "GET", "/info"), _post_check(app, HI)
    clock.now = NOW + SETTINGS.demo.retention_hours * 3600
    gone = _reply(app, "GET", f"/jobs/{posted['body']['job_id']}")
    assert gone["status"] == 410
    page = run_page(tmp_path, {"info": info, "demo": posted, "status": [gone], "sentence": HI})
    assert page["error"] == gone["body"]["error"] and "Check the sentence again." in page["error"]
    assert page["busy"] == "false" and page["status"] == "" and page["pendingTimers"] == 0


@needs_node
def test_network_failures_back_off_then_give_up(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "sentence": HI, "failGets": 5})
    base = SETTINGS.demo.poll_interval_s * 1000
    assert page["delays"] == [base, 2 * base, 4 * base, 8 * base, 16 * base]
    assert page["error"].startswith("Lost contact with the server.") and page["busy"] == "false"
    page = run_page(tmp_path, {**flow, "sentence": HI, "postDown": True})
    assert page["error"].startswith("Could not reach the model server.") and page["submitAriaDisabled"] == "false"


def _unreadable(reply: dict) -> dict:
    """The same reply, but its body cannot be read (json() rejects, e.g. the connection dropped mid-body)."""
    return {**reply, "unreadable": True}


@needs_node
def test_an_unreadable_status_body_is_retried_then_given_up(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "status": [_unreadable(flow["status"][1])], "sentence": HI})
    base = SETTINGS.demo.poll_interval_s * 1000
    assert page["delays"] == [base, 2 * base, 4 * base, 8 * base, 16 * base]  # like a failed fetch
    assert page["error"].startswith("Lost contact with the server.") and page["busy"] == "false"
    assert page["submitAriaDisabled"] == "false" and page["pendingTimers"] == 0 and page["result"] == []


@needs_node
def test_one_unreadable_poll_then_a_good_one_finishes(tmp_path: Path) -> None:
    flow = _finished_check(BN)
    queued, done = flow["status"]
    page = run_page(tmp_path, {**flow, "status": [_unreadable(queued), done], "sentence": BN})
    base = SETTINGS.demo.poll_interval_s * 1000
    assert page["delays"] == [base, 2 * base] and page["status"] == "Done." and page["error"] == ""
    assert page["busy"] == "false" and page["pendingTimers"] == 0 and page["result"][0]["text"] == "Result"


@needs_node
def test_an_unreadable_check_reply_ends_the_check_and_allows_another(tmp_path: Path) -> None:
    flow = _finished_check(HI)
    page = run_page(tmp_path, {**flow, "demo": _unreadable(flow["demo"]), "sentence": HI})
    assert page["calls"] == ["GET /info", "POST /demo"] and page["pendingTimers"] == 0
    assert page["error"].startswith("The server sent a reply that could not be read.") and page["status"] == ""
    assert page["busy"] == "false" and page["submitAriaDisabled"] == "false"
    page = run_page(tmp_path, {**flow, "demo": _unreadable(flow["demo"]), "sentence": HI,
                               "action": "check twice"})
    assert page["calls"] == ["GET /info", "POST /demo", "POST /demo"]  # the card is usable again

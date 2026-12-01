// Climate stance labeller: upload a CSV to the Modal job API, poll, download the result; or check one
// sentence (POST /demo) and show its label, language and probabilities.
// Plain browser JavaScript, no libraries, no analytics. Server text is shown with textContent only.
"use strict";

(function () {
  const API = String(window.STANCE_API_URL || "").replace(/\/+$/, "");
  const MAX_POLL_FAILURES = 5;      // consecutive network failures before giving up
  const RETRY_BACKOFF = 2;          // poll interval multiplier after a failure
  const JOB_HASH = /^#job=([A-Za-z0-9_-]{16,128})$/;  // our random job ids (stance.serve.new_job_id)
  // Shown instead of the page's default id help when the server refuses repeated ids
  // (deploy/config.yaml input.on_duplicate_ids: refuse; the default 'warn' accepts them).
  const REFUSE_IDS_HELP = "Ids must be unique in the file. If your Hindi and Bengali comments are both numbered " +
    "1..500, upload two files or prefix the ids (hi_1, bn_1).";
  const UPLOAD_FAILED = "The upload did not finish.";
  const el = (id) => document.getElementById(id);
  const state = { info: null, jobId: null, started: 0, timer: null, failures: 0, fileStem: "comments" };

  function show(node, visible) { node.hidden = !visible; }
  function fmtInt(n) { return Number(n).toLocaleString("en-US"); }
  function fmtBytes(n) { return (n / 1048576).toFixed(1) + " MB"; }

  function setStatus(text) { show(el("status-card"), true); el("status").textContent = text; }
  function setError(text) {
    show(el("status-card"), true);
    el("error").textContent = text;
    show(el("error"), Boolean(text));
  }
  // Server warnings about an accepted file (e.g. "N ids repeat; output keeps your row order. ..."),
  // from the upload reply and again from the finished job's summary. Text only, never HTML.
  function setWarnings(list) {
    const box = el("warnings");
    const items = (Array.isArray(list) ? list : []).filter((w) => typeof w === "string" && w);
    box.replaceChildren(...items.map((text) => {
      const p = document.createElement("p");
      p.textContent = text;
      return p;
    }));
    show(box, items.length > 0);
  }
  function setBusy(busy) {
    el("submit").disabled = busy;
    el("file").disabled = busy;
    el("status-card").setAttribute("aria-busy", busy ? "true" : "false");
  }

  function headers(extra) {
    const h = Object.assign({}, extra || {});
    const key = el("key").value;
    if (state.info && state.info.requires_key && key) { h[state.info.access_key_header] = key; }
    return h;
  }

  async function readError(response) {
    try {
      const body = await response.json();
      if (body && typeof body.error === "string") { return body.error; }
    } catch (e) { /* not JSON */ }
    return "The server answered " + response.status + ".";
  }

  // A reply whose body cannot be read (connection lost mid-body, or not JSON): null instead of a rejection,
  // which would otherwise leave the caller's card busy for good.
  async function readJson(response) {
    try { return await response.json(); } catch (e) { return null; }
  }

  function tickElapsed() {
    if (!state.started || !state.timer) { return; }
    const s = Math.round((Date.now() - state.started) / 1000);
    el("elapsed").textContent = "Elapsed: " + Math.floor(s / 60) + " min " + (s % 60) + " s";
  }

  function pollEvery() {
    const base = (state.info && state.info.poll_interval_s) || 4;
    return base * 1000 * Math.pow(RETRY_BACKOFF, state.failures);
  }

  function stopPolling() {
    if (state.timer) { clearTimeout(state.timer); }
    state.timer = null;
  }

  function summaryRows(summary) {
    const dl = el("summary");
    dl.replaceChildren();
    const add = (term, value) => {
      const dt = document.createElement("dt"); dt.textContent = term;
      const dd = document.createElement("dd"); dd.textContent = value;
      dl.append(dt, dd);
    };
    const counts = (obj) => Object.entries(obj || {}).map(([k, v]) => k + " " + fmtInt(v)).join(", ") || "none";
    const emptyLabel = (state.info && state.info.empty_text_label) || "NONE";
    add("Rows", fmtInt(summary.n_rows));
    add("Labels", counts(summary.label_counts));
    add("Script detected", counts(summary.lang_counts));
    if (summary.n_repeated_ids) {
      add("Ids that repeat (output keeps your row order)", fmtInt(summary.n_repeated_ids));
    }
    if (summary.n_empty_text) { add("Empty texts (labelled " + emptyLabel + ", not scored)", fmtInt(summary.n_empty_text)); }
    if (summary.n_truncated) { add("Very long texts shortened", fmtInt(summary.n_truncated)); }
    if (summary.n_ids_formula_escaped) {
      add("Ids written with a leading ' (they start with = + - or @)", fmtInt(summary.n_ids_formula_escaped));
    }
    add("Model run", summary.run_id || "");
    show(dl, true);
  }

  function finish() {
    stopPolling();
    show(el("progress"), false);
    setBusy(false);
  }

  // A failed poll (no reply, or a reply whose body could not be read): back off and retry, then give up.
  function retryPoll() {
    state.failures += 1;
    if (state.failures >= MAX_POLL_FAILURES) {
      setError("Lost contact with the server. Reload this page to check the job again; it keeps running.");
      finish();
      return;
    }
    setStatus("Connection problem; trying again.");
    state.timer = setTimeout(poll, pollEvery());
  }

  async function poll() {
    state.timer = null;
    let response;
    try {
      response = await fetch(API + "/jobs/" + encodeURIComponent(state.jobId), { headers: headers() });
    } catch (e) {
      retryPoll();
      return;
    }
    if (!response.ok) {  // 202 counts as ok
      setError(await readError(response));
      finish();
      return;
    }
    const body = await readJson(response);
    if (body === null) { retryPoll(); return; }
    state.failures = 0;
    if (response.status === 202) {
      if (body.state === "scoring" && body.total) {
        setStatus("Scoring comments: " + fmtInt(body.done) + " of " + fmtInt(body.total) + ".");
        el("progress").max = body.total; el("progress").value = body.done; show(el("progress"), true);
      } else {
        const waited = (Date.now() - state.started) / 1000;
        const limit = (state.info && state.info.startup_timeout_s) || Infinity;
        setStatus(waited > limit
          ? "Still waiting for the GPU after " + Math.round(waited / 60) + " minutes; the server may have a problem. " +
            "The job keeps its place: reload this page later, or tell the people who run this service."
          : "Waiting for the GPU. After a quiet period the model needs a few minutes to load.");
        el("progress").removeAttribute("value"); show(el("progress"), true);
      }
      show(el("delete"), true);
      state.timer = setTimeout(poll, pollEvery());
      return;
    }
    finish();
    if (body.state === "done") {
      const hours = state.info && state.info.retention_hours;
      setStatus("Done. Download the labels below" + (hours ? " (kept for " + hours + " hours)." : "."));
      summaryRows(body.summary || {});
      setWarnings((body.summary || {}).warnings);
      show(el("downloads"), true);
      show(el("delete"), true);
      el("dl-labels").focus();
    } else {
      setError(body.error || "The job did not finish.");
    }
  }

  function startPolling(jobId) {
    stopPolling();
    state.jobId = jobId;
    state.started = state.started || Date.now();
    state.failures = 0;
    history.replaceState(null, "", "#job=" + encodeURIComponent(jobId));
    show(el("downloads"), false);
    show(el("summary"), false);
    show(el("delete"), false);
    setWarnings([]);
    setError("");
    setBusy(true);
    setStatus("File accepted. Starting the job.");
    el("status-title").focus();
    poll();
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    if (!API) { setError("This page is not connected to a model server (no API address configured)."); return; }
    const file = el("file").files[0];
    if (!file) { setError("Choose a CSV file first."); el("file").focus(); return; }
    if (state.info && file.size > state.info.max_bytes) {
      setError("The file is " + fmtBytes(file.size) + "; the limit is " + fmtBytes(state.info.max_bytes) + ".");
      return;
    }
    if (state.info && state.info.requires_key && !el("key").value) {
      setError("Enter the access key."); el("key").focus(); return;
    }
    state.fileStem = file.name.replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9_-]+/g, "_") || "comments";
    state.started = Date.now();
    setBusy(true);
    setStatus("Uploading " + file.name + " (" + fmtBytes(file.size) + ").");
    let response;
    try {
      response = await fetch(API + "/jobs", {
        method: "POST", body: file, headers: headers({ "Content-Type": "text/csv" }),
      });
    } catch (e) {
      setBusy(false);
      setStatus(UPLOAD_FAILED);  // never leave "Uploading ..." above the reason it stopped
      setError("Could not reach the model server. Check your connection and try again.");
      return;
    }
    if (response.status !== 202) {
      setBusy(false);
      setStatus("The file was not accepted.");
      setError(await readError(response));
      return;
    }
    const body = await readJson(response);
    if (!body || typeof body.job_id !== "string") {
      setBusy(false);
      setStatus(UPLOAD_FAILED);
      setError("The server sent a reply that could not be read. Upload the file again.");
      return;
    }
    const langs = Object.entries(body.lang_counts || {}).map(([k, v]) => k + " " + fmtInt(v)).join(", ");
    startPolling(body.job_id);
    setStatus("Accepted " + fmtInt(body.n_rows) + " comments (" + langs + "). Starting the job.");
    setWarnings(body.warnings);
  }

  async function download(name, suffix) {
    setError("");
    let response;
    try {
      response = await fetch(API + "/jobs/" + encodeURIComponent(state.jobId) + "/" + name, { headers: headers() });
    } catch (e) {
      setError("Could not reach the model server to download the file.");
      return;
    }
    if (!response.ok) { setError(await readError(response)); return; }
    let blob;
    try { blob = await response.blob(); } catch (e) {
      setError("The download was cut off before the file arrived. Try the download again.");
      return;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = state.fileStem + "_" + suffix + ".csv";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function deleteJob() {
    if (!state.jobId) { return; }
    setError("");
    let response;
    try {
      response = await fetch(API + "/jobs/" + encodeURIComponent(state.jobId), { method: "DELETE", headers: headers() });
    } catch (e) {
      setError("Could not reach the model server to delete the results.");
      return;
    }
    if (!response.ok && response.status !== 404 && response.status !== 410) {
      setError(await readError(response));
      return;
    }
    finish();
    state.jobId = null;
    state.started = 0;
    history.replaceState(null, "", location.pathname + location.search);
    show(el("downloads"), false);
    show(el("summary"), false);
    show(el("delete"), false);
    setWarnings([]);
    el("elapsed").textContent = "";
    setStatus("The results were deleted from the server.");
    el("file").focus();
  }

  async function loadInfo() {
    if (!API) { setError("This page is not connected to a model server (no API address configured)."); return; }
    try {
      const response = await fetch(API + "/info");
      if (!response.ok) { throw new Error(String(response.status)); }
      state.info = await response.json();
    } catch (e) {
      setError("The model server is not answering right now. Try again in a minute.");
      return;
    }
    const info = state.info;
    if (info.claim) { el("claim").textContent = info.claim; }
    el("max-rows").textContent = fmtInt(info.max_rows);
    el("max-size").textContent = fmtBytes(info.max_bytes);
    el("out-header").textContent = (info.output_header || ["id", "label"]).join(",");
    el("run-id").textContent = info.run_id || "unknown";
    if (info.retention_hours) { el("retention").textContent = String(info.retention_hours); }
    if (info.on_duplicate_ids === "refuse") { el("ids-help").textContent = REFUSE_IDS_HELP; }
    show(el("key-field"), Boolean(info.requires_key));
  }

  // ------------------------------------------------------------------ single-sentence check
  // POST /demo {"text"} starts a ONE-ROW job on the file path (same cleaning, same model); GET /jobs/<id> is
  // polled like a file job and, when done, answers {"state": "done", "demo_result": {label, p_<label>..., lang,
  // empty_text, truncated}}. Own state, so a check and a file job can run side by side. Server text is shown
  // with textContent only; the result is built with createElement.
  const DEMO_DEFAULT_MAX_CHARS = 1000;  // until /info answers (deploy/config.yaml demo.max_chars)
  const DEMO_DEFAULT_POLL_S = 1.5;      // until /info answers (demo.poll_interval_s)
  const DEMO_WAIT = "Waiting for the GPU. The first check after a quiet period can take 1–3 minutes while the " +
    "GPU starts and the model loads. A check also waits while a file is being labelled.";
  const LABEL_MEANINGS = new Map([
    ["FAVOUR", "Agrees that climate change is a serious concern."],
    ["AGAINST", "Disagrees with the claim or dismisses the concern."],
    ["NONE", "Unrelated to the claim, or neutral about it."],
  ]);
  const LANG_NAMES = new Map([["hi", "Hindi (Devanagari script)"], ["bn", "Bengali (Bengali script)"]]);
  const LANG_UNDETECTED = "not detected (Latin or mixed script, or no letters); the model still reads the text";
  const demo = { jobId: null, timer: null, failures: 0, started: 0, busy: false };

  function demoMaxChars() { return (state.info && state.info.demo_max_chars) || DEMO_DEFAULT_MAX_CHARS; }
  function charCount(text) { return Array.from(text).length; }  // code points, as the server counts them
  function percent(p) { return (p * 100).toFixed(1) + "%"; }

  function setDemoStatus(text) {
    const node = el("demo-status");
    if (node.textContent !== text) { node.textContent = text; }  // unchanged text is not announced again
  }
  function setDemoError(text) {
    el("demo-error").textContent = text;
    show(el("demo-error"), Boolean(text));
  }
  function setDemoBusy(busy) {
    demo.busy = busy;
    // aria-disabled, not disabled: a focused button that becomes disabled can drop keyboard focus to the page
    // (HTML "focus fixup"), so whoever pressed Check would lose their place while the check runs. The button
    // keeps focus and is announced as unavailable; demo.busy makes checkSentence refuse a second check.
    el("demo-submit").setAttribute("aria-disabled", busy ? "true" : "false");
    el("demo-card").setAttribute("aria-busy", busy ? "true" : "false");
  }
  function updateDemoCount() { el("demo-count").textContent = fmtInt(charCount(el("demo-text").value)); }

  function demoPollEvery() {
    const base = (state.info && state.info.demo_poll_interval_s) || DEMO_DEFAULT_POLL_S;
    return base * 1000 * Math.pow(RETRY_BACKOFF, demo.failures);
  }

  function tickDemoElapsed() {
    if (!demo.busy || !demo.started) { return; }
    const s = Math.round((Date.now() - demo.started) / 1000);
    el("demo-elapsed").textContent = "Elapsed: " + (s >= 60 ? Math.floor(s / 60) + " min " : "") + (s % 60) + " s";
  }

  function endDemo(status, error) {
    if (demo.timer) { clearTimeout(demo.timer); }
    demo.timer = null;
    demo.jobId = null;
    demo.started = 0;
    setDemoBusy(false);
    el("demo-elapsed").textContent = "";
    setDemoStatus(status);
    setDemoError(error);
  }

  function demoWaitText() {
    const waited = (Date.now() - demo.started) / 1000;
    const limit = (state.info && state.info.startup_timeout_s) || Infinity;
    return waited > limit
      ? "Still waiting for the GPU after " + Math.round(waited / 60) + " minutes; the server may have a problem. " +
        "Try again later."
      : DEMO_WAIT;
  }

  function textNode(tag, className, text) {
    const node = document.createElement(tag);
    if (className) { node.className = className; }
    node.textContent = text;
    return node;
  }

  function probabilityRow(name, p, top) {
    const row = document.createElement("li");
    row.className = top ? "bar top" : "bar";
    const track = document.createElement("span");
    track.className = "bar-track";
    track.setAttribute("aria-hidden", "true");  // the percentage next to it is the accessible value
    const fill = document.createElement("span");
    fill.className = "bar-fill";
    fill.style.width = (Math.max(0, Math.min(1, p)) * 100).toFixed(1) + "%";  // CSSOM property: allowed by the CSP
    track.append(fill);
    row.append(textNode("span", "bar-name", name), track, textNode("span", "bar-pct", percent(p)));
    return row;
  }

  function renderDemoResult(result) {
    const label = String(result.label || "");
    const verdict = document.createElement("p");
    verdict.className = "demo-verdict";
    verdict.append(textNode("strong", "demo-label", label), " ",
                   textNode("span", "demo-meaning", LABEL_MEANINGS.get(label) || ""));
    const lang = String(result.lang || "");
    const nodes = [textNode("h3", "", "Result"), verdict,
                   textNode("p", "help", "Detected language: " + (LANG_NAMES.get(lang) || LANG_UNDETECTED) + ".")];
    if (result.empty_text) {
      // clean_text keeps links and mentions as <url> / <user>, so this is rare: e.g. only spreadsheet escapes
      // of control characters (_x000D_), which cleaning turns into spaces.
      nodes.push(textNode("p", "help", "Nothing was left of the text after cleaning, so the model did not run. " +
        "Such a text gets " + label + ", like an empty row in a file."));
    } else {
      const bars = document.createElement("ul");
      bars.className = "bars";
      bars.setAttribute("aria-label", "Probability of each label");
      Object.keys(result).filter((k) => k.startsWith("p_") && typeof result[k] === "number").forEach((k) => {
        bars.append(probabilityRow(k.slice(2), result[k], k.slice(2) === label));
      });
      nodes.push(bars);
      if (result.truncated) {
        nodes.push(textNode("p", "help", "The sentence was longer than the model's prompt budget, so its end " +
          "was cut before scoring."));
      }
    }
    el("demo-result").replaceChildren(...nodes);
  }

  // A failed poll (no reply, or a reply whose body could not be read): back off and retry, then give up.
  function retryDemoPoll() {
    demo.failures += 1;
    if (demo.failures >= MAX_POLL_FAILURES) {
      endDemo("", "Lost contact with the server. Try the check again in a minute.");
      return;
    }
    setDemoStatus("Connection problem; trying again.");
    demo.timer = setTimeout(pollDemo, demoPollEvery());
  }

  async function pollDemo() {
    demo.timer = null;
    if (!demo.jobId) { return; }
    let response;
    try {
      response = await fetch(API + "/jobs/" + encodeURIComponent(demo.jobId), { headers: headers() });
    } catch (e) {
      retryDemoPoll();
      return;
    }
    if (!response.ok) { endDemo("", await readError(response)); return; }  // 202 counts as ok
    const body = await readJson(response);
    if (body === null) { retryDemoPoll(); return; }
    demo.failures = 0;
    if (response.status === 202) {
      setDemoStatus(body.state === "scoring" ? "Scoring the sentence." : demoWaitText());
      demo.timer = setTimeout(pollDemo, demoPollEvery());
      return;
    }
    if (body.state === "done" && body.demo_result) {
      endDemo("Done.", "");
      renderDemoResult(body.demo_result);
    } else {
      endDemo("", body.error || "The check did not finish.");
    }
  }

  async function checkSentence(event) {
    if (event) { event.preventDefault(); }
    if (demo.busy) { return; }
    setDemoError("");
    if (!API) { setDemoError("This page is not connected to a model server (no API address configured)."); return; }
    // Checked trimmed, but SENT as typed: the server's clean_text must see the raw text, exactly as for a file
    // cell (a trailing NBSP can be the last byte of a garbled character that cleaning repairs).
    const typed = el("demo-text").value;
    const text = typed.trim();
    if (!text) { setDemoError("Type a sentence first."); el("demo-text").focus(); return; }
    const max = demoMaxChars();
    if (charCount(text) > max) {
      setDemoError("The sentence has " + fmtInt(charCount(text)) + " characters; the limit is " + fmtInt(max) + ".");
      el("demo-text").focus();
      return;
    }
    if (state.info && state.info.requires_key && !el("key").value) {
      setDemoError("Enter the access key first (the Access key field under \"Upload a CSV\").");
      el("key").focus();
      return;
    }
    el("demo-result").replaceChildren();
    setDemoBusy(true);
    demo.started = Date.now();
    demo.failures = 0;
    setDemoStatus("Sending the sentence.");
    let response;
    try {
      response = await fetch(API + "/demo", {
        method: "POST", body: JSON.stringify({ text: typed }), headers: headers({ "Content-Type": "application/json" }),
      });
    } catch (e) {
      endDemo("", "Could not reach the model server. Check your connection and try again.");
      return;
    }
    if (response.status !== 202) { endDemo("", await readError(response)); return; }
    const body = await readJson(response);
    if (!body || typeof body.job_id !== "string") {
      endDemo("", "The server sent a reply that could not be read. Check the sentence again.");
      return;
    }
    demo.jobId = body.job_id;
    setDemoStatus(DEMO_WAIT);
    demo.timer = setTimeout(pollDemo, demoPollEvery());
  }

  function onDemoKey(event) {
    // Ctrl+Enter (Cmd+Enter) checks; not while an input method (e.g. a Hindi or Bengali keyboard) is composing
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault();
      checkSentence();
    }
  }

  function applyDemoInfo() {
    const max = demoMaxChars();
    el("demo-text").setAttribute("maxlength", String(max));
    el("demo-max").textContent = fmtInt(max);
    const hours = state.info && state.info.demo_retention_hours;
    if (hours) { el("demo-retention").textContent = hours + (hours === 1 ? " hour" : " hours"); }
    updateDemoCount();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    el("upload-form").addEventListener("submit", submit);
    el("dl-labels").addEventListener("click", () => download("labels.csv", "labels"));
    el("dl-details").addEventListener("click", () => download("details.csv", "details"));
    el("delete").addEventListener("click", deleteJob);
    el("demo-form").addEventListener("submit", checkSentence);
    el("demo-text").addEventListener("keydown", onDemoKey);
    el("demo-text").addEventListener("input", updateDemoCount);
    setInterval(tickElapsed, 1000);
    setInterval(tickDemoElapsed, 1000);
    await loadInfo();
    applyDemoInfo();
    const match = JOB_HASH.exec(location.hash);
    if (match && API) { startPolling(match[1]); }
  });
})();

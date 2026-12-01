// Climate stance labeller: upload a CSV to the Modal job API, poll, download the result.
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

  async function poll() {
    state.timer = null;
    let response;
    try {
      response = await fetch(API + "/jobs/" + encodeURIComponent(state.jobId), { headers: headers() });
    } catch (e) {
      state.failures += 1;
      if (state.failures >= MAX_POLL_FAILURES) {
        setError("Lost contact with the server. Reload this page to check the job again; it keeps running.");
        finish();
        return;
      }
      setStatus("Connection problem; trying again.");
      state.timer = setTimeout(poll, pollEvery());
      return;
    }
    state.failures = 0;
    if (response.status === 202) {
      const body = await response.json();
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
    if (!response.ok) {
      setError(await readError(response));
      finish();
      return;
    }
    const body = await response.json();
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
      setError("Could not reach the model server. Check your connection and try again.");
      return;
    }
    if (response.status !== 202) {
      setBusy(false);
      setError(await readError(response));
      return;
    }
    const body = await response.json();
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
    const blob = await response.blob();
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

  document.addEventListener("DOMContentLoaded", async () => {
    el("upload-form").addEventListener("submit", submit);
    el("dl-labels").addEventListener("click", () => download("labels.csv", "labels"));
    el("dl-details").addEventListener("click", () => download("details.csv", "details"));
    el("delete").addEventListener("click", deleteJob);
    setInterval(tickElapsed, 1000);
    await loadInfo();
    const match = JOB_HASH.exec(location.hash);
    if (match && API) { startPolling(match[1]); }
  });
})();

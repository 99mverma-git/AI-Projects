// Enterprise Document Assistant - browser UI.
// Plain JavaScript, no build step. It only calls the FastAPI
// endpoints in main.py, so anything you do here can also be
// done with curl or the Swagger page at /docs.

const state = {
  documents: [],
  documentId: null,
  sessionId: null,
  pendingEdits: [],
  busy: false,
};

const $ = (id) => document.getElementById(id);

const SUGGESTIONS = [
  "Summarise this document in 5 bullet points",
  "What are the key dates and deadlines?",
  "List every number or amount mentioned, with pages",
  "Fix any spelling mistakes on page 1",
];

const THINKING_LINES = [
  "Reading the document",
  "Searching for relevant passages",
  "Connecting the dots",
  "Checking page numbers",
  "Drafting an answer",
];

// ---------------------------------------------------------
// Small helpers
// ---------------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try {
    body = await response.json();
  } catch (_) {
    // Non-JSON response (should not happen for API calls).
  }
  if (!response.ok) {
    let detail = body && body.detail;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return body;
}

function postJson(path, data) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function svgIcon(path) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(ns, "path");
  p.setAttribute("d", path);
  p.setAttribute("fill", "currentColor");
  svg.appendChild(p);
  return svg;
}

const PAGE_ICON = "M6 2h8l6 6v14H6zM14 2v6h6";
const DOWNLOAD_ICON = "M11 4h2v8.2l3.3-3.3 1.4 1.4L12 16 6.3 10.3l1.4-1.4 3.3 3.3zM5 18h14v2H5z";

function relativeTime(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (isNaN(date)) return iso;
  const seconds = (Date.now() - date) / 1000;
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return date.toLocaleDateString();
}

// Give every document a stable gradient colour based on its name.
function docGradient(name) {
  let hash = 0;
  for (const ch of name) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  const hue = hash % 360;
  return `linear-gradient(135deg, hsl(${hue} 85% 62%), hsl(${(hue + 50) % 360} 85% 52%))`;
}

function sessionKey(documentId) {
  return `eda-session-${documentId}`;
}

function toast(message, kind = "") {
  const node = el("div", `toast ${kind}`, message);
  $("toasts").appendChild(node);
  setTimeout(() => {
    node.classList.add("out");
    setTimeout(() => node.remove(), 300);
  }, 3500);
}

function confetti() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const colours = ["#7c5cff", "#00d4ff", "#ff5ca8", "#2ee6a0", "#ffb547"];
  for (let i = 0; i < 70; i++) {
    const piece = el("span", "confetti");
    piece.style.left = `${Math.random() * 100}vw`;
    piece.style.background = colours[i % colours.length];
    piece.style.animationDuration = `${1.6 + Math.random() * 1.6}s`;
    piece.style.animationDelay = `${Math.random() * 0.3}s`;
    piece.style.transform = `rotate(${Math.random() * 360}deg)`;
    document.body.appendChild(piece);
    setTimeout(() => piece.remove(), 3800);
  }
}

// ---------------------------------------------------------
// Theme
// ---------------------------------------------------------

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("eda-theme", theme);
}

applyTheme(localStorage.getItem("eda-theme") || "dark");

$("theme-btn").addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});

// ---------------------------------------------------------
// Status bar
// ---------------------------------------------------------

async function loadStatus() {
  const status = $("status");
  try {
    const info = await api("/status");
    const m = info.models || {};
    $("status-text").textContent = `Agent: ${m.agent}`;
    status.title = `Agent model: ${m.agent}\nEmbeddings: ${m.embeddings}\n/ask model: ${m.ask}`;
    status.classList.remove("bad");
  } catch (error) {
    $("status-text").textContent = "Server not reachable";
    status.classList.add("bad");
  }
}

// ---------------------------------------------------------
// Upload (click or drag and drop)
// ---------------------------------------------------------

const dropzone = $("dropzone");

$("file-input").addEventListener("change", () => {
  const file = $("file-input").files[0];
  if (file) uploadFile(file);
});

["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.add("drag");
  })
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    dropzone.classList.remove("drag");
  })
);
dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (file) uploadFile(file);
});

async function uploadFile(file) {
  const msg = $("upload-msg");
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    msg.className = "hint error";
    msg.textContent = "Please choose a PDF file.";
    return;
  }

  msg.className = "hint";
  msg.textContent = `Reading and indexing ${file.name}... large PDFs can take a minute.`;
  dropzone.classList.add("busy");
  dropzone.querySelector(".dz-title").textContent = "Indexing...";

  try {
    const form = new FormData();
    form.append("file", file);
    const result = await api("/upload", { method: "POST", body: form });
    msg.className = "hint ok";
    msg.textContent = `✓ ${result.filename}: ${result.total_pages} pages, ${result.total_chunks} chunks indexed.`;
    toast(`${result.filename} is ready to chat`, "success");
    await loadDocuments();
    await selectDocument(result.document_id);
  } catch (error) {
    msg.className = "hint error";
    msg.textContent = `Upload failed: ${error.message}`;
  } finally {
    dropzone.classList.remove("busy");
    dropzone.querySelector(".dz-title").textContent = "Drop a PDF here";
    $("file-input").value = "";
  }
}

// ---------------------------------------------------------
// Documents
// ---------------------------------------------------------

async function loadDocuments() {
  try {
    const data = await api("/documents");
    state.documents = data.documents || [];
  } catch (error) {
    state.documents = [];
  }
  renderDocuments();
}

function renderDocuments() {
  const list = $("doc-list");
  list.innerHTML = "";
  $("doc-empty").hidden = state.documents.length > 0;
  $("doc-count").textContent = state.documents.length || "";

  state.documents.forEach((doc, i) => {
    const item = el("li");
    item.style.animationDelay = `${i * 0.04}s`;
    if (doc.document_id === state.documentId) item.classList.add("active");

    const badge = el("div", "doc-badge", "PDF");
    badge.style.background = docGradient(doc.filename);
    item.appendChild(badge);

    const info = el("div");
    info.appendChild(el("div", "name", doc.filename));
    const sub = el("div", "sub");
    sub.append(`${doc.total_pages} pages · `);
    sub.appendChild(el("span", "pill", `v${doc.current_version}`));
    sub.append(` · ${relativeTime(doc.created_at)}`);
    info.appendChild(sub);
    item.appendChild(info);

    item.title = doc.document_id;
    item.addEventListener("click", () => selectDocument(doc.document_id));
    list.appendChild(item);
  });
}

function currentDocument() {
  return state.documents.find((d) => d.document_id === state.documentId);
}

async function selectDocument(documentId) {
  if (state.busy) return;
  state.documentId = documentId;
  state.sessionId = localStorage.getItem(sessionKey(documentId));
  state.pendingEdits = [];
  renderDocuments();

  const doc = currentDocument();
  $("doc-title").textContent = doc ? doc.filename : documentId;
  document.querySelector(".doc-icon").style.background = doc ? docGradient(doc.filename) : "";
  updateDocMeta();
  $("new-chat-btn").disabled = false;
  setBusy(false);

  $("messages").innerHTML = "";
  await restoreSession();
  await loadVersions();
  $("chat-input").focus();
}

function updateDocMeta() {
  const doc = currentDocument();
  $("doc-meta").textContent = doc
    ? `${doc.total_pages} pages · version ${doc.current_version}`
    : "";
}

// ---------------------------------------------------------
// Versions and export
// ---------------------------------------------------------

async function loadVersions() {
  if (!state.documentId) return;
  const panel = $("versions-panel");
  const list = $("version-list");

  let versions = [];
  try {
    versions = (await api(`/documents/${state.documentId}/versions`)).versions || [];
  } catch (error) {
    panel.hidden = true;
    return;
  }

  panel.hidden = false;
  list.innerHTML = "";

  // Newest first.
  versions.slice().reverse().forEach((v, i) => {
    const item = el("li");
    item.style.animationDelay = `${i * 0.05}s`;
    if (i === 0) item.classList.add("latest");

    const title = el("div", "v-title", v.version === 0 ? "Original" : `Version ${v.version}`);
    if (i === 0) title.appendChild(el("span", "tag", "current"));
    item.appendChild(title);
    item.appendChild(el("div", "v-summary", v.summary || ""));
    item.appendChild(el("div", "v-date", relativeTime(v.created_at)));

    const actions = el("div", "v-actions");
    for (const format of ["md", "docx"]) {
      const link = el("a");
      link.href = `/documents/${state.documentId}/export?format=${format}&version=${v.version}`;
      link.setAttribute("download", "");
      const button = el("button", "ghost small");
      button.type = "button";
      button.appendChild(svgIcon(DOWNLOAD_ICON));
      button.append(` .${format}`);
      link.appendChild(button);
      actions.appendChild(link);
    }
    item.appendChild(actions);
    list.appendChild(item);
  });
}

async function refreshAfterEdit() {
  await loadDocuments();
  updateDocMeta();
  await loadVersions();
}

// ---------------------------------------------------------
// Chat
// ---------------------------------------------------------

function scrollToBottom() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function addMessage(role, text, extras = {}) {
  document.querySelectorAll(".welcome").forEach((n) => n.remove());

  const row = el("div", `msg ${role}`);
  if (role === "assistant") row.appendChild(el("div", "orb"));
  const bubble = el("div", "bubble", text);

  if (extras.sources && extras.sources.length) {
    const sources = el("div", "sources");
    sources.appendChild(el("span", "label", "Sources"));
    const pages = [...new Set(extras.sources.map((s) => s.page_number))].sort((a, b) => a - b);
    for (const page of pages) {
      const how = extras.sources
        .filter((s) => s.page_number === page)
        .map((s) => (s.type === "read" ? "read in full" : "found by search"));
      const chip = el("span", "chip");
      chip.appendChild(svgIcon(PAGE_ICON));
      chip.append(`p. ${page}`);
      chip.title = `Page ${page}: ${[...new Set(how)].join(" and ")}`;
      sources.appendChild(chip);
    }
    bubble.appendChild(sources);
  }

  if (extras.steps && extras.steps.length) {
    const details = el("details", "steps");
    const n = extras.steps.length;
    details.appendChild(el("summary", null, `How I worked it out · ${n} step${n > 1 ? "s" : ""}`));
    const listNode = el("div", "step-list");
    extras.steps.forEach((step, i) => {
      const item = el("div", "step");
      const tool = el("div", "tool");
      tool.append(`${i + 1}. `);
      tool.appendChild(el("b", null, step.tool));
      tool.append(`(${JSON.stringify(step.arguments)})`);
      item.appendChild(tool);
      if (step.result_preview) item.appendChild(el("pre", null, step.result_preview));
      listNode.appendChild(item);
    });
    details.appendChild(listNode);
    bubble.appendChild(details);
  }

  row.appendChild(bubble);
  $("messages").appendChild(row);
  scrollToBottom();
  return row;
}

function addEvent(text, kind = "") {
  return addMessage(`event ${kind}`, text);
}

function addThinking() {
  document.querySelectorAll(".welcome").forEach((n) => n.remove());
  const row = el("div", "msg assistant");
  row.appendChild(el("div", "orb thinking"));
  const bubble = el("div", "bubble");
  const typing = el("span", "typing");
  const dots = el("span", "dots");
  dots.append(el("i"), el("i"), el("i"));
  const label = el("span", null, `${THINKING_LINES[0]}...`);
  typing.append(dots, label);
  bubble.appendChild(typing);
  row.appendChild(bubble);
  $("messages").appendChild(row);
  scrollToBottom();

  let i = 0;
  const timer = setInterval(() => {
    i = (i + 1) % THINKING_LINES.length;
    label.textContent = `${THINKING_LINES[i]}...`;
  }, 2200);
  return () => {
    clearInterval(timer);
    row.remove();
  };
}

function setBusy(busy) {
  state.busy = busy;
  const off = busy || !state.documentId;
  $("send-btn").disabled = off;
  $("chat-input").disabled = off;
  document.querySelectorAll("#pending button, .suggestion").forEach((b) => (b.disabled = busy));
}

function showWelcome() {
  const doc = currentDocument();
  const box = el("div", "welcome");
  box.appendChild(el("div", "orb big"));
  box.appendChild(el("h3", null, doc ? `Let's explore ${doc.filename}` : "Hi! I'm your document agent."));
  box.appendChild(el(
    "p", null,
    "Ask me anything about it and I'll cite the pages I used. " +
    "Ask for a change and I'll propose an edit for you to approve."
  ));
  $("messages").appendChild(box);
}

function renderSuggestions() {
  const box = $("suggestions");
  box.innerHTML = "";
  const empty = !$("messages").querySelector(".msg");
  box.hidden = !state.documentId || !empty;
  if (box.hidden) return;

  SUGGESTIONS.forEach((text, i) => {
    const button = el("button", "suggestion", text);
    button.type = "button";
    button.style.animationDelay = `${i * 0.06}s`;
    button.addEventListener("click", () => sendMessage(text));
    box.appendChild(button);
  });
}

async function restoreSession() {
  if (state.sessionId) {
    try {
      const session = await api(`/agent/sessions/${state.sessionId}`);
      if (session.document_id !== state.documentId) throw new Error("wrong document");
      for (const turn of session.turns || []) {
        addMessage(turn.role, turn.content, { steps: turn.steps });
      }
      state.pendingEdits = Object.values(session.pending_edits || {});
    } catch (error) {
      // Session was deleted or belongs elsewhere: start fresh.
      localStorage.removeItem(sessionKey(state.documentId));
      state.sessionId = null;
    }
  }
  if (!$("messages").querySelector(".msg")) showWelcome();
  renderPending();
  renderSuggestions();
}

$("new-chat-btn").addEventListener("click", () => {
  if (!state.documentId || state.busy) return;
  localStorage.removeItem(sessionKey(state.documentId));
  state.sessionId = null;
  state.pendingEdits = [];
  $("messages").innerHTML = "";
  showWelcome();
  renderPending();
  renderSuggestions();
  toast("Started a new conversation");
});

// Auto-grow the message box as you type.
const input = $("chat-input");
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("chat-form").requestSubmit();
  }
});

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  input.style.height = "auto";
  sendMessage(message);
});

async function sendMessage(message) {
  if (!state.documentId || state.busy) return;

  $("suggestions").hidden = true;
  addMessage("user", message);
  const stopThinking = addThinking();
  setBusy(true);

  try {
    const result = await postJson("/agent/chat", {
      document_id: state.documentId,
      session_id: state.sessionId,
      message,
    });

    state.sessionId = result.session_id;
    localStorage.setItem(sessionKey(state.documentId), result.session_id);

    stopThinking();
    addMessage("assistant", result.answer, { sources: result.sources, steps: result.steps });

    state.pendingEdits = result.pending_edits || [];
    renderPending();

    if (result.applied_edits && result.applied_edits.length) {
      addEvent(`✓ Applied ${result.applied_edits.length} edit(s) · now at version ${result.current_version}`, "success");
      confetti();
      await refreshAfterEdit();
    }
  } catch (error) {
    stopThinking();
    addMessage("error", `Something went wrong: ${error.message}`);
  } finally {
    setBusy(false);
    input.focus();
  }
}

// ---------------------------------------------------------
// Word-level diff for proposed edits
// ---------------------------------------------------------

function wordDiff(before, after) {
  // Split into words and whitespace, then find the longest common
  // subsequence so only the words that changed are highlighted.
  const a = before.split(/(\s+)/);
  const b = after.split(/(\s+)/);
  if (a.length * b.length > 250000) {
    return { before: [{ text: before, changed: true }], after: [{ text: after, changed: true }] };
  }

  const dp = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const left = [], right = [];
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      left.push({ text: a[i], changed: false });
      right.push({ text: b[j], changed: false });
      i++; j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      left.push({ text: a[i++], changed: true });
    } else {
      right.push({ text: b[j++], changed: true });
    }
  }
  while (i < a.length) left.push({ text: a[i++], changed: true });
  while (j < b.length) right.push({ text: b[j++], changed: true });
  return { before: left, after: right };
}

function renderDiffColumn(kind, label, parts) {
  const col = el("div", `diff-col ${kind}`);
  col.appendChild(el("span", "col-label", label));
  const tag = kind === "before" ? "del" : "ins";
  for (const part of parts) {
    if (part.changed && part.text.trim()) col.appendChild(el(tag, null, part.text));
    else col.appendChild(document.createTextNode(part.text));
  }
  return col;
}

// ---------------------------------------------------------
// Pending edits (Apply / Reject)
// ---------------------------------------------------------

function renderPending() {
  const box = $("pending");
  const list = $("pending-list");
  list.innerHTML = "";
  box.hidden = state.pendingEdits.length === 0;

  for (const edit of state.pendingEdits) {
    const card = el("div", "edit-card");
    card.dataset.editId = edit.edit_id;

    const meta = el("div", "meta");
    meta.appendChild(el("span", "pill", edit.edit_id));
    meta.append(`Page ${edit.page_number}`);
    if (edit.reason) meta.append(` · ${edit.reason}`);
    card.appendChild(meta);

    const diff = wordDiff(edit.old_text, edit.new_text);
    const grid = el("div", "diff-grid");
    grid.appendChild(renderDiffColumn("before", "Before", diff.before));
    grid.appendChild(renderDiffColumn("after", "After", diff.after));
    card.appendChild(grid);

    const actions = el("div", "actions");
    const reject = el("button", "danger small", "Reject");
    reject.addEventListener("click", () => rejectEdits([edit.edit_id]));
    const apply = el("button", "primary small", "Apply edit");
    apply.addEventListener("click", () => applyEdits([edit.edit_id]));
    actions.append(reject, apply);
    card.appendChild(actions);

    list.appendChild(card);
  }
  setBusy(state.busy);
}

function animateOut(editIds) {
  for (const id of editIds) {
    const card = document.querySelector(`.edit-card[data-edit-id="${CSS.escape(id)}"]`);
    if (card) card.classList.add("leaving");
  }
  return new Promise((resolve) => setTimeout(resolve, 280));
}

async function applyEdits(editIds) {
  if (!state.sessionId || state.busy || !editIds.length) return;
  setBusy(true);
  try {
    const result = await postJson(`/agent/sessions/${state.sessionId}/edits/apply`, { edit_ids: editIds });
    const applied = (result.applied || []).map((e) => e.edit_id);
    const failed = result.failed || [];

    if (applied.length) {
      await animateOut(applied);
      let note = `✓ Applied ${applied.join(", ")} · now at version ${result.version}`;
      if (result.reindexed === false) note += " (search index not updated yet)";
      addEvent(note, "success");
      toast(`Saved version ${result.version}`, "success");
      confetti();
    }
    for (const f of failed) addMessage("error", `Could not apply ${f.edit_id}: ${f.error}`);

    await syncPendingFromSession();
    await refreshAfterEdit();
  } catch (error) {
    addMessage("error", `Apply failed: ${error.message}`);
    await syncPendingFromSession();
  } finally {
    setBusy(false);
  }
}

async function rejectEdits(editIds) {
  if (!state.sessionId || state.busy || !editIds.length) return;
  setBusy(true);
  try {
    const result = await postJson(`/agent/sessions/${state.sessionId}/edits/discard`, { edit_ids: editIds });
    if (result.discarded && result.discarded.length) {
      await animateOut(result.discarded);
      addEvent(`Rejected ${result.discarded.join(", ")} · document unchanged`, "neutral");
    }
    await syncPendingFromSession();
  } catch (error) {
    addMessage("error", `Reject failed: ${error.message}`);
  } finally {
    setBusy(false);
  }
}

async function syncPendingFromSession() {
  try {
    const session = await api(`/agent/sessions/${state.sessionId}`);
    state.pendingEdits = Object.values(session.pending_edits || {});
  } catch (_) {
    state.pendingEdits = [];
  }
  renderPending();
}

$("apply-all-btn").addEventListener("click", () => applyEdits(state.pendingEdits.map((e) => e.edit_id)));
$("reject-all-btn").addEventListener("click", () => rejectEdits(state.pendingEdits.map((e) => e.edit_id)));

// ---------------------------------------------------------
// Start
// ---------------------------------------------------------

(async function init() {
  await loadStatus();
  await loadDocuments();
  if (state.documents.length) {
    await selectDocument(state.documents[0].document_id);
  }
})();

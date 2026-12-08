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

function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  return isNaN(date) ? iso : date.toLocaleString();
}

function sessionKey(documentId) {
  return `eda-session-${documentId}`;
}

// ---------------------------------------------------------
// Status bar
// ---------------------------------------------------------

async function loadStatus() {
  const status = $("status");
  try {
    const info = await api("/status");
    const m = info.models || {};
    status.textContent = `Agent model: ${m.agent} · Embeddings: ${m.embeddings}`;
    status.classList.remove("bad");
  } catch (error) {
    status.textContent = "Server not reachable";
    status.classList.add("bad");
  }
}

// ---------------------------------------------------------
// Upload
// ---------------------------------------------------------

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file-input").files[0];
  if (!file) return;

  const msg = $("upload-msg");
  const button = $("upload-btn");
  msg.className = "hint";
  msg.textContent = `Uploading and indexing ${file.name}... this can take a minute for large PDFs.`;
  button.disabled = true;

  try {
    const form = new FormData();
    form.append("file", file);
    const result = await api("/upload", { method: "POST", body: form });
    msg.textContent = `Indexed ${result.filename}: ${result.total_pages} pages, ${result.total_chunks} chunks.`;
    $("file-input").value = "";
    await loadDocuments();
    await selectDocument(result.document_id);
  } catch (error) {
    msg.className = "hint error";
    msg.textContent = `Upload failed: ${error.message}`;
  } finally {
    button.disabled = false;
  }
});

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

  for (const doc of state.documents) {
    const item = el("li");
    if (doc.document_id === state.documentId) item.classList.add("active");
    item.appendChild(el("div", "name", doc.filename));
    item.appendChild(el(
      "div", "sub",
      `${doc.total_pages} pages · version ${doc.current_version} · ${formatDate(doc.created_at)}`
    ));
    item.title = doc.document_id;
    item.addEventListener("click", () => selectDocument(doc.document_id));
    list.appendChild(item);
  }
}

function currentDocument() {
  return state.documents.find((d) => d.document_id === state.documentId);
}

async function selectDocument(documentId) {
  state.documentId = documentId;
  state.sessionId = localStorage.getItem(sessionKey(documentId));
  state.pendingEdits = [];
  renderDocuments();

  const doc = currentDocument();
  $("doc-title").textContent = doc ? doc.filename : documentId;
  updateDocMeta();
  $("chat-input").disabled = false;
  $("send-btn").disabled = false;
  $("new-chat-btn").disabled = false;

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
  for (const v of versions.slice().reverse()) {
    const item = el("li");
    const label = v.version === 0 ? "Version 0 (original)" : `Version ${v.version}`;
    item.appendChild(el("div", "name", label));
    item.appendChild(el("div", "sub", v.summary || ""));
    item.appendChild(el("div", "sub", formatDate(v.created_at)));

    const actions = el("div", "version-actions");
    for (const format of ["md", "docx"]) {
      const link = el("a");
      link.href = `/documents/${state.documentId}/export?format=${format}&version=${v.version}`;
      link.setAttribute("download", "");
      const button = el("button", "secondary small", `Download .${format}`);
      button.type = "button";
      link.appendChild(button);
      actions.appendChild(link);
    }
    item.appendChild(actions);
    list.appendChild(item);
  }
}

async function refreshAfterEdit() {
  await loadDocuments();
  updateDocMeta();
  await loadVersions();
}

// ---------------------------------------------------------
// Chat
// ---------------------------------------------------------

function clearEmptyHint() {
  const hint = document.querySelector(".empty-chat");
  if (hint) hint.remove();
}

function scrollToBottom() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function addMessage(role, text, extras = {}) {
  clearEmptyHint();
  const row = el("div", `msg ${role}`);
  const bubble = el("div", "bubble", text);

  if (extras.sources && extras.sources.length) {
    const sources = el("div", "sources");
    const pages = [...new Set(extras.sources.map((s) => s.page_number))].sort((a, b) => a - b);
    for (const page of pages) {
      const how = extras.sources
        .filter((s) => s.page_number === page)
        .map((s) => (s.type === "read" ? "read" : "search"));
      const chip = el("span", "chip", `Page ${page}`);
      chip.title = `Used via ${[...new Set(how)].join(" and ")}`;
      sources.appendChild(chip);
    }
    bubble.appendChild(sources);
  }

  if (extras.steps && extras.steps.length) {
    const details = el("details", "steps");
    details.appendChild(el("summary", null, `How the agent worked (${extras.steps.length} tool call${extras.steps.length > 1 ? "s" : ""})`));
    extras.steps.forEach((step, i) => {
      details.appendChild(el("div", null, `${i + 1}. ${step.tool}(${JSON.stringify(step.arguments)})`));
      if (step.result_preview) details.appendChild(el("pre", null, step.result_preview));
    });
    bubble.appendChild(details);
  }

  row.appendChild(bubble);
  $("messages").appendChild(row);
  scrollToBottom();
  return row;
}

function setBusy(busy) {
  state.busy = busy;
  $("send-btn").disabled = busy || !state.documentId;
  $("chat-input").disabled = busy || !state.documentId;
  document.querySelectorAll("#pending button").forEach((b) => (b.disabled = busy));
}

async function restoreSession() {
  if (!state.sessionId) {
    showStarterHint();
    renderPending();
    return;
  }
  try {
    const session = await api(`/agent/sessions/${state.sessionId}`);
    if (session.document_id !== state.documentId) throw new Error("wrong document");
    for (const turn of session.turns || []) {
      addMessage(turn.role, turn.content, { steps: turn.steps });
    }
    if (!(session.turns || []).length) showStarterHint();
    state.pendingEdits = Object.values(session.pending_edits || {});
  } catch (error) {
    // Session was deleted or belongs elsewhere: start fresh.
    localStorage.removeItem(sessionKey(state.documentId));
    state.sessionId = null;
    showStarterHint();
  }
  renderPending();
}

function showStarterHint() {
  const hint = el("div", "empty-chat");
  hint.innerHTML =
    'Ask a question about this document, e.g. <em>"Summarise page 1"</em>, ' +
    'or ask for an edit, e.g. <em>"Change 20 days to 25 days"</em>. ' +
    "Proposed edits appear above the message box for you to apply or reject.";
  $("messages").appendChild(hint);
}

$("new-chat-btn").addEventListener("click", () => {
  if (!state.documentId || state.busy) return;
  localStorage.removeItem(sessionKey(state.documentId));
  state.sessionId = null;
  state.pendingEdits = [];
  $("messages").innerHTML = "";
  showStarterHint();
  renderPending();
});

$("chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("chat-form").requestSubmit();
  }
});

$("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("chat-input");
  const message = input.value.trim();
  if (!message || !state.documentId || state.busy) return;

  input.value = "";
  addMessage("user", message);
  const thinking = addMessage("assistant thinking", "Thinking... (local models can take a little while)");
  setBusy(true);

  try {
    const result = await postJson("/agent/chat", {
      document_id: state.documentId,
      session_id: state.sessionId,
      message,
    });

    state.sessionId = result.session_id;
    localStorage.setItem(sessionKey(state.documentId), result.session_id);

    thinking.remove();
    addMessage("assistant", result.answer, { sources: result.sources, steps: result.steps });

    state.pendingEdits = result.pending_edits || [];
    renderPending();

    if (result.applied_edits && result.applied_edits.length) {
      addMessage("system", `Applied ${result.applied_edits.length} edit(s). The document is now at version ${result.current_version}.`);
      await refreshAfterEdit();
    }
  } catch (error) {
    thinking.remove();
    addMessage("error", `Error: ${error.message}`);
  } finally {
    setBusy(false);
    input.focus();
  }
});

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
    card.appendChild(el(
      "div", "meta",
      `${edit.edit_id} · page ${edit.page_number}${edit.reason ? " · " + edit.reason : ""}`
    ));

    const diff = el("div", "diff");
    diff.appendChild(el("del", null, edit.old_text));
    diff.appendChild(document.createTextNode("  →  "));
    diff.appendChild(el("ins", null, edit.new_text));
    card.appendChild(diff);

    const actions = el("div", "actions");
    const apply = el("button", "small", "Apply");
    apply.addEventListener("click", () => applyEdits([edit.edit_id]));
    const reject = el("button", "danger small", "Reject");
    reject.addEventListener("click", () => rejectEdits([edit.edit_id]));
    actions.append(apply, reject);
    card.appendChild(actions);

    list.appendChild(card);
  }
  setBusy(state.busy);
}

async function applyEdits(editIds) {
  if (!state.sessionId || state.busy) return;
  setBusy(true);
  try {
    const result = await postJson(`/agent/sessions/${state.sessionId}/edits/apply`, { edit_ids: editIds });
    const applied = (result.applied || []).map((e) => e.edit_id);
    const failed = result.failed || [];

    if (applied.length) {
      let note = `Applied ${applied.join(", ")}. The document is now at version ${result.version}.`;
      if (result.reindexed === false) note += " (Search index update failed; search may show old text.)";
      addMessage("system", note);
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
  if (!state.sessionId || state.busy) return;
  setBusy(true);
  try {
    const result = await postJson(`/agent/sessions/${state.sessionId}/edits/discard`, { edit_ids: editIds });
    if (result.discarded && result.discarded.length) {
      addMessage("system", `Rejected ${result.discarded.join(", ")}. The document was not changed.`);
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

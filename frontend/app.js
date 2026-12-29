/* ═══════════════════════════════════════════════════════════
   ECE Lecture RAG — Chat UI Controller
   ═══════════════════════════════════════════════════════════ */

const $ = (id) => document.getElementById(id);

const el = {
  // Sidebar
  subjectSelect:      $("subjectSelect"),
  modeSelect:         $("modeSelect"),
  topKInput:          $("topKInput"),
  thresholdInput:     $("thresholdInput"),
  firstStageInput:    $("firstStageInput"),
  strictGroundingChk: $("strictGroundingChk"),
  evaluateChk:        $("evaluateChk"),
  healthBadge:        $("healthBadge"),
  healthBadgeMobile:  $("healthBadgeMobile"),
  healthText:         $("healthText"),
  openIngestBtn:      $("openIngestBtn"),
  menuToggle:         $("menuToggle"),
  sidebar:            $("sidebar"),

  // Chat area
  welcomeScreen:      $("welcomeScreen"),
  chatMessages:       $("chatMessages"),
  queryForm:          $("queryForm"),
  queryInput:         $("queryInput"),
  submitBtn:          $("submitBtn"),
  formError:          $("formError"),

  // Details panel
  detailsPanel:       $("detailsPanel"),
  closeDetails:       $("closeDetails"),
  evalSection:        $("evalSection"),
  evalVerdictBadge:   $("evalVerdictBadge"),
  evalGroundedness:   $("evalGroundedness"),
  evalRelevance:      $("evalRelevance"),
  evalCitationVal:    $("evalCitationVal"),
  evalRefusalOk:      $("evalRefusalOk"),
  evalOverall:        $("evalOverall"),
  evalRationale:      $("evalRationale"),
  evalUnsupportedBox: $("evalUnsupportedBox"),
  evalUnsupportedList:$("evalUnsupportedList"),
  sourcesSection:     $("sourcesSection"),
  chunkCountLabel:    $("chunkCountLabel"),
  latencySummary:     $("latencySummary"),
  chunksList:         $("chunksList"),

  // Ingest modal
  ingestModalBackdrop:  $("ingestModalBackdrop"),
  closeIngestBtn:       $("closeIngestBtn"),
  cancelIngestBtn:      $("cancelIngestBtn"),
  ingestForm:           $("ingestForm"),
  ingestSubjectInput:   $("ingestSubjectInput"),
  ingestStrategySelect: $("ingestStrategySelect"),
  ingestProviderSelect: $("ingestProviderSelect"),
  fixedChunkOptions:    $("fixedChunkOptions"),
  ingestChunkSize:      $("ingestChunkSize"),
  ingestChunkOverlap:   $("ingestChunkOverlap"),
  ingestContinuousChk:  $("ingestContinuousChk"),
  folderInput:          $("folderInput"),
  filesInput:           $("filesInput"),
  selectedFilesInfo:    $("selectedFilesInfo"),
  ingestStatus:         $("ingestStatus"),
  runIngestBtn:         $("runIngestBtn"),
};

let pendingUploadFiles = [];
let messageCount = 0;

/* ── Helpers ── */

function esc(str) {
  return String(str).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}

function renderMarkdown(md) {
  const raw = String(md || "");
  const codeBlocks = [];
  const withPH = raw.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const i = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${esc(lang||"text")}">${esc(code.trimEnd())}</code></pre>`);
    return `\0CB_${i}\0`;
  });

  let html = esc(withPH);
  html = html.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/^### (.+)$/gm, "<h4>$1</h4>");
  html = html.replace(/^## (.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^(?:-|\*) (.+)$/gm, "<li>$1</li>");
  html = html.replace(/(<li>.*<\/li>\n?)+/g, m => `<ul>${m}</ul>`);
  html = html.replace(/\[(\d+)\]/g, '<button type="button" class="cite-pill" data-cite-idx="$1">[$1]</button>');

  html = html.split(/\n{2,}/).map(block => {
    const t = block.trim();
    if (!t) return "";
    if (/^<(ul|h3|h4|pre|\0CB)/.test(t)) return t;
    return `<p>${t.replace(/\n/g,"<br/>")}</p>`;
  }).join("");

  html = html.replace(/\0CB_(\d+)\0/g, (_, i) => codeBlocks[Number(i)] || "");
  return html;
}

function showError(msg) {
  el.formError.textContent = msg;
  el.formError.classList.remove("hidden");
}

function clearError() {
  el.formError.textContent = "";
  el.formError.classList.add("hidden");
  el.subjectSelect.classList.remove("invalid-field");
}

function autoResize(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = Math.min(textarea.scrollHeight, 150) + "px";
}

/* ── Health & Options ── */

async function loadOptions(preserveSelection = true) {
  const prev = preserveSelection ? el.subjectSelect.value : "";
  try {
    const res = await fetch("/api/options");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    el.subjectSelect.innerHTML = '<option value="">Select subject…</option>';
    for (const s of data.subjects || []) {
      const opt = document.createElement("option");
      opt.value = s.subject_id;
      opt.textContent = `${s.subject_id} (${s.chunk_count} slides)`;
      el.subjectSelect.appendChild(opt);
    }

    if (prev && [...el.subjectSelect.options].some(o => o.value === prev)) {
      el.subjectSelect.value = prev;
    }

    setStatus(true, "Connected — Baseline Ready");
  } catch (err) {
    setStatus(false, "Connection Error");
    showError(`Backend unreachable: ${err.message}`);
  }
}

function setStatus(ok, text) {
  el.healthBadge.className = `status-dot${ok ? " ok" : ""}`;
  if (el.healthBadgeMobile) el.healthBadgeMobile.className = `status-dot${ok ? " ok" : ""}`;
  el.healthText.textContent = text;
}

/* ── Chat Messages ── */

function addUserMessage(text) {
  el.welcomeScreen.classList.add("hidden");
  el.chatMessages.classList.remove("hidden");

  const row = document.createElement("div");
  row.className = "msg-row user";
  row.innerHTML = `
    <div class="msg-avatar user-av">You</div>
    <div class="msg-bubble user-bubble">${esc(text)}</div>
  `;
  el.chatMessages.appendChild(row);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

function addTypingIndicator() {
  const row = document.createElement("div");
  row.className = "msg-row";
  row.id = "typing-indicator";
  row.innerHTML = `
    <div class="msg-avatar bot-av">🎓</div>
    <div class="msg-bubble bot-bubble typing-indicator">
      <span></span><span></span><span></span>
    </div>
  `;
  el.chatMessages.appendChild(row);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
}

function removeTypingIndicator() {
  const ti = document.getElementById("typing-indicator");
  if (ti) ti.remove();
}

function addBotMessage(data) {
  messageCount++;
  removeTypingIndicator();

  const row = document.createElement("div");
  row.className = "msg-row";

  // Build bubble content
  let bubbleHTML = "";

  // Refusal banner
  if (data.refused) {
    const reason = data.refusal_reason || "Retrieved slides did not contain sufficient evidence.";
    bubbleHTML += `
      <div class="refusal-banner">
        <strong>⚠ Refusal — Insufficient Evidence</strong>
        <p>${esc(reason)}</p>
      </div>
    `;
  }

  // Answer body
  bubbleHTML += `<div class="answer-body">${renderMarkdown(data.answer)}</div>`;

  // Citation chips
  const citations = data.citations || [];
  if (citations.length > 0) {
    bubbleHTML += `<div class="citation-chips">`;
    for (const c of citations) {
      bubbleHTML += `<button type="button" class="citation-badge" data-cite-idx="${c.citation_index}">[${c.citation_index}] ${esc(c.document)} · Slide ${esc(c.page)}</button>`;
    }
    bubbleHTML += `</div>`;
  }

  // Meta chips
  const tokens = data.token_usage?.total_tokens ? `${data.token_usage.total_tokens} tok` : "";
  const m = data.metrics || {};
  const chips = [
    `${data.mode}`,
    `K=${data.top_k}`,
    `${Math.round(m.total_ms || 0)}ms`,
    tokens,
  ].filter(Boolean);
  bubbleHTML += `<div class="msg-meta">${chips.map(c => `<span class="meta-chip">${esc(c)}</span>`).join("")}</div>`;

  // Action buttons
  bubbleHTML += `
    <div class="msg-actions">
      <button type="button" class="msg-action-btn view-sources-btn" data-msg-id="${messageCount}">📄 Sources (${(data.retrieved_chunks||[]).length})</button>
      ${data.evaluation ? `<button type="button" class="msg-action-btn view-eval-btn" data-msg-id="${messageCount}">📊 Evaluation</button>` : ""}
    </div>
  `;

  row.innerHTML = `
    <div class="msg-avatar bot-av">🎓</div>
    <div class="msg-bubble bot-bubble">${bubbleHTML}</div>
  `;

  el.chatMessages.appendChild(row);
  el.chatMessages.scrollTop = el.chatMessages.scrollHeight;

  // Wire cite-pill clicks
  row.querySelectorAll(".cite-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      openDetailsPanel();
      highlightChunk(btn.dataset.citeIdx);
    });
  });
  row.querySelectorAll(".citation-badge").forEach(btn => {
    btn.addEventListener("click", () => {
      openDetailsPanel();
      highlightChunk(btn.dataset.citeIdx);
    });
  });

  // Wire action buttons
  row.querySelectorAll(".view-sources-btn").forEach(btn => {
    btn.addEventListener("click", () => openDetailsPanel());
  });
  row.querySelectorAll(".view-eval-btn").forEach(btn => {
    btn.addEventListener("click", () => openDetailsPanel());
  });

  // Store latest data for details panel
  window._latestResponse = data;
  updateDetailsPanel(data);
}

/* ── Details Panel ── */

function openDetailsPanel() {
  el.detailsPanel.classList.remove("hidden");
}

function closeDetailsPanel() {
  el.detailsPanel.classList.add("hidden");
}

function highlightChunk(idx) {
  el.chunksList.querySelectorAll(".chunk-item").forEach(c => c.classList.remove("highlight"));
  const target = document.getElementById(`chunk-card-${idx}`);
  if (target) {
    target.classList.add("highlight");
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function updateDetailsPanel(data) {
  // Evaluation
  if (data.evaluation) {
    const ev = data.evaluation;
    el.evalSection.classList.remove("hidden");
    el.evalVerdictBadge.textContent = ev.verdict;
    el.evalVerdictBadge.className = `verdict-badge verdict-${ev.verdict}`;
    el.evalGroundedness.textContent = `${Math.round(ev.groundedness_score * 100)}%`;
    el.evalRelevance.textContent = `${Math.round(ev.relevance_score * 100)}%`;
    el.evalCitationVal.textContent = `${Math.round(ev.citation_validity * 100)}%`;
    el.evalRefusalOk.textContent = ev.refusal_appropriate ? "✓ Appropriate" : "✗ Mismatch";
    el.evalOverall.textContent = `${Math.round(ev.overall_score * 100)}%`;
    el.evalRationale.textContent = `${ev.rationale} (${ev.judge_model}, ${ev.evaluation_latency_ms.toFixed(0)}ms)`;

    if (ev.unsupported_claims && ev.unsupported_claims.length > 0) {
      el.evalUnsupportedBox.classList.remove("hidden");
      el.evalUnsupportedList.innerHTML = ev.unsupported_claims.map(u => `<li>${esc(u)}</li>`).join("");
    } else {
      el.evalUnsupportedBox.classList.add("hidden");
    }
  } else {
    el.evalSection.classList.add("hidden");
  }

  // Sources
  const chunks = data.retrieved_chunks || [];
  const citedSet = new Set((data.citations || []).map(c => c.citation_index));
  el.chunkCountLabel.textContent = String(chunks.length);
  const m = data.metrics || {};
  el.latencySummary.textContent = `Ret ${m.retrieval_ms??0}ms · Gen ${m.generation_ms??0}ms`;

  if (chunks.length === 0) {
    el.chunksList.innerHTML = '<p class="files-info">No matching slides retrieved.</p>';
  } else {
    el.chunksList.innerHTML = chunks.map((ch, i) => {
      const idx = i + 1;
      const isCited = citedSet.has(idx);
      const scores = [];
      if (ch.similarity > 0) scores.push(`sim=${ch.similarity.toFixed(3)}`);
      if (ch.bm25_score != null) scores.push(`bm25=${ch.bm25_score.toFixed(2)}`);
      if (ch.rrf_score != null) scores.push(`rrf=${ch.rrf_score.toFixed(4)}`);
      if (ch.rerank_score != null) scores.push(`rerank=${ch.rerank_score.toFixed(3)}`);
      return `
        <div id="chunk-card-${idx}" class="chunk-item${isCited ? " cited" : ""}">
          <div class="chunk-header">
            <span class="chunk-title">[${idx}] ${esc(ch.document)} · Slide ${esc(ch.page)}${isCited ? " · Cited" : ""}</span>
            <span class="chunk-score">${esc(scores.join(" | ") || "—")}</span>
          </div>
          <pre class="chunk-text">${esc(ch.text)}</pre>
        </div>
      `;
    }).join("");
  }
}

/* ── Query Submission ── */

el.queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();

  const query = el.queryInput.value.trim();
  const subjectId = el.subjectSelect.value.trim();

  if (!subjectId) {
    el.subjectSelect.classList.add("invalid-field");
    showError("Please select a Subject in the sidebar before querying.");
    return;
  }
  if (!query) {
    showError("Please enter a question.");
    return;
  }

  addUserMessage(query);
  el.queryInput.value = "";
  autoResize(el.queryInput);
  el.submitBtn.disabled = true;
  addTypingIndicator();

  try {
    const payload = {
      query,
      subject_id: subjectId,
      mode: el.modeSelect.value,
      top_k: Number(el.topKInput.value) || 3,
      first_stage_k: Number(el.firstStageInput.value) || 25,
      threshold: Number(el.thresholdInput.value) || 0.0,
      strict_grounding: el.strictGroundingChk.checked,
      evaluate_response: el.evaluateChk.checked,
    };

    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    addBotMessage(data);
  } catch (err) {
    removeTypingIndicator();
    showError(`Query failed: ${err.message}`);
  } finally {
    el.submitBtn.disabled = false;
  }
});

/* ── Textarea auto-resize + Enter to send ── */

el.queryInput.addEventListener("input", () => autoResize(el.queryInput));

el.queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    el.queryForm.requestSubmit();
  }
});

/* ── Sample chips ── */

document.querySelectorAll(".sample-chip").forEach(chip => {
  chip.addEventListener("click", () => {
    el.queryInput.value = chip.dataset.q || "";
    el.queryInput.focus();
    autoResize(el.queryInput);
  });
});

/* ── Details panel close ── */

el.closeDetails.addEventListener("click", closeDetailsPanel);

/* ── Mobile sidebar toggle ── */

if (el.menuToggle) {
  el.menuToggle.addEventListener("click", () => {
    el.sidebar.classList.toggle("open");
  });
}

/* ── Ingestion Modal ── */

function openModal() {
  el.ingestModalBackdrop.classList.remove("hidden");
  el.ingestModalBackdrop.setAttribute("aria-hidden", "false");
}

function closeModal() {
  el.ingestModalBackdrop.classList.add("hidden");
  el.ingestModalBackdrop.setAttribute("aria-hidden", "true");
}

el.openIngestBtn.addEventListener("click", openModal);
el.closeIngestBtn.addEventListener("click", closeModal);
el.cancelIngestBtn.addEventListener("click", closeModal);
el.ingestModalBackdrop.addEventListener("click", (e) => {
  if (e.target === el.ingestModalBackdrop) closeModal();
});

el.ingestStrategySelect.addEventListener("change", () => {
  if (el.ingestStrategySelect.value === "slide_level" || el.ingestStrategySelect.value === "multimodal") {
    el.fixedChunkOptions.classList.add("hidden");
  } else {
    el.fixedChunkOptions.classList.remove("hidden");
  }
});

function handleFileSelection(fileList) {
  const valid = [...fileList].filter(f => /\.(pdf|zip)$/i.test(f.name) && !f.name.startsWith("._"));
  pendingUploadFiles = valid;
  if (valid.length === 0) {
    el.selectedFilesInfo.textContent = "No valid PDF or ZIP files found.";
  } else {
    const names = valid.slice(0, 3).map(f => f.name).join(", ");
    const extra = valid.length > 3 ? ` (+${valid.length - 3} more)` : "";
    el.selectedFilesInfo.textContent = `${valid.length} file(s): ${names}${extra}`;
  }
}

el.folderInput.addEventListener("change", (e) => handleFileSelection(e.target.files));
el.filesInput.addEventListener("change", (e) => handleFileSelection(e.target.files));

el.ingestForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.ingestStatus.className = "ingest-status hidden";

  const subjectId = el.ingestSubjectInput.value.trim();
  if (!subjectId) {
    el.ingestStatus.textContent = "Target Subject ID is required.";
    el.ingestStatus.className = "ingest-status error";
    return;
  }
  if (pendingUploadFiles.length === 0) {
    el.ingestStatus.textContent = "Please choose files to ingest.";
    el.ingestStatus.className = "ingest-status error";
    return;
  }

  const formData = new FormData();
  formData.append("subject_id", subjectId);
  formData.append("chunk_strategy", el.ingestStrategySelect.value);
  formData.append("chunk_size", el.ingestChunkSize.value || "1000");
  formData.append("chunk_overlap", el.ingestChunkOverlap.value || "200");
  formData.append("continuous", String(el.ingestContinuousChk.checked));
  formData.append("provider", el.ingestProviderSelect.value);
  for (const file of pendingUploadFiles) {
    formData.append("files", file, file.name);
  }

  el.runIngestBtn.disabled = true;
  el.ingestStatus.textContent = `Ingesting ${pendingUploadFiles.length} file(s)…`;
  el.ingestStatus.className = "ingest-status";

  try {
    const res = await fetch("/api/ingest/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    el.ingestStatus.textContent = `✓ Processed ${data.files_processed} PDF(s) → ${data.total_inserted} chunks inserted, ${data.total_skipped} skipped.`;
    el.ingestStatus.className = "ingest-status success";
    await loadOptions(false);
    if ([...el.subjectSelect.options].some(o => o.value === data.subject_id)) {
      el.subjectSelect.value = data.subject_id;
    }
  } catch (err) {
    el.ingestStatus.textContent = `Error: ${err.message}`;
    el.ingestStatus.className = "ingest-status error";
  } finally {
    el.runIngestBtn.disabled = false;
  }
});

/* ── Init ── */
loadOptions(false);

/* Research Brief Generator Frontend Application */

const PRESETS = {
  banking: {
    topic: "Indian Banking and Financial Sector",
    geography: "India",
    period: "Latest available information",
    areas: [
      "Credit growth",
      "Asset quality",
      "Profitability",
      "Financial stability",
      "Major developments",
      "Risks and challenges",
      "Future outlook",
    ].join("\n"),
  },
  macro: {
    topic: "India Macroeconomic Outlook and GDP Growth",
    geography: "India",
    period: "FY25–FY27",
    areas: [
      "Real GDP growth",
      "Inflation and monetary policy",
      "Fiscal deficit and public debt",
      "External sector and current account",
      "Risks and medium-term outlook",
    ].join("\n"),
  },
  trade: {
    topic: "India Trade Opportunities and Export Competitiveness",
    geography: "India",
    period: "Latest available information",
    areas: [
      "Merchandise and services exports",
      "Global value chain participation",
      "Trade policy and tariffs",
      "Sectoral opportunities",
      "Key risks and outlook",
    ].join("\n"),
  },
};

let currentRun = null;
let pollTimer = null;
let sourceFilter = "all";
let evidenceFilter = "all";

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showError(msg) {
  const box = document.getElementById("form-error");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

async function fetchJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
  }
  return data;
}

async function refreshHealth() {
  try {
    const h = await fetchJson("/api/health");
    const kbPill = document.getElementById("kb-status-pill");
    const llmPill = document.getElementById("llm-status-pill");
    kbPill.textContent = `KB: ${h.indexed_pdf_sources}/${h.input_pdf_files} PDFs (${h.total_passages} passages)`;
    kbPill.className = `pill ${h.indexed_pdf_sources >= h.input_pdf_files && h.input_pdf_files > 0 ? "pill-ok" : "pill-warn"}`;

    llmPill.textContent = h.groq_configured
      ? `Groq: Configured (${h.groq_model})`
      : "Groq: API Key Missing";
    llmPill.className = `pill ${h.groq_configured ? "pill-ok" : "pill-warn"}`;
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

async function loadKnowledgeBase() {
  try {
    const data = await fetchJson("/api/knowledge-base");
    const tbody = document.getElementById("kb-tbody");
    const pdfs = (data.sources || []).filter((s) => s.source_category === "uploaded_pdf");
    if (!pdfs.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted-text">No PDFs indexed yet. Click "Index PDFs" in the top bar.</td></tr>';
      return;
    }
    tbody.innerHTML = pdfs
      .map(
        (s) => `
      <tr>
        <td><a href="/api/pdfs/${encodeURIComponent(s.original_filename)}" target="_blank">${escapeHtml(s.original_filename)}</a></td>
        <td><strong>${escapeHtml(s.title)}</strong></td>
        <td>${escapeHtml(s.publisher)}</td>
        <td>${escapeHtml(s.publication_date || "Unknown")}</td>
        <td>${s.page_count ?? "-"}</td>
        <td>${s.passage_count ?? 0}</td>
        <td class="muted-text">${escapeHtml(s.retrieval_note || s.retrieval_status)}</td>
      </tr>`
      )
      .join("");
  } catch (err) {
    console.error("KB load error:", err);
  }
}

async function loadRecentRuns() {
  try {
    const data = await fetchJson("/api/research");
    const container = document.getElementById("recent-runs-list");
    const runs = data.runs || [];
    if (!runs.length) {
      container.innerHTML = '<div class="muted-text">No runs recorded yet.</div>';
      return;
    }
    container.innerHTML = runs
      .slice(0, 8)
      .map(
        (r) => `
      <button type="button" class="recent-run-btn" data-run-id="${escapeHtml(r.run_id)}">
        <div><strong>${escapeHtml(r.topic)}</strong></div>
        <div class="muted-text">${escapeHtml(r.geography)} · ${escapeHtml(r.status)} · ${escapeHtml(r.run_id)}</div>
      </button>`
      )
      .join("");

    container.querySelectorAll(".recent-run-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadRun(btn.dataset.runId));
    });
  } catch (err) {
    console.error("Failed loading recent runs:", err);
  }
}

async function loadRun(runId) {
  try {
    const run = await fetchJson(`/api/research/${encodeURIComponent(runId)}`);
    renderRunState(run);
  } catch (err) {
    showError(err.message);
  }
}

function updateProgressStages(run) {
  const badge = document.getElementById("run-status-badge");
  badge.textContent = run.status.toUpperCase();
  badge.className = `badge ${
    run.status === "completed" ? "badge-ok" : run.status === "failed" ? "badge-err" : "badge-info"
  }`;

  const stageItems = document.querySelectorAll("#progress-stages li");
  const latestByStage = {};
  (run.progress || []).forEach((ev) => {
    latestByStage[ev.stage] = ev;
  });

  stageItems.forEach((li) => {
    const st = latestByStage[li.dataset.stage];
    li.className = st ? st.status : "";
  });

  const logEl = document.getElementById("live-log");
  if (run.progress && run.progress.length) {
    logEl.innerHTML = run.progress
      .slice(-5)
      .map((ev) => `<div><strong>[${escapeHtml(ev.stage)}]</strong> ${escapeHtml(ev.message)}</div>`)
      .join("");
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function linkifyCitationsHtml(text, citations) {
  const citeMap = new Map((citations || []).map((c) => [c.citation_number, c]));
  const escaped = escapeHtml(text);
  return escaped.replace(/\[([0-9,\s]+)\]/g, (full, inner) => {
    const parts = inner.split(",").map((p) => p.trim());
    const rendered = parts.map((p) => {
      const n = parseInt(p, 10);
      const c = citeMap.get(n);
      if (!c) return p;
      const href = c.clickable_link || "#tab-sources";
      const title = `${c.source_title} (${c.publisher}${c.page_number ? ", p. " + c.page_number : ""})`;
      return `<a class="cite-link" href="${escapeHtml(href)}" target="_blank" rel="noopener" title="${escapeHtml(title)}">${n}</a>`;
    });
    return `[${rendered.join(", ")}]`;
  });
}

function renderBrief(run) {
  const empty = document.getElementById("brief-empty");
  const sheet = document.getElementById("brief-sheet");
  const exportBtn = document.getElementById("btn-export-pdf");

  if (!run.brief) {
    empty.classList.remove("hidden");
    sheet.classList.add("hidden");
    exportBtn.classList.add("disabled");
    exportBtn.href = "#";
    return;
  }

  const b = run.brief;
  empty.classList.add("hidden");
  sheet.classList.remove("hidden");
  if (run.status === "completed" && run.pdf_export_path) {
    exportBtn.classList.remove("disabled");
    exportBtn.href = `/api/research/${encodeURIComponent(run.run_id)}/export-pdf`;
  } else {
    exportBtn.classList.add("disabled");
  }

  const kpisHtml = (b.key_metrics || [])
    .map(
      (km) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(km.label)}</div>
        <div class="kpi-value">${linkifyCitationsHtml(`${km.value} ${km.citation_ref || ""}`, b.citations)}</div>
        <div class="kpi-period">${escapeHtml(km.period)}</div>
      </div>`
    )
    .join("");

  const sectionsHtml = (b.sections || [])
    .map(
      (sec) => `
      <div class="brief-section">
        <h3>${escapeHtml(sec.heading)}</h3>
        <ul>
          ${(sec.bullets || []).map((bul) => `<li>${linkifyCitationsHtml(bul, b.citations)}</li>`).join("")}
        </ul>
      </div>`
    )
    .join("");

  const gapsHtml =
    b.conflicts_and_gaps && b.conflicts_and_gaps.length
      ? `
      <div class="brief-section">
        <h3>Evidence Reconciliation &amp; Data Gaps</h3>
        <ul>
          ${b.conflicts_and_gaps.map((g) => `<li>${linkifyCitationsHtml(g, b.citations)}</li>`).join("")}
        </ul>
      </div>`
      : "";

  const registerHtml = (b.citations || [])
    .map((c) => {
      const catBadge =
        c.source_category === "uploaded_pdf"
          ? '<span class="badge badge-navy">Uploaded PDF</span>'
          : '<span class="badge badge-info">Internet</span>';
      const locText =
        c.source_category === "uploaded_pdf"
          ? `${c.original_filename || ""}${c.page_number ? ", p. " + c.page_number : " (page unestablished)"}`
          : c.original_url || "";
      const linkHtml = c.clickable_link
        ? `<a href="${escapeHtml(c.clickable_link)}" target="_blank" rel="noopener">${escapeHtml(c.source_title)}</a>`
        : escapeHtml(c.source_title);
      return `<div class="cite-item"><strong>[${c.citation_number}]</strong> ${catBadge} ${linkHtml} — ${escapeHtml(c.publisher)}${c.publication_date ? ` (${escapeHtml(c.publication_date)})` : ""} <span class="muted-text">[${escapeHtml(locText)}]</span></div>`;
    })
    .join("");

  const cv = b.citation_validation || {};
  const cvBadge = cv.passed
    ? `<span class="badge badge-ok">Citation Check Passed: ${cv.verified_numerical_claims}/${cv.total_numerical_claims} numerical claims verified</span>`
    : `<span class="badge badge-warn">Citation Check: ${cv.verified_numerical_claims || 0}/${cv.total_numerical_claims || 0} verified (${(cv.uncited_claims || []).length} uncited, ${(cv.unmatched_numbers || []).length} unmatched)</span>`;

  sheet.innerHTML = `
    <div class="brief-banner">
      <h2>${escapeHtml(b.title)}</h2>
      <div class="brief-meta">${escapeHtml(b.subtitle)} · Geography: ${escapeHtml(b.geography)} · Period: ${escapeHtml(b.research_period)} · Generated: ${escapeHtml(b.generated_at)}</div>
    </div>
    <div class="brief-body">
      ${kpisHtml ? `<div class="kpi-grid">${kpisHtml}</div>` : ""}
      <div class="brief-section">
        <h3>Executive Summary</h3>
        <p>${linkifyCitationsHtml(b.executive_summary, b.citations)}</p>
      </div>
      ${sectionsHtml}
      ${gapsHtml}
    </div>
    <div class="brief-register">
      <h4>Sources &amp; Clickable Citations</h4>
      ${registerHtml || '<div class="muted-text">No citations attached.</div>'}
    </div>
    <div class="validation-strip">
      <div>${cvBadge}</div>
      <div class="muted-text">Model: ${escapeHtml(b.model_used)}</div>
    </div>
  `;
}

function renderSources(run) {
  const sources = run.sources || [];
  document.getElementById("count-sources").textContent = String(sources.length);

  const filtered =
    sourceFilter === "all" ? sources : sources.filter((s) => s.source_category === sourceFilter);
  const pdfCount = sources.filter((s) => s.source_category === "uploaded_pdf").length;
  const webCount = sources.filter((s) => s.source_category === "internet").length;
  document.getElementById("sources-summary").textContent =
    `${pdfCount} Uploaded PDFs · ${webCount} Internet Sources`;

  const tbody = document.getElementById("sources-tbody");
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted-text">No sources match this filter.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map((s) => {
      const catBadge =
        s.source_category === "uploaded_pdf"
          ? '<span class="badge badge-navy">Uploaded PDF</span>'
          : '<span class="badge badge-info">Internet</span>';
      const statusCls =
        s.retrieval_status === "extracted"
          ? "badge-ok"
          : s.retrieval_status === "paywalled_or_blocked"
          ? "badge-warn"
          : "badge-err";
      const locHtml =
        s.source_category === "uploaded_pdf"
          ? `<a href="/api/pdfs/${encodeURIComponent(s.original_filename || "")}" target="_blank">${escapeHtml(s.original_filename || "")}</a> (${s.page_count || 0} pages)`
          : s.original_url
          ? `<a href="${escapeHtml(s.original_url)}" target="_blank" rel="noopener">${escapeHtml(s.original_url.slice(0, 65))}${s.original_url.length > 65 ? "..." : ""}</a>`
          : "-";

      return `
      <tr>
        <td>${catBadge}</td>
        <td><strong>${escapeHtml(s.title)}</strong><div class="muted-text">${escapeHtml(s.source_type)}</div></td>
        <td>${escapeHtml(s.publisher)}</td>
        <td>${escapeHtml(s.publication_date || "-")}<div class="muted-text">${escapeHtml(s.reporting_period || "")}</div></td>
        <td>${locHtml}</td>
        <td><span class="badge ${statusCls}">${escapeHtml(s.retrieval_status)}</span><div class="muted-text">${escapeHtml(s.retrieval_note || "")}</div></td>
      </tr>`;
    })
    .join("");
}

function renderEvidence(run) {
  const facts = run.facts || [];
  const conflicts = run.conflicts || [];
  document.getElementById("count-evidence").textContent = String(facts.length);

  const conflictsPanel = document.getElementById("conflicts-panel");
  if (conflicts.length) {
    conflictsPanel.classList.remove("hidden");
    conflictsPanel.innerHTML =
      `<strong>Detected Conflicts / Figure Differences (${conflicts.length}):</strong>` +
      conflicts
        .map(
          (c) =>
            `<div style="margin-top:6px;"><strong>${escapeHtml(c.conflict_id)} (${escapeHtml(c.indicator)}):</strong> ${escapeHtml(c.reason)} — ` +
            c.values_summary
              .map((v) => `${v.value}${v.unit ? " " + v.unit : ""} [${v.period || "N/A"}, ${v.source_title}]`)
              .join(" vs. ") +
            `</div>`
        )
        .join("");
  } else {
    conflictsPanel.classList.add("hidden");
  }

  const query = (document.getElementById("evidence-search").value || "").toLowerCase().trim();
  const filtered = facts.filter((f) => {
    if (evidenceFilter !== "all" && f.verification_status !== evidenceFilter) return false;
    if (query) {
      const hay = `${f.claim_or_indicator} ${f.numerical_value ?? ""} ${f.source_title} ${f.supporting_passage}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  const tbody = document.getElementById("evidence-tbody");
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="muted-text">No extracted facts match this filter.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map((f) => {
      const stCls =
        f.verification_status === "verified"
          ? "badge-ok"
          : f.verification_status === "derived"
          ? "badge-info"
          : f.verification_status === "flagged"
          ? "badge-warn"
          : "badge-err";
      const valDisplay = f.is_numerical
        ? `<strong>${escapeHtml(f.numerical_value)}</strong> ${escapeHtml(f.unit || "")} ${escapeHtml(f.currency || "")}`
        : '<span class="muted-text">Qualitative</span>';
      const refHtml =
        f.source_category === "uploaded_pdf" && f.local_file_reference
          ? `<a href="/api/pdfs/${encodeURIComponent(f.local_file_reference)}${f.pdf_page_number ? "#page=" + f.pdf_page_number : ""}" target="_blank">${escapeHtml(f.source_title)} (p. ${f.pdf_page_number ?? "?"})</a>`
          : f.original_url
          ? `<a href="${escapeHtml(f.original_url)}" target="_blank" rel="noopener">${escapeHtml(f.source_title)}</a>`
          : escapeHtml(f.source_title);

      return `
      <tr>
        <td><code>${escapeHtml(f.fact_id)}</code></td>
        <td>
          <strong>${escapeHtml(f.claim_or_indicator)}</strong>
          <details>
            <summary class="muted-text" style="cursor:pointer;">Inspect supporting passage &amp; notes</summary>
            <div class="passage-preview">${escapeHtml(f.supporting_passage)}</div>
            ${f.formula ? `<div class="muted-text" style="margin-top:4px;">Formula: <code>${escapeHtml(f.formula)}</code></div>` : ""}
            ${(f.validation_notes || []).length ? `<div class="muted-text" style="margin-top:4px;">Notes: ${escapeHtml(f.validation_notes.join(" | "))}</div>` : ""}
          </details>
        </td>
        <td>${valDisplay}</td>
        <td>${escapeHtml(f.reporting_period || "-")}<div class="muted-text">${escapeHtml(f.temporal_type)}</div></td>
        <td>${refHtml}<div class="muted-text">${escapeHtml(f.publisher)}</div></td>
        <td><span class="badge ${stCls}">${escapeHtml(f.verification_status)}</span></td>
      </tr>`;
    })
    .join("");
}

function renderChecklistAndMetrics(run) {
  const cBox = document.getElementById("checklist-container");
  const qs = run.checklist || [];
  if (!qs.length) {
    cBox.innerHTML = '<div class="muted-text">No questions planned yet.</div>';
  } else {
    cBox.innerHTML = qs
      .map((q) => {
        const cls =
          q.status === "evidence_validated"
            ? "badge-ok"
            : q.status === "insufficient_information"
            ? "badge-warn"
            : "badge-info";
        return `
        <div style="padding:8px 0; border-bottom:1px solid var(--border);">
          <div><strong>${escapeHtml(q.question_id)} · ${escapeHtml(q.area)}</strong> <span class="badge ${cls}">${escapeHtml(q.status)}</span></div>
          <div style="font-size:13px;">${escapeHtml(q.question)}</div>
          ${q.notes ? `<div class="muted-text">${escapeHtml(q.notes)}</div>` : ""}
        </div>`;
      })
      .join("");
  }

  const mBox = document.getElementById("metrics-container");
  const m = run.metrics || {};
  const rows = [
    ["Initial PDF Extraction", m.initial_pdf_extraction_sec],
    ["BM25 + FAISS Indexing", m.indexing_sec],
    ["Internet Source Discovery", m.internet_discovery_sec],
    ["Web/PDF Retrieval & Extraction", m.source_retrieval_extraction_sec],
    ["Hybrid RAG Retrieval", m.hybrid_retrieval_sec],
    ["Structured Fact Extraction", m.fact_extraction_sec],
    ["Evidence & Conflict Validation", m.validation_sec],
    ["Brief Synthesis & PDF Export", m.brief_generation_sec],
    ["Total Pipeline Time", m.total_sec],
  ];
  mBox.innerHTML = `
    <table class="data-table">
      <thead><tr><th>Pipeline Stage</th><th>Measured Time (s)</th></tr></thead>
      <tbody>
        ${rows.map(([label, val]) => `<tr><td>${escapeHtml(label)}</td><td><strong>${Number(val || 0).toFixed(3)} s</strong></td></tr>`).join("")}
      </tbody>
    </table>`;
}

function renderRunState(run) {
  currentRun = run;
  updateProgressStages(run);
  renderBrief(run);
  renderSources(run);
  renderEvidence(run);
  renderChecklistAndMetrics(run);

  if (run.status === "failed" && run.error) {
    showError(run.error);
  }
}

async function pollRun(runId) {
  if (pollTimer) clearInterval(pollTimer);
  const btn = document.getElementById("btn-generate");

  const tick = async () => {
    try {
      const run = await fetchJson(`/api/research/${encodeURIComponent(runId)}`);
      renderRunState(run);
      if (run.status === "completed" || run.status === "failed") {
        clearInterval(pollTimer);
        pollTimer = null;
        btn.disabled = false;
        btn.textContent = "Generate Research Brief";
        refreshHealth();
        loadRecentRuns();
        loadKnowledgeBase();
      }
    } catch (err) {
      clearInterval(pollTimer);
      pollTimer = null;
      btn.disabled = false;
      btn.textContent = "Generate Research Brief";
      showError(err.message);
    }
  };

  await tick();
  pollTimer = setInterval(tick, 1400);
}

// Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  refreshHealth();
  loadKnowledgeBase();
  loadRecentRuns();

  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  // Presets
  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = PRESETS[chip.dataset.preset];
      if (!p) return;
      document.getElementById("topic").value = p.topic;
      document.getElementById("geography").value = p.geography;
      document.getElementById("period").value = p.period;
      document.getElementById("areas").value = p.areas;
    });
  });

  // Source filters
  document.querySelectorAll("[data-src-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-src-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      sourceFilter = btn.dataset.srcFilter;
      if (currentRun) renderSources(currentRun);
    });
  });

  // Evidence filters
  document.querySelectorAll("[data-ev-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-ev-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      evidenceFilter = btn.dataset.evFilter;
      if (currentRun) renderEvidence(currentRun);
    });
  });
  document.getElementById("evidence-search").addEventListener("input", () => {
    if (currentRun) renderEvidence(currentRun);
  });

  // Test Groq API button
  document.getElementById("btn-test-llm").addEventListener("click", async () => {
    const pill = document.getElementById("llm-status-pill");
    pill.textContent = "Groq: Testing...";
    try {
      const res = await fetchJson("/api/health/test-groq", { method: "POST" });
      if (res.ok) {
        pill.textContent = `Groq: Connected (${res.model})`;
        pill.className = "pill pill-ok";
        showError("");
      } else {
        pill.textContent = "Groq: Error";
        pill.className = "pill pill-warn";
        showError(res.error || "Groq API connection failed.");
      }
    } catch (err) {
      showError(err.message);
    }
  });

  // Index KB button
  document.getElementById("btn-index-kb").addEventListener("click", async () => {
    const btn = document.getElementById("btn-index-kb");
    btn.disabled = true;
    btn.textContent = "Indexing...";
    try {
      await fetchJson("/api/knowledge-base/index", { method: "POST" });
      await refreshHealth();
      await loadKnowledgeBase();
    } catch (err) {
      showError(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Index PDFs";
    }
  });

  document.getElementById("btn-reload-kb").addEventListener("click", loadKnowledgeBase);
  document.getElementById("btn-refresh-runs").addEventListener("click", loadRecentRuns);

  // Research Submit
  document.getElementById("research-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    showError("");
    const btn = document.getElementById("btn-generate");
    btn.disabled = true;
    btn.textContent = "Running Research...";

    const areasRaw = document.getElementById("areas").value;
    const areas = areasRaw
      .split(/[\n,]+/)
      .map((a) => a.trim())
      .filter(Boolean);

    const payload = {
      topic: document.getElementById("topic").value.trim(),
      geography: document.getElementById("geography").value.trim(),
      period: document.getElementById("period").value.trim(),
      areas_to_cover: areas,
      use_internet_research: document.getElementById("use-internet").checked,
    };

    try {
      const res = await fetchJson("/api/research", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      await pollRun(res.run_id);
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Generate Research Brief";
      showError(err.message);
    }
  });
});

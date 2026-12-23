const state = {
  overview: null,
  models: null,
  features: null,
  samples: [],
  currentFlowFeatures: {},
  currentSampleMeta: null,
  lastPrediction: null,
  aiReady: false,
};

const EDITABLE_FEATURES = [
  "Destination Port",
  "Flow Duration",
  "Total Fwd Packets",
  "Total Backward Packets",
  "Flow Bytes/s",
  "Flow Packets/s",
  "Packet Length Mean",
  "Packet Length Std",
  "SYN Flag Count",
  "ACK Flag Count",
  "PSH Flag Count",
  "Init_Win_bytes_forward",
];

function fmtNum(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toLocaleString();
}

function fmtPct(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "N/A";
  return (n * 100).toFixed(2) + "%";
}

function fmtScore(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Number(n).toFixed(4);
}

function sevBadge(sev) {
  const s = (sev || "LOW").toUpperCase();
  const cls = s === "CRITICAL" ? "badge-critical" : s === "HIGH" ? "badge-high" : s === "MEDIUM" ? "badge-medium" : "badge-low";
  return `<span class="badge ${cls}">${s}</span>`;
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  if (tabId === "alerts") loadAlerts();
  if (tabId === "live") {
    enterLiveTab();
  } else {
    stopLivePolling();
  }
}

document.getElementById("tabBar").addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (btn) switchTab(btn.dataset.tab);
});

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function renderConfusionMatrix(container, cm) {
  if (!cm) {
    container.innerHTML = `<div class="empty-state">No confusion matrix data</div>`;
    return;
  }
  container.innerHTML = `
    <div class="cm-grid">
      <div></div>
      <div class="card-sub" style="font-weight:700;">Pred BENIGN</div>
      <div class="card-sub" style="font-weight:700;">Pred ATTACK</div>

      <div class="card-sub" style="font-weight:700; text-align:right; padding-right:8px;">True BENIGN</div>
      <div class="cm-cell cm-tn"><strong>${fmtNum(cm.tn)}</strong><span>True Negative</span></div>
      <div class="cm-cell cm-fp"><strong>${fmtNum(cm.fp)}</strong><span>False Positive</span></div>

      <div class="card-sub" style="font-weight:700; text-align:right; padding-right:8px;">True ATTACK</div>
      <div class="cm-cell cm-fn"><strong>${fmtNum(cm.fn)}</strong><span>False Negative</span></div>
      <div class="cm-cell cm-tp"><strong>${fmtNum(cm.tp)}</strong><span>True Positive</span></div>
    </div>
  `;
}

function renderOverview() {
  const ov = state.overview;
  if (!ov) return;
  const ds = ov.dataset;
  const bestIv = ov.best_model_metrics.internal_validation;
  const ocTest = ov.ocsvm_metrics ? ov.ocsvm_metrics.test : null;
  const mon = ov.monitoring;

  document.getElementById("kpiCards").innerHTML = `
    <div class="card">
      <div class="kpi-label">CIC-IDS2017 Records</div>
      <div class="kpi-value kpi-accent">${fmtNum(ds.total_records)}</div>
      <div class="kpi-meta">${fmtPct(ds.attack_ratio)} malicious · ${ds.selected_features}/${ds.model_features} features selected</div>
    </div>
    <div class="card">
      <div class="kpi-label">Best Supervised SVM</div>
      <div class="kpi-value kpi-green">${fmtPct(bestIv.f1_score)}</div>
      <div class="kpi-meta">${ov.best_model_name} · AUC ${fmtScore(bestIv.roc_auc)}</div>
    </div>
    <div class="card">
      <div class="kpi-label">One-Class Anomaly (Test)</div>
      <div class="kpi-value" style="color:var(--purple);">${ocTest ? fmtPct(ocTest.recall) : "—"}</div>
      <div class="kpi-meta">Zero-day recall on DDoS/PortScan/Bot · FPR ${ocTest ? fmtPct(ocTest.fpr) : "—"}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Logged Alerts</div>
      <div class="kpi-value kpi-red">${fmtNum(mon.total_alerts)}</div>
      <div class="kpi-meta">${fmtNum(mon.total_flows_scanned)} live flows scanned · ${mon.severity_counts.CRITICAL} critical</div>
    </div>
  `;

  // Attack distribution bars (log scale)
  const distEntries = Object.entries(ds.label_distribution || {}).filter(([k]) => k !== "BENIGN");
  const maxLog = Math.max(...distEntries.map(([, v]) => Math.log10(v + 1)), 1);
  document.getElementById("attackDistChart").innerHTML = distEntries
    .map(([lbl, cnt]) => {
      const pct = (Math.log10(cnt + 1) / maxLog) * 100;
      return `
        <div class="bar-row">
          <div class="bar-label" title="${lbl}">${lbl}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%; background:linear-gradient(90deg,#f97316,#ef4444);"></div></div>
          <div class="bar-val">${fmtNum(cnt)}</div>
        </div>
      `;
    })
    .join("");

  // Best model confusion matrix
  updateOverviewCm();

  // Top features
  if (state.features && state.features.features) {
    const top12 = state.features.features.slice(0, 12);
    const maxF = Math.max(...top12.map((f) => f.f_score), 1);
    document.getElementById("featureChart").innerHTML = top12
      .map((f) => {
        const pct = (f.f_score / maxF) * 100;
        return `
          <div class="bar-row">
            <div class="bar-label" title="${f.name}">${f.name}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;"></div></div>
            <div class="bar-val">${fmtNum(Math.round(f.f_score))}</div>
          </div>
        `;
      })
      .join("");
  }
}

function updateOverviewCm() {
  if (!state.overview) return;
  const split = document.getElementById("overviewCmSplit").value;
  const m = state.overview.best_model_metrics[split];
  document.getElementById("overviewCmSub").textContent = `${state.overview.best_model_name} · ${split.replace("_", " ")} (${fmtNum(m.samples)} flows)`;
  renderConfusionMatrix(document.getElementById("overviewCm"), m.confusion_matrix);
  document.getElementById("overviewMetricsRow").innerHTML = `
    <div style="text-align:center;"><div class="kpi-label">Precision</div><div style="font-size:18px;font-weight:700;color:var(--accent);">${fmtPct(m.precision)}</div></div>
    <div style="text-align:center;"><div class="kpi-label">Recall</div><div style="font-size:18px;font-weight:700;color:var(--purple);">${fmtPct(m.recall)}</div></div>
    <div style="text-align:center;"><div class="kpi-label">F1-Score</div><div style="font-size:18px;font-weight:700;color:var(--green);">${fmtPct(m.f1_score)}</div></div>
    <div style="text-align:center;"><div class="kpi-label">FPR</div><div style="font-size:18px;font-weight:700;color:var(--amber);">${fmtPct(m.fpr)}</div></div>
  `;
}

document.getElementById("overviewCmSplit").addEventListener("change", updateOverviewCm);

function renderKernels() {
  if (!state.models) return;
  const split = document.getElementById("kernelSplitSelect").value;
  const tbody = document.querySelector("#kernelTable tbody");
  const rows = [];
  const barHtml = [];

  for (const [key, info] of Object.entries(state.models.models)) {
    const m = info.metrics[split];
    if (!m) continue;
    const isBest = key === state.models.best_supervised_model;
    const paramsStr = Object.entries(info.best_params || {})
      .map(([k, v]) => `${k}=${v}`)
      .join(", ");

    rows.push(`
      <tr>
        <td><strong>${info.display_name}</strong> ${isBest ? '<span class="badge badge-benign">BEST</span>' : ""}</td>
        <td><span class="mono">${info.kernel}</span></td>
        <td>${fmtPct(m.precision)}</td>
        <td>${fmtPct(m.recall)}</td>
        <td><strong>${fmtPct(m.f1_score)}</strong></td>
        <td>${fmtPct(m.accuracy)}</td>
        <td>${fmtScore(m.roc_auc)}</td>
        <td>${fmtScore(m.average_precision)}</td>
        <td>${fmtPct(m.fpr)}</td>
        <td class="mono muted" style="font-size:11.5px;">${paramsStr}</td>
      </tr>
    `);

    const f1Pct = (m.f1_score * 100).toFixed(1);
    barHtml.push(`
      <div class="bar-row" style="grid-template-columns: 220px 1fr 90px;">
        <div class="bar-label">${info.display_name}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${f1Pct}%; ${isBest ? "background:linear-gradient(90deg,#10b981,#38bdf8);" : ""}"></div></div>
        <div class="bar-val">F1 ${f1Pct}%</div>
      </div>
    `);
  }

  tbody.innerHTML = rows.join("");
  document.getElementById("kernelBarChart").innerHTML = barHtml.join("");

  // GridSearchCV cards
  const gsKeys = ["linear_svc", "poly_svc", "rbf_svc"];
  document.getElementById("gridSearchCards").innerHTML = gsKeys
    .filter((k) => state.models.models[k]?.grid_search)
    .map((k) => {
      const info = state.models.models[k];
      const gs = info.grid_search;
      const topRows = gs.results
        .slice(0, 5)
        .map(
          (r) => `
          <tr>
            <td class="mono" style="font-size:11px;">${Object.entries(r.params).map(([pk, pv]) => `${pk}=${pv}`).join(", ")}</td>
            <td class="mono">${r.mean_f1.toFixed(4)}</td>
            <td class="mono muted">±${r.std_f1.toFixed(4)}</td>
          </tr>`
        )
        .join("");
      return `
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">GridSearchCV — ${info.display_name}</div>
              <div class="card-sub">Best CV F1: <strong>${gs.best_cv_f1.toFixed(4)}</strong> · ${gs.search_seconds}s</div>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Params</th><th>Mean F1</th><th>Std</th></tr></thead>
              <tbody>${topRows}</tbody>
            </table>
          </div>
        </div>
      `;
    })
    .join("");
}

document.getElementById("kernelSplitSelect").addEventListener("change", renderKernels);

function renderAnomaly() {
  if (!state.models || !state.models.models.one_class_svm) return;
  const oc = state.models.models.one_class_svm;
  const splits = [
    ["internal_validation", "Internal Validation", "DoS, Brute Force, Heartbleed"],
    ["external_validation", "External Validation", "Unseen Web Attacks & Infiltration"],
    ["test", "Test Split", "Unseen DDoS, PortScan & Bot"],
  ];
  document.getElementById("ocsvmSplitCards").innerHTML = splits
    .map(([key, title, desc]) => {
      const m = oc.metrics[key];
      return `
        <div class="card">
          <div class="kpi-label">${title}</div>
          <div class="kpi-value" style="color:var(--purple);">Rec ${fmtPct(m.recall)}</div>
          <div class="kpi-meta">${desc} · Precision ${fmtPct(m.precision)} · FPR ${fmtPct(m.fpr)}</div>
        </div>
      `;
    })
    .join("");
  updateOcCm();
}

function updateOcCm() {
  if (!state.models || !state.models.models.one_class_svm) return;
  const split = document.getElementById("ocSplitSelect").value;
  renderConfusionMatrix(document.getElementById("ocCm"), state.models.models.one_class_svm.metrics[split].confusion_matrix);
}

document.getElementById("ocSplitSelect").addEventListener("change", updateOcCm);

function populateSamples() {
  const sel = document.getElementById("sampleSelect");
  sel.innerHTML = state.samples
    .map((s, idx) => `<option value="${idx}">[${s.split}] ${s.id} — True: ${s.true_label}</option>`)
    .join("");
  if (state.samples.length > 0) loadSampleIntoForm(0);
}

function loadSampleIntoForm(idx) {
  const s = state.samples[idx];
  if (!s) return;
  state.currentSampleMeta = s;
  state.currentFlowFeatures = { ...s.features };
  const form = document.getElementById("inspectorForm");
  form.innerHTML = EDITABLE_FEATURES.map(
    (fname) => `
      <div class="field">
        <label>${fname}</label>
        <input type="number" step="any" data-feat="${fname}" value="${s.features[fname] ?? 0}" />
      </div>
    `
  ).join("");
}

document.getElementById("sampleSelect").addEventListener("change", (e) => {
  loadSampleIntoForm(Number(e.target.value));
});

document.getElementById("btnRandomSample").addEventListener("click", () => {
  if (!state.samples.length) return;
  const idx = Math.floor(Math.random() * state.samples.length);
  document.getElementById("sampleSelect").value = String(idx);
  loadSampleIntoForm(idx);
});

document.getElementById("btnClassify").addEventListener("click", async () => {
  const features = { ...state.currentFlowFeatures };
  document.querySelectorAll("#inspectorForm input[data-feat]").forEach((inp) => {
    features[inp.dataset.feat] = Number(inp.value);
  });
  const selectedVal = document.getElementById("inspectModelSelect").value;
  const meta = state.currentSampleMeta;

  let res;
  if (selectedVal.startsWith("frozen:")) {
    const frozenKey = selectedVal.slice("frozen:".length);
    res = await apiPost("/api/frozen/predict", {
      features,
      model_key: frozenKey,
      flow_id: meta ? meta.id : "manual_flow",
      source_split: meta ? `inspector:${meta.split}` : "inspector:manual",
    });
  } else {
    res = await apiPost("/api/predict", {
      features,
      model_key: selectedVal || null,
      flow_id: meta ? meta.id : "manual_flow",
      source_split: meta ? `inspector:${meta.split}` : "inspector:manual",
      true_label: meta ? meta.true_label : null,
    });
  }

  state.lastPrediction = res;
  const btnAi = document.getElementById("btnAnalyzeAi");
  if (btnAi) btnAi.disabled = false;
  document.getElementById("aiAnalysisArea").innerHTML = `
    <div class="empty-state">Latest prediction ready (<strong>${escapeHtml(res.flow_id)}</strong> · ${escapeHtml(res.model_used)}). Click <strong>Analyze with Qwen AI Analyst</strong> to generate an advisory brief.</div>
  `;

  const voteRows = Object.entries(res.model_votes)
    .map(
      ([k, v]) => `
      <tr>
        <td class="mono">${escapeHtml(k)}</td>
        <td><span class="badge ${v.flagged ? (k.includes("one_class_svm") ? "badge-anomaly" : "badge-attack") : "badge-benign"}">${escapeHtml(v.label)}</span></td>
        <td class="mono">${fmtScore(v.score)}${v.threshold !== undefined ? ` <span class="muted">(t=${Number(v.threshold).toFixed(3)})</span>` : ""}</td>
      </tr>
    `
    )
    .join("");

  const confLine = res.confidence !== undefined
    ? `<div class="card-sub" style="margin-top:6px;">Confidence: <strong>${fmtPct(res.confidence)}</strong></div>`
    : `<div class="card-sub" style="margin-top:6px;">Threshold: <strong class="mono">${Number(res.threshold).toFixed(4)}</strong></div>`;

  document.getElementById("verdictArea").innerHTML = `
    <div class="verdict-box ${res.is_attack ? "attack" : "benign"}">
      <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
        <div>
          <div class="kpi-label">Predicted Verdict ${res.path === "step20k_frozen" ? "(Step 20K Frozen)" : "(Historical)"}</div>
          <div style="font-size:26px; font-weight:800; color:${res.is_attack ? "var(--red)" : "var(--green)"};">
            ${escapeHtml(res.predicted_label)}
          </div>
          ${res.true_label ? `<div class="card-sub">Ground Truth: <strong>${escapeHtml(res.true_label)}</strong></div>` : ""}
        </div>
        <div style="text-align:right;">
          ${sevBadge(res.severity)}
          ${confLine}
          <div class="card-sub">One-Class: <span class="badge ${res.is_anomaly ? "badge-anomaly" : "badge-normal"}">${res.is_anomaly ? "ANOMALY" : "NORMAL"}</span></div>
        </div>
      </div>
      <div style="display:flex; gap:18px; margin-top:12px; font-size:12.5px; flex-wrap:wrap;" class="muted mono">
        <span>SVM Score: ${fmtScore(res.decision_score)}</span>
        <span>Anomaly Score: ${fmtScore(res.anomaly_score)}</span>
        <span>Model: ${escapeHtml(res.model_used)}</span>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model</th><th>Prediction</th><th>Score</th></tr></thead>
        <tbody>${voteRows}</tbody>
      </table>
    </div>
  `;

  refreshOverviewSummary();
});

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function parseAiSections(text) {
  const markers = [
    { key: "1", title: "1. Observed Results", regex: /(?:^|\n)\s*1\.\s*\*?\*?Observed results\*?\*?/i },
    { key: "2", title: "2. Model Agreement / Disagreement", regex: /(?:^|\n)\s*2\.\s*\*?\*?Model agreement or disagreement\*?\*?/i },
    { key: "3", title: "3. Interpretation & Uncertainty", regex: /(?:^|\n)\s*3\.\s*\*?\*?Interpretation and uncertainty\*?\*?/i },
    { key: "4", title: "4. Recommended Defensive Investigation", regex: /(?:^|\n)\s*4\.\s*\*?\*?Recommended defensive investigation\*?\*?/i },
  ];
  const positions = markers
    .map((m) => {
      const match = m.regex.exec(text);
      return match ? { ...m, start: match.index, contentStart: match.index + match[0].length } : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.start - b.start);

  if (positions.length < 2) {
    return [{ title: "Qwen AI Analyst Brief", body: text.trim() }];
  }
  return positions.map((p, i) => {
    const end = i + 1 < positions.length ? positions[i + 1].start : text.length;
    return {
      title: p.title,
      body: text.slice(p.contentStart, end).replace(/^\s*[:\-–]+\s*/, "").trim(),
    };
  });
}

async function checkAiStatus() {
  const badge = document.getElementById("aiStatusBadge");
  if (!badge) return;
  try {
    const st = await apiGet("/api/ai/status");
    state.aiReady = Boolean(st.ready);
    if (st.ready) {
      badge.className = "status-pill";
      badge.innerHTML = `<span class="status-dot"></span>${escapeHtml(st.model)} Ready (${escapeHtml((st.execution_mode || "cpu").toUpperCase())})`;
    } else if (st.connected) {
      badge.className = "status-pill ai-status-off";
      badge.textContent = `${st.model} Not Found`;
    } else {
      badge.className = "status-pill ai-status-err";
      badge.textContent = "Ollama Offline";
    }
  } catch {
    state.aiReady = false;
    badge.className = "status-pill ai-status-err";
    badge.textContent = "AI Status Unavailable";
  }
}

document.getElementById("btnAnalyzeAi").addEventListener("click", async () => {
  if (!state.lastPrediction) return;
  const btn = document.getElementById("btnAnalyzeAi");
  const area = document.getElementById("aiAnalysisArea");
  btn.disabled = true;
  area.innerHTML = `<div class="ai-loading">Querying local <strong>Qwen3:8B</strong> (CPU mode) — typically takes 45–90 seconds...</div>`;

  try {
    const resp = await fetch("/api/ai/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prediction: state.lastPrediction }),
    });
    if (!resp.ok) {
      const errText = await resp.text();
      let detail = errText;
      try { detail = JSON.parse(errText).detail || errText; } catch {}
      area.innerHTML = `<div class="ai-error-box"><strong>AI Analyst Unavailable (HTTP ${resp.status}):</strong> ${escapeHtml(detail)}</div>`;
      return;
    }
    const data = await resp.json();
    const sections = parseAiSections(data.analysis || "");
    const sectionCards = sections
      .map(
        (s) => `
        <div class="ai-section-card">
          <h4>${escapeHtml(s.title)}</h4>
          <div class="ai-section-body">${escapeHtml(s.body)}</div>
        </div>
      `
      )
      .join("");

    area.innerHTML = `
      <div class="ai-meta-row">
        <span class="ai-meta-chip">model=${escapeHtml(data.model)}</span>
        <span class="ai-meta-chip">mode=${escapeHtml(data.execution_mode)}</span>
        <span class="ai-meta-chip">duration=${escapeHtml(data.duration_seconds)}s</span>
        ${data.eval_count !== undefined && data.eval_count !== null ? `<span class="ai-meta-chip">tokens=${escapeHtml(data.eval_count)}</span>` : ""}
        ${data.done_reason ? `<span class="ai-meta-chip">done=${escapeHtml(data.done_reason)}</span>` : ""}
        <span class="ai-meta-chip" style="color:${data.truncated ? "var(--amber)" : "var(--green)"};">truncated=${escapeHtml(String(Boolean(data.truncated)))}</span>
        <span class="ai-meta-chip" style="color:var(--green);">prediction_modified=${escapeHtml(String(Boolean(data.prediction_modified)))}</span>
        <span class="ai-meta-chip" style="color:var(--green);">thresholds_modified=${escapeHtml(String(Boolean(data.thresholds_modified)))}</span>
      </div>
      <div class="ai-sections-grid">${sectionCards}</div>
    `;
  } catch (err) {
    area.innerHTML = `<div class="ai-error-box"><strong>Request failed:</strong> ${escapeHtml(err.message)}</div>`;
  } finally {
    btn.disabled = !state.lastPrediction;
  }
});

document.getElementById("btnScanCsv").addEventListener("click", async () => {
  const input = document.getElementById("csvFileInput");
  if (!input.files.length) {
    alert("Please choose a CSV file first.");
    return;
  }
  const fd = new FormData();
  fd.append("file", input.files[0]);
  const area = document.getElementById("batchResultArea");
  area.innerHTML = `<div class="empty-state">Scanning network flows...</div>`;
  try {
    const res = await fetch("/api/predict/batch", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    const previewRows = data.preview
      .slice(0, 20)
      .map(
        (r) => `
        <tr>
          <td class="mono">${r.flow_id}</td>
          <td>${r.true_label || "—"}</td>
          <td><span class="badge ${r.predicted_label === "ATTACK" ? "badge-attack" : "badge-benign"}">${r.predicted_label}</span></td>
          <td>${sevBadge(r.severity)}</td>
          <td class="mono">${fmtScore(r.decision_score)}</td>
          <td>${r.is_anomaly ? '<span class="badge badge-anomaly">ANOMALY</span>' : '<span class="badge badge-normal">NORMAL</span>'}</td>
        </tr>
      `
      )
      .join("");
    area.innerHTML = `
      <div class="grid-4" style="margin-bottom:12px;">
        <div class="card"><div class="kpi-label">Flows Scanned</div><div class="kpi-value kpi-accent">${fmtNum(data.total_flows)}</div></div>
        <div class="card"><div class="kpi-label">Attacks Flagged</div><div class="kpi-value kpi-red">${fmtNum(data.attack_flows)}</div><div class="kpi-meta">${fmtPct(data.attack_rate)} attack rate</div></div>
        <div class="card"><div class="kpi-label">Anomalies (OC-SVM)</div><div class="kpi-value" style="color:var(--purple);">${fmtNum(data.anomaly_flows)}</div></div>
        <div class="card"><div class="kpi-label">Alerts Logged</div><div class="kpi-value kpi-amber">${fmtNum(data.alerts_logged)}</div></div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Flow ID</th><th>True Label</th><th>Verdict</th><th>Severity</th><th>SVM Score</th><th>Anomaly</th></tr></thead>
          <tbody>${previewRows}</tbody>
        </table>
      </div>
    `;
    refreshOverviewSummary();
  } catch (err) {
    area.innerHTML = `<div class="empty-state" style="color:var(--red);">Scan failed: ${err.message}</div>`;
  }
});

async function simulateBurst() {
  await apiPost("/api/simulate", { count: 12 });
  await refreshOverviewSummary();
  await loadAlerts();
}

document.getElementById("btnSimulateTop").addEventListener("click", simulateBurst);
document.getElementById("btnSimulateAlerts").addEventListener("click", simulateBurst);

async function loadAlerts() {
  const sev = document.getElementById("alertSeverityFilter").value;
  const data = await apiGet(`/api/alerts?limit=120&severity=${encodeURIComponent(sev)}`);
  const tbody = document.querySelector("#alertsTable tbody");
  const rows = data.alerts.map(
    (a) => `
      <tr>
        <td class="mono muted" style="font-size:11.5px;">${a.timestamp}</td>
        <td class="mono">${a.flow_id || "—"}</td>
        <td class="muted" style="font-size:12px;">${a.source_split || "live"}</td>
        <td>${a.true_label || "—"}</td>
        <td><span class="badge ${a.predicted_label === "ATTACK" ? "badge-attack" : "badge-benign"}">${a.predicted_label}</span></td>
        <td>${sevBadge(a.severity)}</td>
        <td class="mono">${fmtScore(a.decision_score)}</td>
        <td>${a.is_anomaly ? '<span class="badge badge-anomaly">ANOMALY</span>' : '<span class="badge badge-normal">NORMAL</span>'}</td>
        <td class="mono">${fmtNum(a.dst_port)}</td>
        <td class="mono">${fmtNum(Math.round(a.flow_bytes_s))}</td>
      </tr>
    `
  );
  tbody.innerHTML = rows.length ? rows.join("") : `<tr><td colspan="10" class="empty-state">No alerts logged yet. Click <strong>Simulate Traffic Burst</strong> to test live detection.</td></tr>`;

  // Also update overview recent alerts
  const recent = data.alerts.slice(0, 6);
  const overviewAlerts = document.getElementById("overviewRecentAlerts");
  if (recent.length === 0) {
    overviewAlerts.innerHTML = `<div class="empty-state">No suspicious alerts yet. Click <strong>Simulate Traffic Burst</strong> in the header to run live detection.</div>`;
  } else {
    overviewAlerts.innerHTML = `
      <div class="table-wrap">
        <table>
          <thead><tr><th>Flow</th><th>True Label</th><th>Verdict</th><th>Severity</th><th>Score</th></tr></thead>
          <tbody>
            ${recent
              .map(
                (a) => `
              <tr>
                <td class="mono">${a.flow_id}</td>
                <td>${a.true_label || "—"}</td>
                <td><span class="badge ${a.predicted_label === "ATTACK" ? "badge-attack" : "badge-benign"}">${a.predicted_label}</span></td>
                <td>${sevBadge(a.severity)}</td>
                <td class="mono">${fmtScore(a.decision_score)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    `;
  }
}

document.getElementById("alertSeverityFilter").addEventListener("change", loadAlerts);
document.getElementById("btnRefreshAlerts").addEventListener("click", loadAlerts);
document.getElementById("btnClearAlerts").addEventListener("click", async () => {
  await fetch("/api/alerts", { method: "DELETE" });
  await refreshOverviewSummary();
  await loadAlerts();
});

async function refreshOverviewSummary() {
  state.overview = await apiGet("/api/overview");
  renderOverview();
}

async function init() {
  try {
    const health = await apiGet("/api/health");
    const badge = document.getElementById("healthBadge");
    if (health.status === "ok") {
      badge.innerHTML = `<span class="status-dot"></span>${health.models_loaded.length} SVM Models Ready`;
    } else {
      badge.textContent = "Models Initializing...";
    }

    const [overview, models, features, samples] = await Promise.all([
      apiGet("/api/overview"),
      apiGet("/api/models"),
      apiGet("/api/features?top=30"),
      apiGet("/api/samples"),
    ]);
    state.overview = overview;
    state.models = models;
    state.features = features;
    state.samples = samples.samples || [];

    renderOverview();
    renderKernels();
    renderAnomaly();
    populateSamples();
    await loadAlerts();
    checkAiStatus();
  } catch (err) {
    document.getElementById("healthBadge").textContent = "Backend Error";
    console.error(err);
  }
}

init();

// =========================================================================
// Live Monitor Tab (Step 4B-7) — isolated state & 2-second active-tab poll
// =========================================================================
const liveState = {
  pollTimer: null,
  inFlight: false,
  interfacesLoaded: false,
  isAdmin: false,
  interfaceCount: 0,
  connected: false,
  running: false,
  lastStatus: null,
  busyAction: false,
};

function isLiveTabActive() {
  const panel = document.getElementById("tab-live");
  return Boolean(panel && panel.classList.contains("active"));
}

function liveFmtRate(val) {
  if (val === null || val === undefined || typeof val === "boolean") return "—";
  const num = Number(val);
  if (!Number.isFinite(num)) return "—";
  return Math.round(num).toLocaleString();
}

function liveFmtDuration(us) {
  if (us === null || us === undefined || typeof us === "boolean") return "—";
  const num = Number(us);
  if (!Number.isFinite(num)) return "—";
  if (num === 0) return "0 ms";
  if (num < 1_000_000) return `${(num / 1000).toFixed(1)} ms`;
  return `${(num / 1_000_000).toFixed(2)} s`;
}

function liveProtoLabel(proto) {
  const p = Number(proto);
  if (p === 6) return "TCP";
  if (p === 17) return "UDP";
  if (Number.isFinite(p)) return String(p);
  return "—";
}

function liveComputeElapsed(startedAt, stoppedAt, running) {
  if (!startedAt) return "—";
  const startMs = Date.parse(String(startedAt).replace(" ", "T"));
  if (!Number.isFinite(startMs)) return "—";
  const endMs = !running && stoppedAt ? Date.parse(String(stoppedAt).replace(" ", "T")) : Date.now();
  if (!Number.isFinite(endMs) || endMs < startMs) return "—";
  return `${((endMs - startMs) / 1000).toFixed(0)} s`;
}

function setLiveBanner(message, kind = "error") {
  const el = document.getElementById("liveBanner");
  if (!el) return;
  if (!message) {
    el.style.display = "none";
    el.textContent = "";
    el.className = "live-banner mb-12";
    return;
  }
  el.style.display = "block";
  el.className = `live-banner mb-12 ${kind === "warn" ? "live-banner-warn" : "live-banner-err"}`;
  el.textContent = message;
}

function updateLiveControlButtons() {
  const btnStart = document.getElementById("btnLiveStart");
  const btnStop = document.getElementById("btnLiveStop");
  const selIface = document.getElementById("liveInterfaceSelect");
  if (!btnStart || !btnStop || !selIface) return;

  const hasIface = Boolean(selIface.value);
  btnStart.disabled =
    liveState.busyAction ||
    !liveState.connected ||
    liveState.running ||
    !liveState.isAdmin ||
    liveState.interfaceCount === 0 ||
    !hasIface;
  btnStop.disabled = liveState.busyAction || !liveState.connected || !liveState.running;
}

async function loadLiveInterfaces() {
  const sel = document.getElementById("liveInterfaceSelect");
  const adminBadge = document.getElementById("liveAdminBadge");
  if (!sel || !adminBadge) return;

  const prev = sel.value;
  try {
    const data = await apiGet("/api/live/interfaces");
    liveState.interfacesLoaded = true;
    liveState.connected = true;
    liveState.isAdmin = Boolean(data.is_admin);
    const list = Array.isArray(data.interfaces) ? data.interfaces : [];
    liveState.interfaceCount = list.length;

    if (liveState.isAdmin) {
      adminBadge.className = "status-pill";
      adminBadge.innerHTML = `<span class="status-dot"></span>Admin Ready`;
    } else {
      adminBadge.className = "status-pill ai-status-off";
      adminBadge.textContent = "Admin Required";
    }

    if (list.length === 0) {
      sel.innerHTML = `<option value="">No capture interfaces visible</option>`;
      setLiveBanner(
        data.note ||
          "No capture interfaces visible. Start Uvicorn from an elevated (Administrator) PowerShell window for live capture.",
        "warn"
      );
    } else {
      const sorted = [...list].sort((a, b) => {
        const aWifi = a.name === "Wi-Fi" ? 0 : 1;
        const bWifi = b.name === "Wi-Fi" ? 0 : 1;
        if (aWifi !== bWifi) return aWifi - bWifi;
        const aIp = a.ip ? 0 : 1;
        const bIp = b.ip ? 0 : 1;
        if (aIp !== bIp) return aIp - bIp;
        return String(a.name || "").localeCompare(String(b.name || ""));
      });
      const hasPrev = prev && sorted.some((i) => i.name === prev);
      const wifi = sorted.find((i) => i.name === "Wi-Fi");
      const preferred = hasPrev ? prev : wifi ? wifi.name : String(sorted[0].name || "");

      sel.innerHTML = sorted
        .map((iface) => {
          const name = String(iface.name || "");
          const ip = iface.ip ? ` (${iface.ip})` : "";
          const desc = iface.description ? ` — ${iface.description}` : "";
          const selectedAttr = name === preferred ? " selected" : "";
          return `<option value="${escapeHtml(name)}"${selectedAttr}>${escapeHtml(name + ip + desc)}</option>`;
        })
        .join("");
      sel.value = preferred;

      if (!liveState.isAdmin) {
        setLiveBanner(
          "Server is running without Administrator privileges. Live capture requires starting Uvicorn from an elevated Windows PowerShell window.",
          "warn"
        );
      } else if (data.note) {
        setLiveBanner(data.note, "warn");
      } else {
        setLiveBanner("");
      }
    }
  } catch (err) {
    liveState.connected = false;
    liveState.isAdmin = false;
    liveState.interfaceCount = 0;
    adminBadge.className = "status-pill ai-status-err";
    adminBadge.textContent = "Server Disconnected";
    sel.innerHTML = `<option value="">Unable to reach /api/live/interfaces</option>`;
    setLiveBanner(`Cannot reach live monitoring backend: ${err.message}. Retrying while this tab stays active.`);
  } finally {
    updateLiveControlButtons();
  }
}

function renderLiveStatus(st) {
  liveState.lastStatus = st;
  liveState.running = Boolean(st.running);
  liveState.isAdmin = Boolean(st.is_admin);

  const runBadge = document.getElementById("liveRunBadge");
  const adminBadge = document.getElementById("liveAdminBadge");
  const payloadBadge = document.getElementById("livePayloadBadge");
  const alertLogBadge = document.getElementById("liveAlertLogBadge");

  if (runBadge) {
    if (st.running) {
      runBadge.className = "status-pill live-pill-running";
      runBadge.innerHTML = `<span class="status-dot live-dot-pulse"></span>RUNNING`;
    } else {
      runBadge.className = "status-pill live-pill-stopped";
      runBadge.innerHTML = `<span class="status-dot"></span>STOPPED`;
    }
  }

  if (adminBadge) {
    if (st.is_admin) {
      adminBadge.className = "status-pill";
      adminBadge.innerHTML = `<span class="status-dot"></span>Admin Ready`;
    } else {
      adminBadge.className = "status-pill ai-status-off";
      adminBadge.textContent = "Admin Required";
    }
  }

  if (payloadBadge) {
    payloadBadge.className = st.payload_retained ? "status-pill ai-status-err" : "status-pill live-pill-privacy";
    payloadBadge.textContent = st.payload_retained ? "Payload Retention: ON" : "Payload Retention: OFF";
  }

  if (alertLogBadge) {
    alertLogBadge.className = st.log_alerts ? "status-pill ai-status-off" : "status-pill live-pill-privacy";
    alertLogBadge.textContent = st.log_alerts ? "Alert Logging: ON" : "Alert Logging: OFF";
  }

  const s = st.stats || {};
  const captured = Number(s.captured_packets || 0);
  const unsupported = Number(s.unsupported_packets || 0);
  const enqueued = Number(s.enqueued_packets || 0);
  const dropped = Number(s.dropped_packets || 0);
  const ooo = Number(s.out_of_order_packets || 0);
  const processed = Number(s.processed_flows || 0);
  const attacks = Number(s.attack_flows || 0);
  const anomalies = Number(s.anomaly_flows || 0);
  const errors = Number(s.error_count || 0);
  const healthColor = errors > 0 || dropped > 0 ? "kpi-red" : ooo > 0 ? "kpi-amber" : "kpi-green";

  const kpi = document.getElementById("liveKpiCards");
  if (kpi) {
    kpi.innerHTML = `
      <div class="card">
        <div class="kpi-label">Captured Packets</div>
        <div class="kpi-value kpi-accent">${fmtNum(captured)}</div>
        <div class="kpi-meta">${fmtNum(enqueued)} enqueued · ${fmtNum(unsupported)} unsupported</div>
      </div>
      <div class="card">
        <div class="kpi-label">Processed Flows</div>
        <div class="kpi-value kpi-green">${fmtNum(processed)}</div>
        <div class="kpi-meta">${fmtNum(st.active_flows || 0)} active · queue ${fmtNum(st.queue_depth || 0)} / ${fmtNum(st.queue_capacity || 0)}</div>
      </div>
      <div class="card">
        <div class="kpi-label">Attack / Anomaly Predictions</div>
        <div class="kpi-value ${attacks > 0 || anomalies > 0 ? "kpi-red" : "kpi-green"}">${fmtNum(attacks)} / ${fmtNum(anomalies)}</div>
        <div class="kpi-meta">Model predictions (not confirmed attacks)</div>
      </div>
      <div class="card">
        <div class="kpi-label">Drops / Out-of-Order / Errors</div>
        <div class="kpi-value ${healthColor}">${fmtNum(dropped)} / ${fmtNum(ooo)} / ${fmtNum(errors)}</div>
        <div class="kpi-meta">Capture pipeline health</div>
      </div>
    `;
  }

  const strip = document.getElementById("liveSessionStrip");
  if (strip) {
    const elapsed = liveComputeElapsed(st.started_at, st.stopped_at, Boolean(st.running));
    strip.innerHTML = `
      <span><strong>Interface:</strong> ${escapeHtml(st.interface || "—")}</span>
      <span><strong>Filter:</strong> <span class="mono">${escapeHtml(st.bpf_filter || "—")}</span></span>
      <span><strong>Model:</strong> <span class="mono">${escapeHtml(st.model_key || "—")}</span></span>
      <span><strong>Started:</strong> <span class="mono">${escapeHtml(st.started_at || "—")}</span></span>
      <span><strong>Stopped:</strong> <span class="mono">${escapeHtml(st.stopped_at || "—")}</span></span>
      <span><strong>Elapsed:</strong> <span class="mono">${escapeHtml(elapsed)}</span></span>
    `;
  }

  if (st.last_error) {
    setLiveBanner(`Live monitor notice: ${st.last_error}`, "warn");
  }

  updateLiveControlButtons();
}

function renderLiveResults(results) {
  const tbody = document.querySelector("#liveFlowsTable tbody");
  if (!tbody) return;

  if (!Array.isArray(results) || results.length === 0) {
    tbody.innerHTML = `<tr><td colspan="11" class="empty-state">No matching live flows yet.</td></tr>`;
    return;
  }

  tbody.innerHTML = results
    .map((r) => {
      const p = r.prediction || {};
      const isAtk = Boolean(p.is_attack);
      const isAnom = Boolean(p.is_anomaly);
      const endpoints = `${r.src_ip ?? "—"}:${r.src_port ?? "—"} → ${r.dst_ip ?? "—"}:${r.dst_port ?? "—"}`;
      const scoreText =
        p.decision_score === null || p.decision_score === undefined || !Number.isFinite(Number(p.decision_score))
          ? "—"
          : Number(p.decision_score).toFixed(4);
      const ocScoreText =
        p.anomaly_score === null || p.anomaly_score === undefined || !Number.isFinite(Number(p.anomaly_score))
          ? "—"
          : Number(p.anomaly_score).toFixed(4);
      const sevText = String(p.severity || "LOW").toUpperCase();
      return `
        <tr>
          <td class="mono">${escapeHtml(r.flow_id || "—")}</td>
          <td class="mono live-endpoint" title="${escapeHtml(endpoints)}">${escapeHtml(endpoints)}</td>
          <td class="mono">${escapeHtml(liveProtoLabel(r.protocol))}</td>
          <td class="mono">${fmtNum(r.total_packets)}</td>
          <td class="mono">${escapeHtml(liveFmtDuration(r.duration_us))}</td>
          <td><span class="badge ${isAtk ? "badge-attack" : "badge-benign"}">${escapeHtml(p.predicted_label || "—")}</span></td>
          <td>${sevBadge(escapeHtml(sevText))}</td>
          <td class="mono">${escapeHtml(scoreText)}</td>
          <td>
            <span class="badge ${isAnom ? "badge-anomaly" : "badge-normal"}">${isAnom ? "ANOMALY" : "NORMAL"}</span>
            <span class="mono muted" style="font-size:11.5px; margin-left:4px;">${escapeHtml(ocScoreText)}</span>
          </td>
          <td class="mono">${escapeHtml(liveFmtRate(p.flow_bytes_s))}</td>
          <td class="mono">${escapeHtml(liveFmtRate(p.flow_packets_s))}</td>
        </tr>
      `;
    })
    .join("");
}

async function refreshLivePanel() {
  if (liveState.inFlight) return;
  liveState.inFlight = true;

  const flagMode = document.getElementById("liveFlagFilter")?.value || "all";
  const limit = Number(document.getElementById("liveLimitSelect")?.value || 50);
  const onlyFlagged = flagMode === "flagged";

  try {
    const res = await fetch(
      `/api/live/results?limit=${encodeURIComponent(String(limit))}&only_flagged=${onlyFlagged ? "true" : "false"}`
    );
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(`HTTP ${res.status}: ${detail.slice(0, 180)}`);
    }
    const data = await res.json();
    liveState.connected = true;
    const prevErr = data.status && data.status.last_error;
    renderLiveStatus(data.status || {});
    renderLiveResults(data.results || []);
    if (!prevErr && liveState.isAdmin && liveState.interfaceCount > 0) {
      setLiveBanner("");
    }
  } catch (err) {
    liveState.connected = false;
    const runBadge = document.getElementById("liveRunBadge");
    if (runBadge) {
      runBadge.className = "status-pill ai-status-err";
      runBadge.textContent = "DISCONNECTED";
    }
    setLiveBanner(`Live API error (${err.message}). Verify the backend server is running and up to date.`);
    updateLiveControlButtons();
  } finally {
    liveState.inFlight = false;
  }
}

function updateLivePollLabel() {
  const lbl = document.getElementById("livePollLabel");
  if (!lbl) return;
  lbl.textContent = liveState.pollTimer ? "Polling: every 2s (tab active)" : "Polling: paused";
}

function startLivePolling() {
  if (liveState.pollTimer || !isLiveTabActive() || document.hidden) return;
  liveState.pollTimer = setInterval(() => {
    if (!isLiveTabActive() || document.hidden) {
      stopLivePolling();
      return;
    }
    refreshLivePanel();
  }, 2000);
  updateLivePollLabel();
}

function stopLivePolling() {
  if (liveState.pollTimer) {
    clearInterval(liveState.pollTimer);
    liveState.pollTimer = null;
  }
  updateLivePollLabel();
}

async function enterLiveTab() {
  if (!liveState.interfacesLoaded) {
    await loadLiveInterfaces();
  }
  await refreshLivePanel();
  startLivePolling();
}

async function startLiveCapture() {
  const iface = document.getElementById("liveInterfaceSelect")?.value || "";
  const modelKey = document.getElementById("liveModelSelect")?.value || "primary_linear_kernel_svc";
  const idleTimeout = Number(document.getElementById("liveIdleTimeout")?.value || 120);
  const bpfFilter = (document.getElementById("liveBpfFilter")?.value || "ip or ip6").trim() || "ip or ip6";
  const logAlerts = Boolean(document.getElementById("liveLogAlerts")?.checked);

  if (!iface) {
    setLiveBanner("Select an authorized network interface before starting capture.", "warn");
    return;
  }
  if (!Number.isInteger(idleTimeout) || idleTimeout < 1 || idleTimeout > 600) {
    setLiveBanner("Idle timeout must be a whole number between 1 and 600 seconds.", "warn");
    return;
  }

  const alertLine = logAlerts
    ? "WARNING: Alert logging is ON — flagged flows WILL be written to backend/alerts.db."
    : "Alert logging is OFF — backend/alerts.db will NOT be modified.";
  const confirmed = window.confirm(
    `Start authorized live packet-metadata capture?\n\n` +
      `Interface: ${iface}\n` +
      `Frozen model: ${modelKey}\n` +
      `BPF filter: ${bpfFilter}\n` +
      `Idle timeout: ${idleTimeout}s\n` +
      `Payload retention: OFF (header metadata only)\n\n` +
      `${alertLine}`
  );
  if (!confirmed) return;

  liveState.busyAction = true;
  updateLiveControlButtons();
  try {
    const status = await apiPost("/api/live/start", {
      interface: iface,
      model_key: modelKey,
      idle_timeout_seconds: idleTimeout,
      bpf_filter: bpfFilter,
      log_alerts: logAlerts,
    });
    renderLiveStatus(status);
    setLiveBanner("");
    await refreshLivePanel();
  } catch (err) {
    setLiveBanner(`Failed to start live capture: ${err.message}`);
  } finally {
    liveState.busyAction = false;
    updateLiveControlButtons();
  }
}

async function stopLiveCapture() {
  const confirmed = window.confirm(
    "Stop live capture?\n\nThe backend will stop sniffing, drain the bounded queue, and flush active flows through the frozen models."
  );
  if (!confirmed) return;

  liveState.busyAction = true;
  updateLiveControlButtons();
  try {
    const status = await apiPost("/api/live/stop", {});
    renderLiveStatus(status);
    await refreshLivePanel();
  } catch (err) {
    setLiveBanner(`Failed to stop live capture: ${err.message}`);
  } finally {
    liveState.busyAction = false;
    updateLiveControlButtons();
  }
}

document.getElementById("btnLiveRefreshIfaces")?.addEventListener("click", loadLiveInterfaces);
document.getElementById("btnLiveRefreshNow")?.addEventListener("click", refreshLivePanel);
document.getElementById("btnLiveStart")?.addEventListener("click", startLiveCapture);
document.getElementById("btnLiveStop")?.addEventListener("click", stopLiveCapture);
document.getElementById("liveInterfaceSelect")?.addEventListener("change", updateLiveControlButtons);
document.getElementById("liveFlagFilter")?.addEventListener("change", refreshLivePanel);
document.getElementById("liveLimitSelect")?.addEventListener("change", refreshLivePanel);

document.getElementById("liveLogAlerts")?.addEventListener("change", (e) => {
  if (e.target.checked) {
    const ok = window.confirm(
      "Enable alert logging?\n\nFlagged live flows will be persisted into backend/alerts.db (and scan_stats)."
    );
    if (!ok) e.target.checked = false;
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopLivePolling();
  } else if (isLiveTabActive()) {
    refreshLivePanel();
    startLivePolling();
  }
});

window.addEventListener("pagehide", stopLivePolling);

const FAMILY_COLORS = {
  "Classical ML": "#3b82f6",
  "Simulated Quantum": "#8b5cf6",
  "Hybrid (Simulated Quantum + Classical)": "#10b981",
};

const charts = {};
let testSamples = [];

// Custom Chart.js plugin to draw mean ± std error bars cleanly on canvas
const errorBarPlugin = {
  id: "errorBarPlugin",
  afterDatasetsDraw(chart) {
    const { ctx, scales } = chart;
    const ds = chart.data.datasets[0];
    if (!ds || !ds.errStds) return;
    const meta = chart.getDatasetMeta(0);
    const yScale = scales.y;
    ctx.save();
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1.5;

    meta.data.forEach((bar, i) => {
      const mean = ds.data[i];
      const std = ds.errStds[i] || 0;
      if (std <= 0) return;
      const hiVal = mean + std;
      const loVal = yScale.type === "logarithmic" ? Math.max(mean - std, yScale.min || 0.05) : Math.max(mean - std, 0);
      const yHi = yScale.getPixelForValue(hiVal);
      const yLo = yScale.getPixelForValue(loVal);
      const x = bar.x;
      ctx.beginPath();
      ctx.moveTo(x, yHi);
      ctx.lineTo(x, yLo);
      ctx.moveTo(x - 4, yHi);
      ctx.lineTo(x + 4, yHi);
      ctx.moveTo(x - 4, yLo);
      ctx.lineTo(x + 4, yLo);
      ctx.stroke();
    });
    ctx.restore();
  },
};
Chart.register(errorBarPlugin);

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "history") loadHistory();
    });
  });
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    document.getElementById("api-status").textContent =
      `API Online | ${data.registered_models} Registered Models`;
  } catch {
    document.getElementById("api-status").textContent = "API Offline";
  }
}

function renderBarChart(canvasId, labels, means, stds, colors, isLog = false, maxY = 1.05) {
  if (charts[canvasId]) charts[canvasId].destroy();
  const ctx = document.getElementById(canvasId).getContext("2d");
  charts[canvasId] = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          data: means,
          errStds: stds,
          backgroundColor: colors,
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (c) => {
              const s = stds[c.dataIndex] || 0;
              return `${c.raw.toFixed(3)} ± ${s.toFixed(3)}`;
            },
          },
        },
      },
      scales: {
        x: { ticks: { color: "#cbd5e1", maxRotation: 30, minRotation: 20 } },
        y: isLog
          ? { type: "logarithmic", min: 0.1, ticks: { color: "#cbd5e1" }, grid: { color: "#1e293b" } }
          : { min: 0, max: maxY, ticks: { color: "#cbd5e1" }, grid: { color: "#1e293b" } },
      },
    },
  });
}

async function loadArena() {
  const fs = document.getElementById("arena-feature-set").value;
  const tm = document.getElementById("arena-train-mode").value;
  const refs = document.getElementById("arena-include-refs").checked;

  const res = await fetch(`/api/benchmark?feature_set=${fs}&train_mode=${tm}&include_refs=${refs}`);
  const data = await res.json();

  const emptyEl = document.getElementById("arena-empty");
  const contentEl = document.getElementById("arena-content");
  if (!res.ok || data.missing) {
    emptyEl.classList.remove("hidden");
    contentEl.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  contentEl.classList.remove("hidden");

  const models = data.models || [];
  const labels = models.map((m) => m.model);
  const colors = models.map((m) => FAMILY_COLORS[m.family] || "#64748b");

  renderBarChart(
    "chart-prauc",
    labels,
    models.map((m) => m.pr_auc_mean),
    models.map((m) => m.pr_auc_std),
    colors
  );
  renderBarChart(
    "chart-recall",
    labels,
    models.map((m) => m.recall_mean),
    models.map((m) => m.recall_std),
    colors
  );
  const maxFpr = Math.max(0.15, ...models.map((m) => m.fpr_mean + m.fpr_std)) * 1.15;
  renderBarChart(
    "chart-fpr",
    labels,
    models.map((m) => m.fpr_mean),
    models.map((m) => m.fpr_std),
    colors,
    false,
    Number(maxFpr.toFixed(2))
  );
  renderBarChart(
    "chart-latency",
    labels,
    models.map((m) => m.latency_ms_per_tx_mean),
    models.map((m) => m.latency_ms_per_tx_std),
    colors,
    true
  );

  const quboEl = document.getElementById("qubo-pill");
  quboEl.textContent = data.qubo_features_6q.length
    ? `6-Qubit QUBO Features: ${data.qubo_features_6q.join(", ")}`
    : "";

  const tbody = document.querySelector("#arena-table tbody");
  tbody.innerHTML = models
    .map(
      (m) => `
      <tr>
        <td><strong>${m.model}</strong></td>
        <td>${m.family}</td>
        <td>${m.train_set}</td>
        <td>${m.n_features}</td>
        <td>${m.pr_auc_mean.toFixed(3)} ± ${m.pr_auc_std.toFixed(3)}</td>
        <td>${m.recall_mean.toFixed(3)} ± ${m.recall_std.toFixed(3)}</td>
        <td>${m.fpr_mean.toFixed(3)} ± ${m.fpr_std.toFixed(3)}</td>
        <td>${m.f1_mean.toFixed(3)} ± ${m.f1_std.toFixed(3)}</td>
        <td>${m.precision_at_paysim_013pct_mean.toFixed(3)}</td>
        <td>${m.latency_ms_per_tx_mean.toFixed(2)} ± ${m.latency_ms_per_tx_std.toFixed(2)}</td>
      </tr>`
    )
    .join("");
}

async function loadSamples() {
  const res = await fetch("/api/sample-transactions");
  if (!res.ok) return;
  const data = await res.json();
  testSamples = data.samples || [];
  const sel = document.getElementById("test-sample-select");
  testSamples.forEach((s, idx) => {
    const opt = document.createElement("option");
    opt.value = idx;
    opt.textContent = `tx_id=${s.tx_id} | ${s.isFraud ? "FRAUD" : "LEGIT"} | ${s.type} | amt=${Number(s.amount).toFixed(0)}`;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", () => {
    if (sel.value === "") return;
    const s = testSamples[Number(sel.value)];
    fillForm({
      type: s.type,
      amount: s.amount,
      oldbalanceOrg: s.oldbalanceOrg,
      newbalanceOrig: s.newbalanceOrig,
      oldbalanceDest: s.oldbalanceDest,
      newbalanceDest: s.newbalanceDest,
      dest_tx_count_1h: s.dest_tx_count_1h,
      syn_is_new_device: s.syn_is_new_device,
      syn_is_odd_hour: s.syn_is_odd_hour,
      syn_beneficiary_familiarity: Number(s.syn_beneficiary_familiarity).toFixed(2),
      label: `test.csv tx_id=${s.tx_id} (actual=${s.isFraud ? "FRAUD" : "LEGIT"})`,
    });
  });
}

function fillForm(vals) {
  document.getElementById("inp-type").value = vals.type;
  document.getElementById("inp-amount").value = vals.amount;
  document.getElementById("inp-old-org").value = vals.oldbalanceOrg;
  document.getElementById("inp-new-org").value = vals.newbalanceOrig;
  document.getElementById("inp-old-dest").value = vals.oldbalanceDest;
  document.getElementById("inp-new-dest").value = vals.newbalanceDest;
  document.getElementById("inp-dest-cnt").value = vals.dest_tx_count_1h;
  document.getElementById("inp-new-dev").value = String(vals.syn_is_new_device);
  document.getElementById("inp-odd-hr").value = String(vals.syn_is_odd_hour);
  document.getElementById("inp-fam").value = vals.syn_beneficiary_familiarity;
  document.getElementById("inp-label").value = vals.label;
}

function setupSimulator() {
  document.getElementById("btn-preset-legit").addEventListener("click", () => {
    fillForm({
      type: "CASH_OUT", amount: 12000, oldbalanceOrg: 95000, newbalanceOrig: 83000,
      oldbalanceDest: 40000, newbalanceDest: 52000, dest_tx_count_1h: 1,
      syn_is_new_device: 0, syn_is_odd_hour: 0, syn_beneficiary_familiarity: 0.85,
      label: "Preset: Normal Daytime UPI",
    });
  });
  document.getElementById("btn-preset-fraud").addEventListener("click", () => {
    fillForm({
      type: "TRANSFER", amount: 450000, oldbalanceOrg: 450000, newbalanceOrig: 0,
      oldbalanceDest: 0, newbalanceDest: 0, dest_tx_count_1h: 4,
      syn_is_new_device: 1, syn_is_odd_hour: 1, syn_beneficiary_familiarity: 0.08,
      label: "Preset: Odd-Hour New-Device Drain",
    });
  });
  document.getElementById("btn-preset-borderline").addEventListener("click", () => {
    fillForm({
      type: "TRANSFER", amount: 185000, oldbalanceOrg: 320000, newbalanceOrig: 135000,
      oldbalanceDest: 15000, newbalanceDest: 200000, dest_tx_count_1h: 2,
      syn_is_new_device: 1, syn_is_odd_hour: 0, syn_beneficiary_familiarity: 0.42,
      label: "Preset: Borderline High Transfer",
    });
  });

  document.getElementById("sim-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("btn-score");
    btn.disabled = true;
    btn.textContent = "Running Classical + Quantum Circuits...";
    try {
      const fd = new FormData(e.target);
      const payload = Object.fromEntries(fd.entries());
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      renderPredictionCards(data);
    } finally {
      btn.disabled = false;
      btn.textContent = "Score Across All 8 Models";
    }
  });
}

function renderPredictionCards(data) {
  const banner = document.getElementById("disagreement-banner");
  banner.classList.remove("hidden", "agreed");
  if (data.disagreement) {
    banner.innerHTML =
      `<strong>MODEL DISAGREEMENT DETECTED</strong> — ` +
      `${data.flagged_count}/${data.total_models} models flagged this transaction ` +
      `(score spread: <strong>${data.score_spread.toFixed(3)}</strong>, ` +
      `Hybrid Consensus: <strong>${data.consensus_tier}</strong>).`;
  } else {
    banner.classList.add("agreed");
    banner.innerHTML =
      `<strong>FULL MODEL CONSENSUS: ${data.consensus_tier}</strong> — ` +
      `All ${data.total_models} models agree (score spread: ${data.score_spread.toFixed(3)}).`;
  }

  const hybBox = document.getElementById("hybrid-breakdown");
  if (data.hybrid_explain) {
    const h = data.hybrid_explain;
    hybBox.classList.remove("hidden");
    hybBox.innerHTML = `
      <h3>Hybrid Meta-Stack Component Breakdown</h3>
      <div class="meta-line">
        XGBoost: <strong>${h.xgb.toFixed(3)}</strong> (w=${h.weights.xgb.toFixed(2)}) &nbsp;|&nbsp;
        Isolation Forest: <strong>${h.iforest.toFixed(3)}</strong> (w=${h.weights.iforest.toFixed(2)}) &nbsp;|&nbsp;
        QSVC (6q): <strong>${h.qsvc.toFixed(3)}</strong> (w=${h.weights.qsvc.toFixed(2)}) &nbsp;|&nbsp;
        QSVDD (6q): <strong>${h.qsvdd.toFixed(3)}</strong> (w=${h.weights.qsvdd.toFixed(2)}) &nbsp;|&nbsp;
        |XGB - QSVC|: <strong>${h.classical_quantum_disagreement.toFixed(3)}</strong>
      </div>`;
  } else {
    hybBox.classList.add("hidden");
  }

  const grid = document.getElementById("cards-grid");
  grid.innerHTML = (data.cards || [])
    .map((c) => {
      const famClass = c.family.includes("Quantum")
        ? c.family.includes("Hybrid") ? "fam-hyb" : "fam-qnt"
        : "";
      return `
        <div class="model-card ${famClass}">
          <div class="model-card-head">
            <div>
              <div class="model-title">${c.model}</div>
              <div class="fam-tag">${c.family} (${c.train_set}, ${c.n_features}f${c.n_qubits ? `/${c.n_qubits}q` : ""})</div>
            </div>
            <span class="tier-badge tier-${c.tier}">${c.tier}</span>
          </div>
          <div class="score-big">${c.score.toFixed(3)}</div>
          <div class="meta-line">
            Flagged: <strong>${c.flagged ? "YES" : "NO"}</strong> &nbsp;|&nbsp;
            Live Latency: <strong>${c.latency_ms.toFixed(2)} ms</strong>
          </div>
          <div class="meta-line">t_flag: ${c.t_flag.toFixed(3)} &nbsp;|&nbsp; t_high: ${c.t_high.toFixed(3)}</div>
        </div>`;
    })
    .join("");
}

async function loadHistory() {
  const res = await fetch("/api/history?limit=40");
  const data = await res.json();
  const rows = data.rows || [];
  const highCount = rows.filter((r) => r.consensus_tier === "HIGH").length;
  const disCount = rows.filter((r) => r.disagreement === 1).length;

  document.getElementById("history-kpis").innerHTML = `
    <div class="kpi-box"><div class="meta-line">Logged Transactions</div><div class="kpi-val">${rows.length}</div></div>
    <div class="kpi-box"><div class="meta-line">HIGH Risk Consensus</div><div class="kpi-val">${highCount}</div></div>
    <div class="kpi-box"><div class="meta-line">Model Disagreements</div><div class="kpi-val">${disCount}</div></div>
  `;

  document.querySelector("#history-table tbody").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td>#${r.id}</td>
        <td>${r.created_at}</td>
        <td>${r.label}</td>
        <td>${r.feature_set} (${r.train_set})</td>
        <td>${r.tx_type}</td>
        <td>${Number(r.amount).toLocaleString()}</td>
        <td><span class="tier-badge tier-${r.consensus_tier}">${r.consensus_tier}</span></td>
        <td>${r.disagreement ? "Yes" : "No"}</td>
        <td>${Number(r.spread).toFixed(3)}</td>
      </tr>`
    )
    .join("");
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  checkHealth();
  loadArena();
  loadSamples();
  setupSimulator();
  document.getElementById("arena-feature-set").addEventListener("change", loadArena);
  document.getElementById("arena-train-mode").addEventListener("change", loadArena);
  document.getElementById("arena-include-refs").addEventListener("change", loadArena);
  document.getElementById("btn-refresh-history").addEventListener("click", loadHistory);
});
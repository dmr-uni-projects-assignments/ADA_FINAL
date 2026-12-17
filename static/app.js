/**
 * WindJob Frontend Application Controller:
 * Manages workload presets, live job table editor, solver brain toggles, complexity display, and comparison benchmarks.
 */
(function () {
  const SOLVERS = [
    {
      id: "Greedy",
      label: "Greedy",
      sub: "Local Heuristic",
      time: "O(N² + T)",
      space: "O(N + T)",
      isHybrid: false,
    },
    {
      id: "Pure_DC",
      label: "Divide & Conquer",
      sub: "Pure D&C (N≤16, No DP)",
      time: "O((N/2)! · T · H)",
      space: "O(N + T + H)",
      isHybrid: false,
    },
    {
      id: "Bitmask_DP",
      label: "Dynamic Programming",
      sub: "N≤16 Exact / Beam",
      time: "O(2^N · N · T · H)",
      space: "O(2^N · T · H)",
      isHybrid: false,
    },
    {
      id: "Hybrid_DC_DP",
      label: "Hybrid D&C + DP",
      sub: "N≤32 Split / Beam",
      time: "O(2^(N/2) · N · T · H²)",
      space: "O(2^(N/2) · T · H)",
      isHybrid: true,
    },
    {
      id: "Brute_Force",
      label: "Brute-Force",
      sub: "N≤10 Exact",
      time: "O(N! · T)",
      space: "O(N + T + N·H)",
      isHybrid: false,
    },
  ];

  const COMPLEXITY_BY_MODE = {
    Greedy: { time: "O(N² + T)", space: "O(N + T)" },
    Pure_DC: { time: "O((N/2)! · T · H)", space: "O(N + T + H)" },
    Bitmask_DP: { time: "O(2^N · N · T · H)", space: "O(2^N · T · H)" },
    Bitmask_DP_Beam: { time: "O(T · B · N)", space: "O(T · B)" },
    Hybrid_DC_DP: { time: "O(2^(N/2) · N · T · H²)", space: "O(2^(N/2) · T · H)" },
    Hybrid_DC_Beam: { time: "O(T · B · N)", space: "O(T · B)" },
    Brute_Force: { time: "O(N! · T)", space: "O(N + T + N·H)" },
  };

  const state = {
    presets: [],
    activePresetId: "thermal_trap",
    activeSolver: "Bitmask_DP",
    T: 25,
    alpha: 0.15,
    jobs: [],
    currentResult: null,
    compareResults: [],
  };

  const els = {
    presetBar: document.getElementById("preset-bar"),
    presetTitle: document.getElementById("active-preset-title"),
    presetDesc: document.getElementById("active-preset-desc"),
    jobCountBadge: document.getElementById("job-count-badge"),
    paramT: document.getElementById("param-T"),
    paramAlpha: document.getElementById("param-alpha"),
    btnRunActive: document.getElementById("btn-run-active"),
    solverToggles: document.getElementById("solver-toggles"),
    btnCompareAll: document.getElementById("btn-compare-all"),
    statusIndicator: document.getElementById("status-indicator"),
    kpiAlgo: document.getElementById("kpi-algo"),
    kpiComplexity: document.getElementById("kpi-complexity"),
    kpiScore: document.getElementById("kpi-score"),
    kpiTime: document.getElementById("kpi-time"),
    kpiMem: document.getElementById("kpi-mem"),
    kpiTemp: document.getElementById("kpi-temp"),
    chartsContainer: document.getElementById("charts-container"),
    chartHoverReadout: document.getElementById("chart-hover-readout"),
    compareSection: document.getElementById("compare-section"),
    compareTbody: document.getElementById("compare-tbody"),
    jobsTbody: document.getElementById("jobs-tbody"),
    addJobForm: document.getElementById("add-job-form"),
    newJobName: document.getElementById("new-job-name"),
    newJobDur: document.getElementById("new-job-dur"),
    newJobVal: document.getElementById("new-job-val"),
    newJobDh: document.getElementById("new-job-dh"),
  };

  function setStatus(msg, isError = false) {
    els.statusIndicator.textContent = msg;
    els.statusIndicator.className = isError ? "status-text err mono" : "status-text mono";
  }

  function isSolverDisabled(solverId, n) {
    if (solverId === "Brute_Force" && n > 10) return true;
    if (solverId === "Pure_DC" && n > 16) return true;
    return false;
  }

  function renderPresetButtons() {
    els.presetBar.innerHTML = "";
    state.presets.forEach((preset) => {
      const isActive = preset.id === state.activePresetId;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = isActive ? "preset-btn active" : "preset-btn";
      btn.textContent = `${preset.name} (N=${preset.jobs.length})`;
      btn.addEventListener("click", () => selectPreset(preset.id));
      els.presetBar.appendChild(btn);
    });
  }

  function renderSolverToggles() {
    els.solverToggles.innerHTML = "";
    const n = state.jobs.length;

    if (isSolverDisabled(state.activeSolver, n)) {
      state.activeSolver = "Bitmask_DP";
    }

    SOLVERS.forEach((solver) => {
      const disabled = isSolverDisabled(solver.id, n);
      const isActive = state.activeSolver === solver.id;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.disabled = disabled;
      btn.className = "solver-btn" + (isActive ? " active" : "");

      if (solver.id === "Brute_Force" && disabled) {
        btn.title = "Disabled for N > 10 due to factorial O(N! * T) complexity";
      } else if (solver.id === "Pure_DC" && disabled) {
        btn.title = "Disabled for N > 16 (Pure non-DP D&C caps at N/2 <= 8 per half)";
      }

      let dynamicSub = solver.sub;
      let timeStr = solver.time;
      let spaceStr = solver.space;

      if (solver.id === "Bitmask_DP") {
        dynamicSub = n <= 16 ? "Exact DP" : "Beam B=200";
        if (n > 16) {
          timeStr = COMPLEXITY_BY_MODE.Bitmask_DP_Beam.time;
          spaceStr = COMPLEXITY_BY_MODE.Bitmask_DP_Beam.space;
        }
      } else if (solver.id === "Hybrid_DC_DP") {
        dynamicSub = n <= 32 ? "Exact Split" : "Beam B=200";
        if (n > 32) {
          timeStr = COMPLEXITY_BY_MODE.Hybrid_DC_Beam.time;
          spaceStr = COMPLEXITY_BY_MODE.Hybrid_DC_Beam.space;
        }
      }

      const hybridBadge = solver.isHybrid ? '<span class="solver-tag">HYBRID</span>' : "";
      btn.innerHTML = `
        <div><span>${solver.label}</span>${hybridBadge} <span class="solver-sub">(${dynamicSub})</span></div>
        <div class="solver-sub">Time: ${timeStr} &middot; Space: ${spaceStr}</div>
      `;
      if (!disabled) {
        btn.addEventListener("click", () => {
          state.activeSolver = solver.id;
          renderSolverToggles();
          solveActive();
        });
      }
      els.solverToggles.appendChild(btn);
    });
  }

  function renderJobTable() {
    els.jobCountBadge.textContent = `N = ${state.jobs.length}`;
    els.jobsTbody.innerHTML = "";

    state.jobs.forEach((job, idx) => {
      const tr = document.createElement("tr");
      tr.className = "job-row";
      const badgeClass =
        job.delta_h >= 15
          ? "badge-heavy"
          : job.delta_h < 0
          ? "badge-cooling"
          : "badge-light";
      const badgeLabel = job.delta_h >= 15 ? "Heavy" : job.delta_h < 0 ? "Cooling" : "Light";

      tr.innerHTML = `
        <td class="muted">JOB_${job.id}</td>
        <td>${job.name || `Workload-${job.id}`}</td>
        <td class="text-right">
          <input data-field="duration" data-idx="${idx}" type="number" min="1" max="100" value="${job.duration}"
                 class="cell-input w-14" />
        </td>
        <td class="text-right">
          <input data-field="value" data-idx="${idx}" type="number" min="1" max="10000" value="${job.value}"
                 class="cell-input w-16" />
        </td>
        <td class="text-right">
          <input data-field="delta_h" data-idx="${idx}" type="number" min="-25" max="40" value="${job.delta_h}"
                 class="cell-input w-dh" />
        </td>
        <td class="text-right">
          <span class="badge-pill ${badgeClass}">${badgeLabel}</span>
        </td>
        <td class="text-right">
          <button type="button" data-del="${idx}" class="btn-del">Delete</button>
        </td>
      `;
      els.jobsTbody.appendChild(tr);
    });

    els.jobsTbody.querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("change", (e) => {
        const idx = parseInt(e.target.dataset.idx, 10);
        const field = e.target.dataset.field;
        let val = parseInt(e.target.value, 10);
        if (field === "duration") val = Math.max(1, val || 1);
        if (field === "value") val = Math.max(1, val || 1);
        if (field === "delta_h") val = Math.max(-25, Math.min(40, isNaN(val) ? 0 : val));
        state.jobs[idx][field] = val;
        renderJobTable();
        solveActive();
      });
    });

    els.jobsTbody.querySelectorAll("button[data-del]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const idx = parseInt(e.target.dataset.del, 10);
        state.jobs.splice(idx, 1);
        renderSolverToggles();
        renderJobTable();
        solveActive();
      });
    });
  }

  function updateKPIsAndCharts(result) {
    state.currentResult = result;
    const comp = COMPLEXITY_BY_MODE[result.algorithm] || { time: "-", space: "-" };
    els.kpiAlgo.textContent = result.algorithm;
    els.kpiComplexity.textContent = `Time: ${comp.time} · Space: ${comp.space}`;
    els.kpiScore.textContent = result.total_score.toLocaleString();
    els.kpiTime.textContent = `${result.execution_time_ms.toFixed(2)} ms`;
    els.kpiMem.textContent = `${result.peak_memory_mb.toFixed(3)} MB`;

    const peakTemp = result.timeline.reduce((mx, s) => Math.max(mx, s.heat_after), 40);
    els.kpiTemp.textContent = `${peakTemp}°C / 100°C`;

    window.renderWindJobCharts({
      container: els.chartsContainer,
      readoutEl: els.chartHoverReadout,
      timeline: result.timeline,
      jobs: state.jobs,
      T: state.T,
      alpha: state.alpha,
    });
  }

  async function callSolveAPI(algorithm) {
    const resp = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        algorithm,
        T: state.T,
        alpha: state.alpha,
        jobs: state.jobs,
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || "Solver API error");
    }
    return resp.json();
  }

  async function solveActive() {
    try {
      setStatus(`Solving with ${state.activeSolver}...`);
      const res = await callSolveAPI(state.activeSolver);
      updateKPIsAndCharts(res);
      setStatus(`Solved (${res.algorithm})`);
    } catch (err) {
      setStatus(err.message, true);
    }
  }

  async function compareAll() {
    const n = state.jobs.length;
    const eligible = SOLVERS.filter((s) => !isSolverDisabled(s.id, n));
    try {
      setStatus("Benchmarking all eligible solvers...");
      const results = await Promise.all(
        eligible.map(async (s) => ({
          requested: s.label,
          isHybrid: s.isHybrid,
          data: await callSolveAPI(s.id),
        }))
      );
      state.compareResults = results;

      const maxScore = Math.max(1, ...results.map((r) => r.data.total_score));
      els.compareTbody.innerHTML = "";

      results.forEach(({ requested, isHybrid, data }) => {
        const pct = ((data.total_score / maxScore) * 100).toFixed(1);
        const isBest = data.total_score === maxScore;
        const comp = COMPLEXITY_BY_MODE[data.algorithm] || { time: "-", space: "-" };
        const hybridTag = isHybrid ? '<span class="solver-tag">HYBRID</span>' : "";
        const tr = document.createElement("tr");
        tr.className = "compare-row";
        tr.innerHTML = `
          <td class="text-white" style="font-weight:600">${requested}${hybridTag}</td>
          <td class="text-sky">${data.algorithm}</td>
          <td class="text-amber">${comp.time}</td>
          <td class="muted">${comp.space}</td>
          <td class="text-right ${isBest ? "text-emerald" : ""}" style="font-weight:700">
            ${data.total_score} ${isBest ? "★" : ""}
          </td>
          <td class="text-right">${data.execution_time_ms.toFixed(2)} ms</td>
          <td class="text-right">${data.peak_memory_mb.toFixed(4)} MB</td>
          <td class="text-right">
            <span class="badge-pill ${isBest ? "badge-opt" : "badge-sub"}">${pct}%</span>
          </td>
        `;
        tr.addEventListener("click", () => updateKPIsAndCharts(data));
        els.compareTbody.appendChild(tr);
      });

      els.compareSection.classList.remove("hidden");
      const activeMatch = results.find(
        (r) =>
          r.data.algorithm === state.activeSolver ||
          (state.activeSolver === "Bitmask_DP" && r.data.algorithm.startsWith("Bitmask_DP")) ||
          (state.activeSolver === "Hybrid_DC_DP" && r.data.algorithm.startsWith("Hybrid_DC"))
      );
      if (activeMatch) {
        updateKPIsAndCharts(activeMatch.data);
      }
      setStatus("Comparison complete");
    } catch (err) {
      setStatus(err.message, true);
    }
  }

  function selectPreset(presetId) {
    const preset = state.presets.find((p) => p.id === presetId);
    if (!preset) return;
    state.activePresetId = preset.id;
    state.T = preset.T;
    state.alpha = preset.alpha;
    state.jobs = preset.jobs.map((j) => ({ ...j }));

    els.presetTitle.textContent = preset.name;
    els.presetDesc.textContent = preset.description;
    els.paramT.value = preset.T;
    els.paramAlpha.value = preset.alpha;
    els.compareSection.classList.add("hidden");

    renderPresetButtons();
    renderSolverToggles();
    renderJobTable();
    solveActive();
  }

  async function init() {
    els.btnRunActive.addEventListener("click", () => {
      state.T = Math.max(1, parseInt(els.paramT.value, 10) || 25);
      state.alpha = Math.min(0.99, Math.max(0.01, parseFloat(els.paramAlpha.value) || 0.15));
      solveActive();
    });

    els.btnCompareAll.addEventListener("click", () => {
      state.T = Math.max(1, parseInt(els.paramT.value, 10) || 25);
      state.alpha = Math.min(0.99, Math.max(0.01, parseFloat(els.paramAlpha.value) || 0.15));
      compareAll();
    });

    els.addJobForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const nextId = state.jobs.reduce((mx, j) => Math.max(mx, j.id), -1) + 1;
      const dur = Math.max(1, parseInt(els.newJobDur.value, 10) || 1);
      const val = Math.max(1, parseInt(els.newJobVal.value, 10) || 50);
      const dh = Math.max(-25, Math.min(40, parseInt(els.newJobDh.value, 10) || 0));
      const label = els.newJobName.value.trim() || `Custom-Job-${nextId}`;
      state.jobs.push({ id: nextId, name: label, duration: dur, value: val, delta_h: dh });
      els.newJobName.value = "";
      renderSolverToggles();
      renderJobTable();
      solveActive();
    });

    window.addEventListener("resize", () => {
      if (state.currentResult) {
        window.renderWindJobCharts({
          container: els.chartsContainer,
          readoutEl: els.chartHoverReadout,
          timeline: state.currentResult.timeline,
          jobs: state.jobs,
          T: state.T,
          alpha: state.alpha,
        });
      }
    });

    const resp = await fetch("/api/workloads");
    state.presets = await resp.json();
    if (state.presets.length > 0) {
      selectPreset(state.presets[0].id);
    }
  }

  init();
})();

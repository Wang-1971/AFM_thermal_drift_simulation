/* ==========================================================================
   Follow-on study interactions
   Depends on window.RESEARCH_DATA from research-data.js.
   ========================================================================== */

(() => {
  "use strict";

  const $ = (selector, context = document) => context.querySelector(selector);
  const $$ = (selector, context = document) => Array.from(context.querySelectorAll(selector));
  const researchData = window.RESEARCH_DATA || null;

  const fixed = (value, digits) =>
    new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(value);

  /* ------------------------------------------------------------------------
     Multi-frame trajectory explorer
     ------------------------------------------------------------------------ */

  const explorer = $("[data-benchmark-explorer]");

  if (explorer) {
    const chart = $("[data-explorer-chart]", explorer);
    const live = $("[data-explorer-live]", explorer);
    const buttons = $$("button[data-explorer-protocol], button[data-explorer-mode], button[data-explorer-noise]", explorer);
    const state = { protocol: "A", mode: "rigid", noise: "0.5" };

    function setExplorerPressed() {
      for (const button of buttons) {
        let pressed = false;
        if (button.dataset.explorerProtocol) pressed = button.dataset.explorerProtocol === state.protocol;
        else if (button.dataset.explorerMode) pressed = button.dataset.explorerMode === state.mode;
        else if (button.dataset.explorerNoise) pressed = button.dataset.explorerNoise === state.noise;
        button.setAttribute("aria-pressed", String(pressed));
      }
    }

    function renderExplorer() {
      if (!chart) return;
      const rows = researchData && researchData.benchmark ? researchData.benchmark[`${state.protocol}|${state.mode}|${state.noise}`] : null;

      if (!rows || !rows.length) {
        chart.replaceChildren();
        if (live) live.textContent = "Interactive explorer unavailable. See the recorded trajectory tables below.";
        return;
      }

      const peak = Math.max(...rows.flatMap((row) => [row.adjacent, row.global])) || 1;
      chart.replaceChildren();

      for (const row of rows) {
        const rowEl = document.createElement("div");
        rowEl.className = "explorer-row";

        const time = document.createElement("span");
        time.className = "explorer-row__label";
        time.textContent = `${row.frame} s`;

        const bars = document.createElement("div");
        bars.className = "explorer-row__bars";

        const methods = [
          { key: "adjacent", label: "Adjacent", value: row.adjacent },
          { key: "global", label: "Global LS", value: row.global },
        ];

        for (const method of methods) {
          const methodEl = document.createElement("div");
          methodEl.className = "explorer-method";

          const name = document.createElement("span");
          name.className = `explorer-method__name explorer-method__name--${method.key}`;
          name.textContent = method.label;

          const track = document.createElement("span");
          track.className = "explorer-track";
          const fill = document.createElement("span");
          fill.className = `explorer-fill explorer-fill--${method.key}`;
          fill.style.setProperty("--value", String(method.value / peak));
          track.appendChild(fill);

          const value = document.createElement("span");
          value.className = "explorer-method__value";
          value.textContent = `${fixed(method.value, 3)} nm`;

          methodEl.append(name, track, value);
          bars.appendChild(methodEl);
        }

        rowEl.append(time, bars);
        chart.appendChild(rowEl);
      }

      const label = `${state.protocol} · ${state.mode} · ${state.noise} nm`;
      chart.setAttribute(
        "aria-label",
        `Trajectory vector RMSE for protocol ${state.protocol}, ${state.mode} frames, ${state.noise} nanometre height noise.`
      );
      if (live) {
        const summary = rows
          .map((row) => `${row.frame} s: adjacent ${fixed(row.adjacent, 3)} nm, global ${fixed(row.global, 3)} nm`)
          .join("; ");
        live.textContent = `${label}. ${summary}.`;
      }
      setExplorerPressed();
    }

    explorer.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button || !explorer.contains(button)) return;
      if (button.dataset.explorerProtocol) state.protocol = button.dataset.explorerProtocol;
      else if (button.dataset.explorerMode) state.mode = button.dataset.explorerMode;
      else if (button.dataset.explorerNoise) state.noise = button.dataset.explorerNoise;
      else return;
      renderExplorer();
    });

    renderExplorer();
  }

  /* ------------------------------------------------------------------------
     SimuScan metric switch
     ------------------------------------------------------------------------ */

  const simuscanChart = $("[data-simuscan-chart]");

  if (simuscanChart) {
    const panel = simuscanChart.closest("[data-simuscan-chart-panel]") || document;
    const buttons = $$("[data-simuscan-metric]", panel);
    const status = $("[data-simuscan-status]", panel);
    let metric = "mAP50-95";

    function renderSimuscan(metricKey) {
      const group = researchData && researchData.simuscan ? researchData.simuscan[metricKey] : null;
      if (!group) {
        if (status) status.textContent = "Interactive metric data unavailable. The complete recorded table is below.";
        return;
      }

      metric = metricKey;
      for (const button of buttons) {
        button.setAttribute("aria-pressed", String(button.dataset.simuscanMetric === metricKey));
      }

      const rows = $$(".mAP-chart__row", simuscanChart);
      for (const row of rows) {
        const entry = group[row.dataset.subset];
        if (!entry) continue;
        for (const weight of ["base", "tuned"]) {
          const bar = $(`[data-simuscan-bar="${weight}"]`, row);
          const value = $(`[data-simuscan-value="${weight}"]`, row);
          if (bar) bar.style.setProperty("--value", String(entry[weight]));
          if (value) value.textContent = fixed(entry[weight], 4);
        }
      }

      simuscanChart.setAttribute(
        "aria-label",
        metricKey === "mAP50"
          ? "Box mAP50 on clean, mild, medium and severe test sets for the base and fine-tuned detectors."
          : "Box mAP50-95 on clean, mild, medium and severe test sets for the base and fine-tuned detectors."
      );

      if (status) {
        status.textContent =
          metricKey === "mAP50"
            ? "Showing box mAP50. Both weights reach 1.0000 on clean, mild and medium; severe rises from 0.9632 to 0.9901."
            : "Showing box mAP50–95. The tuned detector improves on all four test sets; the largest gain is on the clean set.";
      }
    }

    panel.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-simuscan-metric]");
      if (!button) return;
      const nextMetric = button.dataset.simuscanMetric;
      if (nextMetric && nextMetric !== metric) renderSimuscan(nextMetric);
    });

    renderSimuscan("mAP50-95");
  }
})();

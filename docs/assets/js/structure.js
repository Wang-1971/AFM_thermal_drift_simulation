/* ==========================================================================
   Structure lab interactions
   Requires structure-data.js, structure-kernel.js and site.js.
   ========================================================================== */

(() => {
  "use strict";

  const kernel = window.StructureAFM;
  const labData = window.STRUCTURE_LAB_DATA;
  const lab = document.querySelector("[data-structure-lab]");
  if (!kernel || !labData || !lab) {
    const fallback = document.querySelector("[data-lab-message]");
    if (fallback) {
      fallback.textContent = "The structure lab could not load its browser modules.";
      fallback.classList.add("is-error");
    }
    return;
  }

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const els = {
    fileInput: $("[data-lab-file]", lab),
    openFile: $("[data-lab-open-file]", lab),
    useSample: $("[data-lab-use-sample]", lab),
    fileInfo: $("[data-lab-fileinfo]", lab),
    protocolButtons: $$("[data-lab-protocol]", lab),
    duration: $("[data-lab-duration]", lab),
    durationPresets: $$("[data-lab-duration-preset]", lab),
    pixel: $("[data-lab-pixel]", lab),
    tip: $("[data-lab-tip]", lab),
    tipValue: $("[data-lab-tip-value]", lab),
    noise: $("[data-lab-noise]", lab),
    noiseValue: $("[data-lab-noise-value]", lab),
    autoOrient: $("[data-lab-auto-orient]", lab),
    autoLevel: $("[data-lab-auto-level]", lab),
    includeHetatm: $("[data-lab-include-hetatm]", lab),
    includeZ: $("[data-lab-include-z]", lab),
    rotateX: $("[data-lab-rx]", lab),
    rotateY: $("[data-lab-ry]", lab),
    rotateZ: $("[data-lab-rz]", lab),
    render: $("[data-lab-render]", lab),
    reset: $("[data-lab-reset]", lab),
    modeButtons: $$("[data-lab-mode]", lab),
    autoBrightness: $("[data-lab-auto-brightness]", lab),
    heightBar: $(".lab-scale__bar--height", lab),
    compare: $("[data-lab-compare]", lab),
    reveal: $("[data-lab-reveal]", lab),
    clean: $("[data-lab-clean]", lab),
    drift: $("[data-lab-drift]", lab),
    diff: $("[data-lab-diff]", lab),
    driftLabel: $("[data-lab-drift-label]", lab),
    heightView: $("[data-lab-height-view]", lab),
    diffView: $("[data-lab-diff-view]", lab),
    heightScale: $("[data-lab-height-scale]", lab),
    diffScale: $("[data-lab-diff-scale]", lab),
    heightMin: $("[data-lab-height-min]", lab),
    heightMax: $("[data-lab-height-max]", lab),
    diffMin: $("[data-lab-diff-min]", lab),
    diffMax: $("[data-lab-diff-max]", lab),
    atomStat: $("[data-lab-stat-atoms]", lab),
    gridStat: $("[data-lab-stat-grid]", lab),
    fovStat: $("[data-lab-stat-fov]", lab),
    driftStat: $("[data-lab-stat-drift]", lab),
    message: $("[data-lab-message]", lab),
    loading: $("[data-lab-loading]", lab),
    loadingText: $("[data-lab-loading-text]", lab),
    downloadClean: $('[data-lab-download="clean"]', lab),
    downloadDrift: $('[data-lab-download="drift"]', lab),
    stage: $(".lab-stage", lab),
    drop: $("[data-lab-open-file]", lab),
  };

  const HEIGHT_STOPS = [
    [0.00, [0, 0, 0]],
    [0.25, [128, 0, 0]],
    [0.50, [255, 128, 0]],
    [0.75, [255, 255, 128]],
    [1.00, [255, 255, 255]],
  ];

  const DIFF_STOPS = [
    [0.00, [40, 97, 167]],
    [0.25, [126, 166, 204]],
    [0.50, [243, 238, 227]],
    [0.75, [226, 160, 95]],
    [1.00, [189, 76, 44]],
  ];

  const MAX_FILE_BYTES = 16 * 1024 * 1024;
  const MAX_ATOMS = 40000;
  const MAX_GRID = 256;
  const SAMPLE_URL = "assets/data/structures/1AEI.pdb";

  const state = {
    fileName: "",
    sourceText: "",
    parsed: null,
    isSample: false,
    prepared: null,
    clean: null,
    drift: null,
    difference: null,
    protocol: "A",
    duration: 1.0,
    pixelSize: 1.0,
    tipRadius: 20,
    noise: 0.2,
    autoOrient: true,
    autoLevel: true,
    autoBrightness: true,
    includeHetatm: true,
    includeZ: true,
    rotateX: 0,
    rotateY: 0,
    rotateZ: 0,
    mode: "height",
    reveal: 55,
    busy: false,
  };

  let sampleSourceText = null;
  let renderTimer = null;
  let dragDepth = 0;
  let sourceGeneration = 0;
  let renderGeneration = 0;

  const integer = new Intl.NumberFormat("en-US");

  function byId(selector) {
    return $(selector, lab);
  }

  function toNumber(value, fallback) {
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function fixed(value, digits) {
    return Number(value).toFixed(digits);
  }

  function signed(value, digits) {
    const sign = value < 0 ? "−" : "+";
    return sign + Math.abs(value).toFixed(digits);
  }

  function setStatus(text, tone) {
    if (!els.message) return;
    els.message.textContent = text;
    els.message.classList.toggle("is-error", tone === "error");
    els.message.classList.toggle("is-warning", tone === "warning");
  }

  function setBusy(busy, text) {
    state.busy = busy;
    if (els.loading) els.loading.hidden = !busy;
    if (els.loadingText && text) els.loadingText.textContent = text;
    if (els.stage) els.stage.setAttribute("aria-busy", String(busy));
    if (els.render) els.render.disabled = busy;
    updateDownloadAvailability();
  }

  function updateDownloadAvailability() {
    const available = Boolean(state.clean && state.drift && !state.busy);
    if (els.downloadClean) els.downloadClean.disabled = !available;
    if (els.downloadDrift) els.downloadDrift.disabled = !available;
  }

  function parseOptions() {
    return {
      includeHetatm: state.includeHetatm,
      excludeWater: true,
      maxAtoms: MAX_ATOMS,
    };
  }

  function updateFileInfo() {
    if (!els.fileInfo) return;
    if (!state.parsed) {
      els.fileInfo.textContent = "No structure loaded.";
      return;
    }
    const atoms = state.parsed.atoms;
    const chains = new Set(atoms.map((atom) => atom.chain).filter(Boolean));
    const hetatm = atoms.filter((atom) => atom.record === "HETATM").length;
    const parts = [];
    if (state.isSample) {
      parts.push("RCSB PDB 1AEI · annexin XII hexamer");
    } else {
      parts.push(state.fileName || "Uploaded structure");
    }
    parts.push(state.parsed.format.toUpperCase());
    parts.push(`${integer.format(atoms.length)} atoms`);
    if (chains.size) parts.push(`${chains.size} chain${chains.size === 1 ? "" : "s"}`);
    if (hetatm) parts.push(`${integer.format(hetatm)} HETATM`);
    els.fileInfo.textContent = parts.join(" · ");
    els.fileInfo.classList.remove("is-error");
  }

  function syncControls() {
    for (const button of els.protocolButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.labProtocol === state.protocol));
    }
    if (els.duration) els.duration.value = String(state.duration);
    if (els.pixel) els.pixel.value = String(state.pixelSize);
    if (els.autoBrightness) els.autoBrightness.setAttribute("aria-pressed", String(state.autoBrightness));
    if (els.tip) els.tip.value = String(state.tipRadius);
    if (els.tipValue) els.tipValue.textContent = `${state.tipRadius} Å`;
    if (els.noise) els.noise.value = String(state.noise);
    if (els.noiseValue) els.noiseValue.textContent = `${fixed(state.noise, 2)} Å`;
    if (els.autoOrient) els.autoOrient.checked = state.autoOrient;
    if (els.autoLevel) els.autoLevel.checked = state.autoLevel;
    if (els.includeHetatm) els.includeHetatm.checked = state.includeHetatm;
    if (els.includeZ) els.includeZ.checked = state.includeZ;
    if (els.rotateX) els.rotateX.value = String(state.rotateX);
    if (els.rotateY) els.rotateY.value = String(state.rotateY);
    if (els.rotateZ) els.rotateZ.value = String(state.rotateZ);
    if (els.reveal) {
      els.reveal.value = String(state.reveal);
      els.reveal.setAttribute("aria-valuetext", `${state.reveal} percent`);
      els.compare.style.setProperty("--reveal", `${state.reveal}%`);
    }
    for (const button of els.durationPresets) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.labDurationPreset) === state.duration));
    }
    for (const button of els.modeButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.labMode === state.mode));
    }
  }

  function setMode(mode) {
    state.mode = mode === "difference" ? "difference" : "height";
    if (els.heightView) els.heightView.hidden = state.mode !== "height";
    if (els.diffView) els.diffView.hidden = state.mode !== "difference";
    if (els.heightScale) els.heightScale.hidden = state.mode !== "height";
    if (els.diffScale) els.diffScale.hidden = state.mode !== "difference";
    for (const button of els.modeButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.labMode === state.mode));
    }
  }

  function buildLut(stops) {
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let lower = stops[0];
      let upper = stops[stops.length - 1];
      for (let s = 0; s < stops.length - 1; s++) {
        if (t >= stops[s][0] && t <= stops[s + 1][0]) {
          lower = stops[s];
          upper = stops[s + 1];
          break;
        }
      }
      const span = upper[0] - lower[0] || 1;
      const local = (t - lower[0]) / span;
      lut[i * 3] = Math.round(lower[1][0] + (upper[1][0] - lower[1][0]) * local);
      lut[i * 3 + 1] = Math.round(lower[1][1] + (upper[1][1] - lower[1][1]) * local);
      lut[i * 3 + 2] = Math.round(lower[1][2] + (upper[1][2] - lower[1][2]) * local);
    }
    return lut;
  }

  const heightBaseLut = buildLut(HEIGHT_STOPS);
  const diffLut = buildLut(DIFF_STOPS);
  const AUTO_BRIGHTNESS_TARGET = 0.44;
  let heightLut = heightBaseLut;

  function mappedLuminance(gamma, arrays, minimum, maximum) {
    const span = maximum - minimum || 1;
    let total = 0;
    let count = 0;
    for (const values of arrays) {
      for (let i = 0; i < values.length; i++) {
        let t = (values[i] - minimum) / span;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const index = Math.round(Math.pow(t, gamma) * 255) * 3;
        total += (
          0.2126 * heightBaseLut[index] +
          0.7152 * heightBaseLut[index + 1] +
          0.0722 * heightBaseLut[index + 2]
        ) / 255;
        count++;
      }
    }
    return count ? total / count : AUTO_BRIGHTNESS_TARGET;
  }

  function autoGamma(arrays, minimum, maximum) {
    const lowGamma = 0.5;
    const highGamma = 4;
    if (mappedLuminance(highGamma, arrays, minimum, maximum) >= AUTO_BRIGHTNESS_TARGET) return highGamma;
    if (mappedLuminance(lowGamma, arrays, minimum, maximum) <= AUTO_BRIGHTNESS_TARGET) return lowGamma;
    let low = lowGamma;
    let high = highGamma;
    for (let i = 0; i < 12; i++) {
      const mid = (low + high) / 2;
      if (mappedLuminance(mid, arrays, minimum, maximum) > AUTO_BRIGHTNESS_TARGET) low = mid;
      else high = mid;
    }
    return (low + high) / 2;
  }

  function tonedHeightLut(gamma) {
    if (Math.abs(gamma - 1) < 0.001) return heightBaseLut;
    const lut = new Uint8Array(256 * 3);
    for (let i = 0; i < 256; i++) {
      const index = Math.round(Math.pow(i / 255, gamma) * 255) * 3;
      lut[i * 3] = heightBaseLut[index];
      lut[i * 3 + 1] = heightBaseLut[index + 1];
      lut[i * 3 + 2] = heightBaseLut[index + 2];
    }
    return lut;
  }

  function heightGradient(gamma) {
    const stops = [];
    for (let i = 0; i <= 8; i++) {
      const t = i / 8;
      const index = Math.round(Math.pow(t, gamma) * 255) * 3;
      stops.push(`rgb(${heightBaseLut[index]}, ${heightBaseLut[index + 1]}, ${heightBaseLut[index + 2]}) ${t * 100}%`);
    }
    return `linear-gradient(90deg, ${stops.join(", ")})`;
  }

  function paint(canvas, values, width, minimum, maximum, lut) {
    if (!canvas) return;
    const n = width;
    canvas.width = n;
    canvas.height = n;
    const context = canvas.getContext("2d");
    if (!context) return;
    const image = context.createImageData(n, n);
    const pixels = image.data;
    const span = maximum - minimum || 1;
    for (let i = 0; i < values.length; i++) {
      let t = (values[i] - minimum) / span;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const lutIndex = Math.round(t * 255) * 3;
      const offset = i * 4;
      pixels[offset] = lut[lutIndex];
      pixels[offset + 1] = lut[lutIndex + 1];
      pixels[offset + 2] = lut[lutIndex + 2];
      pixels[offset + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }

  function rangeOf(...arrays) {
    let minimum = Infinity;
    let maximum = -Infinity;
    for (const values of arrays) {
      for (let i = 0; i < values.length; i++) {
        const value = values[i];
        if (value < minimum) minimum = value;
        if (value > maximum) maximum = value;
      }
    }
    return { minimum, maximum };
  }

  function maxAbs(values) {
    let maximum = 0;
    for (let i = 0; i < values.length; i++) {
      const value = Math.abs(values[i]);
      if (value > maximum) maximum = value;
    }
    return maximum || 1;
  }

  function drawMaps() {
    if (!state.clean || !state.drift || !state.difference) return;
    const n = state.clean.width;
    const heightRange = rangeOf(state.clean.height, state.drift.height);
    const diffRange = maxAbs(state.difference);
    const heightMinimum = Number.isFinite(heightRange.minimum) ? heightRange.minimum : 0;
    const heightMaximum = Number.isFinite(heightRange.maximum) ? heightRange.maximum : 1;
    const gamma = state.autoBrightness
      ? autoGamma([state.clean.height, state.drift.height], heightMinimum, heightMaximum)
      : 1;
    heightLut = tonedHeightLut(gamma);
    if (els.heightBar) els.heightBar.style.backgroundImage = heightGradient(gamma);

    paint(els.clean, state.clean.height, n, heightMinimum, heightMaximum, heightLut);
    paint(els.drift, state.drift.height, n, heightMinimum, heightMaximum, heightLut);
    paint(els.diff, state.difference, n, -diffRange, diffRange, diffLut);

    if (els.heightMin) els.heightMin.textContent = fixed(heightMinimum, 1);
    if (els.heightMax) els.heightMax.textContent = fixed(heightMaximum, 1);
    if (els.diffMin) els.diffMin.textContent = `−${fixed(diffRange, 2)}`;
    if (els.diffMax) els.diffMax.textContent = `+${fixed(diffRange, 2)}`;

    if (els.clean) {
      els.clean.setAttribute("aria-label", `Clean synthetic HS-AFM height map of ${state.fileName || "the structure"}, ${n} by ${n} pixels.`);
    }
    if (els.drift) {
      els.drift.setAttribute("aria-label", `Thermally drifted height map of ${state.fileName || "the structure"}, protocol ${state.protocol}, ${fixed(state.duration, 1)} second scan, ${n} by ${n} pixels.`);
    }
    if (els.diff) {
      els.diff.setAttribute("aria-label", `Difference map, drifted minus clean, for ${state.fileName || "the structure"}, protocol ${state.protocol}, ${fixed(state.duration, 1)} second scan.`);
    }
  }

  function updateReadout() {
    if (!state.clean || !state.drift) return;
    const clean = state.clean;
    const drift = state.drift;
    if (els.atomStat) els.atomStat.textContent = integer.format(clean.atoms);
    if (els.gridStat) els.gridStat.textContent = `${clean.width} × ${clean.heightPx}`;
    if (els.fovStat) els.fovStat.textContent = `${fixed(clean.fovA / 10, 1)} nm`;
    if (els.driftStat) {
      const end = drift.end;
      const zLabel = state.includeZ ? ` · Δz ${signed(end.dzNm, 2)} nm` : "";
      els.driftStat.textContent = `${state.protocol} · Δx ${signed(end.dxNm, 2)} nm · Δy ${signed(end.dyNm, 2)} nm${zLabel}`;
    }
    if (els.driftLabel) {
      const tone = state.protocol === "A" ? "a" : "b";
      els.driftLabel.dataset.tone = tone;
      els.driftLabel.textContent = `${state.protocol} drift`;
    }
  }

  function updateStatus() {
    if (!state.clean || !state.drift) return;
    const fraction = state.drift.outOfBoundsFraction;
    if (fraction > 0.05) {
      const percent = fraction * 100;
      const warning = percent > 20;
      let text = `Protocol ${state.protocol} at ${fixed(state.duration, 1)} s: ${fixed(percent, 1)}% of drift samples fall outside the image.`;
      if (warning) text += " Reduce the scan duration or use a larger field of view.";
      setStatus(text, warning ? "warning" : "");
      return;
    }
    setStatus(`Ready: ${state.clean.atoms.toLocaleString("en-US")} atoms rendered with protocol ${state.protocol} at ${fixed(state.duration, 1)} s.`);
  }

  function applyDriftAndDraw() {
    if (!state.clean) return;
    const protocolData = labData.protocols[state.protocol];
    if (!protocolData) return;
    const duration = clamp(Number(state.duration) || 0.5, 0.5, 240);
    state.duration = duration;
    const drift = kernel.applyDrift(state.clean.height, state.clean.width, state.clean.pixelSizeA, protocolData, duration, {
      includeZ: state.includeZ,
    });
    state.drift = drift;
    state.difference = kernel.differenceMap(state.clean.height, drift.height);
    drawMaps();
    updateReadout();
    updateStatus();
    updateDownloadAvailability();
  }

  function renderHeightMap() {
    if (!state.parsed) {
      setStatus("Load a PDB/mmCIF structure first.", "error");
      return;
    }
    const generation = ++renderGeneration;
    setBusy(true, `Mapping ${integer.format(state.parsed.atoms.length)} atoms…`);
    setStatus("Rendering the height map…");

    requestAnimationFrame(() => {
      window.setTimeout(() => {
        if (generation !== renderGeneration) return;
        try {
          const prepared = kernel.prepareAtoms(state.parsed.atoms, {
            autoOrient: state.autoOrient,
            autoLevelZ: state.autoLevel,
            rotateX: state.rotateX,
            rotateY: state.rotateY,
            rotateZ: state.rotateZ,
          });
          const clean = kernel.simulateHeightMap(prepared.atoms, {
            tipRadius: state.tipRadius,
            pixelSize: state.pixelSize,
            noiseLevel: state.noise,
            maxAtoms: MAX_ATOMS,
            maxGrid: MAX_GRID,
            seed: 1,
          });
          state.prepared = prepared;
          state.clean = clean;
          state.drift = null;
          state.difference = null;
          applyDriftAndDraw();
          setBusy(false);
          setMode(state.mode);
        } catch (error) {
          setBusy(false);
          setStatus(error && error.message ? error.message : "The height map could not be rendered.", "error");
        }
      }, 20);
    });
  }

  function scheduleHeightRender() {
    if (!state.parsed) return;
    if (renderTimer) window.clearTimeout(renderTimer);
    renderTimer = window.setTimeout(() => {
      renderTimer = null;
      renderHeightMap();
    }, 120);
  }

  function reparseSource() {
    if (!state.sourceText) return false;
    try {
      state.parsed = kernel.parseStructure(state.sourceText, state.fileName, parseOptions());
      updateFileInfo();
      return true;
    } catch (error) {
      setStatus(error && error.message ? error.message : "The structure could not be parsed.", "error");
      return false;
    }
  }

  function loadSource(name, text, isSample) {
    try {
      if (renderTimer) {
        window.clearTimeout(renderTimer);
        renderTimer = null;
      }
      const parsed = kernel.parseStructure(text, name, parseOptions());
      state.fileName = name;
      state.sourceText = text;
      state.parsed = parsed;
      state.isSample = Boolean(isSample);
      updateFileInfo();
      renderHeightMap();
    } catch (error) {
      setBusy(false);
      setStatus(error && error.message ? error.message : "The structure could not be parsed.", "error");
    }
  }

  async function getSampleSource() {
    if (sampleSourceText) return sampleSourceText;
    const response = await fetch(SAMPLE_URL, { cache: "force-cache" });
    if (!response.ok) throw new Error(`Could not load the 1AEI sample (HTTP ${response.status}).`);
    sampleSourceText = await response.text();
    return sampleSourceText;
  }

  async function useSample() {
    const generation = ++sourceGeneration;
    setBusy(true, "Loading RCSB PDB 1AEI…");
    setStatus("Loading the 1AEI sample…");
    try {
      const text = await getSampleSource();
      if (generation !== sourceGeneration) return;
      loadSource("1AEI.pdb", text, true);
    } catch (error) {
      if (generation !== sourceGeneration) return;
      setBusy(false);
      setStatus(error && error.message ? error.message : "The 1AEI sample could not be loaded. Upload a PDB/mmCIF file instead.", "error");
    }
  }

  async function handleFile(file) {
    if (!file) return;
    if (/\.pse$/i.test(file.name)) {
      setStatus("PyMOL .pse sessions are not supported. Export a PDB/mmCIF file from PyMOL first.", "error");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setStatus(`That file is ${fixed(file.size / 1024 / 1024, 1)} MB; the browser limit is 16 MB.`, "error");
      return;
    }
    const generation = ++sourceGeneration;
    setBusy(true, `Reading ${file.name}…`);
    setStatus(`Reading ${file.name}…`);
    try {
      const text = await file.text();
      if (generation !== sourceGeneration) return;
      loadSource(file.name, text, false);
    } catch (error) {
      if (generation !== sourceGeneration) return;
      setBusy(false);
      setStatus(error && error.message ? error.message : "The file could not be read.", "error");
    }
  }

  function resetDefaults() {
    state.protocol = "A";
    state.duration = 1;
    state.pixelSize = 1.0;
    state.tipRadius = 20;
    state.noise = 0.2;
    state.autoOrient = true;
    state.autoLevel = true;
    state.autoBrightness = true;
    state.includeHetatm = true;
    state.includeZ = true;
    state.rotateX = 0;
    state.rotateY = 0;
    state.rotateZ = 0;
    state.mode = "height";
    state.reveal = 55;
    syncControls();
    setMode("height");
    if (state.sourceText && reparseSource()) {
      state.clean = null;
      state.drift = null;
      state.difference = null;
      updateDownloadAvailability();
      scheduleHeightRender();
    }
  }

  function downloadCanvas(canvas, fileName) {
    if (!canvas) return;
    const link = document.createElement("a");
    link.download = fileName;
    link.href = canvas.toDataURL("image/png");
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function baseName() {
    return (state.fileName || "structure")
      .replace(/\.[^.]+$/, "")
      .replace(/[^A-Za-z0-9._-]+/g, "_")
      .slice(0, 48) || "structure";
  }

  function setDurationFromInput() {
    const value = Number.parseFloat(els.duration.value);
    if (!Number.isFinite(value)) return;
    const next = clamp(value, 0.5, 240);
    state.duration = next;
    for (const button of els.durationPresets) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.labDurationPreset) === next));
    }
    applyDriftAndDraw();
  }

  /* Events ----------------------------------------------------------------- */

  els.openFile.addEventListener("click", () => els.fileInput.click());

  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    els.fileInput.value = "";
    if (file) handleFile(file);
  });

  els.useSample.addEventListener("click", () => {
    useSample();
  });

  for (const eventName of ["dragenter", "dragover"]) {
    els.drop.addEventListener(eventName, (event) => {
      event.preventDefault();
      if (eventName === "dragenter") dragDepth++;
      els.drop.classList.add("is-dragover");
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    });
  }

  els.drop.addEventListener("dragleave", () => {
    dragDepth--;
    if (dragDepth <= 0) {
      dragDepth = 0;
      els.drop.classList.remove("is-dragover");
    }
  });

  els.drop.addEventListener("drop", (event) => {
    event.preventDefault();
    dragDepth = 0;
    els.drop.classList.remove("is-dragover");
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  /* Avoid accidental navigation when a file is dropped elsewhere in the lab. */
  for (const eventName of ["dragover", "drop"]) {
    lab.addEventListener(eventName, (event) => {
      if (!event.target.closest("[data-lab-open-file]")) event.preventDefault();
    });
  }

  for (const button of els.protocolButtons) {
    button.addEventListener("click", () => {
      state.protocol = button.dataset.labProtocol;
      syncControls();
      applyDriftAndDraw();
    });
  }

  els.duration.addEventListener("input", setDurationFromInput);
  els.duration.addEventListener("change", () => {
    const value = clamp(toNumber(els.duration.value, state.duration), 0.5, 240);
    state.duration = value;
    els.duration.value = String(value);
    applyDriftAndDraw();
  });

  for (const button of els.durationPresets) {
    button.addEventListener("click", () => {
      state.duration = Number(button.dataset.labDurationPreset);
      els.duration.value = String(state.duration);
      syncControls();
      applyDriftAndDraw();
    });
  }

  els.pixel.addEventListener("change", () => {
    state.pixelSize = toNumber(els.pixel.value, state.pixelSize);
    scheduleHeightRender();
  });

  els.tip.addEventListener("input", () => {
    state.tipRadius = toNumber(els.tip.value, state.tipRadius);
    if (els.tipValue) els.tipValue.textContent = `${state.tipRadius} Å`;
  });
  els.tip.addEventListener("change", scheduleHeightRender);

  els.noise.addEventListener("input", () => {
    state.noise = toNumber(els.noise.value, state.noise);
    if (els.noiseValue) els.noiseValue.textContent = `${fixed(state.noise, 2)} Å`;
  });
  els.noise.addEventListener("change", scheduleHeightRender);

  els.autoOrient.addEventListener("change", () => {
    state.autoOrient = els.autoOrient.checked;
    scheduleHeightRender();
  });
  els.autoLevel.addEventListener("change", () => {
    state.autoLevel = els.autoLevel.checked;
    scheduleHeightRender();
  });

  els.autoBrightness.addEventListener("click", () => {
    state.autoBrightness = !state.autoBrightness;
    syncControls();
    drawMaps();
  });

  els.includeHetatm.addEventListener("change", () => {
    state.includeHetatm = els.includeHetatm.checked;
    if (state.sourceText && reparseSource()) scheduleHeightRender();
  });

  els.includeZ.addEventListener("change", () => {
    state.includeZ = els.includeZ.checked;
    applyDriftAndDraw();
  });

  for (const control of [els.rotateX, els.rotateY, els.rotateZ]) {
    control.addEventListener("change", () => {
      state.rotateX = clamp(toNumber(els.rotateX.value, 0), -180, 180);
      state.rotateY = clamp(toNumber(els.rotateY.value, 0), -180, 180);
      state.rotateZ = clamp(toNumber(els.rotateZ.value, 0), -180, 180);
      els.rotateX.value = String(state.rotateX);
      els.rotateY.value = String(state.rotateY);
      els.rotateZ.value = String(state.rotateZ);
      scheduleHeightRender();
    });
  }

  els.render.addEventListener("click", renderHeightMap);
  els.reset.addEventListener("click", resetDefaults);

  for (const button of els.modeButtons) {
    button.addEventListener("click", () => setMode(button.dataset.labMode));
  }

  els.reveal.addEventListener("input", () => {
    state.reveal = clamp(toNumber(els.reveal.value, state.reveal), 0, 100);
    els.compare.style.setProperty("--reveal", `${state.reveal}%`);
    els.reveal.setAttribute("aria-valuetext", `${state.reveal} percent`);
  });

  els.downloadClean.addEventListener("click", () => {
    downloadCanvas(els.clean, `${baseName()}_clean.png`);
  });
  els.downloadDrift.addEventListener("click", () => {
    downloadCanvas(els.drift, `${baseName()}_${state.protocol}_${fixed(state.duration, 1)}s_drift.png`);
  });

  /* Initial state ---------------------------------------------------------- */

  syncControls();
  setMode("height");
  updateDownloadAvailability();
  useSample();
})();

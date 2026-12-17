/* ==========================================================================
   When Heat Bends the Image — interactions
   Vanilla JavaScript. No dependencies, no network requests.
   ========================================================================== */

(() => {
  "use strict";

  const $ = (selector, context = document) => context.querySelector(selector);
  const $$ = (selector, context = document) => Array.from(context.querySelectorAll(selector));
  const siteData = window.AFM_SITE_DATA || null;
  const protocols = siteData && siteData.protocols ? siteData.protocols : null;
  const svgNS = "http://www.w3.org/2000/svg";

  const fmt = (value, digits = 2) =>
    new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(value);

  const fmtCompact = (value, digits = 4) =>
    new Intl.NumberFormat("en-US", {
      maximumFractionDigits: digits,
    }).format(value);

  /* ------------------------------------------------------------------------
     Header, scroll progress and mobile navigation
     ------------------------------------------------------------------------ */

  const header = $("#site-header");
  const progress = $("#scroll-progress");
  const navToggle = $("#nav-toggle");
  const siteNav = $("#site-nav");
  const navLinks = $$("#site-nav ul a");
  const navHashLinks = navLinks.filter((link) => (link.getAttribute("href") || "").startsWith("#"));
  const navSections = navHashLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  let scrollTicking = false;

  function updateActiveNav() {
    const threshold = 132;
    let currentId = "";
    for (const section of navSections) {
      const rect = section.getBoundingClientRect();
      if (rect.top <= threshold && rect.bottom > threshold) {
        currentId = section.id;
      }
    }
    for (const link of navHashLinks) {
      const href = link.getAttribute("href");
      if (currentId && href === `#${currentId}`) {
        link.setAttribute("aria-current", "location");
      } else {
        link.removeAttribute("aria-current");
      }
    }
  }

  function updateScrollUI() {
    const y = window.scrollY || document.documentElement.scrollTop || 0;
    if (header) header.classList.toggle("is-scrolled", y > 8);
    if (progress) {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const amount = max > 0 ? Math.min(100, Math.max(0, (y / max) * 100)) : 0;
      progress.style.width = `${amount}%`;
    }
    updateActiveNav();
  }

  function requestScrollUpdate() {
    if (scrollTicking) return;
    scrollTicking = true;
    window.requestAnimationFrame(() => {
      updateScrollUI();
      scrollTicking = false;
    });
  }

  window.addEventListener("scroll", requestScrollUpdate, { passive: true });
  window.addEventListener("resize", requestScrollUpdate);
  window.addEventListener("load", requestScrollUpdate);
  updateScrollUI();

  function closeNavigation() {
    if (!siteNav || !navToggle) return;
    siteNav.classList.remove("is-open");
    navToggle.setAttribute("aria-expanded", "false");
    const label = $(".sr-only", navToggle);
    if (label) label.textContent = "Open navigation";
    document.body.classList.remove("nav-open");
  }

  function openNavigation() {
    if (!siteNav || !navToggle) return;
    siteNav.classList.add("is-open");
    navToggle.setAttribute("aria-expanded", "true");
    const label = $(".sr-only", navToggle);
    if (label) label.textContent = "Close navigation";
    document.body.classList.add("nav-open");
  }

  if (navToggle && siteNav) {
    navToggle.addEventListener("click", () => {
      const isOpen = navToggle.getAttribute("aria-expanded") === "true";
      if (isOpen) closeNavigation();
      else openNavigation();
    });

    siteNav.addEventListener("click", (event) => {
      const link = event.target.closest("a");
      if (link) closeNavigation();
    });

    document.addEventListener("click", (event) => {
      const isOpen = navToggle.getAttribute("aria-expanded") === "true";
      if (!isOpen) return;
      if (siteNav.contains(event.target) || navToggle.contains(event.target)) return;
      closeNavigation();
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeNavigation();
    });

    const desktopQuery = window.matchMedia("(min-width: 981px)");
    const onBreakpointChange = (event) => {
      if (event.matches) closeNavigation();
    };
    if (typeof desktopQuery.addEventListener === "function") {
      desktopQuery.addEventListener("change", onBreakpointChange);
    } else if (typeof desktopQuery.addListener === "function") {
      desktopQuery.addListener(onBreakpointChange);
    }
  }

  /* ------------------------------------------------------------------------
     Interactive AFM comparison
     ------------------------------------------------------------------------ */

  const viewer = $("[data-viewer]");
  if (viewer) {
    const mapSources = {
      reference: "assets/img/comparison/reference.webp",
      a: "assets/img/comparison/a.webp",
      b: "assets/img/comparison/b.webp",
      differenceA: "assets/img/comparison/a-minus-reference.webp",
      differenceB: "assets/img/comparison/b-minus-reference.webp",
    };

    const state = {
      mode: viewer.dataset.mode === "difference" ? "difference" : "height",
      protocol: viewer.dataset.protocol === "B" ? "B" : "A",
    };

    const modeButtons = $$("[data-viewer-mode]", viewer);
    const protocolButtons = $$("[data-viewer-protocol]", viewer);
    const protocolGroup = $("[data-protocol-group]", viewer);
    const scaleNote = $("[data-viewer-scale-note]", viewer);
    const compare = $("[data-compare]", viewer);
    const baseImg = $("[data-map-base]", viewer);
    const overlayImg = $("[data-map-overlay]", viewer);
    const leftLabel = $("[data-map-label-left]", viewer);
    const rightLabel = $("[data-map-label-right]", viewer);
    const range = $("[data-compare-range]", viewer);
    const caption = $("[data-viewer-caption]", viewer);

    const rmseFor = (protocol) => {
      const value =
        protocols && protocols[protocol] && protocols[protocol].image_height_rmse_nm;
      return Number.isFinite(Number(value)) ? Number(value) : protocol === "A" ? 1.3968532356930765 : 1.539495980254263;
    };

    function setReveal(value) {
      const next = Math.min(100, Math.max(0, Number(value)));
      if (range) range.value = String(next);
      if (compare) compare.style.setProperty("--reveal", `${next}%`);
      if (range) range.setAttribute("aria-valuetext", `${Math.round(next)} percent from the left`);
    }

    function renderViewer({ resetReveal = false } = {}) {
      const isDifference = state.mode === "difference";
      const protocol = state.protocol;

      viewer.dataset.mode = state.mode;
      viewer.dataset.protocol = protocol;

      if (isDifference) {
        baseImg.src = mapSources.differenceA;
        overlayImg.src = mapSources.differenceB;
        baseImg.alt = "Difference map: Program A minus the reference surface.";
        overlayImg.alt = "Difference map: Program B minus the reference surface.";
        leftLabel.textContent = "A − reference";
        rightLabel.textContent = "B − reference";
        delete rightLabel.dataset.tone;
        if (protocolGroup) protocolGroup.hidden = true;
        if (scaleNote) scaleNote.hidden = false;
        if (caption) {
          caption.textContent =
            "A − reference ↔ B − reference · shared zero-centred difference scale · blue lower, red higher.";
        }
        if (range) {
          range.setAttribute(
            "aria-label",
            "Reveal split between the A and B difference maps"
          );
        }
      } else {
        baseImg.src = mapSources.reference;
        overlayImg.src = protocol === "B" ? mapSources.b : mapSources.a;
        baseImg.alt = "Reference AFM height map of the synthetic 1 by 1 micrometre surface.";
        overlayImg.alt = `Program ${protocol} distorted AFM height map of the same synthetic surface.`;
        leftLabel.textContent = "Reference";
        rightLabel.textContent = `Program ${protocol}`;
        rightLabel.dataset.tone = protocol.toLowerCase();
        if (protocolGroup) protocolGroup.hidden = false;
        if (scaleNote) scaleNote.hidden = true;
        if (caption) {
          caption.textContent = `Reference ↔ Program ${protocol} · shared height scale · RMSE ${fmt(
            rmseFor(protocol),
            4
          )} nm.`;
        }
        if (range) {
          range.setAttribute(
            "aria-label",
            `Reveal split between the reference and Program ${protocol} height map`
          );
        }
      }

      for (const button of modeButtons) {
        button.setAttribute("aria-pressed", String(button.dataset.viewerMode === state.mode));
      }
      for (const button of protocolButtons) {
        button.setAttribute("aria-pressed", String(button.dataset.viewerProtocol === protocol));
      }

      if (resetReveal) setReveal(50);
      else setReveal(range ? range.value : 52);
    }

    for (const button of modeButtons) {
      button.addEventListener("click", () => {
        const nextMode = button.dataset.viewerMode;
        if (!nextMode || nextMode === state.mode) return;
        state.mode = nextMode;
        renderViewer({ resetReveal: true });
      });
    }

    for (const button of protocolButtons) {
      button.addEventListener("click", () => {
        const nextProtocol = button.dataset.viewerProtocol;
        if (!nextProtocol || nextProtocol === state.protocol) return;
        state.protocol = nextProtocol;
        renderViewer();
      });
    }

    if (range) {
      range.addEventListener("input", () => setReveal(range.value));
    }

    renderViewer();
  }

  /* ------------------------------------------------------------------------
     Trade-off chart
     ------------------------------------------------------------------------ */

  const tradeoff = $("[data-tradeoff]");

  function niceDomain(values) {
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min;
    if (!Number.isFinite(span) || span <= 0) {
      const base = Math.max(Math.abs(max), 1);
      return { min: 0, max: base, step: base / 4 };
    }
    const pad = span * 0.28;
    const rawStep = (span + 2 * pad) / 4;
    const magnitude = 10 ** Math.floor(Math.log10(rawStep));
    const normalized = rawStep / magnitude;
    let nice = 10;
    if (normalized <= 1) nice = 1;
    else if (normalized <= 2) nice = 2;
    else if (normalized <= 2.5) nice = 2.5;
    else if (normalized <= 5) nice = 5;
    const step = nice * magnitude;
    return {
      min: Math.floor((min - pad) / step) * step,
      max: Math.ceil((max + pad) / step) * step,
      step,
    };
  }

  function tickFormatter(step) {
    const decimals = Math.max(0, String(step).split(".")[1]?.length || 0);
    return (value) => fmt(value, decimals);
  }

  function makeSvgLine(protocol, y1, y2) {
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", "4");
    line.setAttribute("x2", "96");
    line.setAttribute("y1", String(y1));
    line.setAttribute("y2", String(y2));
    line.setAttribute("class", `tradeoff__line tradeoff__line--${protocol.toLowerCase()}`);
    line.setAttribute("data-protocol", protocol);
    line.setAttribute("vector-effect", "non-scaling-stroke");
    return line;
  }

  if (tradeoff) {
    const empty = $("[data-tradeoff-empty]", tradeoff);
    const leftAxis = $("[data-axis-left]", tradeoff);
    const rightAxis = $("[data-axis-right]", tradeoff);
    const linesSvg = $("[data-tradeoff-lines]", tradeoff);
    const controlsHost = $("[data-tradeoff-controls]", tradeoff);
    const readout = $("[data-tradeoff-readout]", tradeoff);

    if (!protocols || !protocols.A || !protocols.B) {
      tradeoff.dataset.ready = "false";
      if (empty) empty.hidden = false;
      for (const node of $$(".tradeoff__labels, .tradeoff__plot, .tradeoff__controls, .tradeoff__readout", tradeoff)) {
        node.hidden = true;
      }
    } else {
      const a = protocols.A;
      const b = protocols.B;
      const driftDomain = niceDomain([a.hold_lateral_drift_nm, b.hold_lateral_drift_nm]);
      const rmseDomain = niceDomain([a.image_height_rmse_nm, b.image_height_rmse_nm]);
      const yFor = (value, domain) =>
        ((domain.max - value) / (domain.max - domain.min)) * 100;

      function renderAxis(host, domain) {
        if (!host) return;
        host.replaceChildren();
        const format = tickFormatter(domain.step);
        const count = Math.round((domain.max - domain.min) / domain.step);
        for (let index = 0; index <= count; index += 1) {
          const value = domain.min + index * domain.step;
          const tick = document.createElement("span");
          tick.textContent = format(value);
          tick.style.top = `${100 - ((value - domain.min) / (domain.max - domain.min)) * 100}%`;
          host.appendChild(tick);
        }
      }

      renderAxis(leftAxis, driftDomain);
      renderAxis(rightAxis, rmseDomain);

      if (linesSvg) {
        linesSvg.replaceChildren();
        linesSvg.appendChild(
          makeSvgLine("A", yFor(a.hold_lateral_drift_nm, driftDomain), yFor(a.image_height_rmse_nm, rmseDomain))
        );
        linesSvg.appendChild(
          makeSvgLine("B", yFor(b.hold_lateral_drift_nm, driftDomain), yFor(b.image_height_rmse_nm, rmseDomain))
        );
      }

      const pointMap = [
        ["A-left", a.hold_lateral_drift_nm, driftDomain, "A"],
        ["A-right", a.image_height_rmse_nm, rmseDomain, "A"],
        ["B-left", b.hold_lateral_drift_nm, driftDomain, "B"],
        ["B-right", b.image_height_rmse_nm, rmseDomain, "B"],
      ];

      for (const [key, value, domain, protocol] of pointMap) {
        const point = $(`[data-tradeoff-point="${key}"]`, tradeoff);
        if (!point) continue;
        point.style.top = `${yFor(value, domain)}%`;
        point.style.left = key.endsWith("left") ? "4%" : "96%";
        point.textContent = protocol;
      }

      const focusOptions = [
        { key: "all", label: "Both", aria: "Highlight both protocols" },
        { key: "A", label: "A", aria: "Highlight Program A" },
        { key: "B", label: "B", aria: "Highlight Program B" },
      ];

      function setFocus(focus) {
        tradeoff.dataset.focus = focus;
        for (const button of $$("[data-focus-control]", tradeoff)) {
          button.setAttribute("aria-pressed", String(button.dataset.focusControl === focus));
        }
        if (!readout) return;
        if (focus === "A") {
          readout.textContent = `Program A · ${fmt(a.hold_lateral_drift_nm, 2)} nm hold-period drift · ${fmt(
            a.image_height_rmse_nm,
            4
          )} nm image-height RMSE.`;
        } else if (focus === "B") {
          readout.textContent = `Program B · ${fmt(b.hold_lateral_drift_nm, 2)} nm hold-period drift · ${fmt(
            b.image_height_rmse_nm,
            4
          )} nm image-height RMSE.`;
        } else {
          readout.textContent = "Both protocols highlighted. A has more hold-period drift; B has more scan-window RMSE.";
        }
      }

      if (controlsHost) {
        controlsHost.replaceChildren();
        for (const option of focusOptions) {
          const button = document.createElement("button");
          button.type = "button";
          button.className = "tradeoff__control";
          button.dataset.focusControl = option.key;
          button.setAttribute("aria-pressed", "false");
          button.setAttribute("aria-label", option.aria);
          if (option.key !== "all") {
            const swatch = document.createElement("i");
            swatch.setAttribute("aria-hidden", "true");
            button.appendChild(swatch);
          }
          button.appendChild(document.createTextNode(option.label));
          button.addEventListener("click", () => setFocus(option.key));
          controlsHost.appendChild(button);
        }
      }

      setFocus("all");
      tradeoff.dataset.ready = "true";
    }
  }

  /* ------------------------------------------------------------------------
     Figure lightbox
     ------------------------------------------------------------------------ */

  const lightbox = $("#lightbox");
  const plateTriggers = $$("a[data-plate]");

  if (lightbox && plateTriggers.length) {
    const image = $("#lightbox-image", lightbox);
    const title = $("#lightbox-title", lightbox);
    const caption = $("#lightbox-caption", lightbox);
    const count = $("#lightbox-count", lightbox);
    const closeButton = $("[data-lightbox-close]", lightbox);
    const previousButton = $("[data-lightbox-prev]", lightbox);
    const nextButton = $("[data-lightbox-next]", lightbox);
    let currentIndex = 0;
    let lastTrigger = null;

    for (const trigger of plateTriggers) {
      trigger.setAttribute("aria-haspopup", "dialog");
    }

    function showPlate(index) {
      const safeIndex = ((index % plateTriggers.length) + plateTriggers.length) % plateTriggers.length;
      const trigger = plateTriggers[safeIndex];
      const triggerImage = $("img", trigger);
      currentIndex = safeIndex;

      if (image) {
        image.src = trigger.getAttribute("href") || "";
        image.alt = triggerImage ? triggerImage.alt : "";
      }
      if (title) title.textContent = trigger.dataset.title || "";
      if (caption) caption.textContent = trigger.dataset.caption || "";
      if (count) {
        count.textContent = `${String(safeIndex + 1).padStart(2, "0")} / ${String(
          plateTriggers.length
        ).padStart(2, "0")}`;
      }
    }

    function openLightbox(index, trigger) {
      lastTrigger = trigger;
      showPlate(index);
      if (!lightbox.open) {
        lightbox.showModal();
        document.body.classList.add("lightbox-open");
      }
      if (closeButton) closeButton.focus();
    }

    function closeLightbox() {
      if (lightbox.open) lightbox.close();
      document.body.classList.remove("lightbox-open");
    }

    for (const trigger of plateTriggers) {
      trigger.addEventListener("click", (event) => {
        event.preventDefault();
        const index = Number(trigger.dataset.plate);
        openLightbox(Number.isFinite(index) ? index : 0, trigger);
      });
    }

    if (closeButton) closeButton.addEventListener("click", closeLightbox);

    if (plateTriggers.length < 2) {
      if (previousButton) previousButton.hidden = true;
      if (nextButton) nextButton.hidden = true;
    }

    if (previousButton) {
      previousButton.addEventListener("click", () => showPlate(currentIndex - 1));
    }
    if (nextButton) {
      nextButton.addEventListener("click", () => showPlate(currentIndex + 1));
    }

    lightbox.addEventListener("click", (event) => {
      if (event.target === lightbox) closeLightbox();
    });

    lightbox.addEventListener("close", () => {
      document.body.classList.remove("lightbox-open");
      if (image) {
        image.removeAttribute("src");
        image.alt = "";
      }
      if (lastTrigger) lastTrigger.focus();
    });

    document.addEventListener("keydown", (event) => {
      if (!lightbox.open) return;
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        showPlate(currentIndex - 1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        showPlate(currentIndex + 1);
      }
    });
  }

  /* ------------------------------------------------------------------------
     Copy-to-clipboard
     ------------------------------------------------------------------------ */

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return;
      } catch {
        // Fall through to the selection-based copy path.
      }
    }
    const helper = document.createElement("textarea");
    helper.value = text;
    helper.setAttribute("readonly", "");
    helper.style.position = "fixed";
    helper.style.opacity = "0";
    document.body.appendChild(helper);
    helper.select();
    const copied = document.execCommand("copy");
    helper.remove();
    if (!copied) throw new Error("Copy command failed");
  }

  for (const button of $$("[data-copy-target]")) {
    const originalLabel = button.textContent;
    let resetTimer = 0;
    button.addEventListener("click", async () => {
      const target = $(button.dataset.copyTarget);
      if (!target) return;
      try {
        await copyText(target.textContent);
        button.textContent = "Copied";
        button.classList.add("is-copied");
      } catch {
        button.textContent = "Copy failed";
        button.classList.remove("is-copied");
      }
      window.clearTimeout(resetTimer);
      resetTimer = window.setTimeout(() => {
        button.textContent = originalLabel;
        button.classList.remove("is-copied");
      }, 1800);
    });
  }
})();

/* Fixed-torsion configuration diagrams in the main viewport. */
(function (global) {
  "use strict";

  const tau = 2 * Math.PI;
  const wrap = (x) => x - Math.floor(x);
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const isPlane = (kind) => kind === "torus" || kind === "surface";

  function ring(chart, component) {
    return chart.components
      ? { x: component === 1 ? 163 : 57, y: 60, r: 34 }
      : { x: 110, y: 60, r: 42 };
  }

  function toPlot(chart, coordinates) {
    const [x, y = 0] = coordinates;
    if (chart.kind === "circle") {
      const c = ring(chart, y);
      return [c.x + c.r * Math.sin(tau * x), c.y - c.r * Math.cos(tau * x)];
    }
    if (chart.kind === "torus") return [30 + 160 * x, 92 - 74 * y];
    if (chart.kind === "surface") return [110 + 80 * x, 55 - 37 * y];
    if (chart.kind === "curve") return [110 + 80 * x, 60];
    return [110, 60];
  }

  function fromPlot(chart, x, y) {
    if (chart.kind === "circle") {
      const component = chart.components && x > 110 ? 1 : 0;
      const c = ring(chart, component);
      const dx = x - c.x, dy = y - c.y;
      if (Math.abs(Math.hypot(dx, dy) - c.r) > 14) return null;
      const phase = wrap(Math.atan2(dx, -dy) / tau);
      return chart.components ? [phase, component] : [phase];
    }
    if (x < 30 || x > 190) return null;
    if (chart.kind === "curve") return Math.abs(y - 60) <= 16 ? [(x - 110) / 80] : null;
    if (y < 18 || y > 92) return null;
    if (chart.kind === "torus") return [wrap((x - 30) / 160), wrap((92 - y) / 74)];
    return chart.kind === "surface" ? [(x - 110) / 80, (55 - y) / 37] : null;
  }

  function svgNode(parent, tag, attributes, content) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (content !== undefined) node.textContent = content;
    parent.append(node);
    return node;
  }

  function drawAxes(group, chart) {
    group.replaceChildren();
    const line = (x1, y1, x2, y2, cls = "chart-grid") => svgNode(group, "line", { x1, y1, x2, y2, class: cls });
    const text = (x, y, label, anchor = "middle") => svgNode(group, "text", { x, y, "text-anchor": anchor }, label);
    if (chart.kind === "circle") {
      (chart.components || [null]).forEach((name, index) => {
        const c = ring(chart, index);
        svgNode(group, "circle", { cx: c.x, cy: c.y, r: c.r, class: "chart-fibre" });
        for (let i = 0; i < 16; i++) {
          const a = tau * i / 16, dx = Math.sin(a), dy = -Math.cos(a);
          const inner = c.r + 3, outer = c.r + (i % 4 === 0 ? 8 : 5);
          line(c.x + dx * inner, c.y + dy * inner, c.x + dx * outer, c.y + dy * outer);
        }
        text(c.x, c.y - c.r - 10, "0");
        if (name) text(c.x, 116, name);
        else {
          text(171, 63, "¼"); text(110, 119, "½"); text(49, 63, "¾");
        }
      });
    } else if (chart.kind === "curve") {
      for (let i = 0; i <= 8; i++) line(30 + 20 * i, 54, 30 + 20 * i, 66);
      line(30, 60, 190, 60, "chart-fibre");
      text(30, 80, "−1"); text(110, 80, "0"); text(190, 80, "1");
    } else if (isPlane(chart.kind)) {
      const periodic = chart.kind === "torus";
      svgNode(group, "rect", { x: 30, y: 18, width: 160, height: 74, fill: "#172c21", stroke: "#78ad91" });
      for (let i = 1; i < 8; i++) {
        line(30 + i * 20, 18, 30 + i * 20, 92);
        line(30, 18 + i * 74 / 8, 190, 18 + i * 74 / 8);
      }
      if (periodic) {
        // On each pair of glued edges the arrows point in the same direction.
        for (const y of [18, 92]) svgNode(group, "path", {
          d: "M-4,-3 L1,0 L-4,3", transform: "translate(110," + y + ")",
          stroke: "var(--blue)", "stroke-width": 1.8, fill: "none",
        });
        for (const x of [30, 190]) svgNode(group, "path", {
          d: "M-7,-3 L-2,0 L-7,3 M0,-3 L5,0 L0,3", transform: "translate(" + x + ",55) rotate(-90)",
          stroke: "var(--amber)", "stroke-width": 1.8, fill: "none",
        });
      } else {
        line(110, 18, 110, 92, "chart-axis");
        line(30, 55, 190, 55, chart.sheets ? "chart-fibre" : "chart-axis");
      }
      const low = periodic ? "0" : "−1";
      text(24, 21, "1", "end"); text(24, 94, low, "end");
      text(30, 105, low); text(190, 105, "1");
    }
  }

  function create({ getChart, getMobility, moveTo, recenter, onMoveEnd }) {
    const byId = (id) => document.getElementById(id);
    const panel = byId("configurationOverlay"), toggle = byId("toggleConfiguration");
    const plot = byId("configurationPlot"), axes = byId("configurationAxes");
    const marker = byId("configurationMarker"), trail = byId("configurationTrail");
    const summary = byId("configurationSummary"), description = byId("configurationDescription");
    const instructions = byId("configurationInstructions"), readout = byId("configurationCoordinates");
    const feedback = byId("configurationFeedback"), sheet = byId("configurationSheet");
    const recentreButton = byId("configurationRecentre");
    const details = byId("mobilityDetails"), mobility = byId("configurationMobility");
    const directions = byId("configurationFlowDirections"), rank = byId("configurationRank");
    const linearised = byId("configurationLinearised");
    let chart = null, current = null, drawingSheet = 0, lastPoseSheet = null;
    let points = [], changedPosition = false;

    function configure(next) {
      chart = next; current = null; points = []; changedPosition = true;
      drawingSheet = 0; lastPoseSheet = null;
      feedback.textContent = ""; readout.textContent = ""; readout.hidden = true;
      trail.removeAttribute("d"); marker.setAttribute("visibility", "hidden");
      summary.textContent = chart?.title || "Loading configuration…";
      description.textContent = chart?.description || "";
      description.hidden = !chart?.description;
      const kind = chart?.kind || "info";
      plot.dataset.kind = kind;
      plot.toggleAttribute("hidden", kind === "info");
      const interactive = kind === "circle" || kind === "curve" || isPlane(kind);
      plot.setAttribute("tabindex", interactive ? "0" : "-1");
      instructions.hidden = !interactive;
      plot.querySelector("title").textContent = interactive ? instructions.textContent : "";
      recentreButton.hidden = typeof recenter !== "function" || (kind !== "curve" && kind !== "surface");
      byId("configurationSheetControl").hidden = !chart?.sheets;
      sheet.replaceChildren();
      if (chart?.sheets) {
        chart.sheets.forEach((name, index) => sheet.add(new Option(name, String(index))));
      }
      if (chart) drawAxes(axes, chart);
    }

    function render() {
      if (!chart || chart.kind === "info") return;
      const pose = chart.kind === "point" ? [0] : chart.position();
      const realSheet = chart.sheet?.() ?? null;
      if (chart.sheets && realSheet !== null && realSheet !== lastPoseSheet) {
        drawingSheet = realSheet; sheet.value = String(realSheet); points = []; changedPosition = true;
      }
      lastPoseSheet = realSheet;
      const onSheet = realSheet === null || realSheet === drawingSheet;
      if (!pose || !Number.isFinite(pose[0]) || (pose.length > 1 && !Number.isFinite(pose[1]))) {
        current = null; points = [];
        marker.setAttribute("visibility", "hidden"); trail.removeAttribute("d"); readout.hidden = true;
        return;
      }
      if (!changedPosition && current && pose.length === current.length && pose.every((v, i) => v === current[i])) return;
      current = pose.slice(); changedPosition = false;
      const [x, y] = toPlot(chart, current);
      marker.setAttribute("cx", x); marker.setAttribute("cy", y);
      marker.dataset.x = current[0]; marker.dataset.y = current[1] ?? 0;
      marker.setAttribute("visibility", onSheet ? "visible" : "hidden");
      if (chart.kind === "point") return;
      const last = points[points.length - 1];
      if (!onSheet || (last && Math.hypot(x - last[0], y - last[1]) > 32)) points = [];
      if (onSheet && (!points.length || Math.hypot(x - last[0], y - last[1]) > 1)) {
        points.push([x, y]);
        if (points.length > 42) points.shift();
      }
      if (points.length) {
        trail.setAttribute("d", "M" + points.map(([u, v]) => u.toFixed(1) + "," + v.toFixed(1)).join(" L"));
      } else trail.removeAttribute("d");
      const names = chart.axisLabels || (chart.kind === "circle" ? ["Phase"] : ["u", "v"]);
      const values = chart.kind === "curve" || chart.kind === "circle" ? current.slice(0, 1) : current;
      let label = values.map((value, i) => (names[i] || (i === 0 ? "u" : "v")) + " " +
        (chart.kind === "circle" && value > 0.99999999 ? 0 : value).toFixed(3)).join(" · ");
      if (chart.sheets) label += " · " + (realSheet === null ? "Shared line" : chart.sheets[realSheet]);
      if (chart.components) label += " · " + chart.components[current[1]];
      readout.hidden = false;
      if (readout.textContent !== label) readout.textContent = label;
    }

    function update() {
      if (panel.hidden) return;
      const next = getChart();
      if (chart !== next) configure(next);
      const measured = chart && getMobility(chart, details.open);
      setNumber(mobility, chart?.dimension);
      setNumber(directions, measured?.span);
      if (details.open) {
        const constraints = measured?.constraints;
        setNumber(linearised, constraints?.linearisedDimension);
        setNumber(rank, constraints && constraints.rank + " / " + measured.totalConstraints);
      }
      render();
    }

    function setNumber(element, value) {
      const text = String(value ?? "—");
      if (element.textContent !== text) element.textContent = text;
    }

    function select(target) {
      if (!target) return;
      const saved = chart;
      try {
        if (moveTo(saved, target, drawingSheet) === false) {
          feedback.textContent = "This position could not be reached on the current chart.";
          return;
        }
        feedback.textContent = ""; points = []; changedPosition = true;
        update();
      } catch (error) {
        feedback.textContent = error.message;
      }
    }

    function coordinates(event) {
      if (!chart || plot.tabIndex < 0) return null;
      const matrix = plot.getScreenCTM();
      if (!matrix) return null;
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      return fromPlot(chart, p.x, p.y);
    }

    // Local projections can be expensive. Sample the latest valid target
    // once per frame. A new chart changes coordinates, so stop there instead
    // of interpreting the same finger position in a different chart.
    let drag = null;
    function flushMove() {
      const { pending, origin } = drag;
      drag.pending = null;
      drag.frame = null;
      if (origin === chart && !panel.hidden && pending) select(pending);
    }
    function endMove(event) {
      if (!drag || drag.id !== event.pointerId) return;
      if (drag.frame !== null) cancelAnimationFrame(drag.frame);
      if (event.type === "pointerup") flushMove();
      drag = null;
      onMoveEnd?.();
    }
    plot.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || drag) return;
      const target = coordinates(event);
      if (!target) return;
      plot.setPointerCapture(event.pointerId);
      plot.focus({ preventScroll: true });
      drag = { id: event.pointerId, origin: chart, component: target[1], pending: null, frame: null };
      select(target);
    });
    plot.addEventListener("pointermove", (event) => {
      if (!drag || drag.id !== event.pointerId || drag.origin !== chart) return;
      const target = coordinates(event);
      if (!target || (chart.components && target[1] !== drag.component)) return;
      drag.pending = target;
      if (drag.frame === null) drag.frame = requestAnimationFrame(flushMove);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) plot.addEventListener(type, endMove);
    plot.addEventListener("click", (event) => {
      if (event.detail || drag) return; // Pointer events already selected the pose.
      select(coordinates(event));
      onMoveEnd?.();
    });
    plot.addEventListener("keydown", (event) => {
      if (drag || !chart || !current || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home"].includes(event.key)) return;
      event.preventDefault(); event.stopPropagation();
      const right = event.key === "ArrowRight", up = event.key === "ArrowUp";
      const vertical = up || event.key === "ArrowDown";
      const delta = (right || up ? 1 : -1) * (event.shiftKey ? .1 : .025);
      const target = current.slice();
      if (event.key === "Home") target.fill(0);
      else if (chart.components && vertical) target[1] = 1 - current[1];
      else {
        const index = vertical && isPlane(chart.kind) ? 1 : 0;
        const value = target[index] + delta;
        target[index] = chart.kind === "circle" || chart.kind === "torus" ? wrap(value) : clamp(value, -1, 1);
      }
      select(target);
      onMoveEnd?.();
    });
    sheet.addEventListener("change", () => {
      drawingSheet = Number(sheet.value); points = []; changedPosition = true; render();
    });
    recentreButton.addEventListener("click", () => { recenter(); update(); });
    details.addEventListener("toggle", update);
    function show(open) {
      panel.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      if (open) update();
    }
    toggle.addEventListener("click", () => show(panel.hidden));
    // Leave enough space to reach the editing handles beside the diagram.
    const wide = window.matchMedia("(min-width: 1181px) and (min-height: 540px)");
    show(wide.matches);
    wide.addEventListener("change", () => { if (!wide.matches) show(false); });
    return { update, show, get visible() { return !panel.hidden; } };
  }

  global.KaleidocycleConfigurationOverlay = Object.freeze({ create });
})(window);

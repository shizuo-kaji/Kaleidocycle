/* Kaleidocycle Studio: diagnostics, analysis plots and the research panels. */
(function initialiseStudioAnalysis(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { analysisVisible, analysisWorkspace, controls, element, Families, Mathematics, optimizer,
    setPoseEdit, showEditedPose, Stationary, toast, updateConservedAxis } = studio;
  const { constantText, metric } = window.KaleidocycleFormat;
  let axialLab, censusLab, continuumLab, hessianLab;
  let spectrumReference = null;
  let flowConstantsPose = null;
  let flowConstantsTime = 0;
  let comparedConfiguration = null;
  let configurationChart = null;
  const closingCurveCache = new Map();
  const orbits = window.KaleidocycleConfigurationOrbits;
  const atlas = window.KaleidocycleConfigurationChart;
  const configurationOverlay = window.KaleidocycleConfigurationOverlay.create({
    getChart: currentConfigurationChart, moveTo: moveToConfiguration,
    getMobility: currentMobility,
    onMoveEnd() { studio.history?.commit("Move in configuration space"); },
    recenter() { configurationChart = null; },
  });

  function mapForPose() {
    const { model } = studio;
    const saddle = atlas.createSaddle(model);
    if (saddle) return {
      ...saddle, kind: "surface", title: "Crossing sheets",
      description: "The sheets meet at v = 0.",
      sheets: ["Sheet 1", "Sheet 2"],
      sheet: () => saddle.sheetOf(model),
    };
    const circle = exactCircleForPose() || orbits.principalCircle(model);
    if (circle) return orbits.phaseCircle(circle);
    const local = atlas.create(model);
    if (local.kind === "local") {
      const periodic = orbits.periodic(model);
      if (periodic) return periodic;
      return {
        ...local, kind: local.dimension === 1 ? "curve" : "surface",
        title: "Local coordinates",
      };
    }
    if (local.kind === "point") return {
      ...local, title: "Isolated pose",
    };
    return {
      kind: "info", dimension: local.dimension, title: local.dimension == null ? "Unresolved fibre" : "Fixed-torsion fibre",
      description: local.dimension > 2 ? "Maps are available for up to 2 DOF." : local.reason,
    };
  }

  // Keep each chart anchored while the model moves. A changed model, torsion
  // or exhausted local chart needs a fresh coordinate system and trail.
  function currentConfigurationChart() {
    const { model } = studio;
    if (!model) return null;
    const cache = configurationChart;
    const closed = Math.max(studio.lastDiagnostics.closure, studio.lastDiagnostics.monodromy) < 3e-7;
    const critical = studio.lastDiagnostics.criticality < 1e-5;
    if (cache && cache.model === model && Math.abs(cache.mu - model.torsionAngle) < 1e-10) {
      if (cache.q === model.curvatures) return cache.chart;
      if (cache.chart.kind === "info" && cache.closed === closed && cache.critical === critical) {
        cache.q = model.curvatures;
        return cache.chart;
      }
      const position = closed && cache.chart.coordinates?.(model);
      if (position) {
        cache.q = model.curvatures;
        cache.position = position;
        return cache.chart;
      }
    }
    const chart = mapForPose();
    const next = { model, mu: model.torsionAngle, q: model.curvatures, chart, closed, critical,
      position: chart.coordinates?.(model) ?? null };
    chart.position = () => next.position;
    configurationChart = next;
    return chart;
  }

  function currentMobility(chart, details) {
    const { model } = studio;
    const cache = configurationChart;
    if (!cache || cache.chart !== chart || !cache.closed) return null;
    const lab = window.KaleidocycleFibreLab;
    if (cache.measurement?.pose !== model.curvatures) {
      // Stored catalogue hinges can be rounded. Measure a matched phase
      // circle on its analytic representative so rounding cannot add a direction.
      const values = chart.exactCircle && cache.position
        ? chart.target(cache.position[0]).curvatures : model.curvatures;
      cache.measurement = { pose: model.curvatures, values,
        span: lab.flowDirections(model, values).span, totalConstraints: 2 * model.n + 3 };
    }
    const measurement = cache.measurement;
    if (details && measurement.constraints === undefined) {
      measurement.constraints = lab.liveConstraints(model, measurement.values);
    }
    return measurement;
  }

  function moveToConfiguration(chart, coordinates, sheet) {
    const { model } = studio;
    if (!model || currentConfigurationChart() !== chart || !chart.target) return false;
    const target = chart.target(coordinates[0], coordinates[1] ?? 0, sheet);
    if (!target) return false;
    const configuration = Mathematics.reconstruct(target.curvatures, model.torsionAngle, model.sign, model.initialFrame);
    const closure = Mathematics.closureData(configuration, model.sign);
    if (!closure.nearTarget || !(Math.hypot(...closure.residual) < 3e-7)) return false;
    studio.setRunning(false);
    optimizer.reset();
    studio.history?.begin("Move in configuration space");
    studio.pendingTorsion = studio.pendingDragTarget = studio.pendingPhase = null;
    model.curvatures = target.curvatures.slice();
    model.configuration = configuration;
    model.flowTime = 0;
    model.flowTimes = {};
    const phase = studio.currentCircle ? studio.currentCircle.phaseOf(model) : null;
    if (phase !== null) studio.currentPhase = phase;
    showEditedPose(phase !== null ? "" : "edited");
    studio.setEditState("Pose selected");
    studio.writeHash();
    return true;
  }

  function updateDiagnostics() {
    const { model } = studio;
    if (!model) return;
    const diagnostics = model.diagnostics();
    studio.lastDiagnostics = diagnostics;
    if (comparedConfiguration && comparedConfiguration !== model.configuration) {
      clearFlowComparison("Pose changed. Compare again to update.");
    }
    if (studio.currentCircle && !studio.poseEdit) {
      const phase = studio.currentCircle.phaseOf(model);
      if (phase === null) setPoseEdit("edited");
      else {
        studio.currentPhase = phase;
        studio.updatePhaseControl();
      }
    }
    element("metricClosure").textContent = metric(diagnostics.closure);
    element("metricMonodromy").textContent = metric(diagnostics.monodromy);
    element("metricE1").textContent = metric(diagnostics.hamiltonian1);
    element("metricE2").textContent = metric(diagnostics.hamiltonian2);
    element("metricWr").textContent = metric(diagnostics.writhe);
    element("metricLk").textContent = metric(diagnostics.linking);
    element("metricTorsion").textContent = (model.torsionAngle / Math.PI).toFixed(6);
    element("metricCritical").textContent = Number.isFinite(diagnostics.criticality)
      ? diagnostics.criticality.toExponential(2)
      : "—";
    element("closureStatus").textContent = diagnostics.closure.toExponential(1);
    const closurePill = element("closurePill");
    closurePill.classList.toggle("warn", diagnostics.closure >= 1e-6);
    closurePill.classList.toggle("bad", diagnostics.closure >= 1e-3);
    element("flowTime").textContent = model.flowTime === 0
      ? "t = 0" : `t = ${model.flowTime.toExponential(2).replace(/^-/, "−")}`;
    controls.torsionValue.textContent = `${model.torsionAngle.toFixed(4)} rad`;
    const critical = Boolean(exactCircleForPose()) || diagnostics.criticality < 1e-6;
    controls.analysisTag.textContent = critical ? "Critical" : "Not critical";
    controls.analysisTag.classList.toggle("critical", critical);
    studio.updateFlowHint();
    studio.updateStartControls();
    drawAnalysis();
    configurationOverlay.update();
    updateResearchPanels();
    updateConservedAxis();
  }

  function exactCircleForPose() {
    if (!studio.model || !studio.currentCircle || studio.poseEdit) return null;
    return studio.currentCircle;
  }

  function updateResearchPanels() {
    if (!studio.model || !analysisVisible()) return;
    if (!element("hessianSection").hidden) {
      if (!hessianLab) {
        hessianLab = window.KaleidocycleHessianLab.create({
          container: element("hessianLab"), getCircle: exactCircleForPose, getState: () => studio.model,
          vectorControl: element("motionVectors"),
          onMeasure() { studio.setRunning(false); optimizer.pause(); },
        });
      }
      hessianLab.refresh();
    }
    if (!element("axialSection").hidden) {
      if (!axialLab) {
        axialLab = window.KaleidocycleAxialLab.create({
          container: element("axialLab"), getCircle: exactCircleForPose, getState: () => studio.model,
        });
      }
      axialLab.refresh();
    }
    if (!element("continuumSection").hidden) {
      continuumLab ??= window.KaleidocycleContinuumLab.create({
        container: element("continuumLab"), getSelection: currentBranch,
      });
      continuumLab.refresh(studio.model);
    }
    if (!element("censusSection").hidden && window.KaleidocycleCensusLab) {
      censusLab ??= window.KaleidocycleCensusLab.create({
        container: element("censusLab"), getCircle: exactCircleForPose, getState: () => studio.model,
        onSelect(entry) {
          if (!studio.generateCritical(entry.n, entry.winding, entry.level)) return;
          studio.showInModelLab(entry.n, entry.winding, entry.level);
          toast(`Loaded ${window.KaleidocycleCensusLab.circleName(entry)} with N = ${entry.n}.`);
        },
      });
      censusLab.refresh();
    }
    if (!element("flowConstantsSection").hidden) updateFlowConstants();
  }

  // On a critical ring every flow is a constant multiple of X(1). The table
  // compares the predicted constants with the fields at the current pose.
  function updateFlowConstants() {
    const { model } = studio;
    if (!Stationary || !model) return;
    const now = performance.now();
    const fresh = flowConstantsPose === model.configuration;
    if (!fresh && studio.running && now - flowConstantsTime < 400) return;
    const flow = String(studio.selectedFlow());
    const table = element("flowConstantsTable");
    const mark = () => {
      for (const row of table.tBodies[0].rows) {
        row.classList.toggle("selected", row.dataset.flow === flow);
      }
    };
    if (fresh) { mark(); return; }
    flowConstantsPose = model.configuration;
    flowConstantsTime = now;
    let constants;
    try {
      constants = Stationary.flowConstants(
        model.curvatures, model.torsionAngle, model.sign, Math.min(model.n, 6));
    } catch (error) {
      table.hidden = true;
      element("flowConstantsStatus").textContent = String(error.message || error);
      return;
    }
    const critical = Boolean(exactCircleForPose()) || constants.residual < 1e-6;
    element("flowConstantsTag").textContent = critical ? "Critical" : "Not critical";
    element("flowConstantsStatus").textContent = !(constants.speed > 0)
      ? "X(1) vanishes at this pose."
      : critical
        ? `λ = ${constantText(constants.multiplier)} · J = ${constantText(constants.invariant)}`
        : "";
    table.tBodies[0].replaceChildren(...constants.rows.map((row) => {
      const line = document.createElement("tr");
      line.dataset.flow = String(row.flow);
      const cells = [
        studio.flowSymbol(row.flow),
        critical ? constantText(row.predicted) : "—",
        constantText(row.ratio),
        Number.isFinite(row.transverse) ? row.transverse.toExponential(1) : "—",
      ];
      cells.forEach((value, index) => {
        const cell = document.createElement(index ? "td" : "th");
        if (!index) cell.scope = "row";
        cell.textContent = value;
        line.append(cell);
      });
      return line;
    }));
    table.hidden = false;
    mark();
  }

  function currentBranch() {
    const circle = exactCircleForPose();
    return circle ? { n: circle.n, m: circle.winding, j: circle.level, phaseFraction: studio.currentPhase } : null;
  }

  // ---------------------------------------------------------------------
  // Analysis plots
  // ---------------------------------------------------------------------

  const darkPlot = {
    axis: "rgba(233, 245, 235, 0.22)",
    grid: "rgba(233, 245, 235, 0.07)",
    text: "#b2c1b7",
    ink: "#eff5ee",
    lime: "#c9f28c",
    blue: "#75bff2",
    amber: "#f1bc6a",
    faint: "rgba(239, 245, 238, 0.28)",
  };

  const paperPlot = {
    axis: "#6d7c74", grid: "#d1dfd5", text: "#2c4236", ink: "#13241b",
    lime: "#17734c", blue: "#176caa", amber: "#bc6400", faint: "#68746c",
  };
  let plotColours = darkPlot;
  // Reuse the exact plot scales and labels for figures, restoring the live
  // canvas before the browser paints the next frame.
  function drawPaperPlot(copy) {
    try {
      plotColours = paperPlot;
      drawAnalysis();
      copy();
    } finally {
      plotColours = darkPlot;
      drawAnalysis();
    }
  }

  function prepareCanvas() {
    const canvas = controls.analysisCanvas;
    const ratio = plotColours === paperPlot ? 2 : Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(10, canvas.clientWidth);
    const height = Math.max(10, canvas.clientHeight);
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    return { context, width, height };
  }

  // Inspect the live profile without changing the pose.
  const chart = controls.analysisCanvas;
  const profileLeft = 30, profileRight = 8;
  let portraitPoints = [];
  function vertexAt(event) {
    if (!studio.model) return -1;
    const n = studio.model.n;
    if (studio.analysisMode === "profile") {
      const x = event.offsetX - profileLeft;
      const span = chart.clientWidth - profileLeft - profileRight;
      return x < 0 || x >= span ? -1 : Math.floor(n * x / span);
    }
    if (studio.analysisMode !== "portrait") return -1;
    // A periodic orbit can visit one pair several times. Repeated taps
    // cycle through the coincident labels, including their twisted copies.
    const distances = portraitPoints.map(([x, y]) => Math.hypot(x - event.offsetX, y - event.offsetY));
    const closest = Math.min(...distances);
    if (closest > (event.pointerType === "touch" ? 20 : 13)) return -1;
    const candidates = [...new Set(distances.flatMap((d, i) => d <= closest + 0.1 ? [i % n] : []))];
    return candidates[(candidates.indexOf(studio.selectedVertex) + 1) % candidates.length];
  }
  chart.addEventListener("pointermove", (event) => {
    if (event.pointerType === "mouse") studio.previewVertex(vertexAt(event));
  });
  chart.addEventListener("click", (event) => {
    if (chart.tabIndex === 0) studio.selectVertex(vertexAt(event));
  });
  chart.addEventListener("pointerleave", () => studio.previewVertex(-1));
  chart.addEventListener("keydown", (event) => {
    if (chart.tabIndex === 0) studio.selectByKey(event);
  });

  function drawProfile() {
    const { model } = studio;
    const { context, width, height } = prepareCanvas();
    const kappa = model.curvatures;
    const a = studio.comparison?.curvatures;
    const pinned = a?.length === model.n;
    const initial = pinned ? a : model.initialState.curvatures;
    const inspected = studio.inspectedVertex();
    const maximum = Math.max(0.5, ...kappa.map(Math.abs), ...initial.map(Math.abs)) * 1.12;
    const left = profileLeft;
    const right = width - profileRight;
    const top = 22;
    const bottom = height - 18;
    const zero = 0.5 * (top + bottom);
    const scaleY = (value) => zero - (value / maximum) * (0.5 * (bottom - top));
    const slot = (right - left) / model.n;
    context.strokeStyle = plotColours.axis;
    context.beginPath();
    context.moveTo(left, zero);
    context.lineTo(right, zero);
    context.stroke();
    context.fillStyle = plotColours.text;
    context.textAlign = "right";
    context.fillText(maximum.toFixed(1), left - 4, top + 8);
    context.fillText((-maximum).toFixed(1), left - 4, bottom);
    context.fillText("0", left - 4, zero + 3);
    context.textAlign = "left";
    const reading = inspected < 0 ? "κₙ" :
      `n = ${inspected}  κ = ${kappa[inspected].toFixed(4)}  ${pinned ? "A" : "start"} ${initial[inspected].toFixed(4)}`;
    context.fillStyle = inspected < 0 ? plotColours.text : plotColours.lime;
    context.fillText(reading, 8, 15, width - 16);
    chart.setAttribute("aria-label", inspected < 0 ? "Curvature plot" : reading);
    if (inspected >= 0) {
      context.fillStyle = "rgba(201,242,140,.12)";
      context.fillRect(left + slot * inspected, top, slot, bottom - top);
    }
    context.fillStyle = plotColours.text;
    if (slot >= 16) {
      context.textAlign = "center";
      kappa.forEach((_, index) => {
        context.fillStyle = index === inspected ? plotColours.lime : plotColours.text;
        context.fillText(index, left + slot * (index + 0.5), height - 4);
      });
    } else {
      context.textAlign = "right";
      context.fillText(`n = 0…${model.n - 1}`, right, height - 4);
    }
    kappa.forEach((value, index) => {
      const x = left + slot * (index + 0.15);
      const w = Math.max(1, slot * 0.7);
      context.fillStyle = index === inspected ? plotColours.lime
        : value >= 0 ? plotColours.amber : plotColours.blue;
      const y = scaleY(value);
      context.fillRect(x, Math.min(y, zero), w, Math.abs(zero - y));
      context.strokeStyle = pinned ? plotColours.ink : plotColours.faint;
      const y0 = scaleY(initial[index]);
      context.beginPath();
      context.moveTo(x - 1, y0);
      context.lineTo(x + w + 1, y0);
      context.stroke();
    });
    controls.analysisHint.textContent = "Tap a bar or press ← → to pin a vertex. Escape clears it. Ticks mark " +
      (pinned ? "pose A." : "the start pose.");
    element("plotTheory").textContent = "The signed turning angle φₙ gives the Cayley curvature κₙ = 2 tan(φₙ/2). On an elliptic critical circle the first flow translates this profile in phase.";
  }

  function marchingSquares(context, fn, range, toScreen, resolution = 96) {
    const step = (2 * range) / resolution;
    const values = [];
    for (let row = 0; row <= resolution; row += 1) {
      const line = [];
      for (let col = 0; col <= resolution; col += 1) {
        line.push(fn(-range + col * step, -range + row * step));
      }
      values.push(line);
    }
    const interpolate = (a, b, va, vb) => a + ((b - a) * va) / (va - vb);
    context.beginPath();
    for (let row = 0; row < resolution; row += 1) {
      for (let col = 0; col < resolution; col += 1) {
        const x0 = -range + col * step;
        const y0 = -range + row * step;
        const x1 = x0 + step;
        const y1 = y0 + step;
        const v = [
          values[row][col], values[row][col + 1],
          values[row + 1][col + 1], values[row + 1][col],
        ];
        const crossings = [];
        if ((v[0] > 0) !== (v[1] > 0)) crossings.push([interpolate(x0, x1, v[0], v[1]), y0]);
        if ((v[1] > 0) !== (v[2] > 0)) crossings.push([x1, interpolate(y0, y1, v[1], v[2])]);
        if ((v[2] > 0) !== (v[3] > 0)) crossings.push([interpolate(x1, x0, v[2], v[3]), y1]);
        if ((v[3] > 0) !== (v[0] > 0)) crossings.push([x0, interpolate(y1, y0, v[3], v[0])]);
        for (let index = 0; index + 1 < crossings.length; index += 2) {
          const [ax, ay] = toScreen(...crossings[index]);
          const [bx, by] = toScreen(...crossings[index + 1]);
          context.moveTo(ax, ay);
          context.lineTo(bx, by);
        }
      }
    }
    context.stroke();
  }

  function drawPortrait() {
    const { model } = studio;
    const { context, width, height } = prepareCanvas();
    const n = model.n;
    const length = model.sign === -1 ? 2 * n : n;
    const extended = Array.from({ length: length + 1 }, (_, index) => {
      const wraps = Math.floor(index / n);
      const factor = model.sign === -1 && wraps % 2 === 1 ? -1 : 1;
      return factor * model.curvatures[index % n];
    });
    const range = Math.max(0.6, 1.18 * Math.max(...model.curvatures.map(Math.abs)));
    const size = Math.min(width - 20, height - 38);
    const originX = width / 2;
    const originY = height / 2 + 8;
    const toScreen = (x, y) => [
      originX + (x / range) * (size / 2),
      originY - (y / range) * (size / 2),
    ];
    context.strokeStyle = plotColours.grid;
    context.strokeRect(originX - size / 2, originY - size / 2, size, size);
    context.strokeStyle = plotColours.axis;
    context.beginPath();
    context.moveTo(originX - size / 2, originY);
    context.lineTo(originX + size / 2, originY);
    context.moveTo(originX, originY - size / 2);
    context.lineTo(originX, originY + size / 2);
    context.stroke();
    context.fillStyle = plotColours.text;
    context.textAlign = "left";
    context.fillText("κₙ₊₁", originX + 4, originY - size / 2 + 10);
    context.textAlign = "right";
    context.fillText("κₙ", originX + size / 2 - 2, originY - 4);
    context.fillText(`±${range.toFixed(2)}`, width - 6, height - 5);

    const diagnostics = studio.lastDiagnostics || model.diagnostics();
    const critical = Boolean(exactCircleForPose()) || diagnostics.criticality < 1e-6;
    const recurrence = Mathematics.recurrenceDiagnostics(
      model.curvatures,
      model.torsionAngle,
      model.sign,
    );
    const lambda = recurrence.multiplier;
    const level = recurrence.qrt.reduce((sum, value) => sum + value, 0) / n;
    const invariant = (x, y) =>
      (1 + (x * x) / 4) * (1 + (y * y) / 4) - (lambda / 4) * x * y - level;
    context.strokeStyle = critical ? plotColours.lime : "rgba(201, 242, 140, 0.32)";
    context.lineWidth = critical ? 1.6 : 1;
    if (!critical) context.setLineDash([4, 4]);
    marchingSquares(context, invariant, range, toScreen);
    context.setLineDash([]);
    context.lineWidth = 1;

    context.strokeStyle = plotColours.faint;
    context.beginPath();
    portraitPoints = Array.from({ length }, (_, i) => toScreen(extended[i], extended[i + 1]));
    for (let index = 0; index < length; index += 1) {
      const [x, y] = portraitPoints[index];
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.closePath();
    context.stroke();
    for (let index = 0; index < length; index += 1) {
      const [x, y] = portraitPoints[index];
      context.fillStyle = index === 0 ? plotColours.amber : plotColours.ink;
      context.beginPath();
      context.arc(x, y, index === 0 ? 3.4 : 2.4, 0, 2 * Math.PI);
      context.fill();
    }
    const inspected = studio.inspectedVertex();
    const reading = inspected < 0 ? "Curvature pairs" :
      `n = ${inspected}  (${extended[inspected].toFixed(4)}, ${extended[inspected + 1].toFixed(4)})`;
    context.textAlign = "left";
    context.fillStyle = inspected < 0 ? plotColours.text : plotColours.lime;
    context.fillText(reading, 8, 15, width - 16);
    chart.setAttribute("aria-label", "Phase plane. " + reading);
    if (inspected >= 0) {
      // Anti-oriented rings have a second copy at the negated pair.
      for (let i = inspected; i < length; i += n) {
        const [x, y] = portraitPoints[i];
        context.strokeStyle = plotColours.lime;
        context.lineWidth = 2;
        if (i >= n) context.setLineDash([3, 3]);
        context.beginPath();
        context.arc(x, y, i >= n ? 7.5 : 6, 0, 2 * Math.PI);
        context.stroke();
        context.setLineDash([]);
      }
      context.lineWidth = 1;
    }
    controls.analysisHint.textContent = "Tap a pair or press ← → to select a vertex. Repeat to cycle coincident labels." +
      (model.sign < 0 ? " The dashed ring marks the negated pair." : "");
    element("plotTheory").textContent = "At criticality, every pair lies on (1 + x²/4)(1 + y²/4) − (λ/4)xy = J, where λ = 2 cos μ + E₂/N.";
  }

  function closingCurve(n, winding) {
    const key = `${n}:${winding}`;
    if (!closingCurveCache.has(key)) {
      closingCurveCache.set(key, Families.closingAngleCurve(n, winding, 160));
    }
    return closingCurveCache.get(key);
  }

  function drawClosing() {
    const { context, width, height } = prepareCanvas();
    const preview = element("closingSource").value === "lab";
    const branch = preview ? { n: Number(controls.labN.value), m: Number(controls.labWinding.value),
      j: Number(controls.labLevel.value) } : currentBranch();
    context.fillStyle = plotColours.text;
    if (!branch) {
      context.textAlign = "center";
      context.fillText("No elliptic branch on this pose", width / 2, height / 2);
      controls.analysisHint.textContent = "Choose Model lab preview to explore another branch.";
      element("plotTheory").textContent = "Closing angles classify elliptic critical circles by winding and closing index.";
      return;
    }
    // A mirror circle Γ_{N−m,j} closes at the same modulus as Γ_{m,j}.
    const { n, m, j: active } = branch;
    const winding = Math.min(m, n - m);
    controls.analysisHint.textContent = `N = ${n} · m = ${m}${m === winding ? "" : ` (mirror of ${winding})`} · j = ${active}`;
    if (2 * winding === n) {
      const left = 24, right = width - 24, y = height / 2;
      context.strokeStyle = plotColours.axis;
      context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
      context.textAlign = "center";
      const levels = Families.closingLevelCount(n, winding);
      for (let j = 1; j <= levels; ++j) {
        const k = Math.sin(2 * Math.PI * j / n);
        context.fillStyle = j === active ? plotColours.amber : plotColours.ink;
        context.beginPath(); context.arc(left + k * (right - left), y, j === active ? 4 : 3, 0, 2 * Math.PI); context.fill();
      }
      context.fillStyle = plotColours.text;
      context.fillText("k = 0", left, y + 18); context.fillText("1", right, y + 18);
      controls.analysisHint.textContent += ` · k = ${Math.sin(2 * Math.PI * active / n).toFixed(4)}`;
      element("plotTheory").textContent = "At right-angle torsion (μ = π/2), the closed branches have discrete moduli k = sin(2πj/N), with 1 ≤ j < N/4.";
      return;
    }
    element("plotTheory").textContent = "The frame monodromy rotates around the conserved axis. Its angle decreases from 0 to −mπ. Each crossing of −2πj gives a closed elliptic branch.";
    let curve;
    try {
      curve = closingCurve(n, winding);
    } catch (error) {
      context.textAlign = "center";
      context.fillText(String(error.message || error), width / 2, height / 2);
      return;
    }
    const roots = Families.closingModuli(n, winding);
    const left = 34;
    const right = width - 8;
    const top = 10;
    const bottom = height - 20;
    const kMax = curve.moduli[curve.moduli.length - 1];
    const thetaMin = -winding * Math.PI;
    const toScreen = (k, theta) => [
      left + (k / kMax) * (right - left),
      top + (theta / thetaMin) * (bottom - top),
    ];
    context.strokeStyle = plotColours.axis;
    context.strokeRect(left, top, right - left, bottom - top);
    context.textAlign = "right";
    for (let level = 0; level <= Math.floor(winding / 2); level += 1) {
      const [, y] = toScreen(0, -2 * Math.PI * level);
      context.strokeStyle = level === 0 ? plotColours.axis : "rgba(241, 188, 106, 0.4)";
      context.setLineDash(level === 0 ? [] : [3, 3]);
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillStyle = plotColours.text;
      context.fillText(level === 0 ? "0" : `−${2 * level}π`, left - 3, y + 3);
    }
    context.setLineDash([]);
    context.fillText(`−${winding}π`, left - 3, bottom);
    context.strokeStyle = plotColours.lime;
    context.lineWidth = 1.6;
    context.beginPath();
    curve.moduli.forEach((k, index) => {
      const [x, y] = toScreen(k, curve.theta[index]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
    context.lineWidth = 1;
    roots.forEach((k, index) => {
      const [x, y] = toScreen(k, -2 * Math.PI * (index + 1));
      context.fillStyle = index + 1 === active ? plotColours.amber : plotColours.ink;
      context.beginPath();
      context.arc(x, y, index + 1 === active ? 4 : 3, 0, 2 * Math.PI);
      context.fill();
    });
    context.fillStyle = plotColours.text;
    context.textAlign = "left";
    context.fillText(`Θ(k), N = ${n}, m = ${winding}`, left + 4, bottom - 5);
    context.textAlign = "right";
    context.fillText(`k → ${kMax.toFixed(3)} (c = 1)`, right, height - 5);

  }

  // The closing defect D(nu) of the chain with the current curvatures and
  // torsion angle nu. Closure is a zero of order four at nu = mu, and every
  // flow of the hierarchy preserves the whole curve.
  function drawSpectrum() {
    const { model } = studio;
    const { context, width, height } = prepareCanvas();
    const samples = 181;
    const sign = model.sign;
    const curve = Stationary.closingDefectCurve(model.curvatures, sign, samples);
    if (spectrumReference?.state !== model.initialState) {
      spectrumReference = {
        state: model.initialState,
        values: Stationary.closingDefectCurve(model.initialState.curvatures, sign, samples).values,
      };
    }
    const left = 30;
    const right = width - 8;
    const top = 10;
    const bottom = height - 18;
    const toScreen = (angle, value) => [
      left + (angle / Math.PI) * (right - left),
      bottom - (Math.min(Math.max(value, 0), 4) / 4) * (bottom - top),
    ];
    const trace = (points) => {
      context.beginPath();
      points.forEach(([angle, value], index) => {
        const [x, y] = toScreen(angle, value);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.stroke();
    };
    context.strokeStyle = plotColours.axis;
    context.strokeRect(left, top, right - left, bottom - top);
    context.fillStyle = plotColours.text;
    context.textAlign = "right";
    context.fillText("4", left - 4, top + 8);
    context.fillText("0", left - 4, bottom);
    context.textAlign = "left";
    context.fillText("D(ν)", left + 4, top + 10);
    context.fillText("0", left, height - 5);
    context.textAlign = "center";
    context.fillText("ν/π", 0.5 * (left + right), height - 5);
    context.textAlign = "right";
    context.fillText("1", right, height - 5);

    const mu = model.torsionAngle;
    const [muX] = toScreen(mu, 0);
    context.strokeStyle = "rgba(241, 188, 106, 0.4)";
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(muX, top);
    context.lineTo(muX, bottom);
    context.stroke();
    context.strokeStyle = plotColours.faint;
    context.setLineDash([4, 4]);
    trace(curve.angles.map((angle, index) => [angle, spectrumReference.values[index]]));
    const area = Stationary.vectorArea(model.configuration.vertices);
    const areaSquared = area.reduce((sum, value) => sum + value * value, 0);
    const reach = areaSquared > 0 ? Math.min(Math.PI, (4 / areaSquared) ** 0.25) : 0;
    if (reach > 0) {
      context.strokeStyle = plotColours.blue;
      context.setLineDash([2, 3]);
      trace(Array.from({ length: 61 }, (_, index) => {
        const angle = Math.min(Math.PI, Math.max(0, mu + reach * (index / 30 - 1)));
        return [angle, areaSquared * (angle - mu) ** 4];
      }));
    }
    context.setLineDash([]);
    context.strokeStyle = plotColours.lime;
    context.lineWidth = 1.6;
    trace(curve.angles.map((angle, index) => [angle, curve.values[index]]));
    context.lineWidth = 1;
    const defect = Stationary.closingDefect(model.curvatures, sign, mu);
    const [x, y] = toScreen(mu, defect);
    context.fillStyle = plotColours.amber;
    context.beginPath();
    context.arc(x, y, 3.6, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = plotColours.text;
    context.textAlign = muX > 0.5 * (left + right) ? "right" : "left";
    context.fillText("μ", muX + (muX > 0.5 * (left + right) ? -5 : 5), top + 22);

    const moved = Math.max(...curve.values.map(
      (value, index) => Math.abs(value - spectrumReference.values[index])));
    controls.analysisHint.textContent =
      `D(μ) = ${defect.toExponential(1)} · |A|² = ${areaSquared.toFixed(4)} · ` +
      (moved < 1e-6 ? "unchanged since the initial pose" : "moved from the initial pose (faint)");
    element("plotTheory").textContent = "D(ν) = ½‖F_N(ν) − H‖² is the closing defect of the chain with these curvatures and torsion angle ν; it equals 4 sin²(θ/2) for the rotation angle θ of the twisted holonomy. The ring is closed exactly when D vanishes to order four at ν = μ, and then D ≈ |A|²(ν − μ)⁴ for the vector area A of the centre line (dotted blue). The closing defects at different angles Poisson-commute and generate the flows, so every flow leaves the whole curve fixed. Editing or optimising the shape moves it.";
  }

  function drawAnalysis() {
    const active = studio.model && analysisVisible() && analysisView.value === "overview";
    if (!active) return;
    const interactive = studio.analysisMode === "profile" || studio.analysisMode === "portrait";
    chart.tabIndex = interactive ? 0 : -1;
    if (studio.analysisMode === "portrait") drawPortrait();
    else if (studio.analysisMode === "closing") drawClosing();
    else if (studio.analysisMode === "spectrum" && Stationary) drawSpectrum();
    else drawProfile();
    controls.analysisHint.classList.toggle("sr-only", interactive);
    controls.analysisCanvas.title = interactive ? controls.analysisHint.textContent : "";
  }

  function setAnalysisMode(mode) {
    studio.analysisMode = mode;
    element("closingSourceControl").hidden = mode !== "closing";
    Object.entries(controls.analysisButtons).forEach(([key, button]) => {
      button.classList.toggle("active", key === mode);
      button.setAttribute("aria-pressed", String(key === mode));
    });
    controls.analysisCanvas.setAttribute("aria-label", controls.analysisButtons[mode].textContent + " plot");
    drawAnalysis();
  }

  // The sidebar shows all tools. The dock uses the native menu, which keeps
  // the same selection when the workspace moves between the two locations.
  const analysisView = element("analysisView");
  const viewChoices = [...analysisView.options].map((option) => {
    const label = document.createElement("label");
    label.className = "analysis-choice";
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "analysisTool";
    radio.value = option.value;
    radio.checked = option.selected;
    radio.addEventListener("change", () => {
      analysisView.value = radio.value;
      selectAnalysisView();
    });
    label.append(radio, option.text);
    analysisView.before(label);
    return radio;
  });

  function selectAnalysisView() {
    const view = analysisView.value;
    for (const radio of viewChoices) radio.checked = radio.value === view;
    for (const section of analysisWorkspace.querySelectorAll("[data-analysis-view]")) {
      section.hidden = section.dataset.analysisView !== view;
    }
    if (view !== "optimisation") optimizer.pause();
    else optimizer.resize();
    drawAnalysis();
    updateResearchPanels();
    showTheoryNotes();
  }
  analysisView.addEventListener("change", selectAnalysisView);
  // Share the exact same branch controls with the chooser. Keep them next to
  // the plot while previewing, even if the last generated model was a knot.
  function placeClosingParameters() {
    const fields = element("closingParameters");
    fields.hidden = element("closingSource").value !== "lab";
    if (!fields.hidden) fields.append(controls.labCritical);
    drawAnalysis();
  }
  element("closingSource").addEventListener("change", placeClosingParameters);
  element("exampleLibrary").addEventListener("close", placeClosingParameters);
  const theoryToggle = element("analysisTheory");
  try { theoryToggle.checked = localStorage.getItem("kaleidocycle.analysis.theory") === "on"; } catch {}
  function showTheoryNotes() {
    analysisWorkspace.classList.toggle("show-theory", theoryToggle.checked);
    if (theoryToggle.checked) {
      for (const note of analysisWorkspace.querySelectorAll(".theory-note")) note.open = true;
    }
  }
  theoryToggle.addEventListener("change", () => {
    showTheoryNotes();
    try { localStorage.setItem("kaleidocycle.analysis.theory", theoryToggle.checked ? "on" : "off"); } catch {}
  });
  showTheoryNotes();
  element("showConservedAxis").addEventListener("change", updateConservedAxis);
  function clearFlowComparison(message = "") {
    comparedConfiguration = null;
    element("flowComparisonResults").hidden = true;
    element("flowComparison").textContent = message;
  }
  element("compareField").addEventListener("change", () => clearFlowComparison());
  element("compareFlows").addEventListener("click", () => {
    if (!studio.model) return;
    studio.setRunning(false);
    optimizer.pause();
    const flow = Number(element("compareField").value);
    const label = studio.flowSymbol(flow);
    try {
      const result = studio.model.compareFlowComposition(flow);
      const show = (x) => Number.isFinite(x) ? x.toExponential(2) : "—";
      element("compareEndpoint").textContent = show(result.endpointError);
      element("compareDrift").textContent = show(result.integralDrift);
      const values = [
        ["X(1) speed", show(result.speeds[0])], [label + " speed", show(result.speeds[1])],
        ["Transverse fraction", show(result.relativeTransverse)], ["Initial I₃", metric(result.initialIntegral)],
        ["Fold margin (rad)", metric(result.foldMargin)], ["Lower bound (rad)", show(result.energyBound)],
      ];
      element("compareNumbers").replaceChildren(...values.map(([name, value]) => {
        const row = document.createElement("div");
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = name; dd.textContent = value; row.append(dt, dd);
        return row;
      }));
      comparedConfiguration = studio.model.configuration;
      element("flowComparison").textContent = "Current pose · t = " + metric(studio.model.flowTime);
      element("flowComparisonResults").hidden = false;
    } catch (error) { clearFlowComparison(error.message); }
  });

  Object.entries(controls.analysisButtons).forEach(([mode, button]) =>
    button.addEventListener("click", () => setAnalysisMode(mode)));

  Object.assign(studio, { orbits, configurationOverlay, updateDiagnostics, exactCircleForPose, drawPaperPlot,
    selectedHessianMode: () => hessianLab?.selectedMode() ?? null,
    updateResearchPanels, updateFlowConstants, drawAnalysis, clearFlowComparison });
})(window.KaleidocycleStudio);

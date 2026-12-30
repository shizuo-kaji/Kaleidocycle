/* Shape optimisation controls and objective history for Kaleidocycle Studio. */
(function initialiseOptimizer(global) {
  "use strict";

  const iterationLimit = 500;
  const { significant } = global.KaleidocycleFormat;

  function drawHistory(canvas, values) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height || !values.length) return;
    const ratio = Math.min(global.devicePixelRatio || 1, 2);
    const pixels = Math.round(width * ratio), lines = Math.round(height * ratio);
    if (canvas.width !== pixels) canvas.width = pixels;
    if (canvas.height !== lines) canvas.height = lines;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = "10px ui-monospace, monospace";
    const low = Math.min(...values), high = Math.max(...values);
    const precision = low !== high && significant(low, 5) === significant(high, 5) ? 10 : 5;
    const left = Math.max(ctx.measureText(significant(low, precision)).width,
      ctx.measureText(significant(high, precision)).width) + 12;
    const right = width - 12, top = 14, bottom = height - 24;
    const count = values.length - 1;
    const x = (i) => left + (right - left) * i / Math.max(1, count);
    const y = (value) => high === low ? (top + bottom) / 2 :
      bottom - (bottom - top) * (value - low) / (high - low);

    ctx.fillStyle = "#a9b8ad";
    ctx.strokeStyle = "rgba(169,184,173,0.25)";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    for (const value of high === low ? [low] : [high, low]) {
      const level = y(value);
      ctx.fillText(significant(value, precision), left - 5, level + 3);
      ctx.beginPath();
      ctx.moveTo(left, level);
      ctx.lineTo(right, level);
      ctx.stroke();
    }
    ctx.textAlign = "left";
    ctx.fillText("0", left, height - 6);
    ctx.textAlign = "center";
    ctx.fillText("Accepted step", (left + right) / 2, height - 6);
    if (count) {
      ctx.textAlign = "right";
      ctx.fillText(String(count), right, height - 6);
    }
    ctx.strokeStyle = "#a2dfb1";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x(0), y(values[0]));
    for (let i = 1; i <= count; i += 1) ctx.lineTo(x(i), y(values[i]));
    ctx.stroke();
    ctx.fillStyle = "#c9f28c";
    ctx.beginPath();
    ctx.arc(x(count), y(values[count]), 3, 0, 2 * Math.PI);
    ctx.fill();
  }

  function designEnergyResult(model) {
    const n = model.n, mu = model.torsionAngle;
    if (model.sign === -1 && (n === 7 || n === 8)) {
      const c = Math.cos(mu), s = Math.sin(mu);
      const predicted = n === 7
        ? 2 * Math.log(1024 / 5) + 14 * Math.log(Math.sin(mu / 2))
        : 2 * (Math.log(16) + 7 * Math.log(s) - Math.log(Math.abs(c) * (3 + 2 * c * c)));
      const minima = n === 7 ? "the principal circle" : "the principal circle and its mirror";
      return `Global minimum on ${minima}. The exact E₁(μ) for this anti-oriented K${n} is ${significant(predicted)}. Measured E₁ − E₁(μ) = ${(model.optimizationValue("e1") - predicted).toExponential(1)}.`;
    }
    if (n === 8 && model.sign === 1) {
      return `The right-angle circle attains the global minimum 4 log 2 = ${significant(4 * Math.log(2))}. Its fixed-torsion fibre has dimension two.`;
    }
    if (n >= 8 && n % 2 === 0 && model.sign === (-1) ** (n / 2)) {
      return `For K${n}, the right-angle circle with j = 1 is a local energy minimum. Its fixed-torsion fibre has dimension ${n - 6}.`;
    }
    return "Each step decreases or increases E₁ locally over closed designs, according to the selected direction.";
  }

  function create({ getModel, isVisible, onStart, onEnd, onChange, onBeforeRestore, onRestore }) {
    const el = (id) => document.getElementById(id);
    const objective = el("optimizerObjective"), direction = el("optimizerDirection");
    const run = el("optimizerRun"), restore = el("optimizerRestore");
    const status = el("optimizerStatus"), note = el("optimizerNote");
    const constraint = el("optimizerConstraint"), selection = el("energySelection");
    const value = el("optimizerValue"), iterations = el("optimizerIterations");
    const canvas = el("optimizerHistory");
    let state = "Ready", start = null, history = [];
    let lastCurvatures, lastTorsion;

    function render() {
      const model = getModel();
      const active = state === "Running";
      if (status.textContent !== state) status.textContent = state;
      run.textContent = active ? "Pause" : state === "Paused" ? "Resume" : "Start optimisation";
      run.classList.toggle("running", active);
      run.disabled = !model;
      objective.disabled = direction.disabled = active;
      restore.disabled = !start || start.model !== model;
      const current = history.length ? history.at(-1) : model?.optimizationValue(objective.value);
      value.textContent = Number.isFinite(current) ? significant(current) : "—";
      constraint.textContent = !model ? "" : ["torsion", "design-e1"].includes(objective.value)
        ? "Variable torsion μ"
        : `Fixed μ = ${significant(model.torsionAngle, 6)} rad`;
      selection.hidden = !model || objective.value !== "design-e1";
      if (!selection.hidden) selection.textContent = designEnergyResult(model);
      lastCurvatures = model?.curvatures;
      lastTorsion = model?.torsionAngle;
      const count = Math.max(0, history.length - 1);
      iterations.textContent = String(count);
      canvas.hidden = !history.length;
      if (history.length) {
        canvas.setAttribute("aria-label",
          objective.selectedOptions[0].text + " from " + significant(history[0]) +
          " at step 0 to " + significant(current) + " at step " + count);
        drawHistory(canvas, history);
      }
    }

    function reset() {
      if (state === "Running") onEnd?.();
      state = "Ready";
      start = null;
      history = [];
      note.hidden = true;
      render();
    }

    function pause() {
      if (state === "Running") {
        state = "Paused";
        onEnd?.();
        render();
      }
    }

    function toggle() {
      if (state === "Running") return pause();
      const model = getModel();
      if (!model) return;
      const resume = state === "Paused" && start?.model === model;
      onStart(resume);
      if (!resume) {
        start = {
          model, pose: model.snapshot(),
          flowTime: model.flowTime, flowTimes: { ...model.flowTimes },
        };
        history = [model.optimizationValue(objective.value)];
      }
      state = "Running";
      note.hidden = true;
      render();
    }

    function tick() {
      if (state !== "Running") {
        if (!history.length && isVisible()) {
          const model = getModel();
          if (lastCurvatures !== model?.curvatures || lastTorsion !== model?.torsionAngle) render();
        }
        return;
      }
      if (!isVisible()) return pause();
      const model = getModel();
      if (model !== start.model) return reset();
      let result;
      try {
        result = model.optimizeStep(objective.value, direction.value);
      } catch (cause) {
        state = "Stalled";
        onEnd?.();
        note.textContent = cause.message;
        note.classList.add("error");
        note.hidden = false;
        render();
        return;
      }
      if (result.status === "advanced") {
        history.push(result.value);
        if (history.length - 1 >= iterationLimit) state = "Iteration limit";
        onChange();
      } else {
        state = {
          stationary: "Stationary", converged: "Converged", limit: "Limit reached",
        }[result.status] || "Stalled";
        note.textContent = state === "Stationary"
          ? "The constrained gradient is zero within tolerance."
          : state === "Converged" ? "The predicted change of the objective is below the numerical tolerance."
          : state === "Limit reached" ? "The torsion angle reached the end of the range handled here, 0.08 rad from 0 or π."
          : "The search found no improving step within the closure tolerance.";
        note.classList.remove("error");
        note.hidden = false;
      }
      if (state !== "Running") onEnd?.();
      render();
    }

    run.addEventListener("click", toggle);
    restore.addEventListener("click", () => {
      if (!start || getModel() !== start.model) return reset();
      pause();
      onBeforeRestore?.();
      start.model.restore(start.pose);
      start.model.flowTime = start.flowTime;
      start.model.flowTimes = { ...start.flowTimes };
      onRestore();
      reset();
    });
    for (const select of [objective, direction]) {
      select.addEventListener("change", () => {
        // Keep the previous starting pose available until the next run begins.
        state = "Ready";
        history = [];
        note.hidden = true;
        render();
      });
    }
    render();
    return { tick, reset, pause, resize: render };
  }

  global.KaleidocycleOptimizer = Object.freeze({ create });
})(window);

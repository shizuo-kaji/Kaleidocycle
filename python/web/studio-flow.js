/* Kaleidocycle Studio: the flows X(j) and the phase on a critical circle. */
(function initialiseStudioFlow(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, markEdited, Mathematics, optimizer, showEditedPose, Stationary,
    syncTorsionSlider, toast, pointerState, rebuildGeometry, invalidatePrintContacts, printState,
    exactCircleForPose, updateDiagnostics, updateFlowConstants } = studio;
  const { constantText, dot, signed } = window.KaleidocycleFormat;

  let direction = 1;
  const flowTimePerSecond = 0.55;
  // On a critical circle a flow is shown at no more than this many turns of
  // the phase per second; the flow time then advances more slowly.
  const maxTurnsPerSecond = 2;
  const maxSolverStep = 0.008;
  let torsionReleased = false;
  let phaseReleased = false;

  function updatePlayback() {
    const backwards = direction < 0;
    const action = studio.running ? "Pause flow" : backwards ? "Run flow backwards" : "Run flow";
    controls.play.setAttribute("aria-label", action);
    controls.play.title = action + " (Space)";
    controls.play.classList.toggle("running", studio.running);
    controls.reverse.setAttribute("aria-pressed", String(backwards));
    controls.reverse.title = backwards ? "Switch to forwards (B)" : "Reverse direction (B)";
    const step = backwards ? "Single step backwards" : "Single step";
    controls.step.setAttribute("aria-label", step);
    controls.step.title = step + " (.)";
    element("flowStatus").textContent =
      `${studio.running ? "Playing" : "Paused"} · ${flowLabel()} · ${backwards ? "backwards" : "forwards"}`;
    element("flowPill").classList.toggle("active", studio.running);
  }

  function setRunning(next) {
    if (next) optimizer.reset();
    else studio.recordingTurn = null;
    if (next && !studio.running) studio.history?.begin("Run flow");
    if (!next && studio.running) studio.history?.commit("Run flow");
    studio.running = Boolean(next);
    if (studio.model) updateStartControls();
    updatePlayback();
  }

  // The selected flow X(j), j ≠ 0.
  const selectedFlow = () => Number(controls.flow.value);
  const flowSymbol = (flow) => `X(${signed(flow)})`;

  function flowLabel(flow = selectedFlow()) {
    const family = flow > 0 ? "mKdV" : flow === -1 ? "sine–Gordon" : "negative";
    return `${family} ${flowSymbol(flow)}`;
  }

  // X(1), …, X(N) and X(−1), …, X(−N); the negative flows need σ = −1.
  function populateFlows() {
    const { model } = studio;
    const previous = selectedFlow();
    const orders = Array.from({ length: model.n }, (_, index) => index + 1);
    const group = (label, flows) => {
      const options = document.createElement("optgroup");
      options.label = label;
      for (const flow of flows) {
        const option = new Option(flowSymbol(flow), String(flow));
        option.title = flowLabel(flow);
        option.disabled = flow < 0 && model.sign === 1;
        options.append(option);
      }
      return options;
    };
    controls.flow.replaceChildren(
      group("mKdV hierarchy", orders), group("Negative hierarchy", orders.map((order) => -order)));
    const order = Math.min(Math.abs(previous), model.n);
    controls.flow.value = String(previous < 0 && model.sign === -1 ? -order : order);
  }

  // Step j up or down through the flows that can be selected, skipping 0.
  function stepSelectedFlow(step) {
    const flows = [...controls.flow.options].filter((option) => !option.disabled)
      .map((option) => Number(option.value)).sort((a, b) => a - b);
    const index = Math.max(0, Math.min(flows.length - 1, flows.indexOf(selectedFlow()) + step));
    controls.flow.value = String(flows[index]);
  }

  function playbackRate() {
    // Equal slider distances represent equal ratios; zero is normal speed.
    return 2 ** controls.flowRate.valueAsNumber;
  }

  function updateFlowControls() {
    const rate = playbackRate();
    const digits = rate < 0.01 ? 2 : 3;
    const rateLabel = rate < 1 && Number.isInteger(controls.flowRate.valueAsNumber)
      ? `1/${1 / rate}×`
      : `${Number(rate.toPrecision(digits))}×`;
    controls.flowRateValue.textContent = rateLabel;
    controls.flowRate.setAttribute("aria-valuetext", rateLabel);
    updateFlowHint();
    if (studio.model && !element("flowConstantsSection").hidden) updateFlowConstants();
    controls.flow.title = `${flowLabel()} · Previous [  Next ]`;
    updatePlayback();
  }

  const flowHints = {
    positive: "The flows X(j) commute and conserve E₁, E₂, μ and closure. " +
      "On a critical circle X(1) moves exactly along the phase circle.",
    negative: "X(−1) is the semi-discrete sine–Gordon flow; X(−2), X(−3), … are " +
      "the higher negative flows of this anti-oriented ring.",
  };

  // On a torsion-critical ring the selected flow is a known multiple of X(1).
  function updateFlowHint() {
    const { model } = studio;
    const flow = selectedFlow();
    let text = flow > 0 ? flowHints.positive : flowHints.negative;
    let warning = "";
    // X(j) for j > 1 and X(−1) are closed-form multiples of X(1) on a critical ring.
    const multiple = flow > 1 || flow === -1;
    const critical = model && Stationary && studio.lastDiagnostics &&
      (Boolean(exactCircleForPose()) || studio.lastDiagnostics.criticality < 1e-6);
    if (critical && multiple) {
      const lambda = studio.lastDiagnostics.multiplier;
      const constant = flow === -1
        ? Stationary.sineGordonProportionality(model.curvatures, lambda, model.torsionAngle)
        : Stationary.flowProportionality(
          lambda, Stationary.stationaryInvariant(model.curvatures, lambda, model.sign), flow,
        )[flow - 1];
      if (Number.isFinite(constant)) {
        text += ` This ring is torsion-critical, so ${flowSymbol(flow)} = β X(1) with β = ${constantText(constant)}: ` +
          `the same motion along the phase circle${constant < 0 ? ", reversed" : ""}.`;
      }
    }
    // The warning does not concern a ring that is moved by a closed-form rate.
    const moved = model && circleMotion(model, flow);
    if (moved?.closedForm && multiple) {
      text += " The ring is moved along its circle at exactly this rate, with no numerical integration.";
    }
    if (moved) {
      const turns = Math.abs(moved.rate) * flowTimePerSecond * playbackRate();
      if (turns > maxTurnsPerSecond) {
        warning = `Playback is limited to ${maxTurnsPerSecond} phase turns per second. Flow time advances more slowly.`;
      }
    }
    if (!moved?.closedForm) {
      const noise = fieldRoundingError();
      const growth = flow < 0
        ? "by a factor of order (N/π)² with each order" : "like 2 to the order";
      if (noise > 0.1) {
        warning = `Rounding error dominates at this order. It grows ${growth}. Choose a lower order.`;
      } else if (noise > 1e-6) {
        warning = `Rounding error is about ${noise.toExponential(0)} of the field at this order.`;
      }
    }
    text = [flowLabel(flow), warning, text].filter(Boolean).join("\n");
    if (controls.flowHint.textContent !== text) {
      controls.flowHint.textContent = text;
      const info = element("flowInfo");
      info.classList.toggle("warn", Boolean(warning));
      info.setAttribute("aria-label", warning ? "Flow warning. " + warning : "Flow details");
    }
  }

  // The rounding error of the selected field in double precision, relative to
  // the field. For X(j) it is close to 2^(j−1) ε max|κ| / max|X(j)|. The
  // negative fields have no such law: their recurrence amplifies errors by
  // about (N/π)² per order, whatever the size of the field, so the error is
  // estimated from the change of the field when the curvatures move in their
  // last bits. Both estimates were checked against the exact multiples of
  // X(1) on critical circles (the second within a factor of about ten), and
  // change little along a flow.
  let fieldNoise = { pose: null, flow: 0, value: 0 };
  function fieldRoundingError() {
    const { model } = studio;
    const flow = selectedFlow();
    if (!model || Math.abs(flow) < (flow < 0 ? 2 : 8)) return 0;
    if (fieldNoise.flow === flow &&
        (fieldNoise.pose === model.configuration || (studio.running && fieldNoise.model === model))) {
      return fieldNoise.value;
    }
    const supremum = (values) => Math.max(...values.map(Math.abs));
    const field = model.vectorField(flow);
    const size = supremum(field);
    let value = 0;
    if (!(size > 0)) value = 0;
    else if (flow > 0) {
      value = 2 ** (flow - 1) * Number.EPSILON * supremum(model.curvatures) / size;
    } else {
      for (const pattern of [(i) => (i % 2 ? 1 : -1), (i) => (Math.sin(12.9898 * (i + 1)) > 0 ? 1 : -1)]) {
        const nudged = model.vectorField(flow, model.curvatures.map(
          (v, i) => v * (1 + 2 * Number.EPSILON * pattern(i))));
        value = Math.max(value, 8 * supremum(field.map((v, i) => v - nudged[i])) / size);
      }
    }
    value = Number.isFinite(value) ? Math.min(1, value) : 1;
    fieldNoise = { pose: model.configuration, model, flow, value };
    return value;
  }

  // A phase that rounds up to one full period is the phase zero.
  const phaseText = (fraction) => ((Math.round(fraction * 1e3) % 1e3) / 1e3).toFixed(3);

  function updatePhaseControl() {
    const enabled = Boolean(studio.currentCircle) && !studio.poseEdit;
    element("phaseControl").hidden = !studio.currentCircle;
    controls.phase.disabled = !enabled;
    if (!enabled) {
      controls.phaseValue.textContent = studio.currentCircle ? "Off circle" : "—";
      return;
    }
    controls.phase.value = String(studio.currentPhase);
    controls.phaseValue.textContent = `ω = ${phaseText(studio.currentPhase)} · 4K`;
  }

  // maxTurn bounds the motion along a critical circle, in turns of its phase.
  function advanceSelectedFlow(target, maxCalls, deadline = Infinity, maxTurn = Infinity) {
    const { model } = studio;
    const flow = selectedFlow();
    const motion = circleMotion(model, flow);
    flowHeld = false;
    if (motion && Number.isFinite(model.flowTime + target)) {
      // A flow far faster than X(1) would pass many turns between two frames.
      flowHeld = Math.abs(motion.rate * target) > maxTurn;
      const time = flowHeld ? Math.sign(target) * maxTurn / Math.abs(motion.rate) : target;
      moveOnCircle(model, studio.currentCircle, motion.fraction + motion.rate * time);
      model.flowTime += time;
      model.recordFlow(flow, time);
      return time;
    }
    const sign = Math.sign(target);
    let remaining = Math.abs(target);
    let advanced = 0;
    try {
      for (let call = 0; call < maxCalls && remaining > 0; call += 1) {
        if (call > 0 && performance.now() >= deadline) break;
        const requested = sign * Math.min(maxSolverStep, remaining);
        const accepted = model.advanceFlow(flow, requested);
        if (!(accepted * sign > 0) || !Number.isFinite(accepted)) {
          throw new RangeError("The flow could not advance at this precision.");
        }
        advanced += accepted;
        remaining -= Math.abs(accepted);
        studio.projectionCounter += 1;
        if (studio.projectionCounter === 12) {
          studio.projectionCounter = 0;
          model.project(2);
        }
      }
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      setRunning(false);
      toast(error.message);
    }
    if (advanced) keepOnCircle();
    return advanced;
  }

  // On a critical circle every flow moves the phase at a constant rate and
  // does nothing else. For X(j) = β(j) X(1) and for the sine–Gordon flow the
  // rate is the closed-form constant times the rate of X(1), so the ring is
  // moved along its circle with no numerical integration: this is exact at
  // every order, whereas an integrated higher flow is stiff, loses its field
  // to rounding error, and leaves the unstable circles with closing index
  // j ≥ 2. A higher negative flow has no closed-form constant here; its rate
  // is read from the computed field while that field is tangent to the circle.
  // Returns the phase in turns and its rate per unit of flow time, or null.
  let circleRate = { circle: null, flow: 0, value: null };
  function circleMotion(ring, flow) {
    if (!studio.currentCircle || studio.poseEdit || !Stationary) return null;
    const circle = studio.currentCircle;
    const fraction = circle.phaseOf(ring);
    if (fraction === null) return null;
    if (circleRate.circle !== circle || circleRate.flow !== flow) {
      const kappa = circle.curvatures(fraction);
      const tangent = circle.tangent(fraction);
      const along = (field) => dot(field, tangent) / dot(tangent, tangent);
      const first = along(ring.vectorField(1, kappa));
      const lambda = Mathematics.recurrenceDiagnostics(kappa, circle.torsionAngle, circle.sign).multiplier;
      let value = null;
      let closedForm = true;
      if (flow > 0) {
        const invariant = Stationary.stationaryInvariant(kappa, lambda, circle.sign);
        value = first * Stationary.flowProportionality(lambda, invariant, flow)[flow - 1];
      } else if (flow === -1) {
        value = first * Stationary.sineGordonProportionality(kappa, lambda, circle.torsionAngle);
      } else {
        closedForm = false;
        const field = ring.vectorField(flow, kappa);
        const rate = along(field);
        const transverse = Math.hypot(...field.map((v, index) => v - rate * tangent[index]));
        if (transverse <= 1e-6 * Math.hypot(...field)) value = rate;
      }
      circleRate = { circle, flow, value: Number.isFinite(value) ? value : null, closedForm };
    }
    return circleRate.value === null
      ? null : { fraction, rate: circleRate.value, closedForm: circleRate.closedForm };
  }

  function moveOnCircle(ring, circle, fraction) {
    ring.curvatures = circle.curvatures(fraction);
    ring.torsionAngle = circle.torsionAngle;
    ring.update();
  }

  // A phase turn has known flow duration only when the field has a
  // non-zero closed-form proportionality factor on the current circle.
  function phaseTurn() {
    const model = studio.model, flow = selectedFlow(), motion = circleMotion(model, flow);
    if (!motion?.closedForm || Math.abs(motion.rate) < 1e-10 || printState.enabled) return null;
    const duration = direction / Math.abs(motion.rate);
    if (model.flowTime + duration === model.flowTime) return null;
    return { model, flow, direction, start: model.flowTime, duration,
      fraction: motion.fraction, sign: Math.sign(direction * motion.rate), progress: 0,
      curvatures: model.curvatures.slice(), torsion: model.torsionAngle };
  }

  function stepTurn(turn, elapsed) {
    if (turn.model !== studio.model || turn.direction !== direction ||
        turn.flow !== selectedFlow() || !studio.currentCircle || studio.poseEdit ||
        studio.recorder?.state !== "recording") {
      setRunning(false);
      return;
    }
    turn.progress = Math.min(1, turn.progress + elapsed / 6);
    const phase = turn.fraction + turn.sign * turn.progress;
    if (turn.progress === 1) {
      // Preserve the exact loaded numbers, even for a rounded catalogue pose.
      turn.model.curvatures = turn.curvatures;
      turn.model.torsionAngle = turn.torsion;
      turn.model.update();
    } else moveOnCircle(turn.model, studio.currentCircle, phase);
    const time = turn.start + turn.duration * turn.progress;
    turn.model.recordFlow(turn.flow, time - turn.model.flowTime);
    turn.model.flowTime = time;
    rebuildGeometry();
    if (turn.progress === 1) setRunning(false);
  }

  // An integrated flow that started on a critical circle is returned to the
  // point of the circle at its phase while the pose is still on the circle.
  function keepOnCircle() {
    if (!studio.currentCircle || studio.poseEdit) return;
    const phase = studio.currentCircle.phaseOf(studio.model);
    if (phase !== null) moveOnCircle(studio.model, studio.currentCircle, phase);
  }

  // A flow whose reliable time steps are far below one frame does not move:
  // say so instead of running at a frame or two per second.
  let slowFlowSince = null;
  let flowHeld = false;
  function watchFlowProgress(advanced, target, now) {
    if (!studio.running || flowHeld || Math.abs(advanced) >= 1e-4 * Math.abs(target)) {
      slowFlowSince = null;
      return;
    }
    slowFlowSince ??= now;
    if (now - slowFlowSince < 3000) return;
    slowFlowSince = null;
    setRunning(false);
    toast(`${flowLabel()} needs time steps too small to animate here. Try a lower order.`);
  }

  function stepFlow() {
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Single step");
    try {
      const requested = direction * playbackRate() * 0.0012;
      const calls = Math.ceil(Math.abs(requested) / maxSolverStep);
      if (!advanceSelectedFlow(requested, calls, Infinity, maxTurnsPerSecond / 60)) return;
      studio.model.project(3);
      studio.projectionCounter = 0;
      rebuildGeometry();
    } finally {
      studio.history?.commit("Single step");
    }
  }

  function setPlaybackDirection(value) {
    direction = value < 0 ? -1 : 1;
    updatePlayback();
  }

  function reverseFlow() { setPlaybackDirection(-direction); }

  function updateStartControls() {
    const { model } = studio;
    const start = model.initialState;
    const atStart = model.flowTime === 0 && studio.poseEdit === studio.initialPoseEdit &&
      Math.abs(start.torsionAngle - model.torsionAngle) < 1e-12 &&
      model.curvatures.every((v, i) => Math.abs(v - start.curvatures[i]) < 1e-12);
    controls.setInitial.disabled = atStart;
    controls.resetShape.disabled = atStart && !studio.running;
  }

  function resetShape() {
    if (!studio.model) return;
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Return to start");
    studio.pendingTorsion = studio.pendingPhase = studio.pendingDragTarget = null;
    studio.setEditState();
    studio.model.restore();
    showEditedPose(studio.initialPoseEdit);
    studio.writeHash();
    studio.history?.commit("Return to start");
    toast("Returned to the start pose at t = 0.");
  }

  // Apply the pending edits and advance a running flow by one frame.
  function stepFrame(elapsed, now) {
    const { model } = studio;
    try {
      if (studio.pendingTorsion !== null) {
        const requested = studio.pendingTorsion;
        studio.pendingTorsion = null;
        const previous = model.torsionAngle;
        const succeeded = model.setTorsion(requested);
        if (succeeded) invalidatePrintContacts();
        if (model.torsionAngle !== previous) markEdited();
        controls.torsion.value = String(model.torsionAngle);
        const reached = succeeded && Math.abs(model.torsionAngle - requested) < 1e-9;
        studio.setEditState(reached ? "Constraints restored" : "Limit reached", reached ? "" : "warn");
        if (!reached) {
          toast(model.n === 6 && model.sign === -1
            ? "An anti-oriented ring with six hinges closes only at μ = π/2."
            : `That torsion is not reachable here. Current μ = ${model.torsionAngle.toFixed(6)} rad.`);
        }
        rebuildGeometry();
      }
      if (torsionReleased && studio.pendingTorsion === null) {
        // Re-centre the window of the slider on the torsion that was reached.
        torsionReleased = false;
        if (model) syncTorsionSlider();
        studio.history?.commit("Change torsion");
        studio.writeHash();
      }
      if (studio.pendingPhase !== null && studio.currentCircle) {
        // A bed preview may set a phase directly, without a slider gesture.
        if (studio.history && !studio.history.active) {
          studio.history.begin("Change phase");
          phaseReleased = true;
        }
        studio.currentPhase = studio.pendingPhase;
        studio.pendingPhase = null;
        try {
          model.setBinormals(studio.currentCircle.binormals(studio.currentPhase));
          controls.torsion.value = String(model.torsionAngle);
          controls.phaseValue.textContent = `ω = ${phaseText(studio.currentPhase)} · 4K`;
          studio.setEditState("On the critical circle");
        } catch (error) {
          console.error(error);
        }
        rebuildGeometry();
      }
      if (phaseReleased) {
        phaseReleased = false;
        studio.history?.commit("Change phase");
        studio.writeHash();
      }
      if (studio.pendingDragTarget !== null && pointerState.vertex >= 0) {
        const target = studio.pendingDragTarget;
        studio.pendingDragTarget = null;
        model.dragVertex(pointerState.vertex, target);
        invalidatePrintContacts();
        markEdited();
        rebuildGeometry();
      }
      optimizer.tick();
      if (studio.recordingTurn) {
        stepTurn(studio.recordingTurn, elapsed);
      } else if (studio.running && elapsed > 0) {
        const scaledElapsed = playbackRate() * elapsed;
        // Allow up to ten solver calls per 60 Hz frame at 1×, proportionally more at higher rates.
        const maxCalls = Math.min(96, Math.ceil(600 * scaledElapsed));
        const target = direction * flowTimePerSecond * scaledElapsed;
        const advanced = advanceSelectedFlow(
          target, maxCalls, performance.now() + 6, maxTurnsPerSecond * elapsed);
        if (advanced) rebuildGeometry();
        watchFlowProgress(advanced, target, now);
      } else slowFlowSince = null;
    } catch (error) {
      // One failed update must neither stop the display nor repeat with every frame.
      console.error(error);
      setRunning(false);
      studio.pendingTorsion = studio.pendingPhase = studio.pendingDragTarget = null;
      studio.history?.commit();
      studio.setEditState();
      toast(error instanceof Error ? error.message : String(error));
    }
  }

  // A new flow invalidates the contact check, which follows the flow.
  function changeContactFlow() {
    invalidatePrintContacts();
    updateFlowControls();
    if (printState.enabled) rebuildGeometry();
  }

  controls.play.addEventListener("click", () => setRunning(!studio.running));
  controls.reverse.addEventListener("click", reverseFlow);
  controls.step.addEventListener("click", stepFlow);
  controls.flow.addEventListener("change", changeContactFlow);
  controls.flowRate.addEventListener("input", updateFlowControls);
  controls.flowRateValue.addEventListener("click", () => {
    controls.flowRate.value = "0";
    updateFlowControls();
  });

  // Keep long explanations off the canvas until requested, including on touch.
  const info = element("flowInfo");
  let pinned = false;
  function showFlowHint(show) {
    if (!show) pinned = false;
    if (controls.flowHint.hidden === !show) return;
    controls.flowHint.hidden = !show;
    info.setAttribute("aria-expanded", String(show));
  }
  info.addEventListener("pointerenter", (event) => {
    if (event.pointerType === "mouse") showFlowHint(true);
  });
  info.addEventListener("pointerleave", (event) => {
    if (event.pointerType === "mouse" && !pinned) showFlowHint(false);
  });
  info.addEventListener("focus", () => {
    if (info.matches(":focus-visible")) showFlowHint(true);
  });
  info.addEventListener("blur", () => showFlowHint(false));
  info.addEventListener("click", () => {
    pinned = !pinned;
    showFlowHint(pinned);
  });
  document.addEventListener("pointerdown", (event) => {
    if (!info.contains(event.target)) showFlowHint(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") showFlowHint(false);
  });

  function queueTorsion(radians, finish = false) {
    if (!studio.model || !Number.isFinite(radians)) return;
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Change torsion");
    studio.pendingTorsion = radians;
    torsionReleased = finish;
    controls.torsionValue.textContent = `${studio.pendingTorsion.toFixed(4)} rad`;
    studio.setEditState("Solving…", "busy");
  }
  controls.torsion.addEventListener("input", () => queueTorsion(controls.torsion.valueAsNumber));
  controls.torsion.addEventListener("change", () => { torsionReleased = true; });
  controls.resetShape.addEventListener("click", resetShape);
  controls.setInitial.addEventListener("click", () => {
    if (!studio.model) return;
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Set start");
    studio.previousStart = {
      state: studio.model.initialState,
      flowTime: studio.model.flowTime,
      flowTimes: studio.model.flowTimes,
      edit: studio.initialPoseEdit,
      label: element("startSource").textContent,
    };
    element("undoStart").hidden = false;
    studio.model.initialState = studio.model.snapshot();
    studio.initialPoseEdit = studio.poseEdit;
    studio.model.flowTime = 0;
    studio.model.flowTimes = {};
    updateDiagnostics();
    element("startSource").textContent = "Custom pose";
    studio.writeHash();
    studio.history?.commit("Set start");
    toast("Start pose set at t = 0.");
  });
  element("undoStart").addEventListener("click", () => {
    const start = studio.previousStart;
    if (!start) return;
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Restore previous start");
    studio.model.initialState = start.state;
    // Keep any steps taken since the new start and restore the earlier elapsed time.
    studio.model.flowTime += start.flowTime;
    for (const [flow, time] of Object.entries(start.flowTimes)) studio.model.recordFlow(flow, time);
    studio.initialPoseEdit = start.edit;
    studio.previousStart = null;
    element("startSource").textContent = start.label;
    element("undoStart").hidden = true;
    updateDiagnostics();
    studio.history?.commit("Restore previous start");
    toast("Previous start point restored. Current pose unchanged.");
  });
  function queuePhase(turns, finish = false) {
    if (!studio.currentCircle || studio.poseEdit || !Number.isFinite(turns)) return;
    setRunning(false);
    optimizer.reset();
    studio.history?.begin("Change phase");
    studio.pendingPhase = turns - Math.floor(turns);
    phaseReleased = finish;
  }
  controls.phase.addEventListener("input", () => queuePhase(controls.phase.valueAsNumber));
  controls.phase.addEventListener("change", () => { phaseReleased = true; });

  Object.assign(studio, { setRunning, selectedFlow, flowSymbol, flowLabel, populateFlows,
    queuePhase, queueTorsion, fieldRoundingError, setPlaybackDirection, playbackDirection: () => direction,
    stepSelectedFlow, updateFlowControls, updateFlowHint, updatePhaseControl, circleMotion,
    moveOnCircle, phaseTurn, stepFlow, reverseFlow, resetShape, updateStartControls, stepFrame, changeContactFlow });
})(window.KaleidocycleStudio);

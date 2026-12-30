/* A bounded sequence of labelled poses. A negative flow time step and
 * revisiting a recorded frame are deliberately different operations. */
(function initialiseTrace(studio) {
  "use strict";
  if (!studio) return;
  const { element, history, Mathematics, selectedFlow, toast } = studio;
  const panel = element("tracePanel"), button = element("toggleTrace"), metric = element("traceMetric");
  const seek = element("traceSeek"), plot = element("traceGraph"), contact = element("traceCrossing");
  const previous = element("tracePrevious");
  const marker = element("crossingPoint");
  const pairedOption = metric.querySelector('[value="paired"]');
  const key = "counterexample_k12_self_crossing";
  const maxSamples = 500;
  let plottedMetric = metric.value;
  let frames = [], index = -1, backup = null, lastPose, lastTime, lastSample = 0, dirty = false;
  const vertex = () => Math.max(0, studio.selectedVertex);
  const finite = Number.isFinite;
  function format(x) {
    if (!finite(x)) return "—";
    if (Math.abs(x) < 1e-4 && x) return x.toExponential(1);
    return String(Number(x.toPrecision(6)));
  }

  function strandGap(vertices) {
    const n = vertices.length - 1;
    let gap = Infinity;
    for (let i = 0; i < n; i++) {
      for (let j = i + 2; j < n; j++) {
        if (!i && j === n - 1) continue;
        gap = Math.min(gap, Mathematics.segmentDistance(
          vertices[i], vertices[i + 1], vertices[j], vertices[j + 1]));
      }
    }
    return gap;
  }

  function snapshot() {
    const data = history.capture();
    return { data, d: studio.lastDiagnostics, phase: studio.exactCircleForPose() ? data.phase : null,
      gap: metric.value === "gap" ? strandGap(studio.model.configuration.vertices) : null };
  }

  function refresh() {
    lastPose = studio.model.configuration;
    lastTime = studio.model.flowTime;
    dirty = true;
  }

  function currentRun() {
    // The dropdown may already show the next selection when a new
    // comparison saves this run. Keep the quantity actually drawn.
    return { frames, index, quantity: plottedMetric };
  }

  function remember() {
    if (frames.length > 1) backup = currentRun();
  }

  function restart(keep = false) {
    if (keep) remember();
    else backup = null;
    if (metric.value === "paired") metric.value = "curvature";
    frames = [snapshot()];
    index = 0;
    lastSample = 0;
    refresh();
    draw();
  }

  function open(quantity) {
    if (!studio.model) return;
    if (quantity && [...metric.options].some(o => o.value === quantity)) metric.value = quantity;
    panel.hidden = false;
    button.setAttribute("aria-expanded", "true");
    if (metric.value === "curvature" && studio.selectedVertex < 0) studio.selectVertex(0);
    if (!frames.length || frames[0].data.source.hinges !== studio.sourceHinges) restart();
    else { dirty = true; update(performance.now()); }
  }

  function close() {
    panel.hidden = true;
    marker.hidden = true;
    button.setAttribute("aria-expanded", "false");
  }

  function update(now, force = false) {
    if (panel.hidden || !studio.model || history.restoring) return;
    const m = studio.model;
    if (!frames.length || frames[0].data.source.hinges !== studio.sourceHinges) restart();
    if ((lastPose !== m.configuration || lastTime !== m.flowTime) &&
        (force || !studio.running || now - lastSample >= 45)) {
      const current = frames[index].data;
      // Rebuilding the display or restoring an identical pose is not a sample.
      if (current.flowTime !== m.flowTime || current.state.torsionAngle !== m.torsionAngle ||
          current.state.curvatures.some((q,i) => q !== m.curvatures[i])) {
        if (index < frames.length - 1) {
          remember();
          frames = frames.slice(0, index + 1);
        }
        if (metric.value === "paired") metric.value = "curvature";
        frames.push(snapshot());
        if (frames.length > maxSamples) frames.shift();
        index = frames.length - 1;
      }
      lastSample = now;
      refresh();
    }
    if (dirty) draw();
    const event = frames[index]?.contact && !finite(studio.lastDiagnostics.linking);
    if (event && !studio.printState.enabled) showContact();
    else marker.hidden = true;
  }

  function visit(i) {
    if (!frames[i]) return;
    studio.setRunning(false);
    history.restoreFrame(frames[i].data);
    index = i;
    refresh();
    draw();
  }

  // Only mark the certified sample, not a candidate inferred from a
  // rounded value. Edges 0 and 6 meet at their interior line intersection.
  function showContact() {
    const { renderer, camera, lastDisplay, threeVector } = studio;
    const [p,q,r,s] = [0,1,6,7].map(i => threeVector(lastDisplay.points[i]));
    const e = q.sub(p), f = s.sub(r), normal = e.clone().cross(f);
    const fraction = r.sub(p).cross(f).dot(normal) / normal.lengthSq();
    camera.updateMatrixWorld();
    const location = p.addScaledVector(e,fraction).project(camera);
    marker.hidden = Math.max(Math.abs(location.x),Math.abs(location.y),Math.abs(location.z)) > 1;
    const canvas = renderer.domElement;
    marker.style.left = canvas.offsetLeft + (1+location.x)*canvas.clientWidth/2 + "px";
    marker.style.top = canvas.offsetTop + (1-location.y)*canvas.clientHeight/2 + "px";
  }

  // Compute two short forward trajectories without changing the current
  // model. Both use the same time grid. Moving the cursor restores the
  // solid curve's actual state, including its individual flow times.
  function pairFlows() {
    if (!studio.model || studio.model.n > 60) return false;
    studio.setRunning(false);
    const base = history.capture(), order = base.flow === 2 ? 2 : 1;
    const probes = [1,2].map(() => {
      const model = new Mathematics.Model(studio.model.toJSON());
      history.restoreState(model,base);
      return model;
    });
    const samples = [], dt = .3/160/6;
    try {
      for (let i = 0; i <= 160; i++) {
        if (i) {
          for (let k = 0; k < 6; k++) {
            for (const [j,m] of probes.entries()) {
              if (Math.abs(m.advanceFlow(j+1,dt)-dt) > 1e-13) throw new RangeError();
            }
          }
        }
        const m = probes[order-1], alt = probes[2-order];
        const d = m.diagnostics();
        if (Math.max(d.closure,d.monodromy,Math.hypot(...alt.configuration.vertices.at(-1))) > 1e-6) throw new RangeError();
        const phase = studio.exactCircleForPose()?.phaseOf(m) ?? null;
        const data = { ...base, state: m.snapshot(), flowTime: m.flowTime, flow: order,
          flowTimes: { ...m.flowTimes }, phase: phase ?? base.phase, projectionCounter: 0 };
        samples.push({data, d, phase, gap: null, other: alt.curvatures.slice()});
      }
    } catch (error) {
      toast("Cannot resolve both flows on this time grid. Try a different pose.");
      metric.value = plottedMetric;
      draw();
      return false;
    }
    remember();
    frames = samples;
    index = 0;
    metric.value = "paired";
    if (studio.selectedVertex < 0) studio.selectVertex(0);
    if (studio.selectedFlow() !== order) {
      studio.controls.flow.value = String(order);
      studio.controls.flow.dispatchEvent(new Event("change"));
    }
    refresh();
    draw();
    return true;
  }

  function value(frame) {
    if (metric.value === "curvature" || metric.value === "paired") return frame.data.state.curvatures[vertex()];
    return metric.value === "gap" ? frame.gap : frame.d[metric.value];
  }

  function draw(paper = false) {
    paper = paper === true;
    if (panel.hidden || !frames.length || !plot.clientWidth) return;
    dirty = false;
    if (metric.value === "paired" && !frames.every(frame => frame.other)) metric.value = "curvature";
    plottedMetric = metric.value;
    contact.hidden = studio.currentSampleKey !== key || studio.currentSampleMirror;
    previous.hidden = !backup;
    pairedOption.disabled = studio.model.n > 60;
    const end = frames.length - 1, f = frames[index], v = value(f);
    seek.max = end;
    seek.value = index;
    seek.disabled = !end;
    const width = plot.clientWidth, height = plot.clientHeight, ratio = paper ? 2 : Math.min(2,devicePixelRatio || 1);
    if (plot.width !== Math.round(width * ratio) || plot.height !== Math.round(height * ratio)) {
      plot.width = Math.round(width * ratio);
      plot.height = Math.round(height * ratio);
    }
    const ctx = plot.getContext("2d");
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,width,height);
    const values = frames.map(value);
    const twin = metric.value === "paired";
    const other = twin ? frames.map(frame => frame.other[vertex()]) : [];
    const real = values.concat(other).filter(finite);
    let low = real.length ? Math.min(...real) : 0, high = real.length ? Math.max(...real) : 1;
    const pad = Math.max((high - low) * .13, 1e-10 * Math.max(1,Math.abs(high)));
    low -= pad;
    high += pad;
    const x = i => 5 + (width-10)*i/Math.max(1,end);
    const y = q => height - 3 - (height-6)*(q-low)/(high-low);
    const vertical = (i, colour) => {
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x(i),0);
      ctx.lineTo(x(i),height);
      ctx.stroke();
    };
    for (let i=1; i<4; i++) vertical(end*i/4, paper ? "#cadad1" : "#33493d");
    if (twin) {
      ctx.strokeStyle = paper ? "#aa590d" : "#f1bc6a";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5,3]);
      ctx.beginPath();
      for (let i=0;i<=end;i++) {
        if (i === 0) ctx.moveTo(x(i),y(other[i]));
        else ctx.lineTo(x(i),y(other[i]));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const jump = ["writhe","linking"].includes(metric.value);
    const breaks = [];
    ctx.beginPath();
    for (let i=0; i<=end; i++) {
      const q = values[i], p = values[i-1];
      if (!finite(q)) continue;
      const changed = i && frames[i].data.flow !== frames[i-1].data.flow;
      const discontinuity = jump && finite(p) && Math.abs(q-p) > 1;
      if (changed || discontinuity) breaks.push(i);
      if (!finite(p) || changed || discontinuity) ctx.moveTo(x(i),y(q));
      else ctx.lineTo(x(i),y(q));
    }
    ctx.lineWidth = 2;
    ctx.strokeStyle = paper ? "#167449" : "#66d3a0";
    ctx.stroke();
    for (const i of breaks) vertical(i, "#c49353");
    vertical(index, paper ? "#253c32" : "#c9f28c");
    if (finite(v)) {
      ctx.fillStyle = paper ? "#253c32" : "#c9f28c";
      ctx.beginPath();
      ctx.arc(x(index),y(v),3.4,0,Math.PI*2);
      ctx.fill();
    }
    const phase = !twin && frames.every(frame => finite(frame.phase));
    const label = entry => phase ? format(entry.phase) : format(entry.data.flowTime);
    element("traceLeft").textContent = label(frames[0]);
    element("traceRight").textContent = label(frames[end]);
    const position = studio.flowSymbol(f.data.flow) + (phase ? " · ω/4K = " : " · t = ") + label(f);
    element("tracePosition").textContent = position + (twin ? "  /  dashed X("+ (3-f.data.flow) +")" : "");
    element("tracePosition").title = "Horizontal spacing follows sample order, including reversals and changes of flow.";
    seek.setAttribute("aria-valuetext", position + ", sample " + (index+1) + " of " + frames.length);
    const out = element("traceValue");
    const reading = x => twin && width < 420 && finite(x) ? x.toFixed(3) : format(x);
    out.textContent = (metric.value === "curvature" || twin ? "n=" + vertex() + " · " : "") +
      reading(v) + (twin ? " / "+reading(other[index]) : "");
    if (metric.value.startsWith("hamiltonian") && finite(v) && finite(values[0])) {
      const change = v - values[0];
      out.textContent += "  Δ " + (change > 0 ? "+" : "") + format(change);
    }
    out.title = finite(v) ? "Current value " + v : metric.value === "gap" ?
      "Select Strand gap before recording to measure non-adjacent edge distances." :
      "Undefined at contact or outside the closure tolerance.";
  }

  // Re-integrate the built-in pre-contact example to either side of the
  // documented event. Its t = 0 in the Studio is 0.002 before the crossing.
  function crossing() {
    if (studio.currentSampleKey !== key || studio.currentSampleMirror) return false;
    studio.setRunning(false);
    const probe = new Mathematics.Model(studio.samples[key]);
    const seed = history.capture(), next = [];
    const initial = probe.snapshot();
    for (let i=0; i<=200; i++) {
      if (i) probe.advanceFlow(1, .004 / 200);
      const data = { ...seed, state: probe.snapshot(), initialState: initial,
        initialPoseEdit: "", poseEdit: "", flowTime: probe.flowTime, flowTimes: { ...probe.flowTimes },
        projectionCounter: 0, startLabel: "Loaded model", previousStart: null, flow: 1 };
      next.push({ data, d: probe.diagnostics(), phase: null, contact: i === 100, gap: strandGap(probe.configuration.vertices) });
    }
    remember();
    frames = next;
    metric.value = "linking";
    history.begin("Inspect crossing");
    visit(100);
    history.commit("Inspect crossing");
    return true;
  }

  function csv() {
    const rows = [["sample","model","N","flow","time","phase_turns","mu_rad","vertex","kappa","E1","E2",
      "Wr","SL","closure","strand_gap","missing","delta_time","delta_E1","delta_E2","other_flow","other_kappa"]];
    frames.forEach(({ data, d, phase, gap, other },i) => {
      const name = data.source.name.replace(/^[\s=+@-]/, "'$&").replaceAll('"','""');
      rows.push([i,'"'+name+'"',data.source.n,data.flow,data.flowTime,phase,data.state.torsionAngle,
        vertex(),data.state.curvatures[vertex()],d.hamiltonian1,d.hamiltonian2,d.writhe,d.linking,d.closure,gap,
        finite(d.linking) ? "" : "contact or invalid closure",
        i ? data.flowTime - frames[i-1].data.flowTime : null,
        d.hamiltonian1 - frames[0].d.hamiltonian1, d.hamiltonian2 - frames[0].d.hamiltonian2,
        other ? 3-data.flow : null,other?.[vertex()]]);
    });
    return rows.map(row => row.map(x => typeof x === "number" && !finite(x) ? "" : x).join(",")).join("\r\n");
  }

  button.addEventListener("click", () => panel.hidden ? open() : close());
  element("traceClose").addEventListener("click", close);
  element("traceClear").addEventListener("click", () => restart(true));
  previous.addEventListener("click", () => {
    if (!backup) return;
    const target = backup;
    backup = currentRun();
    frames = target.frames;
    metric.value = target.quantity;
    visit(target.index);
    toast("Run restored. The other run is still available.");
  });
  contact.addEventListener("click", crossing);
  element("traceCSV").addEventListener("click", () => {
    update(performance.now(), true);
    studio.download(new Blob([csv()], { type: "text/csv;charset=utf-8" }), studio.currentFileName+"-trace.csv");
  });
  seek.addEventListener("pointerdown", () => studio.setRunning(false));
  seek.addEventListener("input", () => visit(seek.valueAsNumber));
  metric.addEventListener("change", () => {
    if (metric.value === "paired") { pairFlows(); return; }
    if (metric.value === "curvature" && studio.selectedVertex < 0) studio.selectVertex(0);
    if (metric.value === "gap") {
      update(performance.now(), true);
      frames[index].gap ??= strandGap(studio.model.configuration.vertices);
      if (frames.some(frame => frame.gap == null)) toast("Strand gap is measured from this sample onwards.");
    }
    draw();
  });
  document.addEventListener("studio-vertex", () => { dirty = true; });
  new ResizeObserver(draw).observe(plot);
  function resetSource() {
    if (frames[0]?.data.source.hinges !== studio.sourceHinges) {
      frames = [];
      index = -1;
      backup = null;
      if (!panel.hidden) restart();
    }
  }
  document.addEventListener("studio-loaded", () => {
    // Reload can reuse a catalogue array while resetting the clock and pose.
    if (frames.length && frames[0].data.source.hinges === studio.sourceHinges) restart(true);
    else resetSource();
  });
  document.addEventListener("studio-restored", resetSource);
  studio.trace = { open, close, update, crossing, pairFlows, csv, reset: () => restart(),
    drawPaperPlot(copy) {
      try { draw(true); copy(); } finally { draw(); }
    },
    saveLocal: () => ({ frames, index, backup, metric: metric.value, hidden: panel.hidden }),
    restoreLocal(data) {
      frames = data.frames;
      index = data.index;
      backup = data.backup;
      metric.value = data.metric;
      refresh();
      if (data.hidden) close();
      else open();
    },
  };
})(window.KaleidocycleStudio);

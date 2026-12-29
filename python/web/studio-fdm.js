/* Print-in-place FDM assemblies. Freeze the chosen hinge types and build orientation
 * for playback so the parts cannot change shape between frames. */
(function initialiseFdmPanel(studio) {
  "use strict";
  if (!studio?.Print) return;
  const { element, Print, THREE, Mathematics, printState } = studio;
  const Fdm = window.KaleidocycleFdm, Pose = window.KaleidocycleFdmPose;
  const Adaptive = window.KaleidocycleAdaptive, Planner = window.KaleidocycleFdmPlanner;
  const group = new THREE.Group();
  group.visible = false;
  studio.modelGroup.add(group);
  const material = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.03 });
  const examples = element("fdmExamples").querySelectorAll("button");
  const edge = element("fdmEdge"), gap = element("fdmGap"), bed = element("fdmBed");
  const dimensions = new Map();
  let compact = element("fdmRibbon").checked;
  const formats = { fdm3mf: "3mf", fdmStl: "stl", fdmTrial: "trial" };
  const { samples } = Planner;
  let active = false, circle, unit, revision = 0, timer, unavailable = false;

  function printTip(ribbon) {
    return ribbon
      ? "Keep the export orientation. Use Normal (auto) supports, Snug style, from the build plate only."
      : "Keep the export orientation. Disable supports and brims.";
  }

  function setDimensions(saved) {
    const flat = Pose.isCompatible(circle);
    const defaultEdge = compact ? 34 : flat ? Fdm.defaults.edge_length : 56;
    edge.value = saved && (compact || saved.flat === flat) ? saved.edge : defaultEdge;
    gap.value = saved?.gap ?? (compact ? "0.45" : Fdm.defaults.clearance.toFixed(2));
    bed.value = saved?.bed ?? 256;
  }

  function showSlicerAdvice(plan) {
    const hint = element("fdmAdvice");
    if (!compact) {
      hint.textContent = "Keep the parts together at 100% in the exported orientation. Check bed contact and joint gaps in the slicer.";
      return;
    }
    let extra = "";
    if (plan?.state.trim) extra = "Use three wall loops for the flat build. ";
    // Slicer notes for the tested preset. Neither the search nor the
    // geometry depends on the number of links in the example.
    if (plan && circle.n === 10 && circle.winding === 3 && circle.level === 1 &&
        unit.cfg.edge_length === 34 && unit.cfg.clearance === 0.45) {
      extra = "For the full K10 ring, increase top interface spacing to 0.30 mm. ";
    }
    hint.textContent = "Bambu Studio · Normal (auto), Snug, 30°. Set XY and first-layer gaps to 0.55 mm, both Z gaps to " +
      "0.20 mm and top interface spacing to 0.25 mm. Disable independent support layer height. " +
      extra + "Keep the ring together at 100%. Check that supports stay outside the hinges.";
  }

  function showDesign() {
    const hint = element("fdmSupportHint");
    hint.textContent = compact ? "Snug supports · build plate only" : "Disable supports and brims";
    showSlicerAdvice();
    hint.title = printTip(compact);
    element("fdmProfile").title = "PLA · 0.4 mm nozzle · 0.20 mm layers. " + hint.title;
    gap.min = compact ? "0.30" : "0.25";
    gap.parentElement.title = "Nominal separation, " + gap.min + "–" + gap.max +
      " mm. Try the test joints before printing a ring.";
    setDimensions(dimensions.get(compact));
  }

  function notice(text, error = false) {
    element("fdmStatus").textContent = text;
    element("fdmStatus").classList.toggle("error", error);
  }

  function dispose() {
    clearTimeout(timer);
    ++revision;
    if (unit) {
      for (const part of Object.values(unit.parts)) part.delete();
      for (const mesh of group.children) {
        mesh.geometry.dispose();
        mesh.dispose?.();
      }
      group.clear();
      unit = null;
    }
    element("fdmResult").hidden = element("fdmExport").hidden = true;
    element("fdmChecks").textContent = "";
    notice("");
  }

  function update(display, curvatureScale) {
    const { cfg, plan, instances } = unit;
    const matrix = new THREE.Matrix4();
    const frames = plan.state ? Adaptive.matrices(plan.state, display, 1 / cfg.edge_length)
      : Pose.placements(display, cfg, plan.parity, plan.up);
    frames.forEach((m, i) => {
      const mesh = instances[plan.state ? i : Fdm.key(i, plan.parity)];
      const index = plan.state ? 0 : i >> 1;
      mesh.setMatrixAt(index, matrix.fromArray(m));
      mesh.setColorAt(index, studio.linkColours(i, curvatureScale)[0].clone().convertSRGBToLinear());
    });
    for (const mesh of group.children) {
      mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
    }
  }

  // Bed coordinates (x, y, z) become (x, z, -y) in Three.js.
  // This is display-only. Never rotate the simulation or its saved start pose.
  function bedView(points, binormals) {
    if (!unit?.plan || studio.running || element("printPanel").hidden || !printState.enabled) return null;
    const { plan, cfg } = unit;
    const phase = circle.phaseOf(studio.model);
    if (phase === null || Math.abs(Math.sin(Math.PI * (phase - plan.phase))) > 1e-7) return null;
    let x, z;
    if (plan.state) {
      const frame = Adaptive.matrices(plan.state, { points, binormals })[0];
      x = new THREE.Vector3().fromArray(frame);
      z = new THREE.Vector3().fromArray(frame, 8);
    } else {
      x = studio.threeVector(points[1]).sub(studio.threeVector(points[0])).normalize();
      z = studio.threeVector(binormals[plan.parity]).multiplyScalar(plan.up);
    }
    const y = new THREE.Vector3().crossVectors(z, x);
    const radians = plan.angle * Math.PI / 180;
    const c = Math.cos(radians), s = Math.sin(radians);
    const right = x.clone().multiplyScalar(c).addScaledVector(y, -s);
    const back = y.multiplyScalar(-c).addScaledVector(x, -s);
    return {
      rotation: [...right.toArray(), ...z.toArray(), ...back.toArray()],
      height: (plan.state ? plan.state.dz : cfg.height) / cfg.edge_length,
      grid: 10 / cfg.edge_length,
      span: Math.max(...plan.size) / cfg.edge_length,
    };
  }

  function mapView({ meshes, plan }) {
    const canvas = element("fdmMap"), ctx = canvas.getContext("2d");
    const side = canvas.width, scale = side / (Math.max(...plan.size) + 10);
    ctx.clearRect(0, 0, side, side);
    ctx.save();
    ctx.translate(side / 2, side / 2);
    ctx.scale(scale, -scale);
    const r = side / scale / 2;
    ctx.beginPath();
    for (let i = -Math.floor(r / 10) * 10; i <= r; i += 10) {
      ctx.moveTo(-r, i); ctx.lineTo(r, i);
      ctx.moveTo(i, -r); ctx.lineTo(i, r);
    }
    ctx.strokeStyle = "#304037";
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
    for (const { key, matrix } of Fdm.placements(plan)) {
      const { positions, indices } = meshes[key];
      ctx.save();
      ctx.transform(matrix[0], matrix[1], matrix[4], matrix[5], matrix[12], matrix[13]);
      ctx.fillStyle = (plan.state ? key % 2 : key === "socket") ? "#75bff2" : "#c9f28c";
      ctx.beginPath();
      for (let i = 0; i < indices.length; i += 3) {
        const a = 3 * indices[i], b = 3 * indices[i + 1], c = 3 * indices[i + 2];
        // Only upward faces, so projected front and back faces do not cancel.
        if ((positions[b] - positions[a]) * (positions[c + 1] - positions[a + 1]) <=
            (positions[b + 1] - positions[a + 1]) * (positions[c] - positions[a])) continue;
        ctx.moveTo(positions[a], positions[a + 1]);
        ctx.lineTo(positions[b], positions[b + 1]);
        ctx.lineTo(positions[c], positions[c + 1]);
        ctx.closePath();
      }
      ctx.fill();
      ctx.restore();
    }
    ctx.restore();
  }

  function refreshButtons() {
    const valid = bed.validity.valid;
    const fits = valid && Math.max(...unit.plan.size.slice(0, 2)) <= bed.valueAsNumber;
    const fit = element("fdmFit");
    fit.textContent = !valid ? "Check bed size" : fits ? "Fits " + bed.value + " mm bed" : "Exceeds bed size";
    fit.classList.toggle("warn", !fits);
    element("fdm3mf").disabled = element("fdmStl").disabled = !fits || !unit.checked || unit.busy;
    element("fdmTrial").disabled = !valid || unit.busy || !unit.checked;
  }

  function showPlan() {
    const { plan } = unit;
    showSlicerAdvice(plan);
    element("fdmModel").textContent = "K" + circle.n + " · " +
      (unit.cfg.compact ? "Ribbon" : plan.state ? "Inclined axes" : "Flat");
    element("fdmTrial").title = plan.state
      ? "Three consecutive links with two working hinges in the same print orientation"
      : "Two short samples cut from this ring. Check that each hinge turns freely and stays captive.";
    element("fdmSize").textContent = plan.size.map(v => v.toFixed(1)).join(" × ") + " mm";
    const turns = plan.phase.toFixed(5).replace(/(\.\d\d\d*?)0+$/, "$1");
    element("fdmPhase").textContent = "Phase " + turns + " turns";
    element("fdmAngle").textContent = "Bed angle " + plan.angle.toFixed(1) + "°";
    element("fdmAngle").title = plan.state
      ? "In-plane rotation after aligning the bed normal (" +
        plan.state.candidate.up.map(x => x.toFixed(4)).join(", ") + ") with the vertical"
      : "Angle of the first edge relative to the bed X axis";
    mapView(unit);
    element("fdmResult").hidden = element("fdmExport").hidden = false;
    refreshButtons();
  }

  async function checkMotion(id) {
    const { cfg, parts, plan } = unit;
    let minimum = Infinity;
    for (let i = 0; i < samples; ++i) {
      if (i % 3 === 0) notice("Checking motion · " + i + " / " + samples);
      await new Promise(resolve => setTimeout(resolve, 0));
      if (id !== revision) return;
      let matrices = plan.matrices;
      if (i) {
        const hinges = circle.binormals(plan.phase + i / samples);
        const model = new Mathematics.Model({ n: circle.n, hinges });
        matrices = Pose.placements({ points: model.displayVertices(), binormals: model.binormals },
          cfg, plan.parity, plan.up, 1);
      }
      const result = Fdm.check(parts, { matrices, parity: plan.parity }, cfg.clearance);
      if (!result.ok) throw new Error("Insufficient gap between links " +
        result.pair.map(j => j + 1).join(" and ") + ". Try a longer edge.");
      minimum = Math.min(minimum, result.gap);
    }
    unit.checked = true;
    refreshButtons();
    element("fdmChecks").textContent = minimum.toFixed(2) + " mm min. gap · " + samples + " poses";
    notice("");
  }

  async function build(id) {
    try {
      const base = Fdm.config(edge.valueAsNumber, gap.valueAsNumber);
      const cfg = compact ? { ...base, compact: true } : base;
      const builder = await studio.loadPrintEngine();
      if (id !== revision) return;
      const phase = circle.phaseOf(studio.model);
      if (phase === null) throw new Error("Return to a critical circle to compute a print pose.");
      const instances = {};
      if (!cfg.compact && Pose.isCompatible(circle)) {
        const parts = Fdm.build(builder, cfg);
        unit = { cfg, parts, meshes: {}, instances };
        for (const [key, part] of Object.entries(parts)) {
          const arrays = Print.meshArrays(part);
          Fdm.inspect(arrays);
          unit.meshes[key] = arrays;
        }
        unit.plan = Pose.plan(circle, phase, cfg, unit.meshes);
      } else {
        const solution = await Planner.plan(builder, circle, phase, cfg, async (attempt, done, count) => {
          if (id !== revision) throw new Error("Cancelled");
          element("fdmUnavailable").textContent = "Orientation " + attempt + (done
            ? " · Checking motion " + done + " / " + count : " · Fitting hinges…");
          await new Promise(resolve => setTimeout(resolve, 0));
          if (id !== revision) throw new Error("Cancelled");
        });
        if (id !== revision) {
          solution.parts.forEach(part => part.delete());
          return;
        }
        unit = { ...solution, instances };
        element("fdmChecks").textContent = unit.gap.toFixed(2) + " mm min. gap · " + samples + " poses";
      }
      for (const [key, arrays] of Object.entries(unit.meshes)) {
        const count = unit.plan.state ? 1 : circle.n / 2;
        const mesh = new THREE.InstancedMesh(studio.geometryFromMesh(arrays), material, count);
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.frustumCulled = false;
        instances[key] = mesh;
        group.add(mesh);
      }
      element("fdmUnavailable").textContent = "";
      showPlan();
      studio.rebuildGeometry();
      if (studio.onPrintBed()) studio.resetCamera();
      if (!unit.checked) await checkMotion(id);
      if (id === revision && !cfg.compact && unit.plan.state &&
          Adaptive.engagement(unit.plan.state.candidate, cfg.clearance) < 0.2) {
        notice("Shallow pin engagement. Test the joints before printing a ring.");
      }
    } catch (error) {
      if (id !== revision) return;
      dispose();
      unavailable = true;
      element("fdmUnavailable").textContent = error.message;
      studio.setPrintEnabled(false);
    }
  }

  function sync(force = false) {
    const next = studio.exactCircleForPose();
    if (!force && next === circle) return;
    dispose();
    if (!compact && Pose.isCompatible(next) !== Pose.isCompatible(circle)) {
      edge.value = Pose.isCompatible(next) ? Fdm.defaults.edge_length : 56;
    }
    if (next && (unavailable || !circle) && !element("printPanel").hidden) {
      printState.enabled = true;
      studio.controls.surfaceStyle.value = "print";
    }
    unavailable = false;
    circle = next;
    const compatible = !!circle;
    if (!compatible) {
      printState.enabled = false;
      studio.controls.surfaceStyle.value = studio.geometricSurface;
    }
    for (const button of examples) {
      button.setAttribute("aria-pressed", compatible && +button.dataset.n === circle.n &&
        circle.winding === 3 && circle.level === 1);
    }
    element("fdmSettings").hidden = !compatible;
    const label = element("fdmUnavailable");
    if (!compatible) {
      label.textContent = "Select a critical circle in Model lab or load a model above.";
      return;
    }
    if (!edge.validity.valid || !gap.validity.valid) {
      label.textContent = "Use 29–60 mm edges and a " + gap.min + "–" + gap.max + " mm gap.";
      return;
    }
    label.textContent = "Searching phases and bed directions…";
    const id = revision;
    timer = setTimeout(() => build(id), 90);
  }

  async function save(format) {
    if (!unit || unit.busy) return;
    const id = revision, trial = format === "trial", { plan, cfg, parts } = unit;
    unit.busy = true;
    refreshButtons();
    try {
      const { meshes, placements, size } = trial
        ? (plan.state ? Planner.trial(unit) : window.KaleidocycleFdmTrials.prepare(printState.builder, cfg, parts, plan))
        : { meshes: unit.meshes, placements: Fdm.placements(plan), size: plan.size };
      if (Math.max(...size.slice(0, 2)) > bed.valueAsNumber) throw new Error("Exceeds bed size.");
      const design = cfg.compact ? "ribbon" : "support-free";
      const title = "K" + circle.n + "_m" + circle.winding + "_j" + circle.level + "_FDM_" + design +
        (trial ? "_joints" : "_ring") + "_E" + cfg.edge_length + "_gap" + cfg.clearance.toFixed(2);
      const half = bed.valueAsNumber / 2, ext = trial ? "3mf" : format;
      const bytes = ext === "3mf"
        ? await Print.placed3MF({ title, meshes, placements, centre: [half, half] })
        : Print.stl(placements.map(({ key, matrix }) => ({ ...meshes[key], matrix })), title);
      if (revision !== id || half !== bed.valueAsNumber / 2) return;
      studio.download(new Blob([bytes], { type: "model/" + ext }), title + "." + ext);
      notice(printTip(cfg.compact));
    } catch (error) {
      if (id === revision) notice(error.message, true);
    } finally {
      if (id === revision) { unit.busy = false; refreshButtons(); }
    }
  }

  // Keep the nearest corner visible. The diagram can still be opened manually.
  let restoreChart = false;
  function syncDock() {
    if (active && !element("printPanel").hidden) {
      if (studio.configurationOverlay.visible) {
        restoreChart = true;
        studio.configurationOverlay.show(false);
      }
    } else if (restoreChart) {
      if (studio.viewportAnalysis.hidden && window.matchMedia("(min-width: 1181px)").matches) {
        studio.configurationOverlay.show(true);
      }
      restoreChart = false;
    }
  }

  element("printProcess").addEventListener("change", event => {
    active = event.target.value === "fdm";
    element("fdmPanel").hidden = !active;
    element("standardPrint").hidden = active;
    syncDock();
    studio.invalidatePrintContacts();
    clearTimeout(printState.timer);
    printState.timer = null;
    if (active) sync(true);
    else dispose();
    studio.setPrintEnabled(!active || !!circle);
  });
  for (const button of examples) button.addEventListener("click", () => {
    const n = Number(button.dataset.n);
    if (studio.generateCritical(n, 3, 1, 0)) {
      studio.showInModelLab(n, 3, 1, 0);
      if (!printState.enabled) studio.setPrintEnabled(true);
    }
  });
  function recalculate() { sync(true); studio.rebuildGeometry(); }
  element("fdmDesign").addEventListener("change", () => {
    dimensions.set(compact, { edge: edge.value, gap: gap.value, bed: bed.value, flat: Pose.isCompatible(circle) });
    compact = element("fdmRibbon").checked;
    showDesign();
    recalculate();
  });
  for (const input of [edge, gap]) input.addEventListener("input", recalculate);
  bed.addEventListener("input", () => { if (unit) refreshButtons(); });
  element("fdmPlan").addEventListener("click", recalculate);
  element("fdmDefaults").addEventListener("click", () => { setDimensions(); recalculate(); });
  element("fdmPreview").addEventListener("click", () => {
    studio.setRunning(false);
    studio.optimizer.reset();
    studio.pendingPhase = unit.plan.phase;
    studio.setPrintEnabled(true);
    requestAnimationFrame(() => {
      if (studio.onPrintBed()) studio.resetCamera();
      studio.writeHash();
    });
  });
  for (const [id, format] of Object.entries(formats)) element(id).addEventListener("click", () => save(format));
  showDesign();
  studio.fdm = { group, sync, syncDock, update, bedView, get compatible() { return !!circle && !unavailable; },
    get active() { return active; }, get ready() { return !!unit?.plan; } };
})(window.KaleidocycleStudio);

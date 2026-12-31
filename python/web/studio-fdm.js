/* Print-in-place FDM assemblies. Freeze the chosen hinge types and build orientation
 * for playback so the parts cannot change shape between frames. */
(function initialiseFdmPanel(studio) {
  "use strict";
  if (!studio?.Print) return;
  const { element, Print, THREE, Mathematics, printState, printNumber, bindPrintNumber } = studio;
  const Fdm = window.KaleidocycleFdm, Pose = window.KaleidocycleFdmPose;
  const Adaptive = window.KaleidocycleAdaptive, Planner = window.KaleidocycleFdmPlanner;
  const group = new THREE.Group();
  group.visible = false;
  studio.modelGroup.add(group);
  const material = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0.03 });
  const ornamentMaterial = new THREE.MeshStandardMaterial({ color: 0xda7518, roughness: 0.48, metalness: 0.28 });
  const autoPhase = element("fdmAutoPhase");
  const { width: span, defaultClearance } = window.KaleidocycleCompact;
  const ringGap = window.KaleidocycleCompact.ringGap.toFixed(2) + " mm";
  const width = element("fdmWidth"), fit = element("fdmFit");
  width.min = span.min;
  width.max = span.max;
  const widthTip = `Full ribbon width along the hinge (${span.min}–${span.max} mm). ` +
    "Lengthen it to reduce rocking, or shorten it if links touch. Check wide, tightly twisted ribbons " +
    "for thin walls in the slicer. Flat builds trim 0.3 mm at the bed.";
  element("fdmWidthRow").dataset.fit = widthTip;
  width.setAttribute("aria-description", widthTip);

  // These are reproducible library recipes, not a list of allowed models.
  // Bed dimensions (mm) and PLA mass (g) are from the P2S slices.
  const libraryDimensions = { edge: 34, width: 16.8, gap: 0.40 };
  const wide = { width: 20, gap: 0.35 };
  const presets = [
    { n: 6, size: "76 × 76 × 17", grams: 17, walls: 3 },
    { n: 7, size: "78 × 78 × 35", grams: 23, walls: 3, spacing: 0.30, narrow: false,
      variants: [{ designs: ["ribbon"], ...wide, trialFirstLayer: 0.10 }] },
    { n: 8, size: "94 × 94 × 44", grams: 26, arachne: true, spacing: 0.30, narrow: false,
      variants: [{ designs: ["ribbon"], ...wide, arachne: false, outer: 0.42 }] },
    { n: 9, size: "106 × 106 × 30", grams: 26, outer: 0.42,
      variants: [
        { designs: ["ring", "diamond"], ...wide, threshold: 22 },
        { designs: ["frame"], ...wide, outer: 0.45, narrow: false },
        { designs: ["ring"], threshold: 22 },
        { designs: ["diamond", "frame"] },
      ] },
    { n: 10, size: "114 × 114 × 49", grams: 34, outer: 0.45, spacing: 0.30,
      variants: [{ designs: ["ring"] }] },
    { n: 12, size: "140 × 140 × 33", grams: 34, arachne: true,
      variants: [
        { designs: ["ribbon"], width: 20, spacing: 0.20, outer: 0.40, arachne: false, narrow: false },
        { designs: ["ring"], ...wide, outer: 0.42, threshold: 22, arachne: false },
        { designs: ["frame"], ...wide, spacing: 0.20, outer: 0.40, arachne: false, narrow: false },
        { designs: ["diamond"], ...wide, spacing: 0.20, outer: 0.48, arachne: false },
        { designs: ["ring"], edge: 60, width: 60, outer: 0.42, threshold: 35,
          spacing: 0.20, arachne: false, trialOnly: true },
        { designs: ["ring"], outer: 0.40, threshold: 22 },
        { designs: ["diamond", "frame"], spacing: 0.20, outer: 0.40, arachne: false, narrow: false },
      ] },
    { n: 20, m: 4, size: "211 × 211 × 32", grams: 58, arachne: true, spacing: 0.30, narrow: false,
      variants: [{ designs: ["ring"], outer: 0.42 }] },
    { n: 20, m: 5, j: 2, size: "128 × 128 × 42", grams: 64, tree: true, walls: 3, narrow: false },
    { n: 24, m: 6, edge: 29, size: "230 × 236 × 24", grams: 59, outer: 0.50, spacing: 0.20, narrow: false },
  ].map(data => {
    const preset = { m: 3, j: 1, ...libraryDimensions, ...data };
    return { ...preset, key: `print-k${preset.n}-m${preset.m}-j${preset.j}` };
  });
  // The mirror of K9 has a separate ring recipe but no Ribbon library entry.
  const slicerRecipes = [...presets, { n: 9, m: 6, j: 1, ...libraryDimensions,
    variants: [{ designs: ["ring"], outer: 0.45, spacing: 0.30 }], ringOnly: true }];
  const edge = element("fdmEdge"), gap = element("fdmGap"), bed = element("fdmBed");
  const dimensions = new Map();
  const selectedDesign = () => element("fdmDesign").querySelector(":checked").value;
  let compact = selectedDesign() !== "support-free";
  const formats = { fdm3mf: "3mf", fdmStl: "stl", fdmTrial: "trial" };
  const { samples } = Planner;
  let active = element("printProcess").querySelector(":checked").value === "fdm";
  let model, configuration, sourceCircle, circle, unit, revision = 0, timer, unavailable = false;
  // A scene may restore the camera before its asynchronous bed mesh exists.
  // Only that build should skip automatic framing.
  let keepCameraRevision = -1;

  function printTip() {
    return "Keep the export orientation. " + element("fdmSupportHint").textContent + ".";
  }

  function setDimensions(saved) {
    const flat = Pose.isCompatible(circle);
    const defaultEdge = compact ? 34 : flat ? Fdm.defaults.edge_length : 56;
    edge.value = saved && (compact || saved.flat === flat) ? saved.edge : defaultEdge;
    width.value = saved?.width ?? span.default;
    gap.value = (saved?.gap ?? (compact ? defaultClearance : Fdm.defaults.clearance)).toFixed(2);
    updateClearanceTip();
    bed.value = saved?.bed ?? 256;
    updatePrinter();
  }

  function updateClearanceTip() {
    const value = printNumber(gap), step = Number(gap.step);
    const loose = value > Number(gap.min)
      ? "Wobbly or slipping out? Try " + (value - step).toFixed(2) + " mm."
      : "At minimum clearance. If loose, check extrusion and dimensions.";
    const tight = value < Number(gap.max)
      ? "If it still binds or fuses after cleaning, try " + (value + step).toFixed(2) + " mm."
      : "At maximum clearance. Check first-layer spread if stiff.";
    const ring = selectedDesign() === "ring" ? " The loose ring has a separate " + ringGap + " radial gap." : "";
    const text = Number.isFinite(value) ? loose + " " + tight + ring + " Print Test joints first."
      : "Use " + gap.min + "–" + gap.max + " mm in " + gap.step + " mm steps.";
    gap.parentElement.dataset.fit = text;
    gap.setAttribute("aria-description", text);
  }

  function updatePrinter() {
    const printer = element("fdmPrinter");
    const p2s = printNumber(bed) === 256;
    printer.textContent = p2s ? "P2S · PLA Basic" : "Custom bed · PLA";
    printer.title = (p2s ? "Bambu Lab P2S · 256 mm bed" : "Custom bed size") +
      " · 0.4 mm nozzle · 0.20 mm layers. Geometry only. Select your printer in the slicer and test the joints.";
  }

  function showSlicerAdvice() {
    const hint = element("fdmAdvice"), summary = element("fdmSupportHint");
    const design = selectedDesign();
    const length = printNumber(edge), hinge = printNumber(width), clearance = printNumber(gap);
    const recipe = compact && circle && slicerRecipes.find(p => p.n === circle.n &&
      p.m === circle.winding && p.j === circle.level && (!p.ringOnly || design === "ring"));
    const variant = recipe?.variants?.find(v => v.designs.includes(design) &&
      (v.edge === undefined || v.edge === length) &&
      (v.width === undefined || v.width === hinge) &&
      (v.gap === undefined || v.gap === clearance));
    // The wall settings in a Ribbon example may be unsuitable for thin
    // webs and separate rings. Only carry its support style across.
    const preset = variant ? { ...recipe, ...variant } : design === "ribbon" ? recipe : { tree: recipe?.tree };
    summary.textContent = compact ? (preset?.tree ? "Tree" : "Snug") + " supports · build plate only"
      : "Disable supports and brims";
    summary.title = "Show slicer settings. " + printTip();
    element("fdmProfile").title = "PLA · 0.4 mm nozzle · 0.20 mm layers. " + printTip();
    if (!compact) {
      hint.textContent = "Keep the parts together at 100% in the exported orientation. Check bed contact and joint gaps in the slicer.";
      return;
    }
    const support = preset?.tree
      ? "Tree (auto), Default style, 30°. Set XY gap to 0.60 mm and first-layer gap to 0.55 mm"
      : `Normal (auto), Snug, ${preset?.threshold ?? 30}°. Set XY and first-layer gaps to 0.55 mm`;
    const spacing = (preset?.spacing ?? 0.25).toFixed(2);
    const extra = (preset?.walls ? "Use three wall loops. " : "") +
      (preset?.arachne ? "Use Arachne. " : preset?.outer ? "Use Classic. " : "") +
      (preset?.narrow === false ? "Disable Detect narrow internal solid infill. " : "") +
      (preset?.outer ? "Set outer wall line width to " + preset.outer.toFixed(2) + " mm. " : "");
    // Each Ribbon example was also sliced at the wider dimensions.
    const wideRibbon = design === "ribbon" && hinge === wide.width && clearance === wide.gap;
    const reference = preset && (design === "ribbon" || variant) &&
      length === preset.edge && printNumber(bed) === 256 &&
      (wideRibbon || (hinge === preset.width && clearance === preset.gap));
    const firstLayer = reference && preset.trialFirstLayer
      ? "For Test joints only, set the initial layer height to " + preset.trialFirstLayer.toFixed(2) + " mm. "
      : "";
    const intro = !reference ? "Starting point only. Check this combination in your slicer. "
      : preset.trialOnly ? "Sliced for the joint sample only. " : "Bambu Studio · ";
    const finish = design === "ring"
      ? "Gold marks loose rings in the preview. Support can enter the " + ringGap +
        " gaps. Check the first layer of every ring and both slots on the sample and the complete assembly."
      : design === "diamond" || design === "frame" ? "Remove support from each opening before turning the links." : "";
    hint.textContent = intro + support + ", both Z gaps to " +
      "0.20 mm and top interface spacing to " + spacing + " mm. Disable independent support layer height. " +
      extra + firstLayer + "Keep the assembly at 100%. Clear the support under each sleeve from the sides. " +
      "Keep support out of the moving gaps. " + finish;
  }

  function showDesign() {
    element("fdmWidthRow").hidden = width.disabled = !compact;
    gap.min = compact ? "0.30" : "0.25";
    setDimensions(dimensions.get(compact));
    showSlicerAdvice();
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
    fit.textContent = "";
    element("fdmChecks").textContent = "";
    element("fdmChecks").title = "";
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
      unit.rings?.[i].setMatrixAt(0, matrix);
    });
    for (const mesh of group.children) {
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  // Bed coordinates (x, y, z) become (x, z, -y) in Three.js.
  // This is display-only. Never rotate the simulation or its saved start pose.
  function bedView(points, binormals) {
    if (!unit?.plan || studio.running || element("printPanel").hidden || !printState.enabled) return null;
    const { plan, cfg } = unit;
    if (circle) {
      const phase = circle.phaseOf(studio.model);
      if (phase === null || Math.abs(Math.sin(Math.PI * (phase - plan.phase))) > 1e-7) return null;
    }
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

  function bedLimits() {
    const side = printNumber(bed);
    return [side, side === 256 ? 256 : Infinity];
  }

  function refreshButtons() {
    const state = studio.showPlateFit(fit, unit?.plan?.size, ...bedLimits());
    const ready = unit?.checked && !unit.busy;
    element("fdm3mf").disabled = element("fdmStl").disabled = state !== "fits" || !ready;
    element("fdmTrial").disabled = state === "invalid" || !ready;
  }

  function showPlan() {
    const { plan } = unit;
    element("fdmModel").textContent = circle ? `K${model.n} · Γ(${circle.winding}, ${circle.level})`
      : "K" + model.n + " · Current pose";
    element("fdmTrial").title = plan.state
      ? "Three consecutive links with two working hinges in the same print orientation." +
        (unit.cfg.design === "ring" ? " Check all three rings after support removal. The full assembly can sit at a different height." : "")
      : "Two short samples cut from this ring. Check that each hinge turns freely and stays captive.";
    element("fdmSize").textContent = plan.size.map(v => v.toFixed(1)).join(" × ") + " mm";
    const phaseLabel = element("fdmPhase");
    phaseLabel.hidden = !circle;
    phaseLabel.textContent = circle ? "Phase " + Number(plan.phase.toFixed(5)) + " turns" : "";
    element("fdmPreview").title = circle
      ? "Pause at the print phase and align the model with the bed. Export uses this orientation."
      : "Align the current pose with the print bed without changing its shape.";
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
    element("fdmChecks").title = "All pairs of links checked through the sampled cycle.";
    notice("");
  }

  function previewMesh(arrays, finish, count) {
    const mesh = new THREE.InstancedMesh(studio.geometryFromMesh(arrays), finish, count);
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.frustumCulled = false;
    group.add(mesh);
    return mesh;
  }

  async function build(id) {
    try {
      const base = Fdm.config(printNumber(edge), printNumber(gap));
      const cfg = compact ? { ...base, compact: true, design: selectedDesign(), ribbon_width: printNumber(width) } : base;
      const builder = await studio.loadPrintEngine();
      if (id !== revision) return;
      const phase = circle?.phaseOf(model);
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
        const progress = async (attempt, done, count) => {
          if (id !== revision) throw new Error("Cancelled");
          element("fdmUnavailable").textContent = "Orientation " + attempt + (done
            ? " · Checking motion " + done + " / " + count : " · Fitting hinges…");
          await new Promise(resolve => setTimeout(resolve, 0));
          if (id !== revision) throw new Error("Cancelled");
        };
        const solution = circle
          ? await Planner.plan(builder, circle, phase, cfg, progress)
          : await Planner.planPose(builder, model, cfg, progress);
        if (id !== revision) {
          solution.parts.forEach(part => part.delete());
          return;
        }
        unit = { ...solution, instances };
        element("fdmChecks").textContent = unit.gap.toFixed(2) + " mm min. gap · " +
          (circle ? unit.checkedPoses + " poses" : "Current pose only");
        element("fdmChecks").title = circle ? "All pairs of links checked through the sampled cycle."
          : "Only this pose was checked. Clearance during motion is unknown.";
      }
      if (cfg.design === "ring") {
        // Separate colours in the preview only. The slicer receives one
        // build item containing the original closed, disjoint shells.
        unit.rings = unit.parts.map((part, i) => {
          const pieces = part.decompose();
          try {
            const [body, loop] = pieces.sort((a, b) => b.volume() - a.volume());
            instances[i] = previewMesh(Print.meshArrays(body), material, 1);
            return previewMesh(Print.meshArrays(loop), ornamentMaterial, 1);
          } finally { pieces.forEach(p => p.delete()); }
        });
        element("fdmChecks").textContent += " · axial slide";
        element("fdmChecks").title += " Each ring has " + ringGap +
          " nominal radial clearance. Checks include full travel along the rail, without tilt or sideways play.";
      } else {
        for (const [key, arrays] of Object.entries(unit.meshes)) {
          instances[key] = previewMesh(arrays, material, unit.plan.state ? 1 : model.n / 2);
        }
      }
      const risk = unit.ringSupport ? Math.max(...unit.ringSupport) : 0;
      element("fdmUnavailable").textContent = risk === 2
        ? "Ring underside blocked. Try another pose or check supports in the slicer."
        : risk === 1 ? "Limited support access. Check under the rings in the slicer." : "";
      showPlan();
      studio.rebuildGeometry();
      if (id !== keepCameraRevision && studio.onPrintBed()) studio.resetCamera();
      if (!unit.checked) await checkMotion(id);
      if (id === revision && !cfg.compact && unit.plan.state &&
          Adaptive.engagement(unit.plan.state.candidate, cfg.clearance) < 0.2) {
        notice("Shallow pin engagement. Test the joints before printing a ring.");
      }
    } catch (error) {
      if (id !== revision) return;
      dispose();
      refreshButtons();
      unavailable = true;
      element("fdmUnavailable").textContent = error.message;
      studio.setPrintEnabled(false);
    }
  }

  function sync(force = false) {
    const next = studio.model, source = studio.exactCircleForPose();
    if (!next || (!force && next === model && next.configuration === configuration && source === sourceCircle)) return;
    const onCircle = source && source.phaseOf(next) !== null;
    const optimise = onCircle && autoPhase.checked ? source : null;
    const reuse = !force && next === model && optimise && optimise === circle;
    configuration = next.configuration;
    sourceCircle = source;
    if (reuse) return; // Playback on a verified circle keeps the same print plan.

    const changed = next !== model;
    model = next;
    dispose();
    if (!compact && Pose.isCompatible(optimise) !== Pose.isCompatible(circle)) {
      edge.value = Pose.isCompatible(optimise) ? Fdm.defaults.edge_length : 56;
    }
    if ((changed || unavailable) && !element("printPanel").hidden) {
      printState.enabled = true;
      studio.controls.surfaceStyle.value = "print";
    }
    unavailable = false;
    circle = optimise;
    showSlicerAdvice();
    element("fdmSettings").hidden = false;
    element("fdmPhaseOption").hidden = !onCircle;
    const label = element("fdmUnavailable");
    refreshButtons();
    if (compact && !Number.isFinite(printNumber(width))) {
      label.textContent = `Use a hinge length of ${width.min}–${width.max} mm in 0.1 mm steps.`;
      return;
    }
    if (!Number.isFinite(printNumber(edge)) || !Number.isFinite(printNumber(gap))) {
      label.textContent = "Use 29–60 mm edges and a " + gap.min + "–" + gap.max + " mm clearance.";
      return;
    }
    // During edits and playback invalidate the old export immediately,
    // then wait for the current configuration to settle before meshing.
    label.textContent = circle ? "Searching phases and bed directions…"
      : studio.running ? "Pause to check this pose." : "Checking the current pose…";
    const id = revision;
    timer = setTimeout(() => build(id), circle ? 90 : 230);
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
      const state = Print.plateFit(size, ...bedLimits());
      if (state === "tall") throw new Error("Exceeds P2S build height.");
      if (state !== "fits") throw new Error("Check bed size. This model needs " +
        Math.ceil(Math.max(...size.slice(0, 2))) + " mm across.");
      const design = { diamond: "diamonds", frame: "open-frame", ring: "captive-ring" }[cfg.design]
        ?? (cfg.compact ? "ribbon" : "support-free");
      const source = circle ? "K" + circle.n + "_m" + circle.winding + "_j" + circle.level
        : ("K" + model.n + "_" + studio.currentFileName.replace(/[^\w.-]+/g, "_") + "_pose");
      const title = source + "_FDM_" + design +
        (trial ? "_joints" : cfg.design === "ring" ? "_assembly" : "_ring") + "_E" + cfg.edge_length +
        (cfg.compact ? "_H" + cfg.ribbon_width : "") + "_gap" + cfg.clearance.toFixed(2);
      const half = printNumber(bed) / 2, ext = trial ? "3mf" : format;
      const bytes = ext === "3mf"
        ? await Print.placed3MF({ title, meshes, placements, centre: [half, half] })
        : Print.stl(placements.map(({ key, matrix }) => ({ ...meshes[key], matrix })), title);
      if (revision !== id || half !== printNumber(bed) / 2) return;
      studio.download(new Blob([bytes], { type: "model/" + ext }), title + "." + ext);
      notice(printTip());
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

  function select(enabled) {
    if (enabled === active) return;
    active = enabled;
    element("fdmPanel").hidden = !active;
    element("standardPrint").hidden = active;
    syncDock();
    if (!active) {
      dispose();
      model = configuration = sourceCircle = circle = undefined;
      unavailable = false;
    }
  }

  function matchingPreset() {
    if (selectedDesign() !== "ribbon" || !circle || printNumber(bed) !== 256) return null;
    return presets.find(p => p.n === circle.n && p.m === circle.winding &&
      p.j === circle.level && p.edge === printNumber(edge) && p.width === printNumber(width) &&
      p.gap === printNumber(gap));
  }

  // Loading a recipe is an explicit library action. Opening 3D print,
  // changing a design or replanning never replaces the Studio model.
  function loadPreset(preset) {
    const { n, m, j } = preset;
    if (!studio.generateCritical(n, m, j, 0)) return false;
    studio.showInModelLab(n, m, j, 0);
    element("printProcess").querySelector('[value="fdm"]').click();
    element("fdmRibbon").click();
    autoPhase.checked = true;
    setDimensions(preset);
    recalculate();
    studio.setPrintEnabled(true);
    return true;
  }

  function recalculate() { sync(true); studio.rebuildGeometry(); }
  element("fdmDesign").addEventListener("change", () => {
    const supported = selectedDesign() !== "support-free";
    if (supported !== compact) {
      dimensions.set(compact, { edge: printNumber(edge), width: printNumber(width), gap: printNumber(gap),
        bed: printNumber(bed), flat: Pose.isCompatible(circle) });
      compact = supported;
      showDesign();
    } else updateClearanceTip();
    recalculate();
    if (!printState.enabled) studio.setPrintEnabled(true);
  });
  autoPhase.addEventListener("change", recalculate);
  bindPrintNumber(edge, recalculate);
  bindPrintNumber(width, recalculate);
  bindPrintNumber(gap, () => { updateClearanceTip(); recalculate(); });
  bindPrintNumber(bed, () => { updatePrinter(); showSlicerAdvice(); refreshButtons(); });
  element("fdmPlan").addEventListener("click", recalculate);
  element("fdmDefaults").addEventListener("click", () => { setDimensions(); recalculate(); });
  element("fdmPreview").addEventListener("click", () => {
    studio.setRunning(false);
    studio.optimizer.reset();
    if (circle) studio.pendingPhase = unit.plan.phase;
    studio.setPrintEnabled(true);
    requestAnimationFrame(() => {
      if (studio.onPrintBed()) studio.resetCamera();
      studio.writeHash();
    });
  });
  for (const [id, format] of Object.entries(formats)) element(id).addEventListener("click", () => save(format));
  showDesign();
  studio.fdm = { group, select, sync, syncDock, update, bedView, presets, loadPreset,
    keepCameraForBuild() { keepCameraRevision = revision; },
    get presetKey() { return active && !element("printPanel").hidden ? matchingPreset()?.key : null; },
    get compatible() { return !!model && !unavailable; },
    get active() { return active; }, get ready() { return !!unit?.plan; } };
})(window.KaleidocycleStudio);

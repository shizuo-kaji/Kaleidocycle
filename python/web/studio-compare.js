/* A comparison reference is independent of the flow clock and undo history. */
(function initialiseComparison(studio) {
  "use strict";
  if (!studio) return;
  const { element, scene, camera, renderer, THREE, Mathematics, requestRender } = studio;
  const output = element("compareReadout"), pin = element("pinPose"), split = element("splitPose");
  const clearButton = element("clearPose"), canvas = element("referenceView");
  const reference = new THREE.Scene();
  for (const light of scene.children.filter(child => child.isLight)) {
    const copy = light.clone();
    copy.castShadow = false;
    reference.add(copy);
  }
  const geometry = new THREE.Group();
  reference.add(geometry);
  const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({
    color: 0xfff9d7, depthTest: false, depthWrite: false, transparent: true, opacity: .86,
    dashSize: .07, gapSize: .05,
  }));
  line.visible = false;
  line.renderOrder = 10;
  scene.add(line);
  let a = null, splitRequested = false, previous = null;
  // A mirror preserves vertex labels even if A is first pinned *after*
  // mirroring. History restores the corresponding source array by identity.
  const mirrorLabels = new WeakMap();
  const labels = hinges => mirrorLabels.get(hinges) ?? hinges;
  let priorSource = null;
  const point = values => new THREE.Vector3(...values);
  const delta = x => !Number.isFinite(x) ? "—" : Math.abs(x) < 5e-7 ? "0" :
    (x > 0 ? "+" : "−") + Math.abs(x).toPrecision(4);

  function buildReference() {
    for (const child of geometry.children) {
      child.geometry.dispose();
      child.material.dispose();
    }
    geometry.clear();
    if (!a) return;
    // Copy just the surface at the instant of pinning. Its neighbours may
    // subsequently be disposed of as the live geometry is rebuilt.
    const mesh = new THREE.Mesh(a.surface.clone(), a.material.clone());
    geometry.add(mesh);
    const base = new THREE.BufferGeometry().setFromPoints(a.points.map(point));
    geometry.add(new THREE.Line(base, new THREE.LineBasicMaterial({ color: 0xf6ffe9 })));
  }

  function setSplit(active) {
    splitRequested = active;
    const visible = active && a && !document.body.classList.contains("compact-panel");
    split.setAttribute("aria-pressed", String(!!visible));
    canvas.hidden = !visible;
    previous = null;
    requestRender();
  }

  function setReference(next) {
    a = next;
    buildReference();
    clearButton.hidden = split.hidden = output.hidden = !a;
    pin.textContent = a ? "Repin A" : "Pin A";
    studio.comparison = null;
    line.visible = false;
    setSplit(!!a && splitRequested);
    updateComparison();
    studio.drawAnalysis();
  }

  function pinPose() {
    if (!studio.model || studio.printState.enabled) return;
    const surface = studio.modelGroup.children.find(child => child.isMesh);
    if (!surface) return;
    const { model, lastDiagnostics: diagnostics } = studio;
    setReference({
      n: model.n, torsion: model.torsionAngle, diagnostics,
      source: studio.sourceHinges,
      points: studio.lastDisplay.points.map(p => p.slice()), curvatures: model.curvatures.slice(),
      surface: surface.geometry.clone(), material: surface.material.clone(),
    });
    if (studio.selectedVertex < 0) studio.selectVertex(0);
  }

  function updateComparison() {
    const { model, lastDisplay: display, lastDiagnostics: diagnostics } = studio;
    if (!model || previous === display) return;
    previous = display;
    const printing = studio.printState.enabled;
    pin.disabled = !!printing;
    pin.title = printing ? "Choose a geometric view to pin a pose" :
      "Compare against the current pose without resetting the start or time";
    if (!a) return;
    const paired = a.n === model.n && labels(a.source) === labels(studio.sourceHinges);
    const old = studio.comparison;
    studio.comparison = paired ? a : null;
    if (studio.comparison !== old) studio.drawAnalysis();
    const vector = new THREE.Matrix3();
    if (paired) vector.set(...Mathematics.bestRotation(a.points.slice(0,-1), display.points.slice(0,-1)));
    geometry.quaternion.setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(vector));
    line.visible = canvas.hidden && paired && !printing;
    if (line.visible) {
      const aligned = a.points.map(p => point(p).applyMatrix3(vector));
      line.geometry.dispose();
      line.geometry = new THREE.BufferGeometry().setFromPoints(aligned);
      line.computeLineDistances();
    }
    const i = studio.selectedVertex;
    const entries = [canvas.hidden ? "A · K" + a.n : "A left · current right"];
    if (!paired) entries.push("No vertex match");
    else if (i >= 0) entries.push("Δκ[" + i + "] " + delta(model.curvatures[i] - a.curvatures[i]));
    else entries.push("‖Δκ‖ " + delta(Math.hypot(...model.curvatures.map((x,j) => x - a.curvatures[j]))).replace("+",""));
    entries.push("Δμ " + delta(model.torsionAngle - a.torsion),
      "ΔE₁ " + delta(diagnostics.hamiltonian1 - a.diagnostics.hamiltonian1),
      "ΔSL " + delta(diagnostics.linking - a.diagnostics.linking));
    output.replaceChildren(...entries.map(text => {
      const span = document.createElement("span");
      span.textContent = text;
      return span;
    }));
    requestRender();
  }

  // Two passes through the same renderer keep one camera and WebGL context.
  // Copy the first result before Three.js clears the buffer for the live ring.
  function renderReference() {
    if (!a || canvas.hidden) return;
    const { width, height } = renderer.domElement;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    renderer.render(reference, camera);
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, width, height);
    context.drawImage(renderer.domElement, 0, 0);
  }

  pin.addEventListener("click", pinPose);
  clearButton.addEventListener("click", () => setReference(null));
  split.addEventListener("click", () => setSplit(!splitRequested));
  new ResizeObserver(() => { if (a) setSplit(splitRequested); }).observe(studio.viewport);
  document.addEventListener("studio-vertex", () => { previous = null; });
  function trackSource(event) {
    if (event.detail === "Mirror" && priorSource) {
      mirrorLabels.set(studio.sourceHinges, labels(priorSource));
    }
    priorSource = studio.sourceHinges;
    previous = null;
  }
  document.addEventListener("studio-loaded", trackSource);
  document.addEventListener("studio-restored", trackSource);
  Object.assign(studio, { renderReference, updateComparison,
    compare: { clear: () => setReference(null),
      setPaper(enabled) { line.material.color.setHex(enabled ? 0x133629 : 0xfff9d7); },
      saveLocal: () => ({ a, splitRequested }),
      restoreLocal(saved) { splitRequested = saved.splitRequested; setReference(saved.a); } },
  });
})(window.KaleidocycleStudio);

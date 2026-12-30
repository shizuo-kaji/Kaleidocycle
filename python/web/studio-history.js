/* Reversible model edits. A gesture or a run has one checkpoint, irrespective
 * of the number of frames computed. The same snapshots can be saved in scenes
 * or sampled along a trajectory without generating any undo entries. */
(function initialiseHistory(studio) {
  "use strict";
  if (!studio) return;
  const { controls, element, Families, Mathematics, optimizer, toast } = studio;
  const undoButton = element("undoPose"), redoButton = element("redoPose");
  const undoStack = [], redoStack = [], limit = 48;
  let transaction = null, restoring = false;

  function copyPose(state) {
    return { curvatures: state.curvatures.slice(), torsionAngle: state.torsionAngle,
      initialFrame: state.initialFrame.slice() };
  }

  // The initial hinges and provenance are immutable for a loaded model. Share
  // them between trace samples; serialisation still gives a self-contained file.
  function capture() {
    const { model, currentCircle: circle, cameraState: camera } = studio;
    if (!model) return null;
    return {
      source: {
        name: model.name, n: model.n, sign: model.sign, hinges: studio.sourceHinges,
        metadata: studio.modelMetadata, fileName: studio.currentFileName,
        label: element("selectedExample").textContent,
        sampleKey: studio.currentSampleKey, sampleMirror: studio.currentSampleMirror,
        samplePhase: studio.samplePhase, generated: studio.generatedSource,
        alternateComment: studio.alternateMirrorComment,
        circle: circle && { n: circle.n, m: circle.winding, j: circle.level },
      },
      state: model.snapshot(), initialState: copyPose(model.initialState),
      poseEdit: studio.poseEdit, initialPoseEdit: studio.initialPoseEdit,
      previousStart: studio.previousStart, startLabel: element("startSource").textContent,
      comment: model.comment, phase: studio.currentPhase,
      flowTime: model.flowTime, flowTimes: { ...model.flowTimes }, flow: studio.selectedFlow(),
      projectionCounter: studio.projectionCounter,
      halfWidth: Number(controls.ribbonWidth.value), selectedVertex: studio.selectedVertex ?? -1,
      displayRotation: studio.displayRotation?.(),
      camera: { yaw: camera.yaw, pitch: camera.pitch, distance: camera.distance, aspect: studio.camera.aspect,
        target: camera.target.toArray() },
    };
  }

  const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  const edit = (value) => ["", "edited", "optimized"].includes(value);
  const object = (o) => o !== null && typeof o === "object" && !Array.isArray(o);
  function rotation(r) {
    if (!vector(r, 9)) return false;
    const mat = new studio.THREE.Matrix3().set(...r);
    if (Math.abs(mat.determinant() - 1) > 1e-6) return false;
    return mat.clone().transpose().multiply(mat).elements.every((x, i) =>
      Math.abs(x - (i % 4 === 0 ? 1 : 0)) < 1e-6);
  }

  // Validate external scene files before stopping playback or replacing a model.
  // Reuse the model's own loader for the source topology and orientation.
  function validate(snapshot) {
    const { source, camera, previousStart, displayRotation } = snapshot ?? {};
    const n = source?.n;
    const pose = state => vector(state?.curvatures, n) && rotation(state.initialFrame) &&
      Number.isFinite(state.torsionAngle) && state.torsionAngle > 0 && state.torsionAngle < Math.PI;
    const order = j => Number.isInteger(j) && j !== 0 && Math.abs(j) <= n &&
      (j > 0 || source.sign === -1);
    const clock = s => Number.isFinite(s.flowTime) && object(s.flowTimes) &&
      Object.entries(s.flowTimes).every(([k, t]) => String(Number(k)) === k && order(Number(k)) && Number.isFinite(t));
    if (!object(source) || !Number.isInteger(n) || n < 3 || ![1, -1].includes(source.sign) ||
        !object(source.metadata) || typeof source.sampleMirror !== "boolean" ||
        ![source.name, source.fileName, source.sampleKey, source.label, source.alternateComment,
          snapshot.comment, snapshot.startLabel].every(x => typeof x === "string") ||
        ![source.samplePhase, snapshot.phase].every(t => Number.isFinite(t) && t >= 0 && t <= 1) ||
        !Number.isFinite(snapshot.halfWidth) || snapshot.halfWidth < 0 ||
        !pose(snapshot.state) || !pose(snapshot.initialState) || !edit(snapshot.poseEdit) ||
        !edit(snapshot.initialPoseEdit) || !order(snapshot.flow) || !clock(snapshot) ||
        !Number.isInteger(snapshot.projectionCounter) || snapshot.projectionCounter < 0 ||
        snapshot.projectionCounter >= 12 || !Number.isInteger(snapshot.selectedVertex) ||
        snapshot.selectedVertex < -1 || snapshot.selectedVertex >= n ||
        (previousStart != null && (!pose(previousStart.state) || !clock(previousStart) ||
          !edit(previousStart.edit) || typeof previousStart.label !== "string")) ||
        (displayRotation !== undefined && !rotation(displayRotation)) ||
        !vector(camera?.target, 3) || ![camera.yaw, camera.pitch, camera.distance].every(Number.isFinite) ||
        camera.distance <= 0 ||
        (camera.aspect !== undefined && !(Number.isFinite(camera.aspect) && camera.aspect > 0))) {
      throw new Error("The scene does not contain a valid model snapshot.");
    }
    if (new Mathematics.Model(source).sign !== source.sign) {
      throw new Error("The scene and its source disagree on orientation.");
    }
    const { circle, generated, sampleKey } = source;
    if (circle && (circle.n !== n || !Number.isInteger(circle.m) || !Number.isInteger(circle.j) ||
        (-1) ** circle.m !== source.sign)) throw new Error("Invalid critical circle in scene.");
    if (generated != null) {
      const { type, cells, turns, mirror } = generated;
      const critical = type === "critical" && circle && generated.n === n &&
        generated.m === circle.m && generated.j === circle.j;
      const knot = type === "knot" && !circle && 3 * cells === n && Number.isInteger(cells) &&
        Number.isInteger(turns) && turns >= 1 && 2 * turns < cells && Families.gcd(cells, turns) === 1 &&
        typeof mirror === "boolean" && source.sign === (mirror ? (-1) ** n : 1);
      if ((!critical && !knot) || sampleKey) throw new Error("Invalid generator in scene.");
    }
    if (sampleKey && (!Object.hasOwn(studio.samples, sampleKey) || studio.samples[sampleKey].n !== n)) {
      throw new Error("This scene does not match a catalogue example.");
    }
  }

  function restoreState(model, snapshot) {
    model.restore(snapshot.state);
    model.initialState = copyPose(snapshot.initialState);
    model.flowTime = snapshot.flowTime;
    model.flowTimes = { ...snapshot.flowTimes };
  }

  function restore(snapshot) {
    validate(snapshot);
    const { source, camera } = snapshot;
    const c = source.circle;
    const circle = c ? Families.criticalCircle(c.n, c.m, c.j) : null;
    restoring = true;
    try {
      if (!studio.loadData({ ...source, comment: snapshot.comment }, source.fileName, source.sampleKey, {
        resume: snapshot, circle, phase: snapshot.phase, generated: source.generated,
        alternateComment: source.alternateComment, halfWidth: snapshot.halfWidth,
      })) throw new Error("The scene could not be restored.");
      studio.projectionCounter = snapshot.projectionCounter;
      const state = studio.cameraState;
      state.yaw = camera.yaw;
      state.pitch = camera.pitch;
      // ResizeObserver can run after the dock or split view is restored.
      // Express the saved zoom in the renderer's current aspect first.
      state.distance = camera.aspect === undefined ? camera.distance :
        camera.distance * studio.fittedDistance(studio.camera.aspect) / studio.fittedDistance(camera.aspect);
      state.target.fromArray(camera.target);
      studio.updateCamera();
      studio.selectVertex?.(snapshot.selectedVertex);
      if (circle) studio.showInModelLab(c.n, c.m, c.j, snapshot.phase);
      else if (source.generated?.type === "knot") studio.customiseFamily(source.generated);
      document.dispatchEvent(new Event("studio-restored"));
    } finally {
      restoring = false;
    }
  }

  // Only for snapshots captured in this session, from the same loaded source.
  // Keep the model object, active plot, vertex and camera while scrubbing.
  function restoreFrame(snapshot) {
    const { model } = studio;
    if (!model || snapshot?.source?.hinges !== studio.sourceHinges) {
      throw new Error("This frame belongs to another model.");
    }
    studio.setRunning(false);
    optimizer.reset();
    restoring = true;
    try {
      studio.pendingDragTarget = studio.pendingTorsion = studio.pendingPhase = null;
      restoreState(model, snapshot);
      studio.initialPoseEdit = snapshot.initialPoseEdit;
      studio.previousStart = snapshot.previousStart;
      element("startSource").textContent = snapshot.startLabel;
      element("undoStart").hidden = !snapshot.previousStart;
      studio.currentPhase = snapshot.phase;
      controls.flow.value = String(snapshot.flow);
      studio.showEditedPose(snapshot.poseEdit);
      studio.projectionCounter = snapshot.projectionCounter;
      studio.updateFlowControls();
      studio.writeHash();
    } finally {
      restoring = false;
    }
  }

  function refreshButtons() {
    function update(button, action, entry, key) {
      if (!button) return;
      button.disabled = !entry;
      button.title = action + (entry ? " · " + entry.label : "") + " (" + key + ")";
      button.setAttribute("aria-label", button.title);
    }
    update(undoButton, "Undo", transaction || undoStack.at(-1), "⌘/Ctrl+Z");
    update(redoButton, "Redo", redoStack.at(-1), "⌘/Ctrl+Shift+Z");
  }

  const samePose = (a, b) => a.torsionAngle === b.torsionAngle &&
    a.curvatures.every((x, i) => x === b.curvatures[i]) &&
    a.initialFrame.every((x, i) => x === b.initialFrame[i]);

  function changed(before) {
    const { model } = studio;
    return before.source.hinges !== studio.sourceHinges || before.source.sampleKey !== studio.currentSampleKey ||
      before.source.sampleMirror !== studio.currentSampleMirror || before.previousStart !== studio.previousStart ||
      before.poseEdit !== studio.poseEdit || before.initialPoseEdit !== studio.initialPoseEdit ||
      before.flowTime !== model.flowTime || before.comment !== model.comment ||
      !samePose(before.state, model) || !samePose(before.initialState, model.initialState) ||
      Object.keys(before.flowTimes).length !== Object.keys(model.flowTimes).length ||
      Object.entries(before.flowTimes).some(([j, t]) => t !== model.flowTimes[j]);
  }

  function begin(label = "Edit pose", scope = "pose") {
    if (restoring || !studio.model || transaction?.label === label) return;
    commit();
    transaction = { label, scope, snapshot: capture() };
    refreshButtons();
  }

  function commit(label) {
    if (restoring || !transaction || (label && transaction.label !== label)) return;
    if (changed(transaction.snapshot)) {
      if (transaction.scope === "vertex") transaction.endVertex = studio.selectedVertex;
      undoStack.push(transaction);
      if (undoStack.length > limit) undoStack.shift();
      redoStack.length = 0;
    }
    transaction = null;
    refreshButtons();
  }

  function travel(from, to) {
    studio.setRunning(false);
    optimizer.pause();
    studio.finishDrag?.();
    if (studio.pendingTorsion !== null || studio.pendingPhase !== null) {
      studio.stepFrame(0, performance.now());
    }
    commit();
    const entry = from.at(-1);
    if (!entry) return;
    const current = capture();
    try {
      const saved = entry.snapshot;
      const inverse = { label: entry.label, scope: entry.scope, snapshot: current };
      if (entry.scope === "model" || saved.source.hinges !== current.source.hinges) {
        restore(saved);
      } else if (entry.scope === "contact") {
        // Inspecting a close pair also re-frames the camera.
        restore({ ...saved, comment: current.comment, selectedVertex: current.selectedVertex,
          halfWidth: current.halfWidth, flow: current.flow });
      } else {
        // Geometry edits do not own later annotations or view preferences.
        restoreFrame({ ...saved, flow: current.flow });
        if (entry.scope === "vertex" && current.selectedVertex === entry.endVertex) {
          studio.selectVertex(saved.selectedVertex);
          inverse.endVertex = saved.selectedVertex;
        }
      }
      from.pop();
      to.push(inverse);
    } catch (error) {
      toast(error.message);
    }
    refreshButtons();
  }

  function clear() {
    transaction = null;
    undoStack.length = redoStack.length = 0;
    refreshButtons();
  }
  // Work in a separate undo stack during a guide. Returning restores even
  // the pending redo stack. Keeping the final pose creates just one edit.
  function beginGuide() {
    commit();
    const savedUndo = undoStack.splice(0), savedRedo = redoStack.splice(0);
    refreshButtons();
    return function endGuide(keptFrom) {
      clear();
      undoStack.push(...savedUndo);
      redoStack.push(...savedRedo);
      if (keptFrom) {
        transaction = { label: "Keep guided pose", scope: "model", snapshot: keptFrom };
        commit();
      } else refreshButtons();
    };
  }
  const undo = () => travel(undoStack, redoStack);
  const redo = () => travel(redoStack, undoStack);
  undoButton?.addEventListener("click", undo);
  redoButton?.addEventListener("click", redo);
  window.addEventListener("keydown", event => {
    if (event.defaultPrevented || event.altKey || !(event.ctrlKey || event.metaKey) ||
        document.querySelector("dialog[open]") || event.target.isContentEditable ||
        event.target.matches?.("textarea, select, input:not([type=range]):not([type=checkbox])")) return;
    const key = event.key.toLowerCase();
    if (key !== "z" && key !== "y") return;
    event.preventDefault();
    if (key === "y" || event.shiftKey) redo();
    else undo();
  });
  studio.history = Object.freeze({
    capture, restore, restoreFrame, restoreState, validate, begin, commit, clear, undo, redo, beginGuide,
    get restoring() { return restoring; },
    get active() { return transaction?.label ?? null; },
  });
  clear();
})(window.KaleidocycleStudio);

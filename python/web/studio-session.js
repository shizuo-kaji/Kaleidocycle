/* Kaleidocycle Studio: the shared namespace, the controls and the model on screen.
 *
 * The studio-*.js scripts share window.KaleidocycleStudio. This script creates
 * it with the libraries, the controls and the mutable state below; each later
 * script adds its functions with Object.assign. A script reads the functions
 * of earlier scripts once, at load time, and calls those of later scripts as
 * studio.name(...).
 */
(function initialiseStudioSession() {
  "use strict";

  const THREE = window.THREE;
  const Mathematics = window.Kaleidocycle;
  const Families = window.KaleidocycleFamilies;
  const Stationary = window.KaleidocycleStationary;
  const Print = window.KaleidocyclePrint;
  const element = (id) => document.getElementById(id);
  const viewport = element("viewport");
  const analysisPanel = element("analysisPanel");
  const analysisWorkspace = element("analysisWorkspace");
  const viewportAnalysis = element("viewportAnalysis");
  const viewportAnalysisToggle = element("toggleViewportAnalysis");
  const analysisVisible = () => !analysisPanel.hidden || !viewportAnalysis.hidden;

  if (!THREE || !Mathematics || !Families || !window.KaleidocycleFormat) {
    const fatal = element("fatalError");
    fatal.textContent =
      "The local application files are incomplete. Check sim.js, families.js and web/vendor/.";
    fatal.classList.add("visible");
    return;
  }

  const controls = {
    browse: element("browseExamples"),
    open: element("openFile"),
    export: element("exportFile"),
    file: element("fileInput"),
    description: element("modelDescription"),
    comment: element("exampleComment"),
    commentPreview: element("commentPreview"),
    chips: element("modelChips"),
    labCriticalTab: element("labCriticalTab"),
    labKnotTab: element("labKnotTab"),
    labCritical: element("labCritical"),
    labKnot: element("labKnot"),
    labN: element("labN"),
    labNValue: element("labNValue"),
    labWinding: element("labWinding"),
    labWindingValue: element("labWindingValue"),
    labLevel: element("labLevel"),
    labLevelValue: element("labLevelValue"),
    labCells: element("labCells"),
    labTurns: element("labTurns"),
    labInfo: element("labInfo"),
    labGenerate: element("labGenerate"),
    phase: element("phase"),
    phaseValue: element("phaseValue"),
    flow: element("flow"),
    flowHint: element("flowHint"),
    flowRate: element("flowRate"),
    flowRateValue: element("flowRateValue"),
    play: element("playFlow"),
    reverse: element("reverseFlow"),
    step: element("stepFlow"),
    torsion: element("torsion"),
    torsionValue: element("torsionValue"),
    resetShape: element("resetShape"),
    setInitial: element("setInitial"),
    mirror: element("mirrorShape"),
    analysisButtons: {
      profile: element("analysisProfile"),
      portrait: element("analysisPortrait"),
      closing: element("analysisClosing"),
      spectrum: element("analysisSpectrum"),
    },
    analysisCanvas: element("analysisCanvas"),
    analysisHint: element("analysisHint"),
    analysisTag: element("analysisTag"),
    surfaceStyle: element("surfaceStyle"),
    colourMode: element("colourMode"),
    ribbonWidth: element("ribbonWidth"),
    widthValue: element("widthValue"),
    opacity: element("surfaceOpacity"),
    opacityValue: element("opacityValue"),
    centreline: element("showCentreline"),
    showHinges: element("showHinges"),
    handles: element("showHandles"),
    stabilise: element("stabilise"),
    resetView: element("resetView"),
    autoRotate: element("autoRotate"),
    capture: element("captureView"),
    record: element("recordView"),
    copyLink: element("copyLink"),
    help: element("toggleHelp"),
    helpOverlay: element("helpOverlay"),
    printCard: element("printCard"),
    printTag: element("printTag"),
    printDesign: element("printDesign"),
    printWidth: element("printWidth"),
    printEdge: element("printEdge"),
    printThickness: element("printThickness"),
    printProcess: element("printProcess"),
    printAxle: element("printAxle"),
    printPinFit: element("printPinFit"),
    printPinTurn: element("printPinTurn"),
    printKnuckleGap: element("printKnuckleGap"),
    printEdgeGap: element("printEdgeGap"),
    printSnapGap: element("printSnapGap"),
    printRingGap: element("printRingGap"),
    printMinClearance: element("printMinClearance"),
    printInfo: element("printInfo"),
    printPlate: element("printPlate"),
    printLink: element("printLink"),
    printAssembly: element("printAssembly"),
    printCheck: element("printCheck"),
    printClosest: element("printClosest"),
    printStatus: element("printStatus"),
  };

  const studio = {
    // The sample library (studio-sources.js).
    samples: {},
    catalogue: { default: null, samples: [] },
    sampleSource: "data/",
    // The model on screen and where it came from: a library sample (perhaps
    // mirrored), a configuration generated in the Model lab, or a file.
    model: null,
    sourceHinges: null,
    modelMetadata: {},
    currentFileName: "kaleidocycle",
    currentSampleKey: "",
    currentSampleMirror: false,
    generatedSource: null,
    // The comment of the mirror partner, restored by the next mirror.
    alternateMirrorComment: "",
    // The exact critical circle behind the model, if any, and the phase in
    // turns of the pose on it (and of the library sample as saved).
    currentCircle: null,
    currentPhase: 0,
    samplePhase: 0,
    // How the pose differs from its source: "", "edited" or "optimized".
    poseEdit: "",
    initialPoseEdit: "",
    previousStart: null,
    // The flow and the edits applied at the next frame (studio-flow.js).
    running: false,
    projectionCounter: 0,
    pendingTorsion: null,
    pendingPhase: null,
    pendingDragTarget: null,
    // The display (studio-scene.js): the surface style other than the
    // printable links, a ribbon width fitted to the model, the geometry drawn.
    geometricSurface: controls.surfaceStyle.value,
    fittedWidth: false,
    lastDisplay: null,
    lastDiagnostics: null,
    analysisMode: "profile",
    recorder: null,
  };
  window.KaleidocycleStudio = studio;

  let toastTimer;
  let optimizationStartEdit = "";
  const optimizer = window.KaleidocycleOptimizer.create({
    getModel: () => studio.model,
    isVisible: () => analysisVisible() && element("analysisView").value === "optimisation",
    onStart(isResume) {
      studio.setRunning(false);
      studio.pendingPhase = null;
      studio.pendingTorsion = null;
      if (!isResume) optimizationStartEdit = studio.poseEdit;
      studio.history?.begin("Optimise shape");
    },
    onEnd() { studio.history?.commit("Optimise shape"); },
    onChange() { showEditedPose("optimized"); },
    onBeforeRestore() { studio.history?.begin("Restore optimisation start"); },
    onRestore() {
      showEditedPose(optimizationStartEdit);
      studio.history?.commit("Restore optimisation start");
    },
  });
  const ordinaryWidth = {
    min: controls.ribbonWidth.min, max: controls.ribbonWidth.max,
    step: controls.ribbonWidth.step, value: controls.ribbonWidth.value,
  };

  function toast(message) {
    const target = element("toast");
    target.textContent = message;
    target.classList.add("visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => target.classList.remove("visible"), 2600);
  }

  let editTimer;
  function setEditState(message = "", state = "") {
    clearTimeout(editTimer);
    const status = element("editState");
    status.textContent = message;
    status.classList.toggle("warn", state === "warn");
    if (message && state !== "busy") {
      editTimer = setTimeout(() => { status.textContent = ""; }, 2000);
    }
  }

  // ---------------------------------------------------------------------
  // Model description
  // ---------------------------------------------------------------------

  function inertiaType(inertia) {
    if (!Array.isArray(inertia)) return null;
    const [positive, negative] = inertia;
    if (negative === 0) return "local minimum of μ";
    if (positive === 0) return "local maximum of μ";
    return `saddle of index ${negative}`;
  }

  function renderComment() {
    const preview = controls.commentPreview;
    preview.textContent = studio.model.comment;
    preview.hidden = !studio.model.comment.trim();
    if (preview.hidden) return;
    window.renderMathInElement(preview, {
      output: "mathml",
      trust: false,
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false },
      ],
    });
  }

  function updateAbout() {
    const { model } = studio;
    const metadata = studio.poseEdit ? {} : studio.modelMetadata;
    controls.comment.value = model.comment;
    renderComment();
    controls.description.textContent = metadata.description || "";
    controls.description.hidden = !metadata.description;
    const chips = [];
    const chip = (text, kind = "") => chips.push([text, kind]);
    chip(`N = ${model.n}`);
    chip(model.sign === 1 ? "oriented · σ = +1" : "anti-oriented · σ = −1");
    const family = metadata.family_parameters;
    if (family?.family === "cn") {
      // The metadata of a dropped file is free-form: show only well-formed values.
      if (Number.isInteger(family.m)) chip(`m = ${family.m}`);
      if (Number.isInteger(family.j)) chip(`j = ${family.j}`);
      if (typeof family.k === "number" && Number.isFinite(family.k)) chip(`k = ${family.k.toFixed(6)}`);
    } else if (family?.family === "torus_knot") {
      chip(`cells ${family.cells} · turns ${family.turns}`);
    }
    const inertia = metadata.hessian_inertia;
    if (Array.isArray(inertia) && inertia.length === 3 && inertia.every(Number.isInteger)) {
      chip(`inertia (${inertia.join(", ")})`);
      chip(inertiaType(inertia), "accent");
    }
    if (metadata.knot) chip(`knot ${metadata.knot}`, "accent");
    if (metadata.kind === "counterexample") chip("counterexample", "warn");
    controls.chips.replaceChildren(...chips.map(([text, kind]) => {
      const span = document.createElement("span");
      span.className = `chip ${kind}`.trim();
      span.textContent = text;
      return span;
    }));
  }

  function updateWidthLabel() {
    const width = Number(controls.ribbonWidth.value);
    controls.widthValue.textContent = studio.fittedWidth ? width.toPrecision(3) : width.toFixed(2);
  }

  function syncTorsionSlider() {
    const angle = studio.model.torsionAngle;
    const fixed = studio.model.n === 6 && studio.model.sign === -1;
    controls.torsion.disabled = fixed;
    element("torsionNote").hidden = !fixed;
    controls.torsion.min = String(Math.min(angle, Math.max(0.08, angle - 0.5)));
    controls.torsion.max = String(Math.max(angle, Math.min(Math.PI - 0.08, angle + 0.5)));
    controls.torsion.value = String(angle);
  }

  function setPoseEdit(edit) {
    if (studio.poseEdit === edit) return;
    studio.poseEdit = edit;
    updateAbout();
    const source = studio.generatedSource ? "generated" : studio.currentSampleMirror ? "mirror" :
      studio.currentSampleKey ? studio.sampleSource : "file";
    const state = edit === "optimized" ? "optimised" : edit;
    element("configurationTag").textContent = `N = ${studio.model.n} · ${state || source}`;
    studio.updatePhaseControl();
  }

  // A model on an identified circle is marked as edited when it leaves the
  // circle (updateDiagnostics); any other model as soon as its shape is edited.
  function markEdited() {
    if (!studio.poseEdit && !studio.currentCircle) setPoseEdit("edited");
  }

  function showEditedPose(edit) {
    setPoseEdit(edit);
    studio.invalidatePrintContacts();
    studio.projectionCounter = 0;
    syncTorsionSlider();
    studio.updatePhaseControl();
    studio.rebuildGeometry();
  }

  function fitModelWidth(fitForDisplay, previousWidth) {
    const slider = controls.ribbonWidth;
    const exactKnot = studio.modelMetadata.family_parameters?.family === "torus_knot";
    studio.fittedWidth = fitForDisplay || exactKnot;
    const hint = element("ribbonWidthHint");
    hint.hidden = !studio.fittedWidth;
    slider.disabled = false;
    if (!studio.fittedWidth) {
      Object.assign(slider, ordinaryWidth);
    } else {
      const { configuration, torsionAngle } = studio.model;
      const widths = Mathematics.ribbonHalfWidths(configuration.vertices, torsionAngle);
      const limit = Math.min(Number(ordinaryWidth.max), widths.clearance);
      const clearanceStep = limit > 0 ? 10 ** (Math.floor(Math.log10(limit)) - 2) : 0;
      const clearanceWidth = clearanceStep ? Math.floor(limit / clearanceStep) * clearanceStep : 0;
      if (fitForDisplay) {
        // Use the catalogue's visual fit for the same geometry in Model lab.
        const fineKnotSlider = studio.generatedSource?.type === "knot" && clearanceStep > 0;
        const step = fineKnotSlider ? Math.min(0.005, clearanceStep) : 0.005;
        Object.assign(slider, { min: String(step), max: ordinaryWidth.max, step: String(step) });
        slider.value = String(Math.round(widths.display / 0.005) * 0.005);
        hint.textContent = "Initial width follows the ring size, strand spacing and hinge angles.";
        if (fineKnotSlider) {
          hint.textContent += ` A half-width of ${clearanceWidth.toPrecision(3)} or less leaves clearance in this initial pose.`;
        }
      } else {
        // Imported explicit knots retain their clearance-limited slider.
        Object.assign(slider, {
          min: String(clearanceStep), max: clearanceWidth.toPrecision(3),
          step: clearanceStep ? String(clearanceStep) : "any",
        });
        slider.value = String(Math.min(Number(ordinaryWidth.value), clearanceWidth));
        slider.disabled = clearanceWidth === 0;
        hint.textContent = "The maximum width leaves clearance in the loaded knot.";
      }
    }
    slider.title = hint.hidden ? "" : hint.textContent;
    if (previousWidth != null) slider.value = previousWidth;
    updateWidthLabel();
  }

  // The arguments of the last load that succeeded.
  let loadedSource = null;

  function loadData(data, name, sampleKey = "", options = {}) {
    const report = (error) => {
      console.error(error);
      toast(error instanceof Error ? error.message : String(error));
    };
    let next;
    try {
      next = new Mathematics.Model(data);
    } catch (error) {
      // Nothing has changed yet: the current model stays as it is.
      report(error);
      return false;
    }
    studio.setRunning(false);
    optimizer.pause();
    studio.finishDrag?.();
    // Mirror changes orientation but preserves the labels of the hinges.
    const mirror = !options.resume && options.alternateComment !== undefined;
    const action = mirror ? "Mirror" : "Load model";
    const selectedVertex = studio.selectedVertex;
    studio.history?.begin(action, "model");
    try {
      installModel(next, data, name, sampleKey, options);
      if (mirror && selectedVertex >= 0) studio.selectVertex(selectedVertex);
      loadedSource = [data, name, sampleKey, options];
      studio.history?.commit(action);
      if (!options.resume) document.dispatchEvent(new CustomEvent("studio-loaded", { detail: action }));
      return true;
    } catch (error) {
      report(error);
      if (loadedSource) {
        // Half of the state belongs to the new model: go back to the last one.
        const [previous, ...rest] = loadedSource;
        try {
          installModel(new Mathematics.Model(previous), previous, ...rest);
        } catch (again) {
          console.error(again);
        }
      }
      studio.history?.commit(action);
      return false;
    }
  }

  function installModel(next, data, name, sampleKey, options) {
    const resume = options.resume;
    studio.model = next;
    studio.sourceHinges = data.hinges;
    studio.invalidatePrintContacts();
    element("compareField").options[1].disabled = studio.model.sign === 1;
    if (studio.model.sign === 1) element("compareField").value = "2";
    studio.clearFlowComparison();
    studio.poseEdit = resume?.poseEdit ?? "";
    studio.initialPoseEdit = resume?.initialPoseEdit ?? "";
    studio.previousStart = resume?.previousStart ?? null;
    element("startSource").textContent = resume?.startLabel ?? "Loaded model";
    element("undoStart").hidden = !studio.previousStart;
    if (resume) studio.history.restoreState(next, resume);
    optimizer.reset();
    studio.pendingTorsion = null;
    studio.pendingPhase = null;
    studio.pendingDragTarget = null;
    studio.projectionCounter = 0;
    studio.modelMetadata = { ...(data.metadata || {}) };
    for (const field of ["label", "knot", "description"]) {
      if (studio.modelMetadata[field] != null && typeof studio.modelMetadata[field] !== "string") {
        delete studio.modelMetadata[field];
      }
    }
    studio.alternateMirrorComment = options.alternateComment ?? "";
    studio.currentSampleKey = sampleKey;
    studio.currentSampleMirror = resume?.source.sampleMirror ?? options.sampleMirror ?? false;
    studio.currentFileName = resume?.source.fileName || name?.replace(/\.json$/i, "") || studio.model.name;
    studio.currentCircle = options.circle === undefined
      ? studio.circleFromMetadata(studio.modelMetadata) || studio.orbits.principalCircle(studio.model)
      : options.circle;
    studio.currentPhase = options.phase ?? 0;
    studio.generatedSource = options.generated || null;
    fitModelWidth(Boolean(sampleKey || studio.generatedSource || options.libraryMirror), options.halfWidth);
    element("commentEditor").open = false;
    studio.resetDisplay(resume?.displayRotation);
    studio.populateFlows();
    if (resume) controls.flow.value = String(resume.flow);
    syncTorsionSlider();
    element("selectedExample").textContent = resume?.source.label ?? (sampleKey
      ? studio.friendlyName(sampleKey, data) : studio.modelMetadata.label || studio.currentFileName);
    const source = studio.generatedSource ? "generated" : studio.currentSampleMirror ? "mirror"
      : sampleKey ? studio.sampleSource : "file";
    const state = studio.poseEdit === "optimized" ? "optimised" : studio.poseEdit;
    element("configurationTag").textContent = `N = ${studio.model.n} · ${state || source}`;
    element("cycleStatus").textContent =
      `K${studio.model.n} · ${studio.model.sign === 1 ? "oriented" : "anti-oriented"}`;
    setEditState();
    for (const button of [controls.play, controls.reverse, controls.step]) {
      button.disabled = false;
    }
    if (studio.pointerState.mode === "vertex") studio.pointerState.mode = null;
    studio.pointerState.vertex = -1;
    studio.pointerState.hovered = -1;
    studio.updateFlowControls();
    studio.updatePhaseControl();
    updateAbout();
    studio.rebuildGeometry();
    studio.resetCamera();
    // The diagnostics have just located a sample on its circle.
    // Mirroring a catalogue item retains the phase of the original sample.
    if (resume) studio.samplePhase = resume.source.samplePhase;
    else if (!options.libraryMirror) studio.samplePhase = sampleKey ? studio.currentPhase : 0;
    studio.writeHash();
  }

  Object.assign(studio, { THREE, Mathematics, Families, Stationary, Print, element, viewport,
    analysisPanel, analysisWorkspace, viewportAnalysis, viewportAnalysisToggle, analysisVisible,
    controls, optimizer, ordinaryWidth, toast, inertiaType, renderComment, updateAbout,
    updateWidthLabel, setEditState, syncTorsionSlider, setPoseEdit, markEdited, showEditedPose, loadData });
})();

/* Kaleidocycle Studio: links that name a sample, a critical circle or a torus knot. */
(function initialiseStudioPermalink(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, Families, toast, rebuildGeometry, generateCritical, generateKnot, loadSample,
    mirrorModel, customiseFamily, showInModelLab } = studio;

  // The phase in turns, to four places; a phase that rounds up to one full
  // period is the phase zero.
  const roundedPhase = (turns) => (Math.round((turns - Math.floor(turns)) * 1e4) % 1e4) / 1e4;

  function writeHash() {
    let hash = "";
    if (studio.generatedSource?.type === "critical") {
      const { n, m, j } = studio.generatedSource;
      hash = `circle=${n},${m},${j}&phase=${roundedPhase(studio.currentPhase).toFixed(4)}`;
    } else if (studio.generatedSource?.type === "knot") {
      const { cells, turns, mirror } = studio.generatedSource;
      hash = `knot=${cells},${turns}${mirror ? "&mirror=1" : ""}`;
    } else if (studio.currentSampleKey) {
      hash = `sample=${encodeURIComponent(studio.currentSampleKey)}`;
      if (studio.currentSampleMirror) hash += "&mirror=1";
      // On its circle a sample records a phase other than the one it was saved
      // at. The phase is on the circle displayed, where the mirror of the
      // saved pose has the opposite phase.
      if (studio.currentCircle && !studio.poseEdit) {
        const saved = studio.currentSampleMirror ? -studio.samplePhase : studio.samplePhase;
        const rounded = roundedPhase(studio.currentPhase);
        if (rounded !== roundedPhase(saved)) hash += `&phase=${rounded.toFixed(4)}`;
      }
    }
    try {
      const url = new URL(window.location.href);
      url.hash = hash;
      window.history.replaceState(null, "", url);
    } catch (error) {
      // History updates are a convenience; ignore failures (e.g. sandboxed frames).
    }
  }

  function applyHash() {
    const hash = window.location.hash.replace(/^#/, "");
    if (!hash) return false;
    const parameters = new URLSearchParams(hash);
    const mirror = parameters.get("mirror") === "1";
    try {
      if (parameters.has("circle")) {
        const [n, m, j] = parameters.get("circle").split(",").map(Number);
        if (![n, m, j].every(Number.isInteger) ||
            n < Number(controls.labN.min) || n > Number(controls.labN.max)) {
          throw new RangeError("The link does not name a critical circle of the Model lab.");
        }
        const phase = parameters.has("phase") ? Number(parameters.get("phase")) : NaN;
        if (!generateCritical(n, m, j, Number.isFinite(phase) ? phase : undefined)) return false;
        showInModelLab(n, m, j, studio.currentPhase);
        return true;
      }
      if (parameters.has("knot")) {
        const [cells, turns] = parameters.get("knot").split(",").map(Number);
        const listed = [...controls.labCells.options].some((option) => Number(option.value) === cells);
        if (!listed || !Number.isInteger(turns) || turns < 1 || 2 * turns >= cells ||
            Families.gcd(cells, turns) !== 1) {
          throw new RangeError("The link does not name a torus knot of the Model lab.");
        }
        if (!generateKnot(cells, turns, mirror)) return false;
        customiseFamily(studio.modelMetadata.family_parameters);
        return true;
      }
      if (parameters.has("sample")) {
        const key = parameters.get("sample");
        if (!studio.samples[key]) {
          toast("The link names an example that this studio does not have.");
          return false;
        }
        if (!loadSample(key)) return false;
        if (mirror) mirrorModel();
        const phase = parameters.has("phase") ? Number(parameters.get("phase")) : NaN;
        if (Number.isFinite(phase) && studio.currentCircle) {
          studio.currentPhase = phase - Math.floor(phase);
          const { n, winding, level } = studio.currentCircle;
          studio.model.setBinormals(studio.currentCircle.binormals(studio.currentPhase));
          // Return to the pose in the link, even when the catalogue stores a different phase.
          studio.model.initialState = studio.model.snapshot();
          showInModelLab(n, winding, level, studio.currentPhase);
          rebuildGeometry();
        }
        writeHash();
        return true;
      }
    } catch (error) {
      console.warn("Ignoring an invalid link.", error);
      toast("The link describes a model that could not be built.");
    }
    return false;
  }

  window.addEventListener("hashchange", () => {
    // Ignore our own replaceState updates; react to edited links only. A link
    // that cannot be followed gives way to the link of the model on screen.
    if (!applyHash() && studio.model) writeHash();
  });

  Object.assign(studio, { writeHash, applyHash });
})(window.KaleidocycleStudio);

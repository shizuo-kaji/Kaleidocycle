/* Kaleidocycle Studio: the sample library, the Model lab and mirror duality. */
(function initialiseStudioSources(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, Families, inertiaType, loadData, toast, drawAnalysis } = studio;
  const { signed } = window.KaleidocycleFormat;
  const staticFallback = window.KALEIDOCYCLE_SAMPLE_FALLBACK;
  const webDirectory = new URL(".", window.location.href);
  const servedFromWebDirectory = /\/web\/$/.test(webDirectory.pathname);
  const dataBaseUrl = new URL(
    servedFromWebDirectory ? "../data/kaleidocycles/" : "./data/kaleidocycles/",
    webDirectory,
  );
  let labMode = "critical";
  const defaultPhase = 0.04;
  let labPhase = defaultPhase;
  const useCurrent = document.createElement("button");
  useCurrent.id = "labUsePhase";
  useCurrent.type = "button";
  useCurrent.className = "customise-example";
  useCurrent.textContent = "Use current phase";
  useCurrent.title = "Copy the phase in turns from the displayed critical circle to this preview.";
  useCurrent.addEventListener("click", () => {
    if (!studio.exactCircleForPose()) return;
    labPhase = studio.currentPhase;
    updateLabInfo();
  });
  element("labCriticalHost").after(useCurrent);

  async function loadSampleData() {
    if (window.location.protocol !== "file:") {
      try {
        const catalogueResponse = await fetch(
          new URL("catalog.json", dataBaseUrl),
          { cache: "no-store" },
        );
        if (!catalogueResponse.ok) {
          throw new Error(`catalogue returned ${catalogueResponse.status}`);
        }
        studio.catalogue = await catalogueResponse.json();
        const records = await Promise.all(
          studio.catalogue.samples.map(async (entry) => {
            const response = await fetch(new URL(entry.file, dataBaseUrl));
            if (!response.ok) {
              throw new Error(`${entry.file} returned ${response.status}`);
            }
            return [entry.name, await response.json()];
          }),
        );
        studio.samples = Object.fromEntries(records);
        studio.sampleSource = "data/";
        return;
      } catch (error) {
        console.warn("Could not read the live data catalogue; using fallback.", error);
      }
    }
    if (!staticFallback) {
      throw new Error(
        "No sample catalogue is available. Rebuild web/sample-fallback.js.",
      );
    }
    studio.catalogue = staticFallback.catalogue;
    studio.samples = staticFallback.samples;
    studio.sampleSource = "static fallback";
  }

  function isOriented(metadata) {
    const value = metadata?.oriented;
    return value === true || String(value).toLowerCase() === "true";
  }

  function friendlyName(key, data) {
    if (data.metadata?.label) return data.metadata.label;
    if (!key.startsWith("generic") && !key.startsWith("mobius")) return key.replaceAll("_", " ");
    const n = data.n || data.metadata?.n || "?";
    const family = key.startsWith("generic") ? "Generic" : "Möbius";
    const orientation = isOriented(data.metadata) ? "oriented" : "anti-oriented";
    const locus = key.includes("noncritical") ? " · non-critical" : "";
    return `${family} K${n} · ${orientation}${locus}`;
  }

  // The critical circle named by the metadata of a sample or a file.
  function circleFromMetadata(metadata) {
    const family = metadata?.family_parameters;
    if (family?.family !== "cn") return null;
    try {
      return Families.criticalCircle(Number(family.N), Number(family.m), Number(family.j));
    } catch (error) {
      console.warn("Could not rebuild the critical circle.", error);
      return null;
    }
  }

  function loadSample(key) {
    const sample = studio.samples[key];
    if (!sample || !loadData(sample, key, key)) return false;
    const family = sample.metadata?.family_parameters;
    if (family?.family === "cn" || family?.family === "torus_knot") customiseFamily(family);
    return true;
  }

  // ---------------------------------------------------------------------
  // Model lab
  // ---------------------------------------------------------------------

  function setLabRange(input, max, requested) {
    const min = Number(input.min);
    input.max = String(max);
    input.value = String(Math.max(min, Math.min(requested, max)));
    input.disabled = min === max;
    return Number(input.value);
  }

  function showLabValue(input, output, note = "") {
    const text = [input.value, note, input.disabled ? "fixed" : ""].filter(Boolean).join(" · ");
    output.textContent = text;
    input.setAttribute("aria-valuetext", text);
    input.title = input.disabled ? text : `${text} (${input.min}–${input.max})`;
    const field = input.parentElement;
    field.querySelector('[data-step="-1"]').disabled = input.valueAsNumber <= Number(input.min);
    field.querySelector('[data-step="1"]').disabled = input.valueAsNumber >= Number(input.max);
  }

  // Set each bound before assigning its value. A link can select a larger
  // winding or closing index than the previously displayed circle allowed.
  const adjustedTimers = new WeakMap();
  function populateWindings(winding = controls.labWinding.value, level = controls.labLevel.value, interactive = false) {
    const n = Number(controls.labN.value);
    const m = setLabRange(controls.labWinding, n - 3, winding);
    setLabRange(controls.labLevel, Families.closingLevelCount(n, m), level);
    showLabValue(controls.labN, controls.labNValue);
    showLabValue(controls.labWinding, controls.labWindingValue,
      2 * m === n ? "right angle" : m === 3 ? "principal" : "");
    showLabValue(controls.labLevel, controls.labLevelValue);
    for (const [field, previous] of [[controls.labWinding, winding], [controls.labLevel, level]]) {
      const output = field.parentElement.querySelector("output");
      clearTimeout(adjustedTimers.get(output));
      output.classList.remove("lab-adjusted");
      if (interactive && Number(previous) !== field.valueAsNumber) {
        const text = output.textContent;
        output.textContent = previous + " → " + text;
        output.classList.add("lab-adjusted");
        adjustedTimers.set(output, setTimeout(() => {
          output.classList.remove("lab-adjusted");
          output.textContent = text;
        }, 1700));
      }
    }
  }

  function populateKnotControls() {
    if (!controls.labCells.children.length) {
      for (let cells = 3; cells <= 15; cells += 1) {
        const option = document.createElement("option");
        option.value = String(cells);
        option.textContent = `${cells} · N = ${3 * cells}`;
        controls.labCells.append(option);
      }
      controls.labCells.value = "5";
    }
    const cells = Number(controls.labCells.value);
    const previous = Number(controls.labTurns.value) || 2;
    controls.labTurns.replaceChildren();
    for (let turns = 1; 2 * turns < cells; turns += 1) {
      if (Families.gcd(cells, turns) !== 1) continue;
      const option = document.createElement("option");
      option.value = String(turns);
      option.textContent = turns === 1 ? "1 · unknot" : `${turns} · knotted`;
      controls.labTurns.append(option);
    }
    const values = [...controls.labTurns.options].map((option) => Number(option.value));
    controls.labTurns.value = String(values.includes(previous) ? previous : values.at(-1));
    controls.labTurns.disabled = values.length === 1;
    updateLabInfo();
  }

  // Build a detached model for the centre-line preview. Only Generate
  // installs a new model, so previewing never changes the pose or its URL.
  function previewCurve(hinges) {
    const preview = new studio.Mathematics.Model({ n: hinges.length - 1, hinges });
    const canvas = window.KaleidocycleExampleLibrary.thumbnail(preview.configuration.vertices, true);
    element("labPreview").replaceChildren(...(canvas ? [canvas] : []));
  }

  function updateLabInfo() {
    if (studio.analysisMode === "closing") drawAnalysis();
    if (!element("exampleLibrary").open || element("labPanel").hidden) return;
    useCurrent.hidden = labMode !== "critical" || !studio.exactCircleForPose();
    controls.labInfo.classList.remove("error");
    controls.labGenerate.disabled = false;
    try {
      if (labMode === "knot") {
        const cells = Number(controls.labCells.value);
        const turns = Number(controls.labTurns.value);
        const knot = turns === 1 ? "unknot" : `T(${turns},${cells}) torus knot`;
        previewCurve(Families.torusKnotBinormals(cells, turns));
        controls.labInfo.textContent =
          `N = ${3 * cells} · σ = +1 · ${knot} · SL = ${cells * turns}`;
        return;
      }
      const circle = Families.criticalCircle(
        Number(controls.labN.value), Number(controls.labWinding.value), Number(controls.labLevel.value),
      );
      previewCurve(circle.binormals(labPhase));
      const inertia = circle.inertia
        ? `Inertia (${circle.inertia.join(", ")}) · ${inertiaType(circle.inertia)}`
        : "The whole configuration space of K6";
      controls.labInfo.textContent =
        `k = ${circle.modulus.toFixed(6)} · μ = ${(circle.torsionAngle / Math.PI).toFixed(5)}π · ` +
        `σ = ${circle.sign === 1 ? "+1" : "−1"}\n${inertia}\n` +
        `Starting phase ω = ${(labPhase - Math.floor(labPhase)).toFixed(4)} · 4K`;
    } catch (error) {
      element("labPreview").replaceChildren();
      controls.labGenerate.disabled = true;
      controls.labInfo.textContent = error instanceof Error ? error.message : String(error);
      controls.labInfo.classList.add("error");
    }
  }

  function showInModelLab(n, m, j, phase = defaultPhase) {
    labPhase = phase;
    controls.labN.value = String(n);
    populateWindings(m, j);
    setLabMode("critical");
  }

  function customiseFamily(family) {
    if (family.family === "cn") {
      const turns = family.phase / family.phase_period;
      showInModelLab(family.N, family.m, family.j, Number.isFinite(turns) ? turns : defaultPhase);
    } else {
      controls.labCells.value = String(family.cells);
      populateKnotControls();
      controls.labTurns.value = String(family.turns);
      setLabMode("knot");
    }
  }

  function setLabMode(mode) {
    labMode = mode;
    controls.labCriticalTab.classList.toggle("active", mode === "critical");
    controls.labKnotTab.classList.toggle("active", mode === "knot");
    controls.labCriticalTab.setAttribute("aria-pressed", String(mode === "critical"));
    controls.labKnotTab.setAttribute("aria-pressed", String(mode === "knot"));
    element("labCriticalHost").hidden = mode !== "critical";
    controls.labKnot.hidden = mode !== "knot";
    updateLabInfo();
  }

  // The family parameters of a pose on a critical circle, with the phase
  // ω = 4K · turns of κₙ = A cn(ω + nδ; k).
  function circleParameters(circle, turns) {
    const period = circle.family.phasePeriod;
    return { family: "cn", N: circle.n, m: circle.winding, j: circle.level, k: circle.modulus,
      phase: turns * period, phase_period: period };
  }

  function criticalData(circle, turns) {
    const { n, winding: m, level: j } = circle;
    const label = circle.rightAngle
      ? `Right-angle circle · N = ${n}, j = ${j}`
      : m === 3 && j === 1
        ? `Principal family · N = ${n}`
        : `cn ${2 * m > n ? "mirror " : ""}circle · N = ${n}, m = ${m}, j = ${j}`;
    const description = [
      `Exact torsion-critical cn circle κₙ = A cn(ω + nδ; k), δ = 2Km/N, generated in the browser.`,
      window.KaleidocycleAxialLab.classifyCircle(circle).description,
      circle.inertia
        ? `Torsion Hessian: ${inertiaType(circle.inertia)}.`
        : "With six hinges this circle is the whole anti-oriented configuration space: the ring closes only at μ = π/2.",
    ].join(" ");
    return {
      name: `cn_n${n}_m${m}_j${j}`,
      n,
      hinges: circle.binormals(turns),
      metadata: {
        kind: "critical",
        label,
        description,
        oriented: circle.sign === 1,
        family_parameters: circleParameters(circle, turns),
        hessian_inertia: circle.inertia,
        generated_in: "Kaleidocycle Studio",
      },
    };
  }

  // Γ_{m,j} with N hinges at a phase in turns.
  function generateCritical(n, m, j, turns = defaultPhase) {
    const circle = Families.criticalCircle(n, m, j);
    const phase = turns - Math.floor(turns);
    const data = criticalData(circle, phase);
    return loadData(data, data.name, "", {
      circle,
      phase,
      generated: { type: "critical", n, m, j },
    });
  }

  function knotLabel(cells, turns, mirror) {
    const type = turns === 1 ? "unknot" : `T(${turns},${cells})`;
    return `${mirror ? "Mirror torus" : "Torus"}-knot K${3 * cells} · ${type}`;
  }

  function generateKnot(cells, turns, mirror = false) {
    const n = 3 * cells;
    const selfLinking = signed(mirror ? 1.5 * cells - cells * turns : cells * turns);
    const knot = turns === 1 ? null : `T(${turns},${cells})`;
    const binormals = Families.torusKnotBinormals(cells, turns);
    const data = {
      name: `torus_knot_m${cells}_k${turns}${mirror ? "_mirror" : ""}`,
      n,
      hinges: mirror ? Families.mirrorBinormals(binormals) : binormals,
      metadata: {
        kind: "knot",
        label: knotLabel(cells, turns, mirror),
        description:
          `Explicit ring with ${cells}-fold rotational symmetry built from one ` +
          `three-hinge cell (turns = ${turns}). ${mirror
            ? "Mirror dual: B[n] ↦ (−1)ⁿB[n]."
            : "Oriented, with every curvature positive."} Its centre line is ` +
          `${knot ? `the ${knot} torus knot` : "an unknot"} and SL = ${selfLinking}, ` +
          "so the self-linking can grow quadratically in N.",
        oriented: !(mirror && cells % 2 === 1),
        family_parameters: { family: "torus_knot", cells, turns, mirror },
        knot: knot ? `${knot}${mirror ? " (mirror image)" : ""}` : undefined,
        generated_in: "Kaleidocycle Studio",
      },
    };
    return loadData(data, data.name, "", {
      circle: null,
      generated: { type: "knot", cells, turns, mirror },
    });
  }

  function generateFromLab() {
    try {
      const loaded = labMode === "knot"
        ? generateKnot(Number(controls.labCells.value), Number(controls.labTurns.value))
        : generateCritical(Number(controls.labN.value), Number(controls.labWinding.value),
          Number(controls.labLevel.value), labPhase);
      if (loaded) element("exampleLibrary").close();
      else throw new Error("Could not load this model. Try different parameters.");
    } catch (error) {
      controls.labInfo.textContent = error instanceof Error ? error.message : String(error);
      controls.labInfo.classList.add("error");
    }
  }

  const mirrorName = (name) => name.endsWith("_mirror")
    ? name.slice(0, -"_mirror".length) : `${name}_mirror`;

  // The mirror image of the model on screen, with its metadata.
  function mirrorData(circle, phase) {
    const { model } = studio;
    const sourceMetadata = studio.poseEdit ? {} : studio.modelMetadata;
    const metadata = {
      kind: sourceMetadata.kind,
      label: sourceMetadata.label?.startsWith("Mirror of ")
        ? sourceMetadata.label.slice("Mirror of ".length)
        : `Mirror of ${sourceMetadata.label || model.name}`,
      description:
        "Mirror duality B[n] ↦ (−1)ⁿB[n] of the previous configuration: " +
        "μ ↦ π − μ, σ ↦ (−1)ᴺσ and SL ↦ N/2 − SL.",
      generated_in: "Kaleidocycle Studio",
    };
    if (Array.isArray(sourceMetadata.hessian_inertia)) {
      const [positive, negative, zero] = sourceMetadata.hessian_inertia;
      metadata.hessian_inertia = [negative, positive, zero];
    }
    if (sourceMetadata.knot) {
      const knot = sourceMetadata.knot;
      metadata.knot = knot.endsWith(" (mirror image)") ? knot.slice(0, -" (mirror image)".length)
        : knot.startsWith("mirror of ") ? knot.slice("mirror of ".length)
          : `${knot} (mirror image)`;
    }
    if (sourceMetadata.family_parameters?.family === "torus_knot") {
      metadata.family_parameters = {
        ...sourceMetadata.family_parameters,
        mirror: !sourceMetadata.family_parameters.mirror,
      };
    }
    if (circle) {
      metadata.description += " " + window.KaleidocycleAxialLab.classifyCircle(circle).description;
      metadata.family_parameters = circleParameters(circle, phase);
    }
    const binormals = Families.mirrorBinormals(model.binormals);
    return { name: mirrorName(model.name), n: model.n, hinges: binormals, metadata };
  }

  function mirrorModel() {
    if (!studio.model) return;
    const { model, poseEdit } = studio;
    // The mirror image of Γ_{m,j} at phase t is Γ_{N−m,j} at phase −t, and
    // a generated circle mirrors to the generated mirror circle.
    const current = poseEdit ? null : studio.currentCircle;
    const circle = current
      ? Families.criticalCircle(current.n, current.n - current.winding, current.level) : null;
    const phase = current ? (1 - studio.currentPhase) % 1 : 0;
    const generated = poseEdit ? null : studio.generatedSource;
    const source = !generated ? null
      : generated.type === "knot" ? { ...generated, mirror: !generated.mirror }
        : { ...generated, m: circle.winding };
    const data = source?.type === "critical" ? criticalData(circle, phase) : mirrorData(circle, phase);
    if (source?.type === "knot") data.metadata.label = knotLabel(source.cells, source.turns, source.mirror);
    const mirrored = !studio.currentSampleMirror;
    const sampleKey = poseEdit || source ? "" : studio.currentSampleKey;
    // Install the complete catalogue identity before recording any undo
    // or trace samples, including when mirroring back to the original.
    if (sampleKey && !mirrored) data.metadata = studio.samples[sampleKey].metadata;
    const ok = loadData(
      { ...data, comment: studio.alternateMirrorComment },
      source?.type === "critical" ? data.name : mirrorName(studio.currentFileName),
      sampleKey,
      { circle, phase, generated: source, alternateComment: model.comment,
        sampleMirror: Boolean(sampleKey && mirrored), libraryMirror: Boolean(sampleKey),
        halfWidth: controls.ribbonWidth.value },
    );
    if (ok && (source || sampleKey)) {
      const family = studio.modelMetadata.family_parameters;
      if (circle) showInModelLab(circle.n, circle.winding, circle.level, phase);
      else if (family?.family === "torus_knot") customiseFamily(family);
    }
    if (ok) toast("Mirrored.");
  }
  controls.mirror.addEventListener("click", mirrorModel);

  controls.labCriticalTab.addEventListener("click", () => setLabMode("critical"));
  controls.labKnotTab.addEventListener("click", () => setLabMode("knot"));
  for (const slider of [controls.labN, controls.labWinding, controls.labLevel]) {
    for (const button of slider.parentElement.querySelectorAll("[data-step]")) {
      button.addEventListener("click", () => {
        slider.stepUp(Number(button.dataset.step));
        slider.dispatchEvent(new Event("input", { bubbles: true }));
      });
    }
    slider.addEventListener("input", () => {
      populateWindings(controls.labWinding.value, controls.labLevel.value, true);
      updateLabInfo();
    });
  }
  controls.labCells.addEventListener("change", populateKnotControls);
  controls.labTurns.addEventListener("change", updateLabInfo);
  controls.labGenerate.addEventListener("click", generateFromLab);

  // Explicit grammar keeps expressions like 3π/8 and 1/4 safe to paste.
  // Forward the original precision, without quantising to the slider step.
  function readNumber(text, phase) {
    const value = text.trim().replace(/\s+/g, "").replace(/pi/i, "π");
    const match = /^(?:(\d+(?:\.\d*)?|\.\d+)(\*?π)?|(π))(?:\/(\d+(?:\.\d*)?|\.\d+))?$/.exec(value);
    if (!match) return NaN;
    const pi = match[2] || match[3];
    if (phase && pi) return NaN;
    const numerator = Number(match[1] ?? 1), denominator = Number(match[4] ?? 1);
    if (!Number.isFinite(denominator) || !denominator) return NaN;
    const result = numerator * (pi ? Math.PI : 1) / denominator;
    if (phase) return result >= 0 && result <= 1 ? result : NaN;
    return result > 0 && result < Math.PI ? result : NaN;
  }

  function editableValue(slider, display, phase) {
    const button = document.createElement("button"), input = document.createElement("input");
    const hint = phase ? "Enter a phase in turns from 0 to 1, e.g. 1/4."
      : "Enter μ in radians, e.g. 1.2, pi/2 or 0.5π.";
    button.type = "button";
    button.className = "geometry-value";
    button.title = hint;
    const label = document.createElement("span");
    label.className = "sr-only";
    label.textContent = phase ? "Edit phase " : "Edit torsion ";
    display.replaceWith(button);
    button.append(label, display);
    input.id = slider.id + "Entry";
    input.className = "geometry-entry";
    input.type = "text";
    input.autocomplete = "off";
    input.spellcheck = false;
    input.setAttribute("aria-label", phase ? "Phase in turns" : "Torsion in radians");
    input.title = hint;
    input.hidden = true;
    button.after(input);
    function sync() {
      button.disabled = slider.disabled;
      if (slider.disabled) close();
    }
    const observer = new MutationObserver(sync);
    observer.observe(slider, { attributes: true, attributeFilter: ["disabled"] });
    sync();
    let target, original;
    button.addEventListener("click", () => {
      if (!studio.model || slider.disabled) return;
      studio.setRunning(false);
      studio.optimizer.pause();
      target = studio.model;
      original = String(Number((phase ? studio.currentPhase : target.torsionAngle).toPrecision(12)));
      input.value = original;
      button.hidden = true;
      input.hidden = false;
      input.focus();
      input.select();
    });
    function close() {
      input.hidden = true;
      button.hidden = false;
      input.setCustomValidity("");
    }
    function apply(enter) {
      if (input.hidden) return;
      if (target !== studio.model || slider.disabled || input.value === original) return close();
      const number = readNumber(input.value, phase);
      if (!Number.isFinite(number)) {
        if (!enter) return close();
        input.setCustomValidity(hint);
        input.reportValidity();
        return;
      }
      close();
      if (phase) studio.queuePhase(number % 1, true);
      else studio.queueTorsion(number, true);
    }
    input.addEventListener("input", () => input.setCustomValidity(""));
    input.addEventListener("blur", () => apply(false));
    input.addEventListener("keydown", event => {
      if (event.isComposing || !["Escape", "Enter"].includes(event.key)) return;
      event.stopPropagation();
      event.preventDefault();
      if (event.key === "Escape") close();
      else apply(true);
      if (input.hidden) button.focus({ preventScroll: true });
    });
  }
  editableValue(controls.torsion, controls.torsionValue, false);
  editableValue(controls.phase, controls.phaseValue, true);

  Object.assign(studio, { loadSampleData, friendlyName, circleFromMetadata, loadSample,
    populateWindings, populateKnotControls, updateLabInfo, showInModelLab, customiseFamily, setLabMode,
    circleParameters, generateCritical, generateKnot, mirrorModel });
})(window.KaleidocycleStudio);

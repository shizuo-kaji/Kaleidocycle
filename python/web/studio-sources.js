/* Kaleidocycle Studio: the sample library, the Model lab and mirror duality. */
(function initialiseStudioSources(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, Families, inertiaType, loadData, toast, updateAbout, drawAnalysis } = studio;
  const { signed } = window.KaleidocycleFormat;
  const staticFallback = window.KALEIDOCYCLE_SAMPLE_FALLBACK;
  const webDirectory = new URL(".", window.location.href);
  const servedFromWebDirectory = /\/web\/$/.test(webDirectory.pathname);
  const dataBaseUrl = new URL(
    servedFromWebDirectory ? "../data/kaleidocycles/" : "./data/kaleidocycles/",
    webDirectory,
  );
  let labMode = "critical";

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
    if (!studio.samples[key]) return false;
    return loadData(studio.samples[key], key, key);
  }

  // ---------------------------------------------------------------------
  // Model lab
  // ---------------------------------------------------------------------

  function populateWindings() {
    const n = Number(controls.labN.value);
    controls.labNValue.textContent = String(n);
    const previous = Number(controls.labWinding.value) || 3;
    controls.labWinding.replaceChildren();
    for (let m = 3; m <= n - 3; m += 1) {
      const option = document.createElement("option");
      option.value = String(m);
      option.textContent = 2 * m === n ? `${m} · right angle`
        : 2 * m > n ? `${m} · mirror of ${n - m}`
          : m === 3 ? "3 · principal" : String(m);
      controls.labWinding.append(option);
    }
    controls.labWinding.value = String(Math.min(previous, n - 3));
    if (!controls.labWinding.value) controls.labWinding.value = "3";
    populateLevels();
  }

  function populateLevels() {
    const n = Number(controls.labN.value);
    const m = Number(controls.labWinding.value);
    const previous = Number(controls.labLevel.value) || 1;
    const count = Families.closingLevelCount(n, m);
    controls.labLevel.replaceChildren();
    for (let level = 1; level <= count; level += 1) {
      const option = document.createElement("option");
      option.value = String(level);
      option.textContent = level === 1 ? "1 · once round" : String(level);
      controls.labLevel.append(option);
    }
    controls.labLevel.value = String(Math.min(previous, count));
    updateLabInfo();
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
    updateLabInfo();
  }

  function labCircle() {
    return Families.criticalCircle(
      Number(controls.labN.value),
      Number(controls.labWinding.value),
      Number(controls.labLevel.value),
    );
  }

  function updateLabInfo() {
    controls.labInfo.classList.remove("error");
    try {
      if (labMode === "knot") {
        const cells = Number(controls.labCells.value);
        const turns = Number(controls.labTurns.value);
        const mirror = controls.labKnotMirror.checked;
        const selfLinking = signed(mirror ? 1.5 * cells - cells * turns : cells * turns);
        const sign = mirror && cells % 2 === 1 ? "−1" : "+1";
        const knot = turns === 1 ? "unknot" : `T(${turns},${cells}) torus knot`;
        controls.labInfo.textContent =
          `N = ${3 * cells} · σ = ${sign} · ${knot} · SL = ${selfLinking}`;
        return;
      }
      const circle = labCircle();
      const inertia = circle.inertia
        ? `inertia (${circle.inertia.join(", ")}): ${inertiaType(circle.inertia)}`
        : "the whole configuration space of K6";
      controls.labInfo.textContent =
        `k = ${circle.modulus.toFixed(6)} · μ = ${(circle.torsionAngle / Math.PI).toFixed(5)}π · ` +
        `σ = ${circle.sign === 1 ? "+1" : "−1"} · ${inertia}`;
    } catch (error) {
      controls.labInfo.textContent = error instanceof Error ? error.message : String(error);
      controls.labInfo.classList.add("error");
    }
    if (studio.analysisMode === "closing") drawAnalysis();
  }

  function showInModelLab(n, m, j) {
    controls.labN.value = String(n);
    populateWindings();
    controls.labWinding.value = String(m);
    populateLevels();
    controls.labLevel.value = String(j);
    setLabMode("critical");
  }

  function setLabMode(mode) {
    labMode = mode;
    controls.labCriticalTab.classList.toggle("active", mode === "critical");
    controls.labKnotTab.classList.toggle("active", mode === "knot");
    controls.labCriticalTab.setAttribute("aria-pressed", String(mode === "critical"));
    controls.labKnotTab.setAttribute("aria-pressed", String(mode === "knot"));
    controls.labCritical.hidden = mode !== "critical";
    controls.labKnot.hidden = mode !== "knot";
    controls.labPrincipal.hidden = mode !== "critical";
    if (mode === "knot") populateKnotControls();
    else updateLabInfo();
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
  function generateCritical(n, m, j, turns = 0.04) {
    const circle = Families.criticalCircle(n, m, j);
    const phase = turns - Math.floor(turns);
    const data = criticalData(circle, phase);
    return loadData(data, data.name, "", {
      circle,
      phase,
      generated: { type: "critical", n, m, j },
    });
  }

  function generateKnot(cells, turns, mirror) {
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
        label: `${mirror ? "Mirror torus" : "Torus"}-knot K${n} · ${knot || "unknot"}`,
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
      if (labMode === "knot") {
        generateKnot(
          Number(controls.labCells.value),
          Number(controls.labTurns.value),
          controls.labKnotMirror.checked,
        );
      } else {
        generateCritical(
          Number(controls.labN.value),
          Number(controls.labWinding.value),
          Number(controls.labLevel.value),
        );
      }
    } catch (error) {
      console.error(error);
      toast(error instanceof Error ? error.message : String(error));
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
    const mirrored = !studio.currentSampleMirror;
    const sampleKey = poseEdit ? "" : studio.currentSampleKey;
    const ok = loadData(
      { ...data, comment: studio.alternateMirrorComment },
      source?.type === "critical" ? data.name : mirrorName(studio.currentFileName),
      "",
      { circle, phase, generated: source, alternateComment: model.comment,
        libraryMirror: Boolean(sampleKey), halfWidth: controls.ribbonWidth.value },
    );
    if (ok && !source && sampleKey) {
      studio.currentSampleKey = sampleKey;
      studio.currentSampleMirror = mirrored;
      element("configurationTag").textContent =
        `N = ${studio.model.n} · ${mirrored ? "mirror" : studio.sampleSource}`;
      if (!mirrored) {
        element("selectedExample").textContent = friendlyName(sampleKey, studio.samples[sampleKey]);
        studio.modelMetadata = { ...(studio.samples[sampleKey]?.metadata || studio.modelMetadata) };
        updateAbout();
      }
      studio.writeHash();
    }
    if (ok) toast("Mirror dual: μ ↦ π − μ, σ ↦ (−1)ᴺσ, SL ↦ N/2 − SL.");
  }
  controls.mirror.addEventListener("click", mirrorModel);

  controls.labCriticalTab.addEventListener("click", () => setLabMode("critical"));
  controls.labKnotTab.addEventListener("click", () => setLabMode("knot"));
  controls.labN.addEventListener("input", populateWindings);
  controls.labWinding.addEventListener("change", populateLevels);
  controls.labLevel.addEventListener("change", updateLabInfo);
  controls.labCells.addEventListener("change", populateKnotControls);
  controls.labTurns.addEventListener("change", updateLabInfo);
  controls.labKnotMirror.addEventListener("change", updateLabInfo);
  controls.labGenerate.addEventListener("click", generateFromLab);
  controls.labPrincipal.addEventListener("click", () => {
    if (Number(controls.labN.value) < 7) controls.labN.value = "7";
    populateWindings();
    controls.labWinding.value = "3";
    populateLevels();
    controls.labLevel.value = "1";
    updateLabInfo();
    generateFromLab();
  });

  Object.assign(studio, { loadSampleData, friendlyName, circleFromMetadata, loadSample,
    populateWindings, populateKnotControls, updateLabInfo, showInModelLab, setLabMode,
    circleParameters, generateCritical, generateKnot, mirrorModel });
})(window.KaleidocycleStudio);

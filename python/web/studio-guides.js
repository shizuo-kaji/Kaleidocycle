/* Short investigations using the normal Studio controls and catalogue. */
(function initialiseGuides(studio) {
  "use strict";
  if (!studio) return;
  const { element, controls } = studio;
  const principal = "principal_k9_minimum", generic = "generic_k15_noncritical";
  const contact = "counterexample_k12_self_crossing";
  const lessons = [
    {
      key: "guide-flows", title: "Do two flows move in the same direction?",
      steps: [
        { sample: principal, configuration: true, vertex: 6,
          prompt: "Run X(1), then switch to X(2). Both move along the phase circle. How many independent flow directions does K9 have?" },
        { sample: generic, configuration: true, vertex: 6, trace: "curvature",
          prompt: "Check Flow directions on this generic K15. Run X(1) briefly and watch the sign of κ₆." },
        { sample: generic, vertex: 6, trace: "curvature", flow: 2,
          prompt: "Drag the trace to t = 0.30. The solid curve follows X(2), the dashed curve X(1). Compare the signs of κ₆." },
      ],
    },
    {
      key: "guide-contact", title: "What changes at a self-crossing?",
      steps: [
        { sample: contact, trace: "linking", vertex: 0,
          prompt: "Edges 0 and 6 are almost touching. Note SL and E₁ in Diagnostics. What will change when they cross?" },
        { sample: contact, trace: "linking", crossing: true, vertex: 0,
          prompt: "At contact, Wr and SL are undefined. Scrub across t = 0.002. SL drops from 4.5 to 2.5. Check E₁ on either side." },
      ],
    },
    {
      key: "guide-energy", title: "Does minimum energy imply one degree of freedom?",
      steps: [
        { sample: "right_angle_k8_oriented", configuration: true,
          prompt: "At μ = π/2, this K8 minimises E₁. Compare Mobility at fixed μ with the one-dimensional critical orbit." },
        { sample: "right_angle_k10_energy", configuration: true,
          prompt: "K10 has a similar energy minimum. Count the degrees of freedom at fixed μ. The phase circle shows only the critical orbit." },
      ],
    },
    {
      key: "guide-limit", title: "How does the ring approach a smooth curve?",
      steps: [
        { sample: principal, view: "continuum",
          prompt: "Compare the current branch. As N increases, follow the total torsion Nμ and compare the discrete and limiting curves." },
        { sample: "principal_k48_continuum", view: "continuum",
          prompt: "Repeat with K48 on the same branch. Compare Nμ with its limit, then change the normalised phase." },
      ],
    },
  ];

  const box = document.createElement("section");
  box.className = "card";
  box.id = "studyGuide";
  box.hidden = true;
  box.setAttribute("aria-label", "Guided example");
  box.innerHTML = `
    <div role="status" aria-atomic="true">
      <strong id="studyTitle"></strong>
      <p id="studyPrompt"></p>
    </div>
    <div class="guide-buttons">
      <button type="button" id="studyExit" title="Return to the model and view from before this guide">Exit &amp; restore</button>
      <button type="button" id="studyBack">Back</button>
      <button type="button" id="studyNext">Next</button>
    </div>`;
  const header = document.querySelector(".studio-header");
  header.after(box);
  const back = element("studyBack"), next = element("studyNext");
  let lesson, original, position, stepSource, loading = false, away = false;

  function setChoice(control, value) {
    control.value = value;
    control.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function showStep(index) {
    const step = lesson.steps[index];
    if (!step) return false;
    loading = true;
    try {
      studio.selectStudioTab(element("analysisTab"));
      if (controls.surfaceStyle.value !== "ribbon") setChoice(controls.surfaceStyle, "ribbon");
      if (!studio.loadSample(step.sample)) return false;
      studio.setPlaybackDirection(1);
      controls.flowRate.value = step.sample === contact ? "-7" : step.sample === generic ? "-2" : "0";
      setChoice(controls.flow, step.flow || 1);
      setChoice(element("analysisView"), step.view || "overview");
      if (!step.view) controls.analysisButtons.profile.click();
      studio.configurationOverlay.show(Boolean(step.configuration));
      studio.selectVertex(step.vertex ?? -1);
      // Reloading a catalogue sample can reuse the same source hinges.
      // Keep the saved run independent, even when the guide starts on it.
      studio.trace.reset();
      if (step.trace) studio.trace.open(step.trace);
      else studio.trace.close();
      if (step.crossing) studio.trace.crossing();
      if (step.sample === generic && step.flow === 2) studio.trace.pairFlows();
      // Back and Next navigate steps. Undo is for the user's edits within a step.
      studio.history.clear();
      stepSource = studio.sourceHinges;
      position = index;
      away = false;
      // On narrow screens the configuration plot sits above the header.
      // Let the question and navigation come first, even for tall plots.
      if (document.body.classList.contains("compact-panel")) header.parentElement.prepend(box);
      else header.after(box);
      box.hidden = false;
      element("studyTitle").textContent = `${index + 1}/${lesson.steps.length} · ${lesson.title}`;
      element("studyPrompt").textContent = step.prompt;
      back.disabled = index === 0;
      next.textContent = index === lesson.steps.length - 1 ? "Keep pose" : "Next";
      next.title = next.textContent === "Next" ? "Load the next example in this guide" : "Finish and continue with the current model";
      header.parentElement.scrollTop = 0;
      if (!element("exampleLibrary").open) next.focus({ preventScroll: true });
      return true;
    } finally {
      loading = false;
    }
  }

  function finish(restore) {
    if (!original) return;
    studio.setRunning(false);
    studio.optimizer.pause();
    if (restore) {
      studio.restoreScene(original.scene);
      studio.compare.restoreLocal(original.comparison);
      studio.trace.restoreLocal(original.trace);
    }
    original.endGuide(restore ? null : original.scene.pose);
    box.hidden = true;
    original = lesson = stepSource = null;
    const focus = controls.browse.getClientRects().length ? controls.browse
      : element("studioTabs").querySelector('[aria-selected="true"]');
    focus.focus({ preventScroll: true });
  }

  // Keep a way back if the user loads another sample mid-investigation.
  function leaveStep() {
    if (!original || loading) return;
    away = true;
    element("studyPrompt").textContent = "Exploring a different model. Resume this step or return to your original model.";
    next.textContent = "Resume";
    next.title = "Reload this step";
  }
  document.addEventListener("studio-loaded", leaveStep);
  document.addEventListener("studio-restored", () => {
    if (lesson && studio.sourceHinges !== stepSource) leaveStep();
  });
  element("studyExit").addEventListener("click", () => finish(true));
  back.addEventListener("click", () => showStep(position - 1));
  next.addEventListener("click", () => {
    if (away) showStep(position);
    else if (position < lesson.steps.length - 1) showStep(position + 1);
    else finish(false);
  });
  studio.guides = {
    available: () => lessons.filter(entry => entry.steps.every(step => studio.samples[step.sample])),
    start(entry) {
      studio.setRunning(false);
      studio.optimizer.pause();
      original ??= {
        scene: studio.captureScene(),
        endGuide: studio.history.beginGuide(),
        comparison: studio.compare.saveLocal(),
        trace: studio.trace.saveLocal(),
      };
      studio.compare.clear();
      studio.trace.close();
      lesson = entry;
      if (showStep(0)) return true;
      finish(true);
      return false;
    },
  };
})(window.KaleidocycleStudio);

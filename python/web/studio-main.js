/* Kaleidocycle Studio: panels, keyboard shortcuts, the animation loop and start-up. */
(function initialiseStudioMain(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { analysisPanel, analysisVisible, analysisWorkspace, controls, element, optimizer, Print,
    viewport, viewportAnalysis, viewportAnalysisToggle, cameraState, pointerState, renderFrame,
    resetCamera, resizeRenderer, updateCamera, printState, setPrintEnabled, configurationOverlay,
    drawAnalysis, updateResearchPanels, changeContactFlow, resetShape, reverseFlow, setRunning,
    stepFlow, stepFrame, stepSelectedFlow, updateFlowControls, friendlyName, loadSample,
    loadSampleData, mirrorModel, populateKnotControls, populateWindings, setLabMode, applyHash,
  } = studio;

  let lastFrameTime = performance.now();
  let autoRotate = false;

  function setAutoRotate(next) {
    autoRotate = Boolean(next);
    controls.autoRotate.classList.toggle("active", autoRotate);
    controls.autoRotate.setAttribute("aria-pressed", String(autoRotate));
  }
  controls.autoRotate.addEventListener("click", () => setAutoRotate(!autoRotate));

  function toggleHelp(force) {
    const show = force ?? controls.helpOverlay.hidden;
    controls.helpOverlay.hidden = !show;
    controls.help.setAttribute("aria-expanded", String(show));
    controls.help.classList.toggle("active", show);
  }
  controls.help.addEventListener("click", () => toggleHelp());

  // ---------------------------------------------------------------------
  // Panel controls
  // ---------------------------------------------------------------------

  let restoreConfiguration = false;

  function refreshAnalysisLocation() {
    if (!analysisVisible()) {
      optimizer.pause();
      return;
    }
    drawAnalysis();
    optimizer.resize();
    updateResearchPanels();
  }

  function returnAnalysisToSidebar(restoreDock) {
    analysisPanel.append(analysisWorkspace);
    viewportAnalysis.hidden = true;
    viewportAnalysisToggle.setAttribute("aria-expanded", "false");
    if (restoreDock) configurationOverlay.show(restoreConfiguration);
  }

  function connectTabs(id, onSelect) {
    const tabs = [...element(id).querySelectorAll('[role="tab"]')].filter((tab) => !tab.hidden);
    function select(next) {
      for (const tab of tabs) {
        const selected = tab === next;
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
        element(tab.getAttribute("aria-controls")).hidden = !selected;
      }
      onSelect(next);
    }

    for (const [index, tab] of tabs.entries()) {
      tab.addEventListener("click", () => select(tab));
      tab.addEventListener("keydown", (event) => {
        const count = tabs.length;
        const targetIndex = {
          ArrowLeft: (index + count - 1) % count,
          ArrowRight: (index + 1) % count,
          Home: 0,
          End: count - 1,
        }[event.key];
        if (targetIndex === undefined) return;
        event.preventDefault();
        const next = tabs[targetIndex];
        next.focus();
        select(next);
      });
    }
    return select;
  }

  const selectStudioTab = connectTabs("studioTabs", (nextTab) => {
    if (nextTab.id === "analysisTab" && !viewportAnalysis.hidden) returnAnalysisToSidebar(true);
    // A design change should be visible immediately. The viewport selector
    // and P remain available to switch back to the geometric view.
    studio.fdm?.syncDock();
    if (nextTab.id === "printTab" && Print && !printState.enabled) setPrintEnabled(true);
    else if (printState.enabled) studio.rebuildGeometry();
    nextTab.closest(".panel").scrollTop = 0;
    refreshAnalysisLocation();
  });

  viewportAnalysisToggle.addEventListener("click", () => {
    if (viewportAnalysis.hidden) {
      restoreConfiguration = configurationOverlay.visible;
      configurationOverlay.show(false);
      viewportAnalysis.append(analysisWorkspace);
      viewportAnalysis.hidden = false;
      viewportAnalysisToggle.setAttribute("aria-expanded", "true");
      if (!analysisPanel.hidden) {
        selectStudioTab(element("motionTab"));
        return;
      }
    } else {
      returnAnalysisToSidebar(true);
    }
    refreshAnalysisLocation();
  });
  element("toggleConfiguration").addEventListener("click", () => {
    if (!viewportAnalysis.hidden) {
      returnAnalysisToSidebar(false);
      refreshAnalysisLocation();
    }
  });

  window.addEventListener("keydown", (event) => {
    if (element("exampleLibrary").open) return;
    // Some keyboard layouts type the brackets with AltGr or Option.
    const bracket = event.key === "[" || event.key === "]";
    if (event.metaKey || (!bracket && (event.ctrlKey || event.altKey)) || !studio.model) return;
    const target = event.target;
    const tag = target?.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA") return;
    if (tag === "INPUT" && target.type !== "range" && target.type !== "checkbox") return;
    const key = event.key;
    if (key === " " && tag !== "BUTTON" && tag !== "SUMMARY" && target.type !== "checkbox") {
      event.preventDefault();
      if (!event.repeat) setRunning(!studio.running);
    } else if (key === ".") stepFlow();
    else if (key === "[" || key === "]") {
      stepSelectedFlow(key === "]" ? 1 : -1);
      changeContactFlow();
    } else if (event.repeat) return; // The remaining keys toggle or reset: once per press.
    else if (key === "b" || key === "B") reverseFlow();
    else if (key === "r" || key === "R") resetShape();
    else if (key === "m" || key === "M") mirrorModel();
    else if (key === "v" || key === "V") resetCamera();
    else if (key === "a" || key === "A") setAutoRotate(!autoRotate);
    else if ((key === "p" || key === "P") && Print) setPrintEnabled(!printState.enabled);
    else if (key === "?") toggleHelp();
    else if (key === "Escape") toggleHelp(false);
  });

  const resizeObserver = new ResizeObserver(() => {
    resizeRenderer();
    drawAnalysis();
    optimizer.resize();
    // The analysis tools size their canvases from the laid-out width.
    updateResearchPanels();
  });
  resizeObserver.observe(viewport);

  function animate(now) {
    requestAnimationFrame(animate);
    const elapsed = Math.min(0.05, Math.max(0, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    stepFrame(elapsed, now);
    if (autoRotate && !pointerState.mode && elapsed > 0) {
      cameraState.yaw += elapsed * 0.32;
      updateCamera();
    }
    // A recording takes its frames from the canvas as they are drawn.
    renderFrame(Boolean(studio.recorder));
  }

  async function start() {
    try {
      await loadSampleData();
      resizeRenderer();
      const selectSource = connectTabs("sourceTabs", (tab) => {
        if (tab.id === "labTab") {
          element("labCriticalHost").append(controls.labCritical);
          studio.updateLabInfo();
        }
      });
      const presets = studio.fdm?.presets ?? [];
      function chooseExample(key) {
        const preset = presets.find(p => p.key === key);
        if (!preset) return loadSample(key);
        if (!studio.fdm.loadPreset(preset)) return false;
        selectStudioTab(element("printTab"));
        return true;
      }
      const openLibrary = window.KaleidocycleExampleLibrary.create(
        studio.catalogue.samples, studio.samples, friendlyName, chooseExample,
        selectSource, studio.customiseFamily, presets,
      );
      for (const button of [controls.browse, element("openLab")]) {
        button.disabled = false;
        button.addEventListener("click", () => {
          const key = studio.currentSampleMirror ? "" : studio.currentSampleKey;
          openLibrary(studio.fdm?.presetKey || key, button);
        });
      }
      populateWindings();
      populateKnotControls();
      setLabMode("critical");
      updateFlowControls();
      if (!applyHash()) {
        const { catalogue } = studio;
        loadSample(studio.samples[catalogue.default] ? catalogue.default : catalogue.samples[0]?.name);
      }
      requestAnimationFrame(animate);
    } catch (error) {
      const fatal = element("fatalError");
      fatal.textContent = error instanceof Error ? error.message : String(error);
      fatal.classList.add("visible");
      console.error(error);
    }
  }

  start();
})(window.KaleidocycleStudio);

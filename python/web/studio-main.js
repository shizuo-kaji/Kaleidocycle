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
  const compact = matchMedia("(max-width: 1093px)");
  const sidebar = document.querySelector(".panel");
  const configuration = element("configurationOverlay");
  const presenting = () => document.body.classList.contains("presenting");
  const stacked = matchMedia("(max-width: 840px)");
  const useSidebar = () => compact.matches && (!presenting() || stacked.matches);
  // Keep the live plots and their keyboard focus in one place. On small
  // screens the existing sidebar doubles as the area below the ring.
  function arrangePanels() {
    const narrow = useSidebar();
    document.body.classList.toggle("compact-panel", narrow);
    if (narrow) {
      if (!viewportAnalysis.hidden) {
        returnAnalysisToSidebar(false);
        selectStudioTab(element("analysisTab"));
      }
      if (configuration.parentElement !== sidebar) sidebar.prepend(configuration);
    } else if (configuration.parentElement === sidebar) {
      viewportAnalysis.before(configuration);
    }
    if (narrow) viewportAnalysisToggle.setAttribute("aria-expanded", String(!analysisPanel.hidden));
    else if (presenting() && !analysisPanel.hidden && viewportAnalysis.hidden) viewportAnalysisToggle.click();
    refreshAnalysisLocation();
  }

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
    if (useSidebar()) {
      configurationOverlay.show(false);
      viewportAnalysisToggle.setAttribute("aria-expanded", String(nextTab.id === "analysisTab"));
    }
    // A design change should be visible immediately. The viewport selector
    // and P remain available to switch back to the geometric view.
    studio.fdm?.syncDock();
    if (nextTab.id === "printTab" && Print && !printState.enabled) setPrintEnabled(true);
    else if (printState.enabled) studio.rebuildGeometry();
    nextTab.closest(".panel").scrollTop = 0;
    refreshAnalysisLocation();
  });

  studio.selectStudioTab = selectStudioTab;
  viewportAnalysisToggle.addEventListener("click", () => {
    if (useSidebar()) {
      selectStudioTab(element(analysisPanel.hidden ? "analysisTab" : "motionTab"));
      return;
    }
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
    if (useSidebar() && configurationOverlay.visible) {
      if (!analysisPanel.hidden) {
        selectStudioTab(element("motionTab"));
        configurationOverlay.show(true);
      }
      sidebar.scrollTop = 0;
    }
    if (!viewportAnalysis.hidden) {
      returnAnalysisToSidebar(false);
      refreshAnalysisLocation();
    }
  });

  let restoreSidebar = false;
  function present(enable) {
    if (enable === presenting()) return;
    if (enable) restoreSidebar = !analysisPanel.hidden;
    document.body.classList.toggle("presenting", enable);
    element("present").setAttribute("aria-pressed", String(enable));
    element("present").title = enable ? "Leave presentation (Esc)" : "Presentation view (F)";
    arrangePanels();
    if (!enable && restoreSidebar) selectStudioTab(element("analysisTab"));
    if (!enable && useSidebar()) arrangePanels();
    resizeRenderer();
  }
  element("present").addEventListener("click", () => present(!presenting()));
  compact.addEventListener("change", arrangePanels);
  stacked.addEventListener("change", arrangePanels);
  studio.present = present;
  window.addEventListener("keydown", (event) => {
    if (document.querySelector("dialog[open]") || event.defaultPrevented) return;
    if (event.key === "Escape" && presenting()) { present(false); return; }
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
    else if (key === "f" || key === "F") present(!presenting());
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
  resizeObserver.observe(studio.renderer.domElement);
  resizeObserver.observe(analysisWorkspace);

  function animate(now) {
    requestAnimationFrame(animate);
    const elapsed = Math.min(0.05, Math.max(0, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    stepFrame(elapsed, now);
    if (autoRotate && !studio.recordingTurn && !pointerState.mode && elapsed > 0) {
      cameraState.yaw += elapsed * 0.32;
      updateCamera();
    }
    studio.trace.update(now);
    studio.updateComparison();
    studio.updateVectors();
    if (studio.recordFrame && studio.recorder?.state === "recording") studio.recordFrame();
    else renderFrame();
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
      for (const button of [controls.browse, element("openLab"), element("selectedExample")]) {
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
      studio.history.clear();
      arrangePanels();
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

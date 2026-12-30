/* Kaleidocycle Studio: files, export, capture and recording. */
(function initialiseStudioIo(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, loadData, renderComment, toast, renderer, renderFrame,
    circleParameters, writeHash } = studio;

  controls.open.addEventListener("click", () => controls.file.click());
  controls.file.addEventListener("change", () => {
    const [file] = controls.file.files;
    if (file) readFile(file);
    controls.file.value = "";
  });

  function readFile(file) {
    const reader = new FileReader();
    reader.addEventListener("load", () => {
      try {
        const data = JSON.parse(reader.result);
        if (data?.schema === schema) {
          restoreScene(data);
          toast("Scene restored.");
        } else loadData(data, file.name);
      } catch (error) {
        toast(`Could not read ${file.name}: ${error.message}`);
      }
    });
    reader.readAsText(file);
  }

  // Selected text and links are dragged as well; only files are for the Studio.
  const carriesFiles = (event) => Array.from(event.dataTransfer?.types ?? []).includes("Files");
  let dragDepth = 0;
  window.addEventListener("dragenter", (event) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    dragDepth += 1;
    element("dropZone").classList.add("visible");
  });
  window.addEventListener("dragover", (event) => {
    if (carriesFiles(event)) event.preventDefault();
  });
  window.addEventListener("dragleave", (event) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    dragDepth -= 1;
    if (dragDepth <= 0) element("dropZone").classList.remove("visible");
  });
  window.addEventListener("drop", (event) => {
    if (!carriesFiles(event)) return;
    event.preventDefault();
    dragDepth = 0;
    element("dropZone").classList.remove("visible");
    const [file] = event.dataTransfer.files;
    if (file) readFile(file);
  });

  function download(blob, filename) {
    const anchor = document.createElement("a");
    anchor.href = URL.createObjectURL(blob);
    anchor.download = filename;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
  }

  controls.comment.addEventListener("input", () => {
    if (!studio.model) return;
    studio.model.comment = controls.comment.value;
    if (studio.currentSampleKey && !studio.currentSampleMirror && !studio.poseEdit) {
      studio.samples[studio.currentSampleKey].comment = studio.model.comment;
    }
    renderComment();
  });

  // The clock may have been reset at a moved pose, including by Mirror.
  // Check the geometry represented by the link, independently of t = 0.
  function poseOrigin() {
    const { model, Families, generatedSource: generator, currentSampleKey: key } = studio;
    if (studio.poseEdit) return studio.poseEdit;
    if (studio.exactCircleForPose()) return "circle";
    let hinges = studio.sourceHinges;
    if (key) {
      const sample = studio.samples[key];
      hinges = studio.currentSampleMirror ?
        Families.mirrorBinormals(new studio.Mathematics.Model(sample).binormals) : sample.hinges;
    } else if (generator?.type === "knot") {
      hinges = Families.torusKnotBinormals(generator.cells, generator.turns);
      if (generator.mirror) hinges = Families.mirrorBinormals(hinges);
    }
    const base = studio.Mathematics.inferCycle({ n: model.n, hinges });
    const same = pose => model.sign === base.sign &&
      Math.abs(pose.torsionAngle - base.torsionAngle) < 1e-10 &&
      pose.curvatures.every((q,i) => Math.abs(q - base.curvatures[i]) < 1e-10 * Math.max(1, Math.abs(q)));
    if (same(model)) return "source";
    // Clock offsets can reconstruct the current pose only from the original start.
    if (same(model.initialState) && Object.values(model.flowTimes).some(t => t !== 0)) return "flow";
    return "edited";
  }

  // The flow times are keyed by j, as in {"1": 0.62, "-2": 0.1}.
  controls.export.addEventListener("click", () => {
    const { model, modelMetadata, currentCircle } = studio;
    if (!model) return;
    const origin = poseOrigin();
    const edited = origin === "edited" || origin === "optimized";
    const payload = model.toJSON();
    const sourceMetadata = modelMetadata.source_metadata ?? modelMetadata;
    // On a critical circle a flow only moves the phase, which is recorded
    // below. Anywhere else the pose it reaches is a different configuration.
    const flowTimes = Object.fromEntries(
      Object.entries(model.flowTimes).filter(([, time]) => time !== 0));
    const suffix = edited ? "_edited" : origin === "flow" ? "_flow" : "";
    if (suffix) payload.name = payload.metadata.name = model.name + suffix;
    const metadata = edited
      ? { [origin === "optimized" ? "optimized_from" : "edited_from"]: model.name,
        source_metadata: sourceMetadata }
      : suffix
        ? { flowed_from: model.name, flow_times: flowTimes, source_metadata: sourceMetadata }
        : { ...payload.metadata, ...modelMetadata };
    if (origin === "circle" && metadata.family_parameters?.family === "cn") {
      metadata.family_parameters = circleParameters(currentCircle, studio.currentPhase);
    }
    payload.metadata = {
      ...metadata,
      name: payload.metadata.name,
      n: payload.metadata.n,
      oriented: payload.metadata.oriented,
      edited_in: "Kaleidocycle Studio",
    };
    download(
      new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
      `${studio.currentFileName}${suffix}.json`,
    );
    toast("The current constrained configuration was exported.");
  });

  const schema = "kaleidocycle-studio/scene-1";
  const flags = ["showHandles", "showCentreline", "showHinges", "stabilise", "showGround",
    "vertexTrail", "analysisTheory", "showConservedAxis"];

  // A measured eigenvector belongs to one live configuration. Neither
  // its measurement nor arrows on a print mesh are part of a saved scene.
  function sceneVectors(surface, value) {
    return surface === "print" || value === "hessian" ? "off" : value;
  }

  function captureScene() {
    return {
      schema, pose: studio.history.capture(),
      view: {
        surface: controls.surfaceStyle.value, colour: controls.colourMode.value,
        opacity: controls.opacity.valueAsNumber, rate: controls.flowRate.valueAsNumber,
        direction: studio.playbackDirection(),
        vectors: sceneVectors(controls.surfaceStyle.value, element("motionVectors").value),
        flags: Object.fromEntries(flags.map(id => [id, element(id).checked])),
        tab: document.querySelector('#studioTabs [aria-selected="true"]').id,
        analysis: element("analysisView").value, plot: studio.analysisMode,
        dock: !studio.viewportAnalysis.hidden, configuration: studio.configurationOverlay.visible,
      },
    };
  }

  function restoreScene(data) {
    const v = data?.view;
    const allowed = (control, value) => [...control.options].some(o => o.value === value && !o.disabled);
    if (data?.schema !== schema || !v || !allowed(controls.surfaceStyle,v.surface) ||
        !allowed(controls.colourMode,v.colour) || !allowed(element("analysisView"),v.analysis) ||
        !["motionTab","analysisTab","printTab"].includes(v.tab) ||
        !allowed(element("motionVectors"), v.vectors) || !Object.hasOwn(controls.analysisButtons,v.plot) || ![-1,1].includes(v.direction) ||
        ![v.opacity,v.rate].every(Number.isFinite) ||
        !flags.every(id => typeof v.flags?.[id] === "boolean") ||
        typeof v.dock !== "boolean" || typeof v.configuration !== "boolean") {
      throw new Error("Invalid scene settings.");
    }
    studio.history.validate(data.pose);
    studio.setRunning(false);
    studio.history.begin("Load scene", "model");
    try {
      if (!studio.viewportAnalysis.hidden) studio.viewportAnalysisToggle.click();
      studio.history.restore(data.pose);
      studio.selectStudioTab(element(v.tab));
      controls.surfaceStyle.value = v.surface;
      controls.surfaceStyle.dispatchEvent(new Event("change"));
      controls.flowRate.value = String(v.rate);
      studio.setPlaybackDirection(v.direction);
      studio.updateFlowControls();
      controls.colourMode.value = v.colour;
      element("motionVectors").value = sceneVectors(v.surface, v.vectors);
      element("motionVectors").dispatchEvent(new Event("change"));
      controls.opacity.value = String(v.opacity);
      controls.opacity.dispatchEvent(new Event("input"));
      for (const id of flags) element(id).checked = v.flags[id];
      element("analysisTheory").dispatchEvent(new Event("change"));
      element("analysisView").value = v.analysis;
      element("analysisView").dispatchEvent(new Event("change"));
      controls.analysisButtons[v.plot].click();
      studio.configurationOverlay.show(v.configuration);
      if (v.dock && studio.viewportAnalysis.hidden && studio.analysisPanel.hidden) studio.viewportAnalysisToggle.click();
      studio.resetDisplay(data.pose.displayRotation);
      studio.rebuildGeometry();
      studio.selectVertex(data.pose.selectedVertex);
      studio.updateCamera();
      if (v.surface === "print") studio.fdm?.keepCameraForBuild();
      return true;
    } finally {
      studio.history.commit("Load scene");
    }
  }

  const share = element("shareDialog"), copy = element("copyModelLink");
  controls.copyLink.addEventListener("click", () => {
    if (!studio.model) return;
    studio.setRunning(false);
    writeHash();
    const local = location.protocol === "file:";
    const hasLink = !!location.hash;
    const circle = studio.exactCircleForPose();
    const startOnly = !["source", "circle"].includes(poseOrigin());
    copy.hidden = !hasLink;
    copy.textContent = "Copy " + (local ? "local " : "") + (startOnly ? "source model link" :
      circle ? "model + phase link" : "model link");
    element("linkScope").textContent =
      (!hasLink ? "This model has no catalogue link. " : local ? "A local link works only at this file path. " : "") +
      (hasLink && startOnly ? "The link opens the source model. Save the current pose to keep this shape." :
        "A scene also keeps the camera, playback settings and analysis view.");
    element("savePose").classList.toggle("recommended", !!(local || startOnly || !hasLink));
    copy.classList.toggle("recommended", !local && !startOnly);
    share.showModal();
  });
  copy.addEventListener("click", async () => {
    share.close();
    writeHash();
    const link = location.href;
    try {
      await navigator.clipboard.writeText(link);
      toast("Link copied.");
    } catch (error) {
      window.prompt("Copy this link:", link);
    }
  });
  element("savePose").addEventListener("click", () => { share.close(); controls.export.click(); });
  element("loadScene").addEventListener("click", () => { share.close(); controls.open.click(); });
  element("saveScene").addEventListener("click", () => {
    share.close();
    const payload = JSON.stringify(captureScene(),null,2);
    download(new Blob([payload],{type:"application/json"}), studio.currentFileName + ".scene.json");
    toast("Scene saved. Reopen it here or drop it into Studio.");
  });

  // Compose the WebGL image and an optional live plot in the same animation
  // frame. A recording keeps its output dimensions even if the window changes.
  const dialog = element("captureDialog"), layout = element("captureLayout");
  const background = element("captureBackground"), record = element("startRecording");
  const oneTurn = element("recordTurn");
  const sourcePlot = kind => kind === "trace" ? element("traceGraph") :
    kind === "analysis" ? controls.analysisCanvas : null;
  const visible = canvas => canvas && canvas.clientWidth > 0 && canvas.clientHeight > 0;
  function captureOptions() {
    const unavailable = ["analysis","trace"].filter(kind => !visible(sourcePlot(kind)));
    for (const option of layout.options) option.disabled = unavailable.includes(option.value);
    if (unavailable.includes(layout.value)) layout.value = "model";
    record.disabled = background.value === "transparent";
    element("recordTurnOption").hidden = record.disabled || !studio.phaseTurn();
    if (element("recordTurnOption").hidden) oneTurn.checked = false;
    element("captureHint").textContent = record.disabled ? "Choose Studio or White paper for video." :
      unavailable.length ? "Open an Overview plot or Trace to include it in your export." : "";
  }
  element("openCapture").addEventListener("click", () => {
    if (studio.recorder) { if (studio.recorder.state === "recording") studio.recorder.stop(); return; }
    oneTurn.checked = false;
    captureOptions();
    dialog.showModal();
  });
  background.addEventListener("change", captureOptions);

  function composer() {
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    const input = renderer.domElement, kind = layout.value, bg = background.value;
    const graph = sourcePlot(kind);
    const ratio = Math.max(1,renderer.getPixelRatio());
    const side = kind === "analysis" ? Math.round(Math.min(input.height, 365*ratio)) : 0;
    const strip = kind === "trace" ? Math.round(138*ratio) : 0;
    const caption = graph ? Math.round(58*ratio) : 0;
    const reference = element("referenceView");
    const offset = reference.hidden ? 0 : input.width;
    const w = input.width + offset, h = input.height;
    canvas.width = w + side;
    canvas.height = h + strip + caption;
    const pad = 12*ratio;
    function frame() {
      // Sampling during playback is throttled. Include the live pose before
      // copying the graph so it agrees with the 3D image and timestamp.
      if (kind === "trace") studio.trace.update(performance.now(), true);
      context.clearRect(0,0,canvas.width,canvas.height);
      if (bg !== "transparent") {
        context.fillStyle = bg === "paper" ? "#ffffff" : "#111916";
        context.fillRect(0,0,canvas.width,canvas.height);
      }
      // Keep the aspect ratio and the marker transform when the live
      // viewport changes size during a fixed-resolution recording.
      const scale = Math.min((w-offset)/input.width, h/input.height);
      const width3D = input.width*scale, height3D = input.height*scale;
      const left = (w-offset-width3D)/2, top = (h-height3D)/2;
      const { floor, grid } = studio;
      const old = [floor.visible, grid.visible, renderer.toneMappingExposure];
      try {
        if (bg !== "studio") {
          floor.visible = grid.visible = false;
          renderer.toneMappingExposure = .83;
          studio.compare.setPaper(true);
        }
        renderFrame(true);
        if (offset) {
          context.drawImage(reference,left,top,width3D,height3D);
          context.fillStyle = bg === "studio" ? "#dcf1dd" : "#183a2b";
          context.font = "600 "+13*ratio+"px system-ui";
          context.fillText("A",pad,2*pad);
          context.fillText("Current",offset+pad,2*pad);
        }
        context.drawImage(input,offset+left,top,width3D,height3D);
      } finally {
        [floor.visible,grid.visible,renderer.toneMappingExposure] = old;
        if (bg !== "studio") {
          studio.compare.setPaper(false);
          studio.requestRender();
        }
      }
      if (!graph) return;
      const contact = !element("crossingPoint").hidden;
      const marker = element(contact ? "crossingPoint" : "profileVertex");
      if (!marker.hidden && (contact || studio.selectedVertex >= 0)) {
        const x = offset + left + (parseFloat(marker.style.left)-input.offsetLeft)*width3D/input.clientWidth;
        const y = top + (parseFloat(marker.style.top)-input.offsetTop)*height3D/input.clientHeight;
        context.beginPath();
        context.arc(x,y,9*ratio,0,2*Math.PI);
        context.strokeStyle = "#122317";
        context.lineWidth = 5*ratio;
        context.stroke();
        context.strokeStyle = contact ? "#f1bc6a" : "#c9f28c";
        context.lineWidth = 2.5*ratio;
        context.stroke();
      }
      const x = side ? w : 0, y = side ? 0 : h, width = side || w, height = strip || h;
      if (bg === "studio") {
        context.fillStyle = "#111b16";
        context.fillRect(x,y,width,height);
      }
      context.fillStyle = bg === "studio" ? "#c9f28c" : "#1a503b";
      context.font = "600 " + 13*ratio + "px system-ui";
      const label = side ? controls.analysisButtons[studio.analysisMode].textContent :
        element("traceMetric").selectedOptions[0].textContent + "   " + element("traceValue").textContent;
      const fit = side ? Math.max(0,Math.min((width-2*pad)/graph.width,(height-4*pad)/graph.height)) : null;
      const dw = side ? graph.width*fit : width-2*pad, dh = side ? graph.height*fit : height-5*pad;
      context.fillText(label,x+pad,y+Math.max(2*pad,(height-dh)/2-pad),width-2*pad);
      const copy = () => context.drawImage(graph,x+(width-dw)/2,y+(height-dh)/2+pad*.6,dw,dh);
      if (bg === "studio") copy();
      else if (side) studio.drawPaperPlot(copy);
      else studio.trace.drawPaperPlot(copy);
      if (strip) {
        context.font = 11*ratio+"px monospace";
        context.fillText(element("traceLeft").textContent,x+pad,y+height-pad);
        context.textAlign = "right";
        context.fillText(element("traceRight").textContent,x+width-pad,y+height-pad);
        context.textAlign = "center";
        context.fillText(element("tracePosition").textContent,x+width/2,y+height-pad,width-8*pad);
        context.textAlign = "left";
      }
      const m = studio.model;
      context.fillStyle = bg === "studio" ? "#f4f8f2" : "#15261a";
      context.font = "600 "+13*ratio+"px system-ui";
      const title = element("selectedExample").textContent;
      context.fillText(title,pad,h+strip+2*pad,canvas.width-2*pad);
      context.font = 12*ratio+"px monospace";
      const extra = (offset || studio.comparison ? " · A = pinned pose" : "") +
        (contact ? " · Contact on edges 0 and 6" : "");
      const phase = studio.exactCircleForPose() ? " · ω/4K = "+studio.currentPhase.toFixed(4) : "";
      const info = studio.flowSymbol(studio.selectedFlow())+" · t = "+Number(m.flowTime.toPrecision(6)) +
        " · μ = "+m.torsionAngle.toFixed(5)+" rad"+phase+extra;
      context.fillText(info,pad,h+strip+3.8*pad,canvas.width-2*pad);
    }
    return { frame, canvas, graph, splitChanged: () => Boolean(offset) === reference.hidden };
  }

  controls.capture.addEventListener("click", () => {
    dialog.close();
    const output = composer();
    output.frame();
    output.canvas.toBlob(blob => {
      if (blob) download(blob,studio.currentFileName+".png");
      else toast("The image could not be saved.");
    });
  });

  function startRecording() {
    dialog.close();
    if (studio.recorder) return;
    if (!renderer.domElement.captureStream || typeof MediaRecorder === "undefined") {
      toast("Video recording is not supported by this browser.");
      return;
    }
    const turn = oneTurn.checked && studio.phaseTurn();
    if (turn) studio.setRunning(false);
    const output = composer();
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    const mimeType = types.find(type => MediaRecorder.isTypeSupported(type)) || "";
    const chunks = [];
    let stream;
    try {
      output.frame();
      stream = output.canvas.captureStream(60);
      const recorder = new MediaRecorder(stream,
        mimeType ? { mimeType, videoBitsPerSecond: 8e6 } : undefined);
      studio.recorder = recorder;
      const name = studio.currentFileName;
      recorder.addEventListener("dataavailable", event => {
        if (event.data.size) chunks.push(event.data);
      });
      recorder.addEventListener("stop", () => {
        if (turn && studio.recordingTurn === turn) studio.setRunning(false);
        const type = recorder.mimeType || mimeType || "video/webm";
        if (chunks.length) download(new Blob(chunks,{type}),name+(type.includes("mp4") ? ".mp4" : ".webm"));
        stream.getTracks().forEach(track => track.stop());
        studio.recorder = studio.recordFrame = null;
        controls.record.hidden = true;
        controls.record.setAttribute("aria-pressed","false");
      });
      recorder.start(250);
      if (turn) {
        studio.recordingTurn = turn;
        studio.setRunning(true);
      }
      studio.recordFrame = () => {
        if (recorder.state !== "recording") return;
        if (output.splitChanged() || (output.graph && !visible(output.graph))) {
          recorder.stop();
          toast("Recording stopped because the view changed.");
        } else {
          output.frame();
          if (turn && studio.recordingTurn !== turn) recorder.stop();
        }
      };
      controls.record.hidden = false;
      controls.record.classList.add("recording");
      controls.record.setAttribute("aria-pressed","true");
      toast(turn ? "Recording one phase turn…" : "Recording… press ● to stop.");
    } catch (error) {
      if (turn && studio.recordingTurn === turn) studio.setRunning(false);
      stream?.getTracks().forEach(track => track.stop());
      studio.recorder = studio.recordFrame = null;
      toast("Could not start the recorder.");
    }
  }
  record.addEventListener("click", startRecording);
  controls.record.addEventListener("click", () => {
    if (studio.recorder?.state === "recording") studio.recorder.stop();
  });
  Object.assign(studio, { download, captureScene, restoreScene });
})(window.KaleidocycleStudio);

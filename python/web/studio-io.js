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
        studio.currentSampleMirror = false;
        loadData(JSON.parse(reader.result), file.name);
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

  // The flow times are keyed by j, as in {"1": 0.62, "-2": 0.1}.
  controls.export.addEventListener("click", () => {
    const { model, modelMetadata, poseEdit, currentCircle } = studio;
    if (!model) return;
    const payload = model.toJSON();
    const sourceMetadata = modelMetadata.source_metadata ?? modelMetadata;
    // On a critical circle a flow only moves the phase, which is recorded
    // below. Anywhere else the pose it reaches is a different configuration.
    const flowTimes = Object.fromEntries(
      Object.entries(model.flowTimes).filter(([, time]) => time !== 0));
    const suffix = poseEdit ? "_edited"
      : !currentCircle && Object.keys(flowTimes).length ? "_flow" : "";
    if (suffix) payload.name = payload.metadata.name = model.name + suffix;
    const metadata = poseEdit
      ? { [poseEdit === "optimized" ? "optimized_from" : "edited_from"]: model.name,
        source_metadata: sourceMetadata }
      : suffix
        ? { flowed_from: model.name, flow_times: flowTimes, source_metadata: sourceMetadata }
        : { ...payload.metadata, ...modelMetadata };
    if (!poseEdit && currentCircle && metadata.family_parameters?.family === "cn") {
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

  controls.capture.addEventListener("click", () => {
    renderFrame(true);
    const anchor = document.createElement("a");
    anchor.download = `${studio.currentFileName}.png`;
    anchor.href = renderer.domElement.toDataURL("image/png");
    anchor.click();
  });

  function toggleRecording() {
    if (studio.recorder) {
      studio.recorder.stop();
      return;
    }
    if (!renderer.domElement.captureStream || typeof MediaRecorder === "undefined") {
      toast("Video recording is not supported by this browser.");
      return;
    }
    const types = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4",
    ];
    const mimeType = types.find((type) => MediaRecorder.isTypeSupported(type)) || "";
    const chunks = [];
    try {
      studio.recorder = new MediaRecorder(
        renderer.domElement.captureStream(60),
        mimeType ? { mimeType, videoBitsPerSecond: 8e6 } : undefined,
      );
    } catch (error) {
      studio.recorder = null;
      toast("Could not start the recorder.");
      return;
    }
    studio.recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) chunks.push(event.data);
    });
    studio.recorder.addEventListener("stop", () => {
      const type = studio.recorder.mimeType || mimeType || "video/webm";
      const extension = type.includes("mp4") ? "mp4" : "webm";
      download(new Blob(chunks, { type }), `${studio.currentFileName}.${extension}`);
      studio.recorder.stream.getTracks().forEach((track) => track.stop());
      studio.recorder = null;
      controls.record.classList.remove("recording");
      controls.record.setAttribute("aria-pressed", "false");
      controls.record.title = "Record a video clip";
      toast("The clip was saved.");
    });
    studio.recorder.start(250);
    controls.record.classList.add("recording");
    controls.record.setAttribute("aria-pressed", "true");
    controls.record.title = "Stop recording";
    toast("Recording… press ● again to stop.");
  }
  controls.record.addEventListener("click", toggleRecording);

  controls.copyLink.addEventListener("click", async () => {
    writeHash();
    if (!window.location.hash) {
      toast("This model has no link. Use Export JSON to share it.");
      return;
    }
    const link = window.location.href;
    try {
      await navigator.clipboard.writeText(link);
      toast(studio.poseEdit ? "Copied the starting model link. Export JSON to save this pose."
        : "A link to this model was copied.");
    } catch (error) {
      window.prompt("Copy this link:", link);
    }
  });

  Object.assign(studio, { download });
})(window.KaleidocycleStudio);

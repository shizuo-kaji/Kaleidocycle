/* Kaleidocycle Studio: printable twisted-plate links built in the browser with manifold-3d. */
(function initialiseStudioPrint(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, Mathematics, optimizer, Print, THREE, toast, viewport, camera,
    cameraState, linkColours, modelGroup, rebuildGeometry, threeVector, updateCamera } = studio;

  // Printable twisted-plate links (one instanced mesh per part).
  const printGroup = new THREE.Group();
  printGroup.visible = false;
  modelGroup.add(printGroup);
  const printMaterials = {
    plate: new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, metalness: 0.03 }),
    ring: new THREE.MeshStandardMaterial({ color: 0xe8efe4, roughness: 0.5, metalness: 0.04 }),
    pin: new THREE.MeshStandardMaterial({ color: 0xd9c38f, roughness: 0.38, metalness: 0.32 }),
  };
  const printPairGroup = new THREE.Group();
  printPairGroup.name = "contact-pair";
  printPairGroup.visible = false;
  printGroup.add(printPairGroup);
  const pairMaterials = [0xff8a42, 0x49ceff].map((colour) =>
    new THREE.MeshStandardMaterial({ color: new THREE.Color(colour).convertSRGBToLinear(), roughness: 0.55 }));
  const contextColour = new THREE.Color(0x788982).convertSRGBToLinear();
  const contactOverlay = element("printContactOverlay");
  const contactSummary = element("printContactSummary");
  const pairMarkers = Array.from(element("printContactMarkers").children);
  let labelledWitness = null;
  const printState = {
    enabled: false,
    loading: null,
    builder: null,
    unit: null,
    instances: {},
    timer: null,
    building: null,
    error: "",
    closestApproach: null,
    contactWitness: null,
    checking: false,
    // A finished check, and the notice shown once its verdict is out of date.
    checked: false,
    contactNotice: "",
    contactRevision: 0,
  };

  const PRINT_ENGINE_URL = "vendor/manifold-classic.js";
  const printMatrix = new THREE.Matrix4();
  const nextTask = () => new Promise((resolve) => setTimeout(resolve, 0));

  // A build or a contact check may finish while the next field is being
  // edited. Keep those readers on the last applied value until blur.
  const edits = new WeakMap();
  function printNumber(input, fallback) {
    if (input.disabled) return undefined;
    if (!edits.has(input) && !input.validity.valid) return NaN;
    const value = edits.get(input) ?? input.value;
    return value === "" ? fallback : Number(value);
  }

  function bindPrintNumber(input, apply) {
    input.enterKeyHint = "done";
    input.setAttribute("aria-keyshortcuts", "Enter Escape");
    input.addEventListener("focus", () => edits.set(input, input.value));
    input.addEventListener("keydown", event => {
      if (event.isComposing || (event.key !== "Enter" && event.key !== "Escape")) return;
      event.preventDefault();
      if (event.key === "Escape") input.value = edits.get(input);
      else if (!input.reportValidity()) return;
      input.blur();
    });
    input.addEventListener("blur", () => {
      const previous = edits.get(input);
      edits.delete(input);
      if (!input.validity.valid) {
        const warning = input.validationMessage;
        input.value = previous;
        toast(warning);
        return;
      }
      if (input.value === previous) return;
      if (input.value !== "" && previous !== "" && Number(input.value) === Number(previous)) return;
      apply();
    });
  }

  const design = () => controls.printDesign.querySelector(":checked").value;
  const hingeType = () => controls.printProcess.querySelector(":checked").value;
  const inPlace = () => hingeType() === "integral";

  function printOverrides() {
    const defaults = Print.DEFAULTS;
    return {
      ribbon_width: printNumber(controls.printWidth, defaults.ribbon_width),
      edge_length: printNumber(controls.printEdge, defaults.edge_length),
      body_thickness: printNumber(controls.printThickness, defaults.body_thickness),
      hinge_type: hingeType(),
      design: design(),
      pin_fit_clearance: printNumber(controls.printPinFit, defaults.pin_fit_clearance),
      pin_clearance: inPlace() ? printNumber(controls.printAxle, Print.IN_PLACE.clearance)
        : printNumber(controls.printPinTurn, defaults.pin_clearance),
      hinge_gap: printNumber(controls.printKnuckleGap, null),
      gap: printNumber(controls.printEdgeGap, defaults.gap),
      snap_gap: printNumber(controls.printSnapGap, defaults.snap_gap),
      ring_gap: printNumber(controls.printRingGap, defaults.ring_gap),
    };
  }

  function printContactLimit() {
    const limit = printNumber(controls.printMinClearance);
    return Number.isFinite(limit) && limit > 0 ? limit : null;
  }

  function printGapText(gap, limit) {
    if (gap > 0 && gap < 0.01) return `${gap.toPrecision(2)} mm`;
    const rounded = gap.toFixed(2);
    return gap < limit && Number(rounded) >= limit ? `< ${limit} mm` : `${rounded} mm`;
  }

  function invalidatePrintContacts() {
    if (Print) updatePrintLabels();
    setPrintStatus("");
    printState.contactRevision++;
    if (printState.checking || printState.checked || printState.closestApproach) {
      printState.contactNotice = "Run Check contacts again to update the result.";
      setMotionStatus(printState.contactNotice);
    }
    printState.checked = false;
    printState.contactWitness = null;
    printState.closestApproach = null;
    controls.printClosest.disabled = true;
  }

  const plateChoice = element("printPlateChoice");

  function syncPlateChoices() {
    const unit = printState.unit;
    const n = studio.model?.n;
    if (!n || !unit || inPlace() || unit.cfg.hinge_type !== hingeType()) {
      plateChoice.hidden = true;
      return;
    }
    if (unit.plateLinkCount !== n) {
      const { lo, hi } = Print.bounds(unitParts(unit).map(part => part.mesh));
      const pin = unit.meshes.pin && Print.bounds([unit.meshes.pin]);
      unit.plates = Print.partPlates(n, hi[0] - lo[0], hi[1] - lo[1],
        pin ? pin.hi[0] - pin.lo[0] : 0, pin ? pin.hi[1] - pin.lo[1] : 0);
      unit.plateLinkCount = n;
      plateChoice.replaceChildren(...unit.plates.map(({ units, pins }, i) => {
        const links = units.length === 1 ? "1 link" : `${units.length} links`;
        const extras = !pins.length ? "" : pins.length === 1 ? " + 1 pin" : ` + ${pins.length} pins`;
        return new Option(`Plate ${i + 1} of ${unit.plates.length} · ${links}${extras}`, String(i));
      }));
    }
    plateChoice.hidden = unit.plates.length <= 1;
  }

  function updatePrintLabels() {
    if (hingeType() === "fdm") return;
    syncPlateChoices();
    const assembled = inPlace();
    const n = studio.model?.n;
    element("printParts").textContent = !n ? "" : `${n} links` + (hingeType() === "pin" ? ` + ${n} pins` : "");
    controls.printPlate.textContent = assembled ? "Assembled ring · 3MF" : "Parts on plate · 3MF";
    controls.printPlate.title = assembled ? "Check and export the current pose as one build item"
      : plateChoice.hidden ? "Lay out the separate parts around the centre of a 256 mm bed"
        : "Save the selected plate. Select and save each plate for a complete set.";
    controls.printLink.textContent = assembled ? "Joint test · 3MF" : "Link · STL";
    controls.printLink.title = assembled ? "Two connected links to test the clearance before printing the whole ring"
      : "One link in its printing orientation";
    controls.printAssembly.title = assembled ? "Check and export the complete ring for powder-bed printing"
      : "Reference assembly in the current pose. Use the plate for separate parts.";
  }

  function syncPrintFitFields() {
    element("slsFit").hidden = !inPlace();
    if (hingeType() === "fdm") return;
    const pins = hingeType() === "pin";
    const assembled = inPlace();
    for (const [input, active] of [
      [controls.printPinFit, pins], [controls.printPinTurn, pins],
      [controls.printSnapGap, hingeType() === "cone"], [controls.printRingGap, !assembled && design() === "ring"],
      [controls.printKnuckleGap, !assembled], [controls.printEdgeGap, !assembled],
      [controls.printAxle, assembled],
    ]) {
      input.closest("label").hidden = !active;
      input.disabled = !active;
    }
    element("printFit").hidden = assembled;
    const gap = Print.CONSTANTS.default_hinge_gap[hingeType()];
    controls.printKnuckleGap.placeholder = assembled ? "" : `Auto (${gap})`;
    if (!assembled) {
      const tip = (pins
        ? "If the link slides along the pin, reduce by 0.05 mm. If the knuckle faces rub, increase by 0.05 mm."
        : "If the cones wobble or pop out, reduce by 0.05 mm. If they bind, increase by 0.05 mm. A larger gap leaves less of each tip in the socket.") +
        " Clear for " + gap.toFixed(2) + " mm.";
      controls.printKnuckleGap.closest("label").dataset.fit = tip;
      controls.printKnuckleGap.setAttribute("aria-description", tip);
    }
    updatePrintLabels();
  }

  // Keep fit advice available to pointer, keyboard and touch users.
  // Position the bubble outside the scrolling sidebar so it cannot be clipped.
  function installFitTips() {
    const tip = element("printFitTip");
    let owner;
    function hide() {
      tip.hidden = true;
      owner = null;
    }
    function show(label) {
      if (!label.dataset.fit) return;
      owner = label;
      const keys = label.matches(":focus-within") ? " Enter or Tab applies the change. Esc cancels." : "";
      tip.textContent = label.dataset.fit.replace(/ mm\b/g, "\u00a0mm") + keys;
      tip.hidden = false;
      const box = label.getBoundingClientRect();
      const left = box.left + (box.width - tip.offsetWidth) / 2;
      const above = box.top - tip.offsetHeight - 8;
      tip.style.left = Math.max(12, Math.min(left, innerWidth - tip.offsetWidth - 12)) + "px";
      tip.style.top = (above >= 8 ? above : box.bottom + 8) + "px";
    }
    for (const label of element("printPanel").querySelectorAll("label[data-fit]")) {
      const input = label.querySelector("input");
      if (label.dataset.fit) input.setAttribute("aria-description", label.dataset.fit);
      label.addEventListener("pointerenter", event => {
        if (event.pointerType !== "touch") show(label);
      });
      label.addEventListener("pointerleave", event => {
        if (event.pointerType !== "touch" && owner === label) hide();
      });
      label.addEventListener("pointerdown", () => show(label));
      input.addEventListener("focus", () => show(label));
      input.addEventListener("blur", () => { if (owner === label) hide(); });
    }
    document.addEventListener("keydown", event => { if (event.key === "Escape") hide(); });
    document.addEventListener("pointerdown", event => { if (!owner?.contains(event.target)) hide(); });
    document.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
  }

  function setPrintTag(text) {
    controls.printTag.textContent = text;
    controls.printTag.classList.toggle("live", text === "Live");
  }

  function setPrintStatus(text, isError = false, output = controls.printStatus) {
    output.textContent = text;
    output.classList.toggle("error", isError);
  }

  function setMotionStatus(text, isError = false) {
    setPrintStatus(text, isError, element("printMotionStatus"));
  }

  function showPrintSettingsStatus() {
    const validLimit = printContactLimit() !== null;
    controls.printMinClearance.setAttribute("aria-invalid", String(!validLimit));
    const error = element("printSettingsError");
    error.hidden = !printState.error;
    error.textContent = printState.error ? `Cannot build the link. ${printState.error}.` : "";
    if (!validLimit) setMotionStatus("Enter a minimum clearance greater than 0 mm.", true);
    else setMotionStatus(printState.contactNotice);
  }

  function loadPrintEngine() {
    if (printState.builder) return Promise.resolve(printState.builder);
    if (printState.loading) return printState.loading;
    setPrintTag("Loading…");
    printState.loading = new Promise((resolve, reject) => {
      if (window.KaleidocycleManifold) {
        resolve();
        return;
      }
      const script = document.createElement("script");
      script.src = PRINT_ENGINE_URL;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error(`Could not load web/${PRINT_ENGINE_URL}.`));
      document.head.append(script);
    })
      .then(() => window.KaleidocycleManifold.load())
      .then((wasm) => {
        printState.builder = Print.createBuilder(wasm);
        return printState.builder;
      });
    printState.loading.catch(() => {
      printState.loading = null;
    });
    return printState.loading;
  }

  function currentPlacements(display = studio.lastDisplay) {
    return Print.linkPlacements(display.points, display.binormals);
  }

  function printKey(overrides, alpha) {
    return JSON.stringify({ ...overrides, alpha: Math.round(alpha * 1e8) });
  }

  function disposePrintUnit() {
    const unit = printState.unit;
    if (!unit) return;
    Object.values(unit.manifolds).forEach((item) => item?.delete());
    printState.unit = null;
  }

  function geometryFromMesh({ positions, indices }) {
    const indexed = new THREE.BufferGeometry();
    indexed.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    indexed.setIndex(new THREE.BufferAttribute(indices, 1));
    const flat = indexed.toNonIndexed();
    indexed.dispose();
    flat.computeVertexNormals();
    return flat;
  }

  function createPrintMeshes() {
    printPairGroup.clear(); // The pair reuses the geometry of the regular instances.
    Object.values(printState.instances).forEach((instanced) => {
      printGroup.remove(instanced);
      instanced.geometry.dispose();
      instanced.dispose?.();
    });
    printState.instances = {};
    const unit = printState.unit;
    if (!unit || !studio.model) return;
    Object.entries(unit.meshes).forEach(([part, arrays]) => {
      const instanced = new THREE.InstancedMesh(
        geometryFromMesh(arrays),
        printMaterials[part],
        studio.model.n,
      );
      instanced.castShadow = true;
      instanced.receiveShadow = true;
      instanced.frustumCulled = false;
      printState.instances[part] = instanced;
      printGroup.add(instanced);
      instanced.userData.pair = pairMaterials.map((material) => {
        const highlighted = new THREE.Mesh(instanced.geometry, material);
        highlighted.name = part;
        highlighted.matrixAutoUpdate = false;
        printPairGroup.add(highlighted);
        return highlighted;
      });
    });
  }

  function updatePrintInstances(display, curvatureScale) {
    const unit = printState.unit;
    if (!unit || !display) return;
    if (printState.instances.plate?.instanceMatrix.count !== studio.model.n) createPrintMeshes();
    const placements = currentPlacements(display);
    const scale = 1 / unit.cfg.edge_length;
    const zb = unit.cfg.zBottomHinge;
    const { plate, ring, pin } = printState.instances;
    const witness = printState.contactWitness;
    printPairGroup.visible = Boolean(witness);
    for (const material of Object.values(printMaterials)) {
      if (material.transparent === Boolean(witness)) continue;
      material.transparent = Boolean(witness);
      material.depthWrite = !witness;
      material.opacity = witness ? 0.23 : 1;
      material.needsUpdate = true;
    }
    let contextCount = 0;
    function place(instanced, selected) {
      if (!instanced) return;
      if (selected < 0) instanced.setMatrixAt(contextCount, printMatrix);
      else {
        const highlighted = instanced.userData.pair[selected];
        highlighted.matrix.copy(printMatrix);
        highlighted.matrixWorldNeedsUpdate = true;
      }
    }
    placements.forEach((placement, index) => {
      const selected = witness?.i === index ? 0 : witness?.j === index ? 1 : -1;
      printMatrix.fromArray(Print.placementMatrix(placement, scale, zb));
      place(plate, selected);
      place(ring, selected);
      if (pin) {
        printMatrix.fromArray(Print.placementMatrix(placement, scale, zb, false));
        place(pin, selected);
      }
      if (selected < 0) {
        const colour = witness ? contextColour : linkColours(index, curvatureScale)[0].clone().convertSRGBToLinear();
        plate.setColorAt(contextCount++, colour);
      }
    });
    [plate, ring, pin].forEach((instanced) => {
      if (instanced) {
        instanced.count = contextCount;
        instanced.instanceMatrix.needsUpdate = true;
      }
    });
    if (plate.instanceColor) plate.instanceColor.needsUpdate = true;
    // The torsion moved (slider, Model lab): rebuild the link.
    if (Math.abs(placements[0].alpha - unit.alpha) > 2e-4 && printState.timer === null) schedulePrintBuild();
  }

  function updatePrintContactOverlay() {
    const witness = printGroup.visible && printState.contactWitness;
    contactOverlay.hidden = !witness;
    if (!witness) {
      labelledWitness = null;
      return;
    }
    const pair = [witness.i, witness.j];
    if (labelledWitness !== witness) {
      labelledWitness = witness;
      contactSummary.querySelector(".link-a").textContent = `Link ${pair[0] + 1}`;
      contactSummary.querySelector(".link-b").textContent = `Link ${pair[1] + 1}`;
      element("printContactGap").textContent = `Gap ${printGapText(witness.gap, witness.limit)} · minimum ${witness.limit} mm`;
      pairMarkers.forEach((g, i) => { g.querySelector("text").textContent = pair[i] + 1; });
    }
    const { clientWidth: width, clientHeight: height } = studio.renderer.domElement;
    camera.updateMatrixWorld();
    const anchors = pair.map((i) => {
      const p = threeVector(studio.lastDisplay.points[i]).lerp(threeVector(studio.lastDisplay.points[i + 1]), 0.5).project(camera);
      return { x: (1 + p.x) * width / 2, y: (1 - p.y) * height / 2, visible: Math.abs(p.z) <= 1 };
    });
    anchors.forEach((p, i) => {
      const g = pairMarkers[i];
      g.style.visibility = p.visible ? "visible" : "hidden";
      if (!p.visible) return;
      // Keep both numbers readable even if the projected link centres coincide.
      const left = (anchors[0].x <= anchors[1].x) === (i === 0);
      const x = THREE.MathUtils.clamp(p.x + (left ? -32 : 32), 16, width - 16);
      const y = THREE.MathUtils.clamp(p.y - 23, 16, height - 16);
      const [line, dot, badge] = g.children;
      line.setAttribute("x1", p.x); line.setAttribute("y1", p.y);
      line.setAttribute("x2", x); line.setAttribute("y2", y);
      dot.setAttribute("cx", p.x); dot.setAttribute("cy", p.y);
      badge.setAttribute("transform", `translate(${x} ${y})`);
    });
  }

  function framePrintContact() {
    if (!printState.contactWitness || !printGroup.visible) return;
    const box = new THREE.Box3();
    for (const mesh of printPairGroup.children) {
      if (!mesh.geometry.boundingBox) mesh.geometry.computeBoundingBox();
      box.union(mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrix));
    }
    if (box.isEmpty()) return;
    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const narrowFov = Math.atan(Math.tan(halfFov) * Math.min(1, camera.aspect));
    cameraState.target.copy(sphere.center);
    cameraState.distance = Math.max(2, 1.35 * sphere.radius / Math.sin(narrowFov));
    updateCamera();
    if (viewport.getBoundingClientRect().top < 0) viewport.scrollIntoView({ block: "start" });
  }

  element("dismissPrintContact").addEventListener("click", () => {
    printState.contactWitness = null;
    rebuildGeometry();
  });

  function schedulePrintBuild(delay = 160) {
    clearTimeout(printState.timer);
    printState.timer = setTimeout(() => {
      printState.timer = null;
      buildPrintUnit().catch((error) => console.error(error));
    }, delay);
  }

  function reportPrintError(error) {
    printState.error = error.message || String(error);
    controls.printInfo.hidden = true;
    setPrintTag("Check settings");
    showPrintSettingsStatus();
    rebuildGeometry();
  }

  async function buildPrintUnit() {
    if (!studio.model || !studio.lastDisplay) return null;
    if (printState.building) return printState.building;
    printState.building = (async () => {
      let builder;
      try {
        builder = await loadPrintEngine();
      } catch (error) {
        printState.error = error.message;
        setPrintTag("Error");
        setPrintStatus(error.message, true);
        return null;
      }
      // The print method can change while the geometry engine loads.
      if (hingeType() === "fdm") return null;
      const overrides = printOverrides();
      const alpha = currentPlacements()[0].alpha;
      let cfg;
      let parts;
      let pin = null;
      const start = performance.now();
      try {
        cfg = Print.validate(Print.config({ ...overrides, torsion_angle: alpha }));
        parts = builder.unit(cfg);
        if (cfg.usesPins) pin = builder.pin(cfg);
      } catch (error) {
        parts?.plate.delete();
        parts?.ring?.delete();
        reportPrintError(error);
        return null;
      }
      const meshes = { plate: Print.meshArrays(parts.plate) };
      if (parts.ring) meshes.ring = Print.meshArrays(parts.ring);
      if (pin) meshes.pin = Print.meshArrays(pin);
      disposePrintUnit();
      printState.unit = {
        cfg,
        alpha,
        key: printKey(overrides, alpha),
        meshes,
        manifolds: { plate: parts.plate, ring: parts.ring || null, pin },
        triangles: Object.values(meshes).reduce((sum, item) => sum + item.indices.length / 3, 0),
        millis: performance.now() - start,
      };
      printState.error = "";
      printState.contactWitness = null;
      printState.closestApproach = null;
      controls.printClosest.disabled = true;
      createPrintMeshes();
      updatePrintInfo();
      setPrintTag(printState.enabled ? "Live" : "Ready");
      showPrintSettingsStatus();
      rebuildGeometry();
      return printState.unit;
    })();
    try {
      return await printState.building;
    } finally {
      printState.building = null;
    }
  }

  /** The link for the current settings and torsion, built if needed. */
  async function ensurePrintUnit() {
    if (!studio.model) return null;
    if (!studio.lastDisplay) rebuildGeometry();
    const key = printKey(printOverrides(), currentPlacements()[0].alpha);
    if (!printState.error && printState.unit?.key === key) {
      updatePrintInfo();
      setPrintTag(printState.enabled ? "Live" : "Ready");
      return printState.unit;
    }
    clearTimeout(printState.timer);
    printState.timer = null;
    return buildPrintUnit();
  }

  function updatePrintInfo() {
    const unit = printState.unit;
    if (!unit) return;
    const cfg = unit.cfg;
    const mm = (value) => Number(value.toFixed(2));
    const joint = cfg.inPlace ? `Ø${mm(cfg.pin_diameter)} axle · Ø${mm(2 * cfg.freeBoreRadius)} bore`
      : cfg.usesPins ? `Ø${mm(2 * cfg.fixedBoreRadius)} / ${mm(2 * cfg.freeBoreRadius)} bores`
        : `Ø${mm(cfg.cone_diameter)} cones`;
    const smallGap = cfg.inPlace && cfg.pin_clearance < 0.6;
    controls.printInfo.hidden = false;
    controls.printInfo.classList.toggle("warn", smallGap);
    controls.printInfo.textContent = smallGap ? "Below 0.6 mm. Check your printer’s clearance before printing."
      : `μ = ${cfg.torsionDegrees.toFixed(2)}° · ${joint} (mm)`;
    controls.printInfo.title = `${mm(cfg.hingeGap)} mm knuckle gap · ${mm(cfg.gap)} mm plate gap · ` +
      `${unit.triangles.toLocaleString("en-GB")} triangles per link · ${Math.round(unit.millis)} ms`;
    updatePrintLabels();
  }

  function setPrintEnabled(enabled) {
    if (enabled && studio.fdm?.active) {
      studio.fdm.sync();
      if (!studio.fdm.compatible) {
        enabled = false;
        if (element("printPanel").hidden) toast("Open 3D print to check the current pose or select Pins or Snap-in.");
      }
    }
    printState.enabled = enabled;
    controls.surfaceStyle.value = enabled ? "print" : studio.geometricSurface;
    if (enabled && !studio.fdm?.active) {
      setPrintTag(printState.unit ? "Live" : "Loading…");
      ensurePrintUnit().then((unit) => {
        if (!unit && printState.enabled && !studio.fdm?.active && !printState.builder) {
          setPrintEnabled(false);
          toast(printState.error || "Could not build the printable links.");
        }
      }).catch((error) => {
        if (printState.enabled && !studio.fdm?.active) {
          setPrintEnabled(false);
          toast(error.message);
        }
      });
    } else {
      setPrintTag(printState.error ? "Check settings" : printState.unit ? "Ready" : "Off");
    }
    rebuildGeometry();
  }

  function printBaseName() {
    const orientation = studio.model.sign > 0 ? "oriented" : "anti_oriented";
    const name = studio.currentFileName && studio.currentFileName !== "kaleidocycle"
      ? studio.currentFileName
      : `k${studio.model.n}_${orientation}`;
    const base = name.replace(/[^\w.-]+/g, "_");
    return inPlace() ? `${base}_${design()}` : `${base}_${design()}_${hingeType()}`;
  }

  async function withPrintUnit(label, action) {
    const buttons = [plateChoice, controls.printPlate, controls.printLink, controls.printAssembly, controls.printCheck];
    const status = printState.checking ? setMotionStatus : setPrintStatus;
    const revision = printState.contactRevision;
    const checking = printState.checking;
    const currentSettings = () => {
      if (!checking && revision !== printState.contactRevision) {
        throw new Error("The model or settings changed. Export again.");
      }
    };
    buttons.forEach((button) => { button.disabled = true; });
    try {
      status(`${label}…`);
      await nextTask();
      currentSettings();
      const unit = await ensurePrintUnit();
      currentSettings();
      if (!unit) { status(""); return; }
      await action(unit, currentSettings);
    } catch (error) {
      status(error instanceof Error ? error.message : String(error), true);
    } finally {
      buttons.forEach((button) => { button.disabled = false; });
    }
  }

  function unitParts(unit) {
    const parts = [{ name: "plate", mesh: unit.meshes.plate }];
    if (unit.meshes.ring) parts.push({ name: "ring", mesh: unit.meshes.ring });
    return parts;
  }

  function exportPrintPlate() {
    return withPrintUnit("Writing the print plate", async (unit, currentSettings) => {
      if (unit.cfg.inPlace) return writeAssembly(unit, "3mf");
      const objects = [{ key: "unit", name: "twisted_plate", parts: unitParts(unit) }];
      if (unit.meshes.pin) {
        objects.push({ key: "pin", name: "hinge_pin", parts: [{ name: "pin", mesh: unit.meshes.pin }] });
      }
      const index = plateChoice.selectedIndex;
      const layout = unit.plates[index];
      if (!layout) throw new Error("The parts do not fit a 256 mm bed. Reduce the link dimensions.");
      const items = [
        ...layout.units.map(([x, y]) => ({ key: "unit", x, y })),
        ...layout.pins.map(([x, y]) => ({ key: "pin", x, y })),
      ];
      const suffix = unit.plates.length > 1 ? `_plate${index + 1}_of_${unit.plates.length}` : "";
      const name = `${printBaseName()}_parts${suffix}`;
      const details = plateChoice.options[index].textContent;
      const bytes = await Print.threeMF({ title: name, objects, items });
      currentSettings();
      studio.download(new Blob([bytes], { type: "model/3mf" }), `${name}.3mf`);
      setPrintStatus(`Saved ${name}.3mf · ${details} on a 256 mm bed.`);
    });
  }

  function exportPrintLink() {
    return withPrintUnit("Writing the link", async (unit, currentSettings) => {
      if (unit.cfg.inPlace) {
        const matrices = Print.jointTestMatrices(unit.cfg);
        const result = await Print.checkAssembly(unit.manifolds, unit.cfg, matrices);
        if (!result.ok) throw new Error("Test joint has too little clearance. Increase the edge length.");
        const name = `${printBaseName()}_joint_${unit.cfg.pin_clearance}mm`;
        const bytes = await Print.assembly3MF({ title: name, mesh: unit.meshes.plate, ring: unit.meshes.ring, matrices });
        currentSettings();
        studio.download(new Blob([bytes], { type: "model/3mf" }), `${name}.3mf`);
        setPrintStatus(`Saved a two-link test joint with ${unit.cfg.pin_clearance} mm clearance.`);
        return;
      }
      const name = `${printBaseName()}_unit`;
      const buffer = Print.stl(unitParts(unit).map((part) => part.mesh), name);
      studio.download(new Blob([buffer], { type: "model/stl" }), `${name}.stl`);
      setPrintStatus(`Saved ${name}.stl (one link, in its printing orientation).`);
    });
  }

  function showPlateFit(output, size, side, height, powder = false) {
    const state = Print.plateFit(size, side, height);
    const labels = { fits: "Fits 1 plate", wide: "Too wide", tall: "Too tall",
      invalid: "Check bed size", unknown: "Fit unknown" };
    const measured = state !== "invalid" && state !== "unknown";
    output.textContent = labels[state] + (powder && measured ? ` · ${side} mm` : "");
    output.dataset.fitState = state;
    output.classList.toggle("warn", state !== "fits" && state !== "unknown");
    const details = powder ? "Reference cube only. Check the powder bed dimensions with your provider."
      : (height === Infinity ? "Check build height. " : "") +
        "Allow extra room for supports, brim and bed margins." +
        (state === "wide" || state === "tall" ? " Try a shorter edge or separate parts." : "");
    output.title = measured ? size.map(v => v.toFixed(1)).join(" × ") + " mm in the export pose. " + details
      : state === "invalid" ? "Enter a usable bed side from 60 to 2000 mm." : "Waiting for a valid print pose.";
    return state;
  }

  // The SLS size indicator and both exports use identical rigid placements in mm.
  function assemblyLayout(unit, display) {
    const cfg = unit.cfg;
    const placements = Print.linkPlacements(
      display.points.map((point) => point.map((value) => value * cfg.edge_length)),
      display.binormals,
    );
    const matrices = placements.map((p) => Print.placementMatrix(p, 1, cfg.zBottomHinge));
    const meshes = [];
    matrices.forEach((matrix, index) => {
      unitParts(unit).forEach((part) => meshes.push({ ...part.mesh, matrix }));
      if (unit.meshes.pin) {
        meshes.push({ ...unit.meshes.pin, matrix: Print.placementMatrix(placements[index], 1, cfg.zBottomHinge, false) });
      }
    });
    const { lo, hi } = Print.bounds(meshes);
    return { matrices, meshes, lo, size: hi.map((v, i) => v - lo[i]) };
  }

  let fitTimer;
  function syncSlsFit() {
    clearTimeout(fitTimer);
    const output = element("slsFit");
    if (output.hidden || element("printPanel").hidden) return;
    // Wait until playback or editing settles before measuring every mesh vertex.
    output.textContent = "";
    fitTimer = setTimeout(() => {
      if (!inPlace() || element("printPanel").hidden || printState.error || printState.timer || !studio.lastDisplay) return;
      const unit = printState.unit;
      // Users can change models while viewing the geometric ribbon. In that
      // view updatePrintInstances never runs, so the cached twist may be stale.
      if (unit?.key !== printKey(printOverrides(), currentPlacements()[0].alpha)) {
        schedulePrintBuild(0);
        return;
      }
      const { size } = assemblyLayout(unit, studio.lastDisplay);
      showPlateFit(output, size, 256, 256, true);
    }, 130);
  }

  async function writeAssembly(unit, format) {
    studio.setRunning(false);
    optimizer.pause();
    const { model, lastDisplay } = studio;
    const pose = model.configuration;
    const cfg = unit.cfg;
    const { matrices, meshes, lo, size: dimensions } = assemblyLayout(unit, lastDisplay);
    const name = cfg.inPlace ? `${printBaseName()}_in_place` : `${printBaseName()}_assembly`;
    const checkCurrent = () => {
      if (model !== studio.model || model.configuration !== pose || printState.unit !== unit ||
          printState.error || unit.key !== printKey(printOverrides(), unit.alpha)) {
        throw new Error("The pose or print settings changed. Export again.");
      }
    };
    if (cfg.inPlace) {
      const result = await Print.checkAssembly(unit.manifolds, cfg, matrices, async (done, total) => {
        setPrintStatus(`Checking the assembly and hinges… ${Math.round(100 * done / total)}%`);
        await nextTask();
        checkCurrent();
      });
      checkCurrent();
      if (!result.ok) {
        const { i, j, gap, limit } = result.closest;
        printState.contactWitness = { i, j, gap, limit, configuration: pose };
        setPrintEnabled(true);
        framePrintContact();
        setPrintStatus(`Export stopped. Links ${i + 1} and ${j + 1} have ${printGapText(gap, limit)} clearance. ` +
          `Need ${limit} mm. Shorten the hinges, increase edge length or change the pose.`, true);
        return;
      }
    }
    const size = dimensions.map(Math.ceil).join(" × ");
    const large = Print.plateFit(dimensions, 256, 256) !== "fits";
    if (format === "3mf") {
      const bytes = await Print.assembly3MF({ title: name, mesh: unit.meshes.plate, ring: unit.meshes.ring, matrices });
      checkCurrent();
      studio.download(new Blob([bytes], { type: "model/3mf" }), `${name}.3mf`);
    } else {
      if (cfg.inPlace) {
        // A plate and its captive ring share the same placement.
        for (const matrix of matrices) matrix[14] -= lo[2];
      }
      studio.download(new Blob([Print.stl(meshes, name)], { type: "model/stl" }), `${name}.stl`);
    }
    setPrintStatus(`Saved ${name}.${format} · ${size} mm. ` + (cfg.inPlace
      ? "Pose clearance checked." + (large ? " Exceeds 256 mm. Check the build volume." : " Check motion separately.")
      : "Reference assembly. Print the separate parts from the plate."));
  }

  function exportPrintAssembly() {
    return withPrintUnit("Writing the assembly", (unit) => writeAssembly(unit, "stl"));
  }

  function checkPrintContacts() {
    if (!studio.model) return;
    const limit = printContactLimit();
    if (limit === null) {
      showPrintSettingsStatus();
      controls.printMinClearance.focus();
      return;
    }
    studio.setRunning(false);
    optimizer.pause();
    invalidatePrintContacts();
    printState.contactNotice = "";
    if (printState.enabled) rebuildGeometry();
    const checkedModel = studio.model;
    const pose = checkedModel.configuration;
    const revision = printState.contactRevision;
    const flow = studio.selectedFlow();
    const current = () => studio.model === checkedModel && studio.model.configuration === pose &&
      printState.contactRevision === revision && studio.selectedFlow() === flow;
    function cancelled() {
      if (current()) return false;
      if (printState.contactRevision === revision) {
        setMotionStatus("Pose or flow changed. Run Check contacts again.");
      }
      return true;
    }
    printState.checking = true;
    return withPrintUnit("Tracing one cycle of the flow", async (unit) => {
      if (cancelled()) return;
      const copy = new Mathematics.Model({ n: checkedModel.n, hinges: checkedModel.binormals });
      copy.restore(checkedModel.snapshot());
      copy.flowTime = checkedModel.flowTime;
      copy.flowTimes = { ...checkedModel.flowTimes };
      // On a known critical circle the cycle is the circle itself: sample it
      // at the spacing the integrator would use.
      const motion = studio.circleMotion(copy, flow);
      let advance;
      if (motion && motion.rate !== 0) {
        const circle = studio.currentCircle;
        let { fraction } = motion;
        advance = (ring) => {
          const tangent = circle.tangent(fraction);
          const speed = ring.curvatures.reduce((largest, value, index) =>
            Math.max(largest, Math.abs(tangent[index]) / Math.hypot(1, value / 2)), 0);
          const turn = 0.018 / speed;
          fraction += Math.sign(motion.rate) * turn;
          studio.moveOnCircle(ring, circle, fraction);
          ring.flowTime += turn / Math.abs(motion.rate);
          ring.recordFlow(flow, turn / Math.abs(motion.rate));
        };
      }
      // Trace in slices: an expensive flow would otherwise freeze the page.
      const trace = Print.cycleTracer(copy, flow, { advance });
      while (!trace.run(performance.now() + 12)) {
        setMotionStatus(`Tracing one cycle of ${studio.flowLabel(flow)}: ${trace.states.length - 1} steps…`);
        await nextTask();
        if (cancelled()) return;
      }
      const E = unit.cfg.edge_length;
      const zb = unit.cfg.zBottomHinge;
      const placementsOf = (state) => Print.linkPlacements(
        state.points.map((point) => point.map((v) => v * E)),
        state.binormals,
      );
      const angleSets = trace.states.map((state) => Print.foldAngles(placementsOf(state), unit.alpha));
      const stride = Math.max(1, Math.ceil(trace.states.length / 72));
      const sampledIndices = trace.states.map((_, index) => index).filter((index) => index % stride === 0);
      const poses = sampledIndices.map((index) =>
        placementsOf(trace.states[index]).map((placement) => Print.placementMatrix(placement, 1, zb)));
      const bodies = printState.builder.linkBodies(unit.manifolds, unit.manifolds.pin, unit.cfg);
      let result;
      try {
        result = await Print.linkGaps(bodies, unit.cfg, {
          poses,
          poseIndices: sampledIndices,
          angles: angleSets.flat(),
          limit,
          onProgress: async (done, total) => {
            setMotionStatus(`Measuring the gaps between links: ${Math.round((100 * done) / total)} %…`);
            await nextTask();
            if (!current()) throw new Error("Contact check interrupted");
          },
        });
      } catch (error) {
        if (cancelled()) return;
        throw error;
      } finally {
        bodies.delete();
      }
      if (cancelled()) return;
      printState.checked = true;
      const closest = result.closest;
      if (closest && closest.gap < result.searchLength) {
        const { state, flowTime, flowTimes } = trace.states[closest.stateIndex];
        printState.closestApproach = { state, flowTime, flowTimes, ...closest, limit };
      }
      controls.printClosest.disabled = !printState.closestApproach;
      const name = studio.flowLabel(flow);
      const span = trace.periodic
        ? `one cycle of ${name}`
        : `${trace.states.length - 1} steps of ${name}, which did not return to the start`;
      const describe = (item, links) => {
        if (!item) return "—";
        if (item.gap >= result.searchLength) return `at least ${Math.floor(result.searchLength * 100) / 100} mm`;
        return `${printGapText(item.gap, limit)}${links ? ` (links ${item.i + 1} and ${item.j + 1})` : ""}`;
      };
      const summary =
        `adjacent links away from their hinge ${describe(result.adjacent, false)}, ` +
        `other links ${describe(result.nonAdjacent, true)}`;
      if (closest && closest.gap < limit) {
        showClosestPose();
        setMotionStatus(
          `Contact over ${span}. Closest pair: links ${closest.i + 1} and ${closest.j + 1} ` +
            `(${printGapText(closest.gap, limit)}, minimum ${limit} mm).`,
          true,
        );
      } else {
        setMotionStatus(`OK over ${span}: ${summary} (${limit} mm required).`);
      }
    }).finally(() => { printState.checking = false; });
  }

  function showClosestPose() {
    const { model } = studio;
    const closest = printState.closestApproach;
    if (!closest) return;
    studio.setRunning(false);
    optimizer.reset();
    studio.history.begin("Show closest pose", "contact");
    studio.pendingTorsion = studio.pendingPhase = studio.pendingDragTarget = null;
    studio.projectionCounter = 0;
    model.restore(closest.state);
    model.flowTime = closest.flowTime;
    model.flowTimes = { ...closest.flowTimes };
    if (closest.gap < closest.limit) {
      const { i, j, gap, limit } = closest;
      printState.contactWitness = { i, j, gap, limit, configuration: model.configuration };
      setPrintEnabled(true);
      framePrintContact();
    } else rebuildGeometry();
    studio.writeHash();
    studio.history.commit("Show closest pose");
  }

  controls.surfaceStyle.addEventListener("change", () => {
    const style = controls.surfaceStyle.value;
    if (style !== "print") studio.geometricSurface = style;
    setPrintEnabled(style === "print");
  });

  if (Print) {
    const defaults = Print.DEFAULTS;
    const dimensions = [
      [controls.printWidth, defaults.ribbon_width], [controls.printEdge, defaults.edge_length],
      [controls.printThickness, defaults.body_thickness], [controls.printEdgeGap, defaults.gap],
      [controls.printPinFit, defaults.pin_fit_clearance], [controls.printPinTurn, defaults.pin_clearance],
      [controls.printSnapGap, defaults.snap_gap], [controls.printRingGap, defaults.ring_gap],
    ];
    dimensions.push([controls.printAxle, Print.IN_PLACE.clearance]);
    function defaultPrintDimensions() {
      for (const [input, value] of dimensions) {
        input.value = String(value);
        input.placeholder = String(value);
      }
      controls.printKnuckleGap.value = "";
    }
    defaultPrintDimensions();
    installFitTips();
    controls.printMinClearance.value = String(Print.MIN_CLEARANCE);
    syncPrintFitFields();

    function applyPrintSettings() {
      syncPrintFitFields();
      element("slsFit").textContent = "";
      const wasInspecting = Boolean(printState.contactWitness);
      invalidatePrintContacts();
      if (wasInspecting) rebuildGeometry();
      clearTimeout(printState.timer);
      printState.timer = null;
      try {
        Print.validate(Print.config(printOverrides()));
      } catch (error) {
        reportPrintError(error);
        return;
      }
      printState.error = "";
      showPrintSettingsStatus();
      controls.printInfo.hidden = true;
      if (printState.enabled || inPlace()) {
        setPrintTag("Updating…");
        schedulePrintBuild();
      } else setPrintTag("Off");
    }

    for (const [input] of dimensions) bindPrintNumber(input, applyPrintSettings);
    bindPrintNumber(controls.printKnuckleGap, applyPrintSettings);
    controls.printDesign.addEventListener("change", () => {
      applyPrintSettings();
      if (!printState.enabled && !printState.error) setPrintEnabled(true);
    });

    // Pins and snap-in sockets have different end clearances. Preserve
    // each adjustment when comparing methods or returning from FDM.
    const knuckleGaps = { pin: "", cone: "" };
    let previous = hingeType();
    controls.printProcess.addEventListener("change", () => {
      const next = hingeType();
      if (Object.hasOwn(knuckleGaps, previous)) knuckleGaps[previous] = controls.printKnuckleGap.value;
      controls.printKnuckleGap.value = knuckleGaps[next] ?? "";
      previous = next;
      clearTimeout(printState.timer);
      printState.timer = null;
      studio.fdm.select(next === "fdm");
      syncPrintFitFields();
      invalidatePrintContacts();
      setPrintEnabled(true);
    });
    element("printDefaults").addEventListener("click", () => {
      defaultPrintDimensions();
      applyPrintSettings();
    });
    bindPrintNumber(controls.printMinClearance, () => {
      invalidatePrintContacts();
      showPrintSettingsStatus();
      if (printState.enabled) rebuildGeometry();
    });
    plateChoice.addEventListener("change", () => setPrintStatus(""));
    controls.printPlate.addEventListener("click", exportPrintPlate);
    controls.printLink.addEventListener("click", exportPrintLink);
    controls.printAssembly.addEventListener("click", exportPrintAssembly);
    controls.printCheck.addEventListener("click", checkPrintContacts);
    controls.printClosest.addEventListener("click", showClosestPose);
  } else {
    controls.printCard.hidden = true;
    element("printTab").hidden = true;
    controls.surfaceStyle.querySelector('option[value="print"]').hidden = true;
  }

  Object.assign(studio, { printGroup, printState, printNumber, bindPrintNumber, invalidatePrintContacts, updatePrintInstances,
    updatePrintContactOverlay, setPrintEnabled, loadPrintEngine, geometryFromMesh, showPlateFit, syncSlsFit });
})(window.KaleidocycleStudio);

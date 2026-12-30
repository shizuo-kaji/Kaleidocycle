/* Kaleidocycle Studio: the three.js scene, the camera and pointer editing. */
(function initialiseStudioScene(studio) {
  "use strict";

  if (!studio) return; // studio-session.js has reported the missing files.
  const { controls, element, markEdited, Mathematics, optimizer, ordinaryWidth, THREE,
    updateWidthLabel, viewport } = studio;

  // On touch screens a one-finger drag orbits until editing is requested.
  if (window.matchMedia("(pointer: coarse)").matches) controls.handles.checked = false;

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  if ("outputColorSpace" in renderer) {
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  } else {
    renderer.outputEncoding = THREE.sRGBEncoding;
  }
  // The vendored three.js (r148) defaults to legacy light units, which wash the
  // vertex colours out to white with these intensities.
  if ("physicallyCorrectLights" in renderer) renderer.physicallyCorrectLights = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  viewport.insertBefore(renderer.domElement, viewport.firstChild);

  // The scene is drawn when something changed, not in every frame.
  let renderRequested = true;
  function requestRender() {
    renderRequested = true;
  }
  const canvas = renderer.domElement;
  const reference = element("referenceView");
  reference.style.cursor = "grab";
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "3D model. Tap a vertex or press ← → to select. Use + and − to zoom.");
  let previewVertex = -1;
  const marker = element("profileVertex");
  // Hovering is temporary. A pinned vertex survives camera motion, playback
  // and plot changes, and is shared with the data plots and the trace.
  function inspectedVertex() {
    return studio.selectedVertex < 0 ? previewVertex : studio.selectedVertex;
  }

  function refreshSelection() {
    highlightHandles();
    if (studio.analysisMode === "profile" || studio.analysisMode === "portrait") studio.drawAnalysis();
  }

  function preview(index) {
    if (previewVertex === index || studio.selectedVertex >= 0) return;
    previewVertex = index;
    refreshSelection();
  }

  function selectVertex(index) {
    if (!Number.isInteger(index) || index < 0 || !(index < studio.model?.n)) index = -1;
    if (index === studio.selectedVertex && previewVertex === -1) return;
    previewVertex = -1;
    studio.selectedVertex = index;
    updateTrail(true);
    refreshSelection();
    document.dispatchEvent(new CustomEvent("studio-vertex", { detail: index }));
  }

  function selectByKey(event) {
    if (!studio.model || event.metaKey || event.altKey || event.ctrlKey) return;
    const n = studio.model.n;
    const index = inspectedVertex();
    const next = { ArrowLeft: index <= 0 ? n - 1 : index - 1,
      ArrowRight: (index + 1) % n, Home: 0, End: n - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    selectVertex(next);
  }
  canvas.addEventListener("keydown", selectByKey);

  function renderFrame(always = false) {
    if (!renderRequested && !always) return;
    renderRequested = false;
    studio.renderReference?.();
    renderer.render(scene, camera);
    marker.hidden = true;
    const index = inspectedVertex();
    const point = studio.lastDisplay?.points[index];
    if (point && !studio.printState.contactWitness && !printBed) {
      const p = threeVector(point).project(camera);
      if (Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) <= 1) {
        marker.hidden = false;
        const x = (1 + p.x) * canvas.clientWidth / 2;
        marker.dataset.label = "n = " + index;
        marker.classList.toggle("flip", x > canvas.clientWidth - 88);
        marker.style.left = (canvas.offsetLeft + x) + "px";
        marker.style.top = (canvas.offsetTop + (1 - p.y) * canvas.clientHeight / 2) + "px";
      }
    }
  }
  // Controls change materials and visibility directly: redraw after any input.
  for (const type of ["input", "change", "click", "keydown", "pointerup"]) {
    document.addEventListener(type, requestRender, true);
  }
  document.addEventListener("visibilitychange", requestRender);
  renderer.domElement.addEventListener("webglcontextrestored", requestRender);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 300);
  const modelGroup = new THREE.Group();
  scene.add(modelGroup);

  const hemisphere = new THREE.HemisphereLight(0xd9f3e0, 0x18231d, 2.1);
  scene.add(hemisphere);
  const keyLight = new THREE.DirectionalLight(0xfff4da, 4.2);
  keyLight.position.set(4.5, 7.5, 5.5);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.near = 1;
  keyLight.shadow.camera.far = 30;
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight(0x79cda9, 2.3);
  rimLight.position.set(-6, 1.5, -5);
  scene.add(rimLight);

  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(11, 80),
    new THREE.MeshStandardMaterial({
      color: 0x101713,
      roughness: 0.98,
      metalness: 0,
      transparent: true,
      opacity: 0.24,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -3.25;
  floor.receiveShadow = true;
  scene.add(floor);

  const ground = element("showGround");
  ground?.addEventListener("change", positionFloor);
  const grid = new THREE.GridHelper(18, 18, 0x314038, 0x202a25);
  grid.position.y = -3.23;
  grid.material.transparent = true;
  grid.material.opacity = 0.16;
  scene.add(grid);

  const surfaceMaterial = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    roughness: 0.31,
    metalness: 0.02,
    clearcoat: 0.36,
    clearcoatRoughness: 0.52,
    transparent: true,
    opacity: Number(controls.opacity.value),
    side: THREE.DoubleSide,
  });
  const edgeMaterial = new THREE.LineBasicMaterial({
    color: 0xdce8dc,
    transparent: true,
    opacity: 0.21,
  });
  const centrelineMaterial = new THREE.LineBasicMaterial({
    color: 0xf0f6ee,
    transparent: true,
    opacity: 0.86,
  });
  const hingeMaterial = new THREE.LineBasicMaterial({
    color: 0xc9f28c,
    transparent: true,
    opacity: 0.68,
  });
  const handleGeometry = new THREE.SphereGeometry(0.078, 20, 14);
  const handleMaterial = new THREE.MeshStandardMaterial({
    color: 0xd8e2d8,
    emissive: 0x1e2b22,
    roughness: 0.36,
    metalness: 0.12,
  });
  const handleHotMaterial = new THREE.MeshStandardMaterial({
    color: 0xd9ff9f,
    emissive: 0x55772d,
    emissiveIntensity: 0.7,
    roughness: 0.28,
  });

  const mesh = new THREE.Mesh(new THREE.BufferGeometry(), surfaceMaterial);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  const edges = new THREE.LineSegments(new THREE.BufferGeometry(), edgeMaterial);
  const centreline = new THREE.Line(new THREE.BufferGeometry(), centrelineMaterial);
  const hingeLines = new THREE.LineSegments(new THREE.BufferGeometry(), hingeMaterial);
  const handleGroup = new THREE.Group();
  const axisLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: 0xf1bc6a}));
  axisLine.visible = false;
  const trailCapacity = 96;
  const trailPositions = new THREE.BufferAttribute(new Float32Array(3 * trailCapacity), 3);
  trailPositions.setUsage(THREE.DynamicDrawUsage);
  const trailGeometry = new THREE.BufferGeometry().setAttribute("position", trailPositions);
  const trail = new THREE.Line(trailGeometry, new THREE.LineBasicMaterial({
    color: 0xc9f28c, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false,
  }));
  trail.frustumCulled = false;
  trail.renderOrder = 3;
  trail.visible = false;
  modelGroup.add(mesh, edges, centreline, hingeLines, handleGroup, axisLine, trail);

  // The trail follows a single vertex in the same display frame as the ring.
  // Ignore pure redraws and large discontinuities such as a chart jump.
  let trailLength = 0;
  const trailControl = element("vertexTrail");
  function updateTrail(clear = false) {
    if (clear) trailLength = 0;
    const point = displayedPoints?.[studio.selectedVertex];
    if (!trailControl?.checked || !point || printBed || studio.printState.enabled) {
      trailLength = 0;
      trail.visible = false;
      return;
    }
    if (trailLength) {
      const previous = new THREE.Vector3().fromBufferAttribute(trailPositions, trailLength - 1);
      const distance = previous.distanceTo(threeVector(point));
      if (distance < 1e-5) return;
      if (distance > 0.5) trailLength = 0;
    }
    if (trailLength === trailCapacity) {
      trailPositions.array.copyWithin(0, 3);
      trailLength--;
    }
    trailPositions.setXYZ(trailLength++, ...point);
    trailPositions.needsUpdate = true;
    trailGeometry.setDrawRange(0, trailLength);
    trail.visible = trailLength > 1;
  }
  trailControl?.addEventListener("change", () => {
    if (trailControl.checked && studio.selectedVertex < 0) selectVertex(0);
    updateTrail();
  });

  const cameraState = {
    yaw: 0.74,
    pitch: 0.34,
    distance: 10,
    target: new THREE.Vector3(),
  };
  const pointerState = {
    mode: null,
    x: 0,
    y: 0,
    vertex: -1,
    hovered: -1,
    plane: new THREE.Plane(),
  };
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const pointers = new Map();
  let candidate = null;

  // The display-only rotation that removes rigid drift (raw → displayed).
  const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  let displayRotation = IDENTITY.slice();
  let displayReference = null;
  let displayedPoints = null;

  function resetDisplay(rotation = IDENTITY) {
    displayRotation = rotation.slice();
    displayReference = null;
    displayedPoints = null;
    pointerState.mode = null;
    pointers.clear();
    reference.style.cursor = "grab";
    canvas.style.cursor = "default";
    candidate = null;
    selectVertex(-1);
  }

  const rotate = (matrix, v) => [
    matrix[0] * v[0] + matrix[1] * v[1] + matrix[2] * v[2],
    matrix[3] * v[0] + matrix[4] * v[1] + matrix[5] * v[2],
    matrix[6] * v[0] + matrix[7] * v[1] + matrix[8] * v[2],
  ];
  const rotateBack = (matrix, v) => [
    matrix[0] * v[0] + matrix[3] * v[1] + matrix[6] * v[2],
    matrix[1] * v[0] + matrix[4] * v[1] + matrix[7] * v[2],
    matrix[2] * v[0] + matrix[5] * v[1] + matrix[8] * v[2],
  ];

  function threeVector(values) {
    return new THREE.Vector3(values[0], values[1], values[2]);
  }

  function replaceGeometry(object, geometry) {
    object.geometry.dispose();
    object.geometry = geometry;
  }

  const paletteStart = new THREE.Color(0x40d5b5);
  const paletteMiddle = new THREE.Color(0xe5f479);
  const paletteEnd = new THREE.Color(0x548ce8);
  const curvatureNegative = new THREE.Color(0x3f7fd6);
  const curvatureZero = new THREE.Color(0xa9b8ad);
  const curvaturePositive = new THREE.Color(0xeb8f3c);
  const alternatingA = new THREE.Color(0xc9f28c);
  const alternatingB = new THREE.Color(0x5b8fc9);
  const monochrome = new THREE.Color(0xb9d8c4);

  function gradient(index, count) {
    const position = count <= 1 ? 0 : index / (count - 1);
    return position < 0.5
      ? paletteStart.clone().lerp(paletteMiddle, position * 2)
      : paletteMiddle.clone().lerp(paletteEnd, (position - 0.5) * 2);
  }

  function hingeCurvature(index) {
    const { model } = studio;
    return index < model.n ? model.curvatures[index] : model.sign * model.curvatures[0];
  }

  function linkColours(index, curvatureScale) {
    const mode = controls.colourMode.value;
    if (mode === "curvature") {
      const colour = (value) => {
        const t = Math.tanh(value / curvatureScale);
        return t < 0
          ? curvatureZero.clone().lerp(curvatureNegative, -t)
          : curvatureZero.clone().lerp(curvaturePositive, t);
      };
      const first = colour(hingeCurvature(index));
      const second = colour(hingeCurvature(index + 1));
      return [first, first, second, second];
    }
    let colour;
    if (mode === "alternating") colour = index % 2 === 0 ? alternatingA : alternatingB;
    else if (mode === "mono") colour = monochrome;
    else colour = gradient(index, studio.model.n);
    return [colour, colour, colour, colour];
  }

  let printBed = null;
  let floorHeight = floor.position.y;
  function positionFloor() {
    floor.visible = grid.visible = Boolean(printBed || ground?.checked);
    floor.position.y = printBed ? -printBed.height - 0.001 : floorHeight;
    grid.position.y = floor.position.y + (printBed ? 0.0005 : 0.02);
    grid.scale.setScalar(printBed ? printBed.grid : 1);
    floor.material.opacity = printBed ? 0.29 : 0.24;
    grid.material.opacity = printBed ? 0.28 : 0.16;
  }

  function displayGeometry() {
    const { model } = studio;
    const raw = model.displayVertices();
    const rawBinormals = model.configuration.frames.map((frame) => [
      frame[2], frame[5], frame[8],
    ]);
    printBed = studio.fdm?.active && studio.fdm.bedView(raw, rawBinormals);
    positionFloor();
    if (printBed) {
      displayRotation = printBed.rotation;
    } else if (!controls.stabilise.checked) {
      displayRotation = IDENTITY.slice();
      displayReference = null;
    } else if (
      displayReference &&
      displayReference.length === raw.length &&
      pointerState.mode !== "vertex"
    ) {
      displayRotation = Mathematics.bestRotation(
        raw.slice(0, model.n),
        displayReference.slice(0, model.n),
      );
    }
    const points = raw.map((point) => rotate(displayRotation, point));
    const binormals = rawBinormals.map((vector) => rotate(displayRotation, vector));
    if (controls.stabilise.checked) displayReference = points;
    return { points, binormals };
  }

  function highlightHandles() {
    handleGroup.children.forEach((handle, index) => {
      handle.material =
        index === pointerState.hovered || index === pointerState.vertex || index === studio.selectedVertex
          ? handleHotMaterial
          : handleMaterial;
    });
    requestRender();
  }

  function rebuildGeometry() {
    const { model, printState } = studio;
    if (!model) return;
    requestRender();
    if (printState.contactWitness?.configuration !== model.configuration) printState.contactWitness = null;
    const positions = [];
    const normals = [];
    const indices = [];
    const colours = [];
    const edgePositions = [];
    const hingePositions = [];
    const fdm = studio.fdm;
    // The default print process is FDM. Defer loading its geometry until
    // the user opens 3D print or asks for the printable view.
    if (fdm?.active && (printState.enabled || !element("printPanel").hidden)) fdm.sync();
    const display = displayGeometry();
    displayedPoints = display.points;
    studio.lastDisplay = display;
    updateTrail();
    if (fdm && !fdm.active) studio.syncSlsFit();
    const points = display.points.map(threeVector);
    const binormals = display.binormals.map(threeVector);
    const width = Number(controls.ribbonWidth.value);
    const showPrint = printState.enabled && (fdm?.active
      ? fdm.ready : Boolean(printState.unit) && !printState.error);
    const showRibbon = studio.geometricSurface === "ribbon" && !showPrint;
    // Root-mean-square curvature: typical values saturate the diverging map.
    const curvatureScale = Math.max(
      0.1,
      Math.sqrt(
        model.curvatures.reduce((sum, value) => sum + value * value, 0) / model.n,
      ),
    );
    const triangleIndices = [
      [0, 1, 2], [1, 3, 2], [0, 2, 3], [0, 3, 1],
    ];
    const edgeIndices = [
      [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
    ];

    for (let index = 0; index < model.n; index += 1) {
      const vertices = [
        points[index].clone().addScaledVector(binormals[index], width),
        points[index].clone().addScaledVector(binormals[index], -width),
        points[index + 1].clone().addScaledVector(binormals[index + 1], width),
        points[index + 1].clone().addScaledVector(binormals[index + 1], -width),
      ];
      // Vertex colours are linear; the palette is specified in sRGB.
      const vertexColours = linkColours(index, curvatureScale).map((colour) =>
        colour.clone().convertSRGBToLinear());
      hingePositions.push(...vertices[0].toArray(), ...vertices[1].toArray());
      if (showRibbon) {
        const patch = Mathematics.ribbonPlateMesh(
          display.points[index], display.points[index + 1],
          display.binormals[index], display.binormals[index + 1], width,
        );
        const base = positions.length / 3;
        positions.push(...patch.positions);
        normals.push(...patch.normals);
        indices.push(...patch.indices.map((vertex) => base + vertex));
        const colour = new THREE.Color();
        for (const t of patch.fractions) {
          colour.lerpColors(vertexColours[0], vertexColours[2], t);
          colours.push(colour.r, colour.g, colour.b);
        }
        for (const vertex of patch.boundary) {
          const offset = 3 * vertex;
          edgePositions.push(
            patch.positions[offset], patch.positions[offset + 1], patch.positions[offset + 2],
          );
        }
        continue;
      }
      triangleIndices.forEach((triangle) => {
        triangle.forEach((vertexIndex) => {
          positions.push(...vertices[vertexIndex].toArray());
          const colour = vertexColours[vertexIndex];
          colours.push(colour.r, colour.g, colour.b);
        });
      });
      edgeIndices.forEach(([a, b]) => {
        edgePositions.push(...vertices[a].toArray(), ...vertices[b].toArray());
      });
    }

    const surfaceGeometry = new THREE.BufferGeometry();
    surfaceGeometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3),
    );
    surfaceGeometry.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(colours, 3),
    );
    if (showRibbon) {
      surfaceGeometry.setIndex(indices);
      surfaceGeometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
    } else {
      surfaceGeometry.computeVertexNormals();
    }
    surfaceGeometry.computeBoundingSphere();
    replaceGeometry(mesh, surfaceGeometry);

    const edgeGeometry = new THREE.BufferGeometry();
    edgeGeometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(edgePositions, 3),
    );
    replaceGeometry(edges, edgeGeometry);

    const hingeGeometry = new THREE.BufferGeometry();
    hingeGeometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(hingePositions, 3),
    );
    replaceGeometry(hingeLines, hingeGeometry);

    const centrelineGeometry = new THREE.BufferGeometry().setFromPoints(points);
    replaceGeometry(centreline, centrelineGeometry);

    while (handleGroup.children.length > model.n) {
      handleGroup.remove(handleGroup.children.at(-1));
    }
    while (handleGroup.children.length < model.n) {
      const handle = new THREE.Mesh(handleGeometry, handleMaterial);
      handle.castShadow = true;
      handle.userData.vertex = handleGroup.children.length;
      handleGroup.add(handle);
    }
    const handleScale = !studio.fittedWidth ? 1
      : Math.min(1, 0.6 * width / handleGeometry.parameters.radius);
    handleGroup.children.forEach((handle, index) => {
      handle.position.copy(points[index]);
      handle.scale.setScalar(handleScale);
    });
    highlightHandles();
    const inspectingContact = showPrint && Boolean(printState.contactWitness);
    const designing = showPrint && !element("printPanel").hidden;
    centreline.visible = controls.centreline.checked && !inspectingContact && !designing;
    hingeLines.visible = controls.showHinges.checked && !inspectingContact && !designing;
    handleGroup.visible = controls.handles.checked && !inspectingContact && !designing;
    controls.handles.disabled = inspectingContact;
    surfaceMaterial.opacity = Number(controls.opacity.value);
    // Give the double-sided ribbon a small depth offset in the shadow map.
    keyLight.shadow.bias = showRibbon ? -0.0003 : 0;
    mesh.visible = !showPrint;
    edges.visible = !showPrint;
    studio.printGroup.visible = showPrint && !fdm?.active;
    if (fdm) fdm.group.visible = showPrint && fdm.active;
    if (showPrint) {
      if (fdm?.active) fdm.update(display, curvatureScale);
      else studio.updatePrintInstances(display, curvatureScale);
    }
    studio.updatePrintContactOverlay();
    studio.updateDiagnostics();
  }

  function updateConservedAxis() {
    const { model } = studio;
    const show = element("showConservedAxis");
    const circle = studio.exactCircleForPose();
    show.disabled = !circle;
    const axis = show.checked && circle && window.KaleidocycleAxialLab.axisGeometry(circle, model);
    if (axisLine.visible || axis) requestRender();
    axisLine.visible = Boolean(axis);
    if (!axis) return;
    const vertices = model.configuration.vertices.slice(0, model.n).map(threeVector);
    const centre = vertices.reduce((sum, v) => sum.add(v), new THREE.Vector3()).divideScalar(model.n);
    const direction = threeVector(axis.direction);
    const point = threeVector(axis.point);
    const heights = vertices.map((v) => v.sub(point).dot(direction));
    const ends = [Math.min(...heights) - 0.7, Math.max(...heights) + 0.7].map((height) => {
      const endpoint = point.clone().addScaledVector(direction, height).sub(centre);
      return threeVector(rotate(displayRotation, endpoint.toArray()));
    });
    replaceGeometry(axisLine, new THREE.BufferGeometry().setFromPoints(ends));
  }

  // ---------------------------------------------------------------------
  // Camera
  // ---------------------------------------------------------------------

  function updateCamera() {
    const { yaw, pitch, distance, target } = cameraState;
    const cosine = Math.cos(pitch);
    camera.position.set(
      target.x + distance * cosine * Math.sin(yaw),
      target.y + distance * Math.sin(pitch),
      target.z + distance * cosine * Math.cos(yaw),
    );
    camera.lookAt(target);
    studio.updatePrintContactOverlay();
    requestRender();
  }

  function preferredViewDirection(vertices) {
    const points = vertices.map(threeVector);
    const areaNormal = new THREE.Vector3();
    for (let index = 0; index + 1 < points.length; index += 1) {
      areaNormal.add(
        new THREE.Vector3().crossVectors(points[index], points[index + 1]),
      );
    }
    if (areaNormal.lengthSq() < 1e-10) {
      return new THREE.Vector3(0.63, 0.33, 0.68).normalize();
    }
    areaNormal.normalize();
    const tangent = new THREE.Vector3();
    for (let index = 0; index + 1 < points.length; index += 1) {
      tangent.copy(points[index + 1]).sub(points[index]);
      tangent.addScaledVector(areaNormal, -tangent.dot(areaNormal));
      if (tangent.lengthSq() > 1e-10) break;
    }
    tangent.normalize();
    const side = new THREE.Vector3().crossVectors(areaNormal, tangent).normalize();
    const result = areaNormal
      .multiplyScalar(0.86)
      .addScaledVector(tangent, 0.38)
      .addScaledVector(side, 0.18)
      .normalize();
    if (result.y < 0) {
      result.multiplyScalar(-1);
    }
    result.y += 0.16;
    result.normalize();
    return result;
  }

  // Keep the user's zoom relative to the fitted view when the dock opens.
  let fitRadius = 2;
  function fittedDistance(aspect) {
    const halfWidth = Math.max(0.05, aspect) * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    if (printBed) return printBed.span * Math.max(2.23, 0.73 / halfWidth);
    return Math.max(7.5, fitRadius * 3.65, fitRadius * 1.35 / halfWidth);
  }

  function resetCamera() {
    const centred = displayedPoints || (studio.model ? studio.model.displayVertices() : [[0, 0, 0]]);
    const radius = Math.max(2, ...centred.map((point) => Math.hypot(...point)));
    const view = preferredViewDirection(centred);
    cameraState.yaw = Math.atan2(view.x, view.z);
    cameraState.pitch = Math.asin(THREE.MathUtils.clamp(view.y, -1, 1));
    fitRadius = radius;
    cameraState.distance = fittedDistance(camera.aspect);
    cameraState.target.set(0, 0, 0);
    floorHeight = -Math.max(3.25, radius * 1.08);
    if (printBed) {
      cameraState.yaw = 0;
      cameraState.pitch = 1.03;
    }
    positionFloor();
    updateCamera();
  }

  // ---------------------------------------------------------------------
  // Pointer interaction
  // ---------------------------------------------------------------------

  function pointerCoordinates(event) {
    const rectangle = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rectangle.left) / rectangle.width) * 2 - 1;
    pointer.y = -((event.clientY - rectangle.top) / rectangle.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    return rectangle;
  }

  function pickHandle(event) {
    if (!handleGroup.visible && studio.printState.enabled) return null;
    const rect = pointerCoordinates(event);
    if (handleGroup.visible) {
      const hit = raycaster.intersectObjects(handleGroup.children, false)[0];
      if (hit) return hit.object;
    }
    // A tap may inspect a vertex even when dragging is disabled.
    let nearest = null;
    let bestDistance = (event.pointerType === "touch" ? 18 : 8) ** 2;
    for (const handle of handleGroup.children) {
      const point = handle.position.clone().project(camera);
      if (point.z < -1 || point.z > 1) continue;
      const dx = (point.x - pointer.x) * rect.width / 2;
      const dy = (point.y - pointer.y) * rect.height / 2;
      const distance = dx * dx + dy * dy;
      if (distance < bestDistance) {
        bestDistance = distance;
        nearest = handle;
      }
    }
    return nearest;
  }

  function zoomBy(factor) {
    const far = Math.max(60, 2 * fittedDistance(camera.aspect));
    cameraState.distance = THREE.MathUtils.clamp(cameraState.distance * factor, 2, far);
    updateCamera();
  }

  function separation() {
    const [a, b] = pointers.values();
    return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
  }

  function finishDrag() {
    if (pointerState.mode !== "vertex") return;
    if (studio.pendingDragTarget !== null) {
      studio.model.dragVertex(pointerState.vertex, studio.pendingDragTarget);
      studio.pendingDragTarget = null;
      studio.invalidatePrintContacts();
      markEdited();
    }
    // Restoration is only linear at a torsion extremum.
    const restored = studio.model.project(96);
    studio.setEditState(restored ? "Constraints restored" : "Closure not restored", restored ? "" : "warn");
    pointerState.vertex = -1;
    pointerState.mode = null;
    rebuildGeometry();
    studio.history?.commit("Move vertex");
  }

  function startPointer(event) {
    if (event.button !== 0 || !studio.model) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event);
    if (pointers.size > 1) {
      finishDrag();
      candidate = null;
      pointerState.mode = "pinch";
      return;
    }
    candidate = event.currentTarget === canvas ? pickHandle(event) : null;
    // Wait for actual movement before stopping playback or mutating a pose.
    pointerState.mode = "press";
    pointerState.x = event.clientX;
    pointerState.y = event.clientY;
  }

  function setHovered(hit) {
    const index = hit?.userData.vertex ?? -1;
    if (index === pointerState.hovered) return;
    pointerState.hovered = index;
    canvas.style.cursor = hit ? handleGroup.visible ? "grab" : "pointer" : "default";
    if (studio.selectedVertex < 0) preview(index);
    else highlightHandles();
  }

  function movePointer(event) {
    if (!pointers.has(event.pointerId)) {
      if (!pointers.size && event.pointerType === "mouse" && event.currentTarget === canvas) setHovered(pickHandle(event));
      return;
    }
    if (pointerState.mode === "pinch") {
      const distance = pointers.size === 2 && separation();
      pointers.set(event.pointerId, event);
      if (distance) zoomBy(distance / separation());
      return;
    }
    pointers.set(event.pointerId, event);
    const dx = event.clientX - pointerState.x, dy = event.clientY - pointerState.y;
    if (pointerState.mode === "press") {
      if (Math.hypot(dx, dy) < (event.pointerType === "touch" ? 8 : 4)) return;
      event.currentTarget.style.cursor = "grabbing";
      if (candidate && handleGroup.visible) {
        studio.setRunning(false);
        optimizer.reset();
        studio.history?.begin("Move vertex", "vertex");
        pointerState.mode = "vertex";
        pointerState.vertex = candidate.userData.vertex;
        const normal = camera.getWorldDirection(new THREE.Vector3());
        pointerState.plane.setFromNormalAndCoplanarPoint(normal, candidate.position);
        studio.setEditState("Moving vertex " + pointerState.vertex, "busy");
        selectVertex(pointerState.vertex);
      } else pointerState.mode = "orbit";
    }
    if (pointerState.mode === "orbit") {
      pointerState.x = event.clientX;
      pointerState.y = event.clientY;
      cameraState.yaw -= dx * 0.007;
      cameraState.pitch = THREE.MathUtils.clamp(cameraState.pitch + dy * 0.006, -1.35, 1.35);
      updateCamera();
    } else if (pointerState.mode === "vertex") {
      pointerCoordinates(event);
      const target = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(pointerState.plane, target)) {
        studio.pendingDragTarget = rotateBack(displayRotation, target.toArray());
      }
    }
  }

  function endPointer(event) {
    if (!pointers.delete(event.pointerId)) return;
    // Keep the remaining finger in pinch mode until all contacts lift. It
    // cannot accidentally sculpt or select a vertex when the pinch ends.
    if (pointers.size) return;
    if (pointerState.mode === "press" && event.type === "pointerup" && event.currentTarget === canvas) {
      selectVertex(candidate?.userData.vertex ?? -1);
    }
    finishDrag();
    candidate = null;
    pointerState.mode = null;
    reference.style.cursor = "grab";
    canvas.style.cursor = "default";
    setHovered(null);
  }

  // Both sides of a comparison control the same camera. Only the live
  // canvas may pick or move a vertex.
  for (const view of [canvas, reference]) {
    view.addEventListener("pointerdown", startPointer);
    view.addEventListener("pointermove", movePointer);
    view.addEventListener("pointerup", endPointer);
    view.addEventListener("pointercancel", endPointer);
    view.addEventListener("lostpointercapture", endPointer);
    view.addEventListener("pointerleave", () => { if (!pointers.size) setHovered(null); });
    view.addEventListener("contextmenu", (event) => event.preventDefault());
    view.addEventListener("wheel", (event) => {
      event.preventDefault();
      zoomBy(Math.exp(event.deltaY * 0.0012));
    }, { passive: false });
  }

  window.addEventListener("keydown", (event) => {
    if (!studio.model || event.metaKey || event.ctrlKey || event.altKey ||
        document.querySelector("dialog[open]") || event.target.closest?.("textarea, select, [contenteditable]")) return;
    if (event.key === "Escape" && !document.body.classList.contains("presenting")) selectVertex(-1);
    if (event.target.tagName === "INPUT") return;
    if (event.key === "+" || event.key === "=" || event.key === "-") {
      event.preventDefault();
      zoomBy(event.key === "-" ? 1.18 : 1 / 1.18);
    }
  });

  controls.colourMode.addEventListener("change", rebuildGeometry);
  controls.ribbonWidth.addEventListener("input", () => {
    if (!studio.fittedWidth) ordinaryWidth.value = controls.ribbonWidth.value;
    updateWidthLabel();
    rebuildGeometry();
  });
  controls.opacity.addEventListener("input", () => {
    controls.opacityValue.textContent = Number(controls.opacity.value).toFixed(2);
    surfaceMaterial.opacity = Number(controls.opacity.value);
  });
  controls.handles.addEventListener("change", () => {
    pointerState.hovered = -1;
    renderer.domElement.style.cursor = "default";
    studio.setEditState(controls.handles.checked ? "Drag a white vertex to edit" : "Vertex dragging off");
    rebuildGeometry();
  });
  [controls.centreline, controls.showHinges, controls.stabilise].forEach(
    (control) => control.addEventListener("change", rebuildGeometry),
  );
  controls.resetView.addEventListener("click", resetCamera);

  function resizeRenderer() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    cameraState.distance *= fittedDistance(width / height) / fittedDistance(camera.aspect);
    camera.aspect = width / height;
    // Leave room for the title and readouts on short screens. The default
    // view of a large ring occupies about three quarters of the canvas.
    const compact = document.body.classList.contains("compact-panel");
    camera.zoom = compact ? 1 : THREE.MathUtils.clamp((height - 130) / (0.75 * height), .76, 1);
    camera.updateProjectionMatrix();
    updateCamera();
  }

  Object.assign(studio, { renderer, renderFrame, requestRender, scene, floor, grid, camera, modelGroup, cameraState, pointerState,
    selectedVertex: -1, selectVertex, selectByKey, previewVertex: preview, inspectedVertex, finishDrag,
    displayRotation: () => displayRotation.slice(),
    threeVector, linkColours, onPrintBed: () => !!printBed, resetDisplay, rebuildGeometry, updateConservedAxis, updateCamera,
    resetCamera, resizeRenderer, fittedDistance });
})(window.KaleidocycleStudio);

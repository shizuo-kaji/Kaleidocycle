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
  let profileVertex = -1;
  const marker = element("profileVertex");
  function pointToVertex(index) {
    if (index === profileVertex) return;
    profileVertex = index;
    requestRender();
  }

  function renderFrame(always = false) {
    if (!renderRequested && !always) return;
    renderRequested = false;
    renderer.render(scene, camera);
    marker.hidden = true;
    const point = studio.lastDisplay?.points[profileVertex];
    if (point && studio.analysisVisible() && !studio.printState.contactWitness) {
      const p = threeVector(point).project(camera);
      if (Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) <= 1) {
        marker.hidden = false;
        marker.style.left = `${(1 + p.x) * renderer.domElement.clientWidth / 2}px`;
        marker.style.top = `${(1 - p.y) * renderer.domElement.clientHeight / 2}px`;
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
      opacity: 0.52,
    }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -3.25;
  floor.receiveShadow = true;
  scene.add(floor);

  const grid = new THREE.GridHelper(18, 18, 0x314038, 0x202a25);
  grid.position.y = -3.23;
  grid.material.transparent = true;
  grid.material.opacity = 0.28;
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
  const handleGeometry = new THREE.SphereGeometry(0.105, 20, 14);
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
  modelGroup.add(mesh, edges, centreline, hingeLines, handleGroup, axisLine);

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

  // The display-only rotation that removes rigid drift (raw → displayed).
  const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  let displayRotation = IDENTITY.slice();
  let displayReference = null;
  let displayedPoints = null;

  function resetDisplay() {
    displayRotation = IDENTITY.slice();
    displayReference = null;
    displayedPoints = null;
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

  const paletteStart = new THREE.Color(0x84d6b0);
  const paletteMiddle = new THREE.Color(0xc9f28c);
  const paletteEnd = new THREE.Color(0x73a9de);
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
    floor.position.y = printBed ? -printBed.height - 0.001 : floorHeight;
    grid.position.y = floor.position.y + (printBed ? 0.0005 : 0.02);
    grid.scale.setScalar(printBed ? printBed.grid : 1);
    floor.material.opacity = printBed ? 0.29 : 0.52;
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
        index === pointerState.hovered || index === pointerState.vertex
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

  function resetCamera() {
    const centred = displayedPoints || (studio.model ? studio.model.displayVertices() : [[0, 0, 0]]);
    const radius = Math.max(2, ...centred.map((point) => Math.hypot(...point)));
    const view = preferredViewDirection(centred);
    cameraState.yaw = Math.atan2(view.x, view.z);
    cameraState.pitch = Math.asin(THREE.MathUtils.clamp(view.y, -1, 1));
    // Fit the ring horizontally as well, for narrow (portrait) viewports.
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const halfWidth = Math.max(0.05, camera.aspect) * halfHeight;
    cameraState.distance = Math.max(7.5, radius * 3.65, (radius * 1.35) / halfWidth);
    cameraState.target.set(0, 0, 0);
    floorHeight = -Math.max(3.25, radius * 1.08);
    if (printBed) {
      cameraState.yaw = 0;
      cameraState.pitch = 1.03;
      cameraState.distance = printBed.span * Math.max(2.23, 0.73 / halfWidth);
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
    if (!handleGroup.visible) return null;
    const rect = pointerCoordinates(event);
    const hit = raycaster.intersectObjects(handleGroup.children, false)[0];
    if (hit || !studio.fittedWidth) return hit?.object || null;
    // Narrow ribbons retain a screen-space target for dragging.
    let nearest = null;
    let bestDistance = (event.pointerType === "touch" ? 10 : 6) ** 2;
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

  renderer.domElement.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !studio.model) return;
    const hit = pickHandle(event);
    renderer.domElement.setPointerCapture(event.pointerId);
    pointerState.x = event.clientX;
    pointerState.y = event.clientY;
    if (hit) {
      studio.setRunning(false);
      optimizer.reset();
      pointerState.mode = "vertex";
      pointerState.vertex = hit.userData.vertex;
      const normal = camera.getWorldDirection(new THREE.Vector3());
      pointerState.plane.setFromNormalAndCoplanarPoint(normal, hit.position);
      renderer.domElement.style.cursor = "grabbing";
      studio.setEditState(`Moving vertex ${pointerState.vertex}`, "busy");
      rebuildGeometry();
    } else {
      pointerState.mode = "orbit";
      renderer.domElement.style.cursor = "grabbing";
    }
  });

  renderer.domElement.addEventListener("pointermove", (event) => {
    if (pointerState.mode === "orbit") {
      const dx = event.clientX - pointerState.x;
      const dy = event.clientY - pointerState.y;
      pointerState.x = event.clientX;
      pointerState.y = event.clientY;
      cameraState.yaw -= dx * 0.007;
      cameraState.pitch = Math.max(
        -1.35,
        Math.min(1.35, cameraState.pitch + dy * 0.006),
      );
      updateCamera();
      return;
    }
    if (pointerState.mode === "vertex") {
      pointerCoordinates(event);
      const target = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(pointerState.plane, target)) {
        // Handles are shown in display coordinates; edit in model coordinates.
        studio.pendingDragTarget = rotateBack(displayRotation, target.toArray());
      }
      return;
    }
    const hit = pickHandle(event);
    const nextHovered = hit ? hit.userData.vertex : -1;
    if (nextHovered !== pointerState.hovered) {
      pointerState.hovered = nextHovered;
      renderer.domElement.style.cursor = hit ? "grab" : "default";
      highlightHandles();
    }
  });

  function endPointer(event) {
    if (pointerState.mode === "vertex" && pointerState.vertex >= 0) {
      if (studio.pendingDragTarget !== null) {
        studio.model.dragVertex(pointerState.vertex, studio.pendingDragTarget);
        studio.pendingDragTarget = null;
        studio.invalidatePrintContacts();
        markEdited();
      }
      // Run the restoration to convergence: it is only linear at a torsion extremum.
      const restored = studio.model.project(96);
      studio.setEditState(restored ? "Constraints restored" : "Closure not restored", restored ? "" : "warn");
    }
    pointerState.mode = null;
    pointerState.vertex = -1;
    renderer.domElement.style.cursor = "default";
    if (renderer.domElement.hasPointerCapture(event.pointerId)) {
      renderer.domElement.releasePointerCapture(event.pointerId);
    }
    rebuildGeometry();
  }
  renderer.domElement.addEventListener("pointerup", endPointer);
  renderer.domElement.addEventListener("pointercancel", endPointer);
  renderer.domElement.addEventListener("contextmenu", (event) => event.preventDefault());
  renderer.domElement.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      cameraState.distance = Math.max(
        3,
        Math.min(60, cameraState.distance * Math.exp(event.deltaY * 0.0012)),
      );
      updateCamera();
    },
    { passive: false },
  );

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
    const width = viewport.clientWidth;
    const height = renderer.domElement.clientHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    // Leave room for the title and readouts on short screens. The default
    // view of a large ring occupies about three quarters of the canvas.
    camera.zoom = THREE.MathUtils.clamp((height - 140) / (0.75 * Math.max(1, height)), 0.75, 1);
    camera.updateProjectionMatrix();
    studio.updatePrintContactOverlay();
    requestRender();
  }

  Object.assign(studio, { renderer, renderFrame, pointToVertex, camera, modelGroup, cameraState, pointerState,
    threeVector, linkColours, onPrintBed: () => !!printBed, resetDisplay, rebuildGeometry, updateConservedAxis, updateCamera,
    resetCamera, resizeRenderer });
})(window.KaleidocycleStudio);

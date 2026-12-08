(function initialiseStudio() {
  "use strict";

  const THREE = window.THREE;
  const Mathematics = window.Kaleidocycle;
  const Families = window.KaleidocycleFamilies;
  const Stationary = window.KaleidocycleStationary;
  const Print = window.KaleidocyclePrint;
  const staticFallback = window.KALEIDOCYCLE_SAMPLE_FALLBACK;
  const webDirectory = new URL(".", window.location.href);
  const servedFromWebDirectory = /\/web\/$/.test(webDirectory.pathname);
  const dataBaseUrl = new URL(
    servedFromWebDirectory ? "../data/kaleidocycles/" : "./data/kaleidocycles/",
    webDirectory,
  );
  const element = (id) => document.getElementById(id);
  const viewport = element("viewport");
  const analysisPanel = element("analysisPanel");
  const analysisWorkspace = element("analysisWorkspace");
  const viewportAnalysis = element("viewportAnalysis");
  const viewportAnalysisToggle = element("toggleViewportAnalysis");
  const analysisVisible = () => !analysisPanel.hidden || !viewportAnalysis.hidden;

  if (!THREE || !Mathematics || !Families) {
    const fatal = element("fatalError");
    fatal.textContent =
      "The local application files are incomplete. Check sim.js, families.js and web/vendor/.";
    fatal.classList.add("visible");
    return;
  }

  const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  let samples = {};
  let catalogue = { default: null, samples: [] };
  let sampleSource = "data/";

  const controls = {
    browse: element("browseExamples"),
    open: element("openFile"),
    export: element("exportFile"),
    file: element("fileInput"),
    description: element("modelDescription"),
    comment: element("exampleComment"),
    commentPreview: element("commentPreview"),
    chips: element("modelChips"),
    labCriticalTab: element("labCriticalTab"),
    labKnotTab: element("labKnotTab"),
    labCritical: element("labCritical"),
    labKnot: element("labKnot"),
    labN: element("labN"),
    labNValue: element("labNValue"),
    labWinding: element("labWinding"),
    labLevel: element("labLevel"),
    labMirror: element("labMirror"),
    labCells: element("labCells"),
    labTurns: element("labTurns"),
    labKnotMirror: element("labKnotMirror"),
    labInfo: element("labInfo"),
    labGenerate: element("labGenerate"),
    labPrincipal: element("labPrincipal"),
    phase: element("phase"),
    phaseValue: element("phaseValue"),
    flowKind: element("flowKind"),
    flowOrder: element("flowOrder"),
    flowOrderValue: element("flowOrderValue"),
    flowHint: element("flowHint"),
    flowRate: element("flowRate"),
    flowRateValue: element("flowRateValue"),
    play: element("playFlow"),
    reverse: element("reverseFlow"),
    step: element("stepFlow"),
    torsion: element("torsion"),
    torsionValue: element("torsionValue"),
    resetShape: element("resetShape"),
    setInitial: element("setInitial"),
    mirror: element("mirrorShape"),
    analysisButtons: {
      profile: element("analysisProfile"),
      portrait: element("analysisPortrait"),
      closing: element("analysisClosing"),
      spectrum: element("analysisSpectrum"),
    },
    analysisCanvas: element("analysisCanvas"),
    analysisHint: element("analysisHint"),
    analysisTag: element("analysisTag"),
    surfaceStyle: element("surfaceStyle"),
    colourMode: element("colourMode"),
    ribbonWidth: element("ribbonWidth"),
    widthValue: element("widthValue"),
    opacity: element("surfaceOpacity"),
    opacityValue: element("opacityValue"),
    centreline: element("showCentreline"),
    hinges: element("showHinges"),
    handles: element("showHandles"),
    stabilise: element("stabilise"),
    resetView: element("resetView"),
    autoRotate: element("autoRotate"),
    capture: element("captureView"),
    record: element("recordView"),
    copyLink: element("copyLink"),
    help: element("toggleHelp"),
    helpOverlay: element("helpOverlay"),
    printCard: element("printCard"),
    printTag: element("printTag"),
    printShow: element("printShow"),
    printWidth: element("printWidth"),
    printEdge: element("printEdge"),
    printThickness: element("printThickness"),
    printHinge: element("printHinge"),
    printRing: element("printRing"),
    printPinFit: element("printPinFit"),
    printPinTurn: element("printPinTurn"),
    printKnuckleGap: element("printKnuckleGap"),
    printEdgeGap: element("printEdgeGap"),
    printSnapGap: element("printSnapGap"),
    printRingGap: element("printRingGap"),
    printMinClearance: element("printMinClearance"),
    printInfo: element("printInfo"),
    printPlate: element("printPlate"),
    printLink: element("printLink"),
    printAssembly: element("printAssembly"),
    printCheck: element("printCheck"),
    printClosest: element("printClosest"),
    printStatus: element("printStatus"),
  };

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
  const hinges = new THREE.LineSegments(new THREE.BufferGeometry(), hingeMaterial);
  const handleGroup = new THREE.Group();
  const axisLine = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: 0xf1bc6a}));
  axisLine.visible = false;
  modelGroup.add(mesh, edges, centreline, hinges, handleGroup, axisLine);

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
  let geometricSurface = controls.surfaceStyle.value;
  let lastDisplay = null;

  let model;
  let modelMetadata = {};
  let axialLab, censusLab, continuumLab, hessianLab;
  let spectrumReference = null;
  let flowConstantsPose = null;
  let flowConstantsTime = 0;
  let comparedConfiguration = null;
  let configurationChart = null;
  let alternateMirrorComment = "";
  let currentSampleKey = "";
  let running = false;
  let direction = 1;
  const flowTimePerSecond = 0.55;
  // On a critical circle a flow is shown at no more than this many turns of
  // the phase per second; the flow time then advances more slowly.
  const maxTurnsPerSecond = 2;
  const maxSolverStep = 0.008;
  let lastFrameTime = performance.now();
  let projectionCounter = 0;
  let pendingTorsion = null;
  let torsionReleased = false;
  let pendingDragTarget = null;
  let pendingPhase = null;
  let toastTimer;
  let currentFileName = "kaleidocycle";
  let autoRotate = false;
  let analysisMode = "profile";
  let labMode = "critical";
  let recorder = null;

  // Exact family behind the current model, if any (drives the phase slider).
  let currentCircle = null;
  let currentPhase = 0;
  // The phase at which the current library sample was saved.
  let samplePhase = 0;
  let generatedSource = null;
  // The exact family and catalogue invariants describe the source configuration.
  let poseEdit = "";
  let initialPoseEdit = "";
  let optimizationStartEdit = "";
  const optimizer = window.KaleidocycleOptimizer.create({
    getModel: () => model,
    isVisible: () => analysisVisible() && element("analysisView").value === "optimisation",
    onStart(isResume) {
      setRunning(false);
      pendingPhase = null;
      pendingTorsion = null;
      if (!isResume) optimizationStartEdit = poseEdit;
    },
    onChange() { showEditedPose("optimized"); },
    onRestore() { showEditedPose(optimizationStartEdit); },
  });
  const ordinaryWidth = {
    min: controls.ribbonWidth.min, max: controls.ribbonWidth.max,
    step: controls.ribbonWidth.step, value: controls.ribbonWidth.value,
  };
  let fittedWidth = false;

  // Display-only rotation that removes rigid drift (raw → displayed).
  let displayRotation = IDENTITY.slice();
  let displayReference = null;
  let displayedPoints = null;

  const closingCurveCache = new Map();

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

  function toast(message) {
    const target = element("toast");
    target.textContent = message;
    target.classList.add("visible");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => target.classList.remove("visible"), 2600);
  }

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
        catalogue = await catalogueResponse.json();
        const records = await Promise.all(
          catalogue.samples.map(async (entry) => {
            const response = await fetch(new URL(entry.file, dataBaseUrl));
            if (!response.ok) {
              throw new Error(`${entry.file} returned ${response.status}`);
            }
            return [entry.name, await response.json()];
          }),
        );
        samples = Object.fromEntries(records);
        sampleSource = "data/";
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
    catalogue = staticFallback.catalogue;
    samples = staticFallback.samples;
    sampleSource = "static fallback";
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
    else colour = gradient(index, model.n);
    return [colour, colour, colour, colour];
  }

  function displayGeometry() {
    const raw = model.displayVertices();
    const rawBinormals = model.configuration.frames.map((frame) => [
      frame[2], frame[5], frame[8],
    ]);
    if (!controls.stabilise.checked) {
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
    if (!model) return;
    requestRender();
    if (printState.contactWitness && printState.contactWitness.configuration !== model.configuration) {
      printState.contactWitness = null;
    }
    const positions = [];
    const normals = [];
    const indices = [];
    const colours = [];
    const edgePositions = [];
    const hingePositions = [];
    const display = displayGeometry();
    displayedPoints = display.points;
    lastDisplay = display;
    const points = display.points.map(threeVector);
    const binormals = display.binormals.map(threeVector);
    const width = Number(controls.ribbonWidth.value);
    const showPrint = printState.enabled && Boolean(printState.unit) && !printState.error;
    const showRibbon = geometricSurface === "ribbon" && !showPrint;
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
    replaceGeometry(hinges, hingeGeometry);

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
    const handleScale = !fittedWidth ? 1
      : Math.min(1, 0.6 * width / handleGeometry.parameters.radius);
    handleGroup.children.forEach((handle, index) => {
      handle.position.copy(points[index]);
      handle.scale.setScalar(handleScale);
    });
    highlightHandles();
    const inspectingContact = showPrint && Boolean(printState.contactWitness);
    centreline.visible = controls.centreline.checked && !inspectingContact;
    hinges.visible = controls.hinges.checked && !inspectingContact;
    handleGroup.visible = controls.handles.checked && !inspectingContact;
    surfaceMaterial.opacity = Number(controls.opacity.value);
    // Give the double-sided ribbon a small depth offset in the shadow map.
    keyLight.shadow.bias = showRibbon ? -0.0003 : 0;
    mesh.visible = !showPrint;
    edges.visible = !showPrint;
    printGroup.visible = showPrint;
    if (showPrint) updatePrintInstances(display, curvatureScale);
    updatePrintContactOverlay();
    updateDiagnostics();
  }

  // ---------------------------------------------------------------------------
  // 3D print: twisted-plate links built in the browser with manifold-3d.

  const PRINT_ENGINE_URL = "vendor/manifold-classic.js";
  const printMatrix = new THREE.Matrix4();
  const nextTask = () => new Promise((resolve) => setTimeout(resolve, 0));

  function printNumber(input, fallback) {
    if (input.disabled) return undefined;
    if (input.validity.badInput) return NaN;
    if (input.value === "") return fallback;
    return input.valueAsNumber;
  }

  function printOverrides() {
    const defaults = Print.DEFAULTS;
    return {
      ribbon_width: printNumber(controls.printWidth, defaults.ribbon_width),
      edge_length: printNumber(controls.printEdge, defaults.edge_length),
      body_thickness: printNumber(controls.printThickness, defaults.body_thickness),
      hinge_type: controls.printHinge.value,
      with_ring: controls.printRing.checked,
      pin_fit_clearance: printNumber(controls.printPinFit, defaults.pin_fit_clearance),
      pin_clearance: printNumber(controls.printPinTurn, defaults.pin_clearance),
      hinge_gap: printNumber(controls.printKnuckleGap, null),
      gap: printNumber(controls.printEdgeGap, defaults.gap),
      snap_gap: printNumber(controls.printSnapGap, defaults.snap_gap),
      ring_gap: printNumber(controls.printRingGap, defaults.ring_gap),
    };
  }

  function printContactLimit() {
    const limit = controls.printMinClearance.valueAsNumber;
    return Number.isFinite(limit) && limit > 0 ? limit : null;
  }

  function printGapText(gap, limit) {
    if (gap > 0 && gap < 0.01) return `${gap.toPrecision(2)} mm`;
    const rounded = gap.toFixed(2);
    return gap < limit && Number(rounded) >= limit ? `< ${limit} mm` : `${rounded} mm`;
  }

  function invalidatePrintContacts() {
    printState.contactRevision++;
    if (printState.checking || printState.checked || printState.closestApproach) {
      printState.contactNotice = "Run Check contacts again to update the result.";
      setPrintStatus(printState.contactNotice);
    }
    printState.checked = false;
    printState.contactWitness = null;
    printState.closestApproach = null;
    controls.printClosest.disabled = true;
  }

  function syncPrintFitFields() {
    const pins = controls.printHinge.value === "pin";
    for (const [input, active] of [
      [controls.printPinFit, pins], [controls.printPinTurn, pins],
      [controls.printSnapGap, !pins], [controls.printRingGap, controls.printRing.checked],
    ]) {
      input.closest("label").hidden = !active;
      input.disabled = !active;
    }
    const gap = Print.CONSTANTS.default_hinge_gap[controls.printHinge.value];
    controls.printKnuckleGap.placeholder = `Auto (${gap})`;
  }

  function setPrintTag(text) {
    controls.printTag.textContent = text;
  }

  function setPrintStatus(text, isError = false) {
    controls.printStatus.textContent = text;
    controls.printStatus.classList.toggle("error", isError);
  }

  function showPrintSettingsStatus() {
    const validLimit = printContactLimit() !== null;
    controls.printMinClearance.setAttribute("aria-invalid", String(!validLimit));
    if (printState.error) setPrintStatus(`Cannot build the link: ${printState.error}.`, true);
    else if (!validLimit) setPrintStatus("Enter a minimum contact clearance greater than 0 mm.", true);
    else setPrintStatus(printState.contactNotice);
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

  function currentPlacements(display = lastDisplay) {
    return Print.linkPlacements(display.points, display.binormals);
  }

  function printKey(overrides, alpha) {
    return JSON.stringify({ ...overrides, alpha: Math.round(alpha * 1e5) });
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
    if (!unit || !model) return;
    Object.entries(unit.meshes).forEach(([part, arrays]) => {
      const instanced = new THREE.InstancedMesh(
        geometryFromMesh(arrays),
        printMaterials[part],
        model.n,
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
    if (printState.instances.plate?.instanceMatrix.count !== model.n) createPrintMeshes();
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
    if (Math.abs(placements[0].alpha - unit.alpha) > 2e-4) schedulePrintBuild();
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
    const width = viewport.clientWidth, height = viewport.clientHeight;
    camera.updateMatrixWorld();
    const anchors = pair.map((i) => {
      const p = threeVector(lastDisplay.points[i]).lerp(threeVector(lastDisplay.points[i + 1]), 0.5).project(camera);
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
    if (!model || !lastDisplay) return null;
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
    if (!model) return null;
    if (!lastDisplay) rebuildGeometry();
    const key = printKey(printOverrides(), currentPlacements()[0].alpha);
    if (!printState.error && printState.unit?.key === key) {
      updatePrintInfo();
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
    const mm = (value) => `${Number(value.toFixed(2))}`;
    const hinge = cfg.usesPins
      ? `pin bores ${mm(2 * cfg.fixedBoreRadius)} / ${mm(2 * cfg.freeBoreRadius)} mm`
      : `${mm(cfg.cone_diameter)} mm snap-in cones`;
    controls.printInfo.hidden = false;
    controls.printInfo.textContent =
      `μ = ${cfg.torsionDegrees.toFixed(2)}° · link ${mm(cfg.ribbon_width)} × ${mm(cfg.edge_length)} mm, ` +
      `${mm(cfg.body_thickness)} mm plate · ${hinge}, knuckle gap ${mm(cfg.hingeGap)} mm · ` +
      `${unit.triangles.toLocaleString("en-GB")} triangles, ${Math.round(unit.millis)} ms`;
  }

  function setPrintEnabled(enabled) {
    printState.enabled = enabled;
    controls.printShow.checked = enabled;
    controls.surfaceStyle.value = enabled ? "print" : geometricSurface;
    if (enabled) {
      setPrintTag(printState.unit ? "Live" : "Loading…");
      ensurePrintUnit().then((unit) => {
        if (!unit && printState.enabled && !printState.builder) {
          setPrintEnabled(false);
          toast(printState.error || "Could not build the printable links.");
        }
      }).catch((error) => {
        if (printState.enabled) {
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
    const orientation = model.sign > 0 ? "oriented" : "anti_oriented";
    const name = currentFileName && currentFileName !== "kaleidocycle"
      ? currentFileName
      : `k${model.n}_${orientation}`;
    return name.replace(/[^\w.-]+/g, "_");
  }

  async function withPrintUnit(label, action) {
    const buttons = [controls.printPlate, controls.printLink, controls.printAssembly, controls.printCheck];
    buttons.forEach((button) => { button.disabled = true; });
    try {
      setPrintStatus(`${label}…`);
      await nextTask();
      const unit = await ensurePrintUnit();
      if (!unit) return;
      await action(unit);
    } catch (error) {
      console.error(error);
      setPrintStatus(error instanceof Error ? error.message : String(error), true);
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
    return withPrintUnit("Writing the print plate", async (unit) => {
      const parts = unitParts(unit);
      const objects = [{ key: "unit", name: "twisted_plate", parts }];
      const { lo, hi } = Print.bounds(parts.map((part) => part.mesh));
      let pinLength = 0;
      let pinWidth = 0;
      if (unit.meshes.pin) {
        const pinBox = Print.bounds([unit.meshes.pin]);
        pinLength = pinBox.hi[0] - pinBox.lo[0];
        pinWidth = pinBox.hi[1] - pinBox.lo[1];
        objects.push({ key: "pin", name: "hinge_pin", parts: [{ name: "pin", mesh: unit.meshes.pin }] });
      }
      const layout = Print.plateLayout(model.n, hi[0] - lo[0], hi[1] - lo[1], {
        pinCount: unit.meshes.pin ? model.n : 0,
        pinLength,
        pinWidth,
      });
      const items = [
        ...layout.units.map(([x, y]) => ({ key: "unit", x, y })),
        ...layout.pins.map(([x, y]) => ({ key: "pin", x, y })),
      ];
      const name = `${printBaseName()}_plate`;
      const bytes = await Print.threeMF({ title: name, objects, items });
      download(new Blob([bytes], { type: "model/3mf" }), `${name}.3mf`);
      const halfWidth = 0.5 * Math.max(hi[0] - lo[0], pinLength);
      const halfDepth = 0.5 * Math.max(hi[1] - lo[1], pinWidth);
      const xs = items.map((item) => item.x);
      const ys = items.map((item) => item.y);
      const span = Math.max(
        Math.max(...xs) + halfWidth - (Math.min(...xs) - halfWidth),
        Math.max(...ys) + halfDepth - (Math.min(...ys) - halfDepth),
      );
      setPrintStatus(
        `Saved ${name}.3mf: ${model.n} links${unit.meshes.pin ? ` and ${model.n} pins` : ""} ` +
          `around the centre of a 256 mm bed (${Math.ceil(span)} mm across).` +
          (span > 256 ? " The layout is larger than a 256 mm bed: print it in batches." : ""),
      );
    });
  }

  function exportPrintLink() {
    return withPrintUnit("Writing the link", async (unit) => {
      const name = `${printBaseName()}_unit`;
      const buffer = Print.stl(unitParts(unit).map((part) => part.mesh), name);
      download(new Blob([buffer], { type: "model/stl" }), `${name}.stl`);
      setPrintStatus(`Saved ${name}.stl (one link, in its printing orientation).`);
    });
  }

  function exportPrintAssembly() {
    return withPrintUnit("Writing the assembly", async (unit) => {
      const E = unit.cfg.edge_length;
      const zb = unit.cfg.zBottomHinge;
      const placements = Print.linkPlacements(
        lastDisplay.points.map((point) => point.map((value) => value * E)),
        lastDisplay.binormals,
      );
      const meshes = [];
      placements.forEach((placement) => {
        const matrix = Print.placementMatrix(placement, 1, zb);
        unitParts(unit).forEach((part) => meshes.push({ ...part.mesh, matrix }));
        if (unit.meshes.pin) {
          meshes.push({ ...unit.meshes.pin, matrix: Print.placementMatrix(placement, 1, zb, false) });
        }
      });
      const name = `${printBaseName()}_assembly`;
      download(new Blob([Print.stl(meshes, name)], { type: "model/stl" }), `${name}.stl`);
      setPrintStatus(`Saved ${name}.stl (the assembled ring in the current pose).`);
    });
  }

  function checkPrintContacts() {
    if (!model) return;
    const limit = printContactLimit();
    if (limit === null) {
      showPrintSettingsStatus();
      controls.printMinClearance.focus();
      return;
    }
    setRunning(false);
    optimizer.pause();
    invalidatePrintContacts();
    printState.contactNotice = "";
    if (printState.enabled) rebuildGeometry();
    const checkedModel = model;
    const pose = model.configuration;
    const revision = printState.contactRevision;
    const kind = controls.flowKind.value;
    const order = Number(controls.flowOrder.value);
    const current = () => model === checkedModel && model.configuration === pose &&
      printState.contactRevision === revision &&
      controls.flowKind.value === kind && Number(controls.flowOrder.value) === order;
    function cancelled() {
      if (current()) return false;
      if (printState.contactRevision === revision) {
        setPrintStatus("Pose or flow changed. Run Check contacts again.");
      }
      return true;
    }
    printState.checking = true;
    return withPrintUnit("Tracing one cycle of the flow", async (unit) => {
      if (cancelled()) return;
      const copy = new Mathematics.Model({ n: model.n, hinges: model.hinges() });
      copy.restore(model.snapshot());
      copy.flowTime = model.flowTime;
      // On a known critical circle the cycle is the circle itself: sample it
      // at the spacing the integrator would use.
      const motion = circleMotion(copy, kind, order);
      let advance;
      if (motion && motion.rate !== 0) {
        const circle = currentCircle;
        let { fraction } = motion;
        advance = (ring) => {
          const tangent = orbits.circleTangent(circle, fraction);
          const speed = ring.curvatures.reduce((largest, value, index) =>
            Math.max(largest, Math.abs(tangent[index]) / Math.hypot(1, value / 2)), 0);
          const turn = 0.018 / speed;
          fraction += Math.sign(motion.rate) * turn;
          moveOnCircle(ring, circle, fraction);
          ring.flowTime += turn / Math.abs(motion.rate);
        };
      }
      // Trace in slices: an expensive flow would otherwise freeze the page.
      const trace = Print.cycleTracer(copy, kind, order, { advance });
      while (!trace.run(performance.now() + 12)) {
        setPrintStatus(`Tracing one cycle of ${flowLabel(kind, order)}: ${trace.states.length - 1} steps…`);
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
            setPrintStatus(`Measuring the gaps between links: ${Math.round((100 * done) / total)} %…`);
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
        const { state, flowTime } = trace.states[closest.stateIndex];
        printState.closestApproach = { state, flowTime, ...closest, limit };
      }
      controls.printClosest.disabled = !printState.closestApproach;
      const flow = flowLabel(kind, order);
      const span = trace.periodic
        ? `one cycle of ${flow}`
        : `${trace.states.length - 1} steps of ${flow}, which did not return to the start`;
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
        setPrintStatus(
          `Contact over ${span}. Closest pair: links ${closest.i + 1} and ${closest.j + 1} ` +
            `(${printGapText(closest.gap, limit)}, minimum ${limit} mm).`,
          true,
        );
      } else {
        setPrintStatus(`OK over ${span}: ${summary} (${limit} mm required).`);
      }
    }).finally(() => { printState.checking = false; });
  }

  function showClosestPose() {
    const closest = printState.closestApproach;
    if (!closest) return;
    setRunning(false);
    optimizer.reset();
    pendingTorsion = pendingPhase = pendingDragTarget = null;
    projectionCounter = 0;
    model.restore(closest.state);
    model.flowTime = closest.flowTime;
    if (closest.gap < closest.limit) {
      const { i, j, gap, limit } = closest;
      printState.contactWitness = { i, j, gap, limit, configuration: model.configuration };
      setPrintEnabled(true);
      framePrintContact();
    } else rebuildGeometry();
    writeHash();
  }

  function metric(value) {
    if (!Number.isFinite(value)) return "—";
    return Math.abs(value) < 1e-3 ? value.toExponential(2) : value.toFixed(6);
  }

  let lastDiagnostics = null;
  const orbits = window.KaleidocycleConfigurationOrbits;
  const atlas = window.KaleidocycleConfigurationChart;
  const configurationOverlay = window.KaleidocycleConfigurationOverlay.create({
    getChart: currentConfigurationChart, moveTo: moveToConfiguration,
    getMobility: currentMobility,
    recenter() { configurationChart = null; },
  });

  function mapForPose() {
    const saddle = atlas.createSaddle(model);
    if (saddle) return {
      ...saddle, kind: "surface", title: "Crossing sheets",
      description: "The sheets meet at v = 0.",
      sheets: ["Sheet 1", "Sheet 2"],
      sheet: () => saddle.sheetOf(model),
    };
    const circle = exactCircleForPose() || orbits.principalCircle(model);
    if (circle) return orbits.phaseCircle(circle);
    const local = atlas.create(model);
    if (local.kind === "local") {
      const periodic = orbits.periodic(model);
      if (periodic) return periodic;
      return {
        ...local, kind: local.dimension === 1 ? "curve" : "surface",
        title: "Local coordinates",
      };
    }
    if (local.kind === "point") return {
      ...local, title: "Isolated pose",
    };
    return {
      kind: "info", dimension: local.dimension, title: local.dimension == null ? "Unresolved fibre" : "Fixed-torsion fibre",
      description: local.dimension > 2 ? "Maps are available for up to 2 DOF." : local.reason,
    };
  }

  // Keep each chart anchored while the model moves. A changed model, torsion
  // or exhausted local chart needs a fresh coordinate system and trail.
  function currentConfigurationChart() {
    if (!model) return null;
    const cache = configurationChart;
    const closed = Math.max(lastDiagnostics.closure, lastDiagnostics.monodromy) < 3e-7;
    const critical = lastDiagnostics.criticality < 1e-5;
    if (cache && cache.model === model && Math.abs(cache.mu - model.torsionAngle) < 1e-10) {
      if (cache.q === model.curvatures) return cache.chart;
      if (cache.chart.kind === "info" && cache.closed === closed && cache.critical === critical) {
        cache.q = model.curvatures;
        return cache.chart;
      }
      const position = closed && cache.chart.coordinates?.(model);
      if (position) {
        cache.q = model.curvatures;
        cache.position = position;
        return cache.chart;
      }
    }
    const chart = mapForPose();
    const next = { model, mu: model.torsionAngle, q: model.curvatures, chart, closed, critical,
      position: chart.coordinates?.(model) ?? null };
    chart.position = () => next.position;
    configurationChart = next;
    return chart;
  }

  function currentMobility(chart, details) {
    const cache = configurationChart;
    if (!cache || cache.chart !== chart || !cache.closed) return null;
    const lab = window.KaleidocycleFibreLab;
    if (cache.measurement?.pose !== model.curvatures) {
      // Stored catalogue hinges can be rounded. Measure a matched phase
      // circle on its analytic representative so rounding cannot add a direction.
      const values = chart.exactCircle && cache.position
        ? chart.target(cache.position[0]).curvatures : model.curvatures;
      cache.measurement = { pose: model.curvatures, values,
        span: lab.flowDirections(model, values).span, totalConstraints: 2 * model.n + 3 };
    }
    const measurement = cache.measurement;
    if (details && measurement.constraints === undefined) {
      measurement.constraints = lab.liveConstraints(model, measurement.values);
    }
    return measurement;
  }

  function moveToConfiguration(chart, coordinates, sheet) {
    if (!model || currentConfigurationChart() !== chart || !chart.target) return false;
    const target = chart.target(coordinates[0], coordinates[1] ?? 0, sheet);
    if (!target) return false;
    const configuration = Mathematics.reconstruct(target.curvatures, model.torsionAngle, model.sign, model.initialFrame);
    const closure = Mathematics.closureData(configuration, model.sign);
    if (!closure.nearTarget || !(Math.hypot(...closure.residual) < 3e-7)) return false;
    setRunning(false);
    optimizer.reset();
    pendingTorsion = pendingDragTarget = pendingPhase = null;
    model.curvatures = target.curvatures.slice();
    model.configuration = configuration;
    model.flowTime = 0;
    const phase = currentCircle && orbits.phaseOf(currentCircle, model);
    if (phase != null) currentPhase = phase * currentCircle.family.phasePeriod;
    showEditedPose(phase != null ? "" : "edited");
    element("editState").textContent = "Selected on the configuration space";
    writeHash();
    return true;
  }

  function updateDiagnostics() {
    if (!model) return;
    const diagnostics = model.diagnostics();
    lastDiagnostics = diagnostics;
    if (comparedConfiguration && comparedConfiguration !== model.configuration) {
      clearFlowComparison("Pose changed. Compare again to update.");
    }
    if (currentCircle && !poseEdit) {
      const phase = orbits.phaseOf(currentCircle, model);
      if (phase === null) setPoseEdit("edited");
      else {
        currentPhase = phase * currentCircle.family.phasePeriod;
        updatePhaseControl();
      }
    }
    element("metricClosure").textContent = metric(diagnostics.closure);
    element("metricMonodromy").textContent = metric(diagnostics.monodromy);
    element("metricE1").textContent = metric(diagnostics.hamiltonian1);
    element("metricE2").textContent = metric(diagnostics.hamiltonian2);
    element("metricWr").textContent = metric(diagnostics.writhe);
    element("metricLk").textContent = metric(diagnostics.linking);
    element("metricTorsion").textContent = (model.torsionAngle / Math.PI).toFixed(6);
    element("metricCritical").textContent = Number.isFinite(diagnostics.criticality)
      ? diagnostics.criticality.toExponential(2)
      : "—";
    element("closureStatus").textContent = diagnostics.closure.toExponential(1);
    const closurePill = element("closurePill");
    closurePill.classList.toggle("warn", diagnostics.closure >= 1e-6);
    closurePill.classList.toggle("bad", diagnostics.closure >= 1e-3);
    element("flowTime").textContent = model.flowTime === 0
      ? "t = 0" : `t = ${model.flowTime.toExponential(2).replace(/^-/, "−")}`;
    controls.torsionValue.textContent = `${model.torsionAngle.toFixed(4)} rad`;
    const critical = Boolean(exactCircleForPose()) || diagnostics.criticality < 1e-6;
    controls.analysisTag.textContent = critical ? "Critical" : "Not critical";
    updateFlowHint();
    drawAnalysis();
    configurationOverlay.update();
    updateResearchPanels();
    updateConservedAxis();
  }

  function exactCircleForPose() {
    if (!model || !currentCircle || poseEdit) return null;
    return currentCircle;
  }

  function updateConservedAxis() {
    const show = element("showConservedAxis");
    const circle = exactCircleForPose();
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

  function updateResearchPanels() {
    if (!model || !analysisVisible()) return;
    if (!element("hessianSection").hidden) {
      if (!hessianLab) {
        hessianLab = window.KaleidocycleHessianLab.create({
          container: element("hessianLab"), getCircle: exactCircleForPose, getState: () => model,
          onMeasure() { setRunning(false); optimizer.pause(); },
        });
      }
      hessianLab.refresh();
    }
    if (!element("axialSection").hidden) {
      if (!axialLab) {
        axialLab = window.KaleidocycleAxialLab.create({
          container: element("axialLab"), getCircle: exactCircleForPose, getState: () => model,
        });
      }
      axialLab.refresh();
    }
    if (!element("continuumSection").hidden) {
      continuumLab ??= window.KaleidocycleContinuumLab.create({
        container: element("continuumLab"), getSelection: currentBranch,
      });
      continuumLab.refresh(model);
    }
    if (!element("censusSection").hidden && window.KaleidocycleCensusLab) {
      censusLab ??= window.KaleidocycleCensusLab.create({
        container: element("censusLab"), getCircle: exactCircleForPose, getState: () => model,
        onSelect(entry) {
          if (!generateCritical(entry.n, entry.base, entry.level, entry.mirror)) return;
          showInModelLab(entry.n, entry.base, entry.level, entry.mirror);
          toast(`Loaded ${window.KaleidocycleCensusLab.circleName(entry)} with N = ${entry.n}.`);
        },
      });
      censusLab.refresh();
    }
    if (!element("flowConstantsSection").hidden) updateFlowConstants();
  }

  const constantText = (value) => !Number.isFinite(value) ? "—"
    : value !== 0 && (Math.abs(value) >= 1e4 || Math.abs(value) < 1e-3)
      ? value.toExponential(3).replace(/^-/, "−")
      : value.toFixed(5).replace("-", "−");

  // On a critical ring every flow is a constant multiple of X(1). The table
  // compares the predicted constants with the fields at the current pose.
  function updateFlowConstants() {
    if (!Stationary || !model) return;
    const now = performance.now();
    const fresh = flowConstantsPose === model.configuration;
    if (!fresh && running && now - flowConstantsTime < 400) return;
    const kind = controls.flowKind.value;
    const order = Number(controls.flowOrder.value);
    const table = element("flowConstantsTable");
    const mark = () => {
      for (const row of table.tBodies[0].rows) {
        row.classList.toggle("selected", row.dataset.flow === `${kind}:${order}`);
      }
    };
    if (fresh) { mark(); return; }
    flowConstantsPose = model.configuration;
    flowConstantsTime = now;
    let constants;
    try {
      constants = Stationary.flowConstants(
        model.curvatures, model.torsionAngle, model.sign, Math.min(model.n, 6));
    } catch (error) {
      table.hidden = true;
      element("flowConstantsStatus").textContent = String(error.message || error);
      return;
    }
    const critical = Boolean(exactCircleForPose()) || constants.residual < 1e-6;
    element("flowConstantsTag").textContent = critical ? "Critical" : "Not critical";
    element("flowConstantsStatus").textContent = !(constants.speed > 0)
      ? "X(1) vanishes at this pose."
      : critical
        ? `λ = ${constantText(constants.multiplier)} · J = ${constantText(constants.invariant)} · every flow is a multiple of X(1).`
        : "This pose is not torsion-critical: the fields are independent.";
    const entries = constants.rows.map((row) => [`hierarchy:${row.order}`, `X(${row.order})`, row]);
    if (constants.sineGordon) entries.push(["negative:1", "X(−1)", constants.sineGordon]);
    table.tBodies[0].replaceChildren(...entries.map(([flow, label, row]) => {
      const line = document.createElement("tr");
      line.dataset.flow = flow;
      const cells = [
        label,
        critical ? constantText(row.predicted) : "—",
        constantText(row.ratio),
        Number.isFinite(row.transverse) ? row.transverse.toExponential(1) : "—",
      ];
      cells.forEach((value, index) => {
        const cell = document.createElement(index ? "td" : "th");
        if (!index) cell.scope = "row";
        cell.textContent = value;
        line.append(cell);
      });
      return line;
    }));
    table.hidden = false;
    mark();
  }

  function currentBranch() {
    const circle = exactCircleForPose();
    return circle ? { n: circle.n, m: circle.family.winding, j: circle.level, mirror: circle.mirror,
      phaseFraction: currentPhase / circle.family.phasePeriod } : null;
  }

  // ---------------------------------------------------------------------
  // Analysis plots
  // ---------------------------------------------------------------------

  const plotColours = {
    axis: "rgba(233, 245, 235, 0.22)",
    grid: "rgba(233, 245, 235, 0.07)",
    text: "#98a59b",
    ink: "#eff5ee",
    lime: "#c9f28c",
    blue: "#75bff2",
    amber: "#f1bc6a",
    faint: "rgba(239, 245, 238, 0.28)",
  };

  function prepareCanvas() {
    const canvas = controls.analysisCanvas;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(10, canvas.clientWidth);
    const height = Math.max(10, canvas.clientHeight);
    if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
    if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    return { context, width, height };
  }

  function drawProfile() {
    const { context, width, height } = prepareCanvas();
    const kappa = model.curvatures;
    const initial = model.initialState.curvatures;
    const maximum = Math.max(0.5, ...kappa.map(Math.abs), ...initial.map(Math.abs)) * 1.12;
    const left = 30;
    const right = width - 8;
    const top = 10;
    const bottom = height - 18;
    const zero = 0.5 * (top + bottom);
    const scaleY = (value) => zero - (value / maximum) * (0.5 * (bottom - top));
    const slot = (right - left) / model.n;
    context.strokeStyle = plotColours.axis;
    context.beginPath();
    context.moveTo(left, zero);
    context.lineTo(right, zero);
    context.stroke();
    context.fillStyle = plotColours.text;
    context.textAlign = "right";
    context.fillText(maximum.toFixed(1), left - 4, top + 8);
    context.fillText((-maximum).toFixed(1), left - 4, bottom);
    context.fillText("0", left - 4, zero + 3);
    context.textAlign = "left";
    context.fillText("κₙ", left + 2, top + 8);
    context.textAlign = "right";
    context.fillText(`n = 0…${model.n - 1}`, right, height - 4);
    kappa.forEach((value, index) => {
      const x = left + slot * (index + 0.15);
      const w = Math.max(1, slot * 0.7);
      context.fillStyle = value >= 0 ? plotColours.amber : plotColours.blue;
      const y = scaleY(value);
      context.fillRect(x, Math.min(y, zero), w, Math.abs(zero - y));
      context.strokeStyle = plotColours.faint;
      const y0 = scaleY(initial[index]);
      context.beginPath();
      context.moveTo(x - 1, y0);
      context.lineTo(x + w + 1, y0);
      context.stroke();
    });
    controls.analysisHint.textContent = "Bars show the current pose. Ticks mark the initial pose.";
    element("plotTheory").textContent = "The signed turning angle φₙ gives the Cayley curvature κₙ = 2 tan(φₙ/2). On an elliptic critical circle the first flow translates this profile in phase.";
  }

  function marchingSquares(context, fn, range, toScreen, resolution = 96) {
    const step = (2 * range) / resolution;
    const values = [];
    for (let row = 0; row <= resolution; row += 1) {
      const line = [];
      for (let col = 0; col <= resolution; col += 1) {
        line.push(fn(-range + col * step, -range + row * step));
      }
      values.push(line);
    }
    const interpolate = (a, b, va, vb) => a + ((b - a) * va) / (va - vb);
    context.beginPath();
    for (let row = 0; row < resolution; row += 1) {
      for (let col = 0; col < resolution; col += 1) {
        const x0 = -range + col * step;
        const y0 = -range + row * step;
        const x1 = x0 + step;
        const y1 = y0 + step;
        const v = [
          values[row][col], values[row][col + 1],
          values[row + 1][col + 1], values[row + 1][col],
        ];
        const crossings = [];
        if ((v[0] > 0) !== (v[1] > 0)) crossings.push([interpolate(x0, x1, v[0], v[1]), y0]);
        if ((v[1] > 0) !== (v[2] > 0)) crossings.push([x1, interpolate(y0, y1, v[1], v[2])]);
        if ((v[2] > 0) !== (v[3] > 0)) crossings.push([interpolate(x1, x0, v[2], v[3]), y1]);
        if ((v[3] > 0) !== (v[0] > 0)) crossings.push([x0, interpolate(y1, y0, v[3], v[0])]);
        for (let index = 0; index + 1 < crossings.length; index += 2) {
          const [ax, ay] = toScreen(...crossings[index]);
          const [bx, by] = toScreen(...crossings[index + 1]);
          context.moveTo(ax, ay);
          context.lineTo(bx, by);
        }
      }
    }
    context.stroke();
  }

  function drawPortrait() {
    const { context, width, height } = prepareCanvas();
    const n = model.n;
    const length = model.sign === -1 ? 2 * n : n;
    const extended = Array.from({ length: length + 1 }, (_, index) => {
      const wraps = Math.floor(index / n);
      const factor = model.sign === -1 && wraps % 2 === 1 ? -1 : 1;
      return factor * model.curvatures[index % n];
    });
    const range = Math.max(0.6, 1.18 * Math.max(...model.curvatures.map(Math.abs)));
    const size = Math.min(width - 20, height - 20);
    const originX = width / 2;
    const originY = height / 2;
    const toScreen = (x, y) => [
      originX + (x / range) * (size / 2),
      originY - (y / range) * (size / 2),
    ];
    context.strokeStyle = plotColours.grid;
    context.strokeRect(originX - size / 2, originY - size / 2, size, size);
    context.strokeStyle = plotColours.axis;
    context.beginPath();
    context.moveTo(originX - size / 2, originY);
    context.lineTo(originX + size / 2, originY);
    context.moveTo(originX, originY - size / 2);
    context.lineTo(originX, originY + size / 2);
    context.stroke();
    context.fillStyle = plotColours.text;
    context.textAlign = "left";
    context.fillText("κₙ₊₁", originX + 4, originY - size / 2 + 10);
    context.textAlign = "right";
    context.fillText("κₙ", originX + size / 2 - 2, originY - 4);
    context.fillText(`±${range.toFixed(2)}`, width - 6, height - 5);

    const diagnostics = lastDiagnostics || model.diagnostics();
    const critical = Boolean(exactCircleForPose()) || diagnostics.criticality < 1e-6;
    const recurrence = Mathematics.recurrenceDiagnostics(
      model.curvatures,
      model.torsionAngle,
      model.sign,
    );
    const lambda = recurrence.multiplier;
    const level = recurrence.qrt.reduce((sum, value) => sum + value, 0) / n;
    const invariant = (x, y) =>
      (1 + (x * x) / 4) * (1 + (y * y) / 4) - (lambda / 4) * x * y - level;
    context.strokeStyle = critical ? plotColours.lime : "rgba(201, 242, 140, 0.32)";
    context.lineWidth = critical ? 1.6 : 1;
    if (!critical) context.setLineDash([4, 4]);
    marchingSquares(context, invariant, range, toScreen);
    context.setLineDash([]);
    context.lineWidth = 1;

    context.strokeStyle = plotColours.faint;
    context.beginPath();
    for (let index = 0; index < length; index += 1) {
      const [x, y] = toScreen(extended[index], extended[index + 1]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }
    context.closePath();
    context.stroke();
    for (let index = 0; index < length; index += 1) {
      const [x, y] = toScreen(extended[index], extended[index + 1]);
      context.fillStyle = index === 0 ? plotColours.amber : plotColours.ink;
      context.beginPath();
      context.arc(x, y, index === 0 ? 3.4 : 2.4, 0, 2 * Math.PI);
      context.fill();
    }
    controls.analysisHint.textContent = critical ? "Curvature pairs on the critical level curve." : "Curvature pairs and the reference level curve.";
    element("plotTheory").textContent = "At criticality, every pair lies on (1 + x²/4)(1 + y²/4) − (λ/4)xy = J, where λ = 2 cos μ + E₂/N.";
  }

  function closingCurve(n, winding) {
    const key = `${n}:${winding}`;
    if (!closingCurveCache.has(key)) {
      closingCurveCache.set(key, Families.closingAngleCurve(n, winding, 160));
    }
    return closingCurveCache.get(key);
  }

  function drawClosing() {
    const { context, width, height } = prepareCanvas();
    const preview = element("closingSource").value === "lab";
    const branch = preview ? { n: Number(controls.labN.value), m: Number(controls.labWinding.value),
      j: Number(controls.labLevel.value), mirror: controls.labMirror.checked } : currentBranch();
    context.fillStyle = plotColours.text;
    if (!branch) {
      context.textAlign = "center";
      context.fillText("No elliptic branch on this pose", width / 2, height / 2);
      controls.analysisHint.textContent = "Choose Model lab preview to explore another branch.";
      element("plotTheory").textContent = "Closing angles classify elliptic critical circles by winding and closing index.";
      return;
    }
    const { n, m: winding, j: active } = branch;
    controls.analysisHint.textContent = `N = ${n} · m = ${winding} · j = ${active}${branch.mirror ? " · mirror" : ""}`;
    if (2 * winding === n) {
      const left = 24, right = width - 24, y = height / 2;
      context.strokeStyle = plotColours.axis;
      context.beginPath(); context.moveTo(left, y); context.lineTo(right, y); context.stroke();
      context.textAlign = "center";
      const levels = Families.closingLevelCount(n, winding);
      for (let j = 1; j <= levels; ++j) {
        const k = Math.sin(2 * Math.PI * j / n);
        context.fillStyle = j === active ? plotColours.amber : plotColours.ink;
        context.beginPath(); context.arc(left + k * (right - left), y, j === active ? 4 : 3, 0, 2 * Math.PI); context.fill();
      }
      context.fillStyle = plotColours.text;
      context.fillText("k = 0", left, y + 18); context.fillText("1", right, y + 18);
      controls.analysisHint.textContent += ` · k = ${Math.sin(2 * Math.PI * active / n).toFixed(4)}`;
      element("plotTheory").textContent = "At right-angle torsion (μ = π/2), the closed branches have discrete moduli k = sin(2πj/N), with 1 ≤ j < N/4.";
      return;
    }
    element("plotTheory").textContent = "The frame monodromy rotates around the conserved axis. Its angle decreases from 0 to −mπ. Each crossing of −2πj gives a closed elliptic branch.";
    let curve;
    try {
      curve = closingCurve(n, winding);
    } catch (error) {
      context.textAlign = "center";
      context.fillText(String(error.message || error), width / 2, height / 2);
      return;
    }
    const roots = Families.closingModuli(n, winding);
    const left = 34;
    const right = width - 8;
    const top = 10;
    const bottom = height - 20;
    const kMax = curve.moduli[curve.moduli.length - 1];
    const thetaMin = -winding * Math.PI;
    const toScreen = (k, theta) => [
      left + (k / kMax) * (right - left),
      top + (theta / thetaMin) * (bottom - top),
    ];
    context.strokeStyle = plotColours.axis;
    context.strokeRect(left, top, right - left, bottom - top);
    context.textAlign = "right";
    for (let level = 0; level <= Math.floor(winding / 2); level += 1) {
      const [, y] = toScreen(0, -2 * Math.PI * level);
      context.strokeStyle = level === 0 ? plotColours.axis : "rgba(241, 188, 106, 0.4)";
      context.setLineDash(level === 0 ? [] : [3, 3]);
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillStyle = plotColours.text;
      context.fillText(level === 0 ? "0" : `−${2 * level}π`, left - 3, y + 3);
    }
    context.setLineDash([]);
    context.fillText(`−${winding}π`, left - 3, bottom);
    context.strokeStyle = plotColours.lime;
    context.lineWidth = 1.6;
    context.beginPath();
    curve.moduli.forEach((k, index) => {
      const [x, y] = toScreen(k, curve.theta[index]);
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.stroke();
    context.lineWidth = 1;
    roots.forEach((k, index) => {
      const [x, y] = toScreen(k, -2 * Math.PI * (index + 1));
      context.fillStyle = index + 1 === active ? plotColours.amber : plotColours.ink;
      context.beginPath();
      context.arc(x, y, index + 1 === active ? 4 : 3, 0, 2 * Math.PI);
      context.fill();
    });
    context.fillStyle = plotColours.text;
    context.textAlign = "left";
    context.fillText(`Θ(k), N = ${n}, m = ${winding}`, left + 4, bottom - 5);
    context.textAlign = "right";
    context.fillText(`k → ${kMax.toFixed(3)} (c = 1)`, right, height - 5);

  }

  // The closing defect D(nu) of the chain with the current curvatures and
  // torsion angle nu. Closure is a zero of order four at nu = mu, and every
  // flow of the hierarchy preserves the whole curve.
  function drawSpectrum() {
    const { context, width, height } = prepareCanvas();
    const samples = 181;
    const sign = model.sign;
    const curve = Stationary.closingDefectCurve(model.curvatures, sign, samples);
    if (spectrumReference?.state !== model.initialState) {
      spectrumReference = {
        state: model.initialState,
        values: Stationary.closingDefectCurve(model.initialState.curvatures, sign, samples).values,
      };
    }
    const left = 30;
    const right = width - 8;
    const top = 10;
    const bottom = height - 18;
    const toScreen = (angle, value) => [
      left + (angle / Math.PI) * (right - left),
      bottom - (Math.min(Math.max(value, 0), 4) / 4) * (bottom - top),
    ];
    const trace = (points) => {
      context.beginPath();
      points.forEach(([angle, value], index) => {
        const [x, y] = toScreen(angle, value);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.stroke();
    };
    context.strokeStyle = plotColours.axis;
    context.strokeRect(left, top, right - left, bottom - top);
    context.fillStyle = plotColours.text;
    context.textAlign = "right";
    context.fillText("4", left - 4, top + 8);
    context.fillText("0", left - 4, bottom);
    context.textAlign = "left";
    context.fillText("D(ν)", left + 4, top + 10);
    context.fillText("0", left, height - 5);
    context.textAlign = "center";
    context.fillText("ν/π", 0.5 * (left + right), height - 5);
    context.textAlign = "right";
    context.fillText("1", right, height - 5);

    const mu = model.torsionAngle;
    const [muX] = toScreen(mu, 0);
    context.strokeStyle = "rgba(241, 188, 106, 0.4)";
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(muX, top);
    context.lineTo(muX, bottom);
    context.stroke();
    context.strokeStyle = plotColours.faint;
    context.setLineDash([4, 4]);
    trace(curve.angles.map((angle, index) => [angle, spectrumReference.values[index]]));
    const area = Stationary.vectorArea(model.configuration.vertices);
    const areaSquared = area.reduce((sum, value) => sum + value * value, 0);
    const reach = areaSquared > 0 ? Math.min(Math.PI, (4 / areaSquared) ** 0.25) : 0;
    if (reach > 0) {
      context.strokeStyle = plotColours.blue;
      context.setLineDash([2, 3]);
      trace(Array.from({ length: 61 }, (_, index) => {
        const angle = Math.min(Math.PI, Math.max(0, mu + reach * (index / 30 - 1)));
        return [angle, areaSquared * (angle - mu) ** 4];
      }));
    }
    context.setLineDash([]);
    context.strokeStyle = plotColours.lime;
    context.lineWidth = 1.6;
    trace(curve.angles.map((angle, index) => [angle, curve.values[index]]));
    context.lineWidth = 1;
    const defect = Stationary.closingDefect(model.curvatures, sign, mu);
    const [x, y] = toScreen(mu, defect);
    context.fillStyle = plotColours.amber;
    context.beginPath();
    context.arc(x, y, 3.6, 0, 2 * Math.PI);
    context.fill();
    context.fillStyle = plotColours.text;
    context.textAlign = muX > 0.5 * (left + right) ? "right" : "left";
    context.fillText("μ", muX + (muX > 0.5 * (left + right) ? -5 : 5), top + 22);

    const moved = Math.max(...curve.values.map(
      (value, index) => Math.abs(value - spectrumReference.values[index])));
    controls.analysisHint.textContent =
      `D(μ) = ${defect.toExponential(1)} · |A|² = ${areaSquared.toFixed(4)} · ` +
      (moved < 1e-6 ? "unchanged since the initial pose" : "moved from the initial pose (faint)");
    element("plotTheory").textContent = "D(ν) = ½‖F_N(ν) − H‖² is the closing defect of the chain with these curvatures and torsion angle ν; it equals 4 sin²(θ/2) for the rotation angle θ of the twisted holonomy. The ring is closed exactly when D vanishes to order four at ν = μ, and then D ≈ |A|²(ν − μ)⁴ for the vector area A of the centre line (dotted blue). The closing defects at different angles Poisson-commute and generate the flows, so every flow leaves the whole curve fixed. Editing or optimising the shape moves it.";
  }

  function drawAnalysis() {
    if (!model || !analysisVisible() || element("analysisView").value !== "overview") return;
    if (analysisMode === "portrait") drawPortrait();
    else if (analysisMode === "closing") drawClosing();
    else if (analysisMode === "spectrum" && Stationary) drawSpectrum();
    else drawProfile();
  }

  function setAnalysisMode(mode) {
    analysisMode = mode;
    element("closingSourceControl").hidden = mode !== "closing";
    Object.entries(controls.analysisButtons).forEach(([key, button]) => {
      button.classList.toggle("active", key === mode);
      button.setAttribute("aria-pressed", String(key === mode));
    });
    drawAnalysis();
  }

  // ---------------------------------------------------------------------
  // Model description
  // ---------------------------------------------------------------------

  function inertiaType(inertia) {
    if (!Array.isArray(inertia)) return null;
    const [positive, negative] = inertia;
    if (negative === 0) return "local minimum of μ";
    if (positive === 0) return "local maximum of μ";
    return `saddle of index ${negative}`;
  }

  function renderComment() {
    const preview = controls.commentPreview;
    preview.textContent = model.comment;
    preview.hidden = !model.comment.trim();
    if (preview.hidden) return;
    window.renderMathInElement(preview, {
      output: "mathml",
      trust: false,
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false },
      ],
    });
  }

  function updateAbout() {
    const metadata = poseEdit ? {} : modelMetadata;
    controls.comment.value = model.comment;
    renderComment();
    controls.description.textContent = metadata.description || "";
    controls.description.hidden = !metadata.description;
    const chips = [];
    const chip = (text, kind = "") => chips.push([text, kind]);
    chip(`N = ${model.n}`);
    chip(model.sign === 1 ? "oriented · σ = +1" : "anti-oriented · σ = −1");
    const family = metadata.family_parameters;
    if (family?.family === "cn") {
      // The metadata of a dropped file is free-form: show only well-formed values.
      if (Number.isInteger(family.m)) chip(`m = ${family.m}${family.mirror ? "*" : ""}`);
      if (Number.isInteger(family.j)) chip(`j = ${family.j}`);
      if (typeof family.k === "number" && Number.isFinite(family.k)) chip(`k = ${family.k.toFixed(6)}`);
    } else if (family?.family === "torus_knot") {
      chip(`cells ${family.cells} · turns ${family.turns}`);
    }
    const inertia = metadata.hessian_inertia;
    if (Array.isArray(inertia) && inertia.length === 3 && inertia.every(Number.isInteger)) {
      chip(`inertia (${inertia.join(", ")})`);
      chip(inertiaType(inertia), "accent");
    }
    if (metadata.knot) chip(`knot ${metadata.knot}`, "accent");
    if (metadata.kind === "counterexample") chip("counterexample", "warn");
    controls.chips.replaceChildren(...chips.map(([text, kind]) => {
      const span = document.createElement("span");
      span.className = `chip ${kind}`.trim();
      span.textContent = text;
      return span;
    }));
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
    updatePrintContactOverlay();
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
    const centred = displayedPoints || (model ? model.displayVertices() : [[0, 0, 0]]);
    const radius = Math.max(2, ...centred.map((point) => Math.hypot(...point)));
    const view = preferredViewDirection(centred);
    cameraState.yaw = Math.atan2(view.x, view.z);
    cameraState.pitch = Math.asin(THREE.MathUtils.clamp(view.y, -1, 1));
    // Fit the ring horizontally as well, for narrow (portrait) viewports.
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const halfWidth = Math.max(0.05, camera.aspect) * halfHeight;
    cameraState.distance = Math.max(7.5, radius * 3.65, (radius * 1.35) / halfWidth);
    cameraState.target.set(0, 0, 0);
    floor.position.y = -Math.max(3.25, radius * 1.08);
    grid.position.y = floor.position.y + 0.02;
    updateCamera();
  }

  // ---------------------------------------------------------------------
  // Flow controls
  // ---------------------------------------------------------------------

  function setRunning(next) {
    if (next) optimizer.reset();
    running = Boolean(next);
    controls.play.textContent = running ? "Pause flow" : "Run flow";
    controls.play.classList.toggle("running", running);
    element("flowStatus").textContent = running
      ? `${direction < 0 ? "−" : "+"} ${flowLabel()}`
      : "Paused";
    element("flowPill").classList.toggle("warn", running);
  }

  function flowLabel(kind = controls.flowKind.value, order = controls.flowOrder.value) {
    return kind === "negative" ? `sine–Gordon X(−${order})` : `mKdV X(${order})`;
  }

  function playbackRate() {
    // Equal slider distances represent equal ratios; zero is normal speed.
    return 2 ** controls.flowRate.valueAsNumber;
  }

  function updateFlowControls() {
    const kind = controls.flowKind.value;
    controls.flowOrderValue.textContent = `X(${kind === "negative" ? "−" : ""}${controls.flowOrder.value})`;
    const rate = playbackRate();
    const rateLabel = rate < 1 && Number.isInteger(controls.flowRate.valueAsNumber)
      ? `1/${1 / rate}×`
      : `${rate < 0.1 ? rate.toPrecision(2) : rate.toFixed(2)}×`;
    controls.flowRateValue.textContent = rateLabel;
    controls.flowRate.setAttribute("aria-valuetext", rateLabel);
    const hints = {
      hierarchy: "The flows X(j) commute and conserve E₁, E₂, μ and closure. " +
        "On a critical circle X(1) moves exactly along the phase circle.",
      negative: "X(−1) is the semi-discrete sine–Gordon flow. Increase the order " +
        "to follow a higher negative flow on this anti-oriented ring.",
    };
    flowHints = hints;
    updateFlowHint();
    if (model && !element("flowConstantsSection").hidden) updateFlowConstants();
    element("flowStatus").textContent = running
      ? `${direction < 0 ? "−" : "+"} ${flowLabel()}`
      : "Paused";
  }

  let flowHints = {};

  // On a torsion-critical ring the selected flow is a known multiple of X(1).
  function updateFlowHint() {
    const kind = controls.flowKind.value;
    const order = Number(controls.flowOrder.value);
    let text = flowHints[kind] || "";
    const critical = model && Stationary && lastDiagnostics &&
      (Boolean(exactCircleForPose()) || lastDiagnostics.criticality < 1e-6);
    if (critical && (kind === "negative" ? order === 1 : order > 1)) {
      const lambda = lastDiagnostics.multiplier;
      const constant = kind === "negative"
        ? Stationary.sineGordonProportionality(model.curvatures, lambda, model.torsionAngle)
        : Stationary.flowProportionality(
          lambda, Stationary.stationaryInvariant(model.curvatures, lambda, model.sign), order,
        )[order - 1];
      if (Number.isFinite(constant)) {
        const name = kind === "negative" ? "X(−1)" : `X(${order})`;
        text += ` This ring is torsion-critical, so ${name} = β X(1) with β = ${constantText(constant)}: ` +
          `the same motion along the phase circle${constant < 0 ? ", reversed" : ""}.`;
      }
    }
    // The warning does not concern a ring that is moved by a closed-form rate.
    const moved = model && circleMotion(model, kind, order);
    if (moved?.closedForm) {
      if (kind === "negative" ? order === 1 : order > 1) {
        text += " The ring is moved along its circle at exactly this rate, with no numerical integration.";
      }
    }
    if (moved) {
      const turns = Math.abs(moved.rate) * flowTimePerSecond * playbackRate();
      if (turns > maxTurnsPerSecond) {
        text += ` At this animation rate that is ${turns < 100 ? Math.round(turns) : turns.toExponential(0)} turns of the phase` +
          ` per second: the animation is held at ${maxTurnsPerSecond}, and t advances accordingly.`;
      }
    }
    if (!moved?.closedForm) {
      const noise = fieldRoundingError();
      const growth = kind === "negative"
        ? "by a factor of order (N/π)² with each order" : "like 2 to the order";
      if (noise > 0.1) {
        text += ` At this order the computed field is mostly rounding error, which grows ${growth}: choose a lower order.`;
      } else if (noise > 1e-6) {
        text += ` At this order rounding error is about ${noise.toExponential(0)} of the field.`;
      }
    }
    if (controls.flowHint.textContent !== text) controls.flowHint.textContent = text;
  }

  // The rounding error of the selected field in double precision, relative to
  // the field. For X(j) it is close to 2^(j−1) ε max|κ| / max|X(j)|. The
  // negative fields have no such law: their recurrence amplifies errors by
  // about (N/π)² per order, whatever the size of the field, so the error is
  // estimated from the change of the field when the curvatures move in their
  // last bits. Both estimates were checked against the exact multiples of
  // X(1) on critical circles (the second within a factor of about ten), and
  // change little along a flow.
  let fieldNoise = { pose: null, kind: "", order: 0, value: 0 };
  function fieldRoundingError() {
    const kind = controls.flowKind.value;
    const order = Number(controls.flowOrder.value);
    if (!model || order < (kind === "negative" ? 2 : 8)) return 0;
    if (fieldNoise.kind === kind && fieldNoise.order === order &&
        (fieldNoise.pose === model.configuration || (running && fieldNoise.model === model))) {
      return fieldNoise.value;
    }
    const supremum = (values) => Math.max(...values.map(Math.abs));
    const field = model.vectorField(kind, order);
    const size = supremum(field);
    let value = 0;
    if (!(size > 0)) value = 0;
    else if (kind === "hierarchy") {
      value = 2 ** (order - 1) * Number.EPSILON * supremum(model.curvatures) / size;
    } else {
      for (const pattern of [(i) => (i % 2 ? 1 : -1), (i) => (Math.sin(12.9898 * (i + 1)) > 0 ? 1 : -1)]) {
        const nudged = model.vectorField(kind, order, model.curvatures.map(
          (v, i) => v * (1 + 2 * Number.EPSILON * pattern(i))));
        value = Math.max(value, 8 * supremum(field.map((v, i) => v - nudged[i])) / size);
      }
    }
    value = Number.isFinite(value) ? Math.min(1, value) : 1;
    fieldNoise = { pose: model.configuration, model, kind, order, value };
    return value;
  }

  // A phase that rounds up to one full period is the phase zero.
  const phaseText = (fraction) => ((Math.round(fraction * 1e3) % 1e3) / 1e3).toFixed(3);

  function updatePhaseControl() {
    const enabled = Boolean(currentCircle) && !poseEdit;
    element("phaseControl").hidden = !enabled;
    controls.phase.disabled = !enabled;
    if (!enabled) {
      controls.phaseValue.textContent = "—";
      return;
    }
    const period = currentCircle.family.phasePeriod;
    const fraction = ((currentPhase / period) % 1 + 1) % 1;
    controls.phase.value = String(fraction);
    controls.phaseValue.textContent = `ω = ${phaseText(fraction)} · 4K`;
  }

  // ---------------------------------------------------------------------
  // Loading
  // ---------------------------------------------------------------------

  function circleFromMetadata(metadata) {
    const family = metadata?.family_parameters;
    if (family?.family !== "cn") return null;
    try {
      return Families.criticalCircle(
        Number(family.N),
        Number(family.m_base ?? family.m),
        Number(family.j),
        { mirror: Boolean(family.mirror) },
      );
    } catch (error) {
      console.warn("Could not rebuild the critical circle.", error);
      return null;
    }
  }

  function updateWidthLabel() {
    const width = Number(controls.ribbonWidth.value);
    controls.widthValue.textContent = fittedWidth ? width.toPrecision(3) : width.toFixed(2);
  }

  function syncTorsionSlider() {
    const angle = model.torsionAngle;
    controls.torsion.min = String(Math.min(angle, Math.max(0.08, angle - 0.5)));
    controls.torsion.max = String(Math.max(angle, Math.min(Math.PI - 0.08, angle + 0.5)));
    controls.torsion.value = String(angle);
  }

  function setPoseEdit(edit) {
    if (poseEdit === edit) return;
    poseEdit = edit;
    updateAbout();
    const source = generatedSource ? "generated" : currentSampleMirror ? "mirror" :
      currentSampleKey ? sampleSource : "file";
    const state = edit === "optimized" ? "optimised" : edit;
    element("configurationTag").textContent = `N = ${model.n} · ${state || source}`;
    updatePhaseControl();
  }

  // A model on an identified circle is marked as edited when it leaves the
  // circle (updateDiagnostics); any other model as soon as its shape is edited.
  function markEdited() {
    if (!poseEdit && !currentCircle) setPoseEdit("edited");
  }

  function showEditedPose(edit) {
    setPoseEdit(edit);
    invalidatePrintContacts();
    projectionCounter = 0;
    syncTorsionSlider();
    updatePhaseControl();
    rebuildGeometry();
  }

  function fitModelWidth(fitForDisplay, previousWidth) {
    const slider = controls.ribbonWidth;
    const exactKnot = modelMetadata.family_parameters?.family === "torus_knot";
    fittedWidth = fitForDisplay || exactKnot;
    const hint = element("ribbonWidthHint");
    hint.hidden = !fittedWidth;
    slider.disabled = false;
    if (!fittedWidth) {
      Object.assign(slider, ordinaryWidth);
    } else {
      const widths = Mathematics.ribbonHalfWidths(model.configuration.vertices, model.torsionAngle);
      const limit = Math.min(Number(ordinaryWidth.max), widths.clearance);
      const clearanceStep = limit > 0 ? 10 ** (Math.floor(Math.log10(limit)) - 2) : 0;
      const clearanceWidth = clearanceStep ? Math.floor(limit / clearanceStep) * clearanceStep : 0;
      if (fitForDisplay) {
        // Use the catalogue's visual fit for the same geometry in Model lab.
        const fineKnotSlider = generatedSource?.type === "knot" && clearanceStep > 0;
        const step = fineKnotSlider ? Math.min(0.005, clearanceStep) : 0.005;
        Object.assign(slider, { min: String(step), max: ordinaryWidth.max, step: String(step) });
        slider.value = String(Math.round(widths.display / 0.005) * 0.005);
        hint.textContent = "Initial width follows the ring size, strand spacing and hinge angles.";
        if (fineKnotSlider) {
          hint.textContent += ` A half-width of ${clearanceWidth.toPrecision(3)} or less leaves clearance in this initial pose.`;
        }
      } else {
        // Imported explicit knots retain their clearance-limited slider.
        Object.assign(slider, {
          min: String(clearanceStep), max: clearanceWidth.toPrecision(3),
          step: clearanceStep ? String(clearanceStep) : "any",
        });
        slider.value = String(Math.min(Number(ordinaryWidth.value), clearanceWidth));
        slider.disabled = clearanceWidth === 0;
        hint.textContent = "The maximum width leaves clearance in the loaded knot.";
      }
    }
    if (previousWidth != null) slider.value = previousWidth;
    updateWidthLabel();
  }

  function loadData(data, name, sampleKey = "", options = {}) {
    try {
      setRunning(false);
      model = new Mathematics.Model(data);
      invalidatePrintContacts();
      element("compareField").options[1].disabled = model.sign === 1;
      if (model.sign === 1) element("compareField").value = "hierarchy";
      clearFlowComparison();
      poseEdit = "";
      initialPoseEdit = "";
      optimizer.reset();
      pendingTorsion = null;
      pendingPhase = null;
      pendingDragTarget = null;
      projectionCounter = 0;
      modelMetadata = { ...(data.metadata || {}) };
      for (const field of ["label", "knot", "description"]) {
        if (modelMetadata[field] != null && typeof modelMetadata[field] !== "string") {
          delete modelMetadata[field];
        }
      }
      alternateMirrorComment = options.alternateComment ?? "";
      currentSampleKey = sampleKey;
      currentSampleMirror = false;
      currentFileName = name.replace(/\.json$/i, "") || model.name;
      currentCircle = options.circle === undefined
        ? circleFromMetadata(modelMetadata) || orbits.principalCircle(model)
        : options.circle;
      currentPhase = options.phase ?? Number(modelMetadata.family_parameters?.phase ?? 0);
      generatedSource = options.generated || null;
      fitModelWidth(Boolean(sampleKey || generatedSource || options.libraryMirror), options.halfWidth);
      element("commentEditor").open = false;
      displayRotation = IDENTITY.slice();
      displayReference = null;
      displayedPoints = null;
      controls.flowOrder.max = String(model.n);
      controls.flowOrder.value = String(
        Math.min(Number(controls.flowOrder.value), model.n),
      );
      for (const option of controls.flowKind.querySelectorAll("[data-anti-oriented]")) {
        option.disabled = model.sign !== -1;
      }
      if (controls.flowKind.selectedOptions[0].disabled) {
        controls.flowKind.value = "hierarchy";
      }
      syncTorsionSlider();
      element("selectedExample").textContent = sampleKey
        ? friendlyName(sampleKey, data) : modelMetadata.label || currentFileName;
      element("configurationTag").textContent = `N = ${model.n} · ${
        generatedSource ? "generated" : sampleKey ? sampleSource : "file"
      }`;
      element("cycleStatus").textContent =
        `K${model.n} · ${model.sign === 1 ? "oriented" : "anti-oriented"}`;
      element("editState").textContent = "Ready";
      for (const button of [controls.play, controls.reverse, controls.step]) {
        button.disabled = false;
      }
      if (pointerState.mode === "vertex") pointerState.mode = null;
      pointerState.vertex = -1;
      pointerState.hovered = -1;
      updateFlowControls();
      updatePhaseControl();
      updateAbout();
      rebuildGeometry();
      resetCamera();
      // The diagnostics have just located a sample on its circle.
      if (sampleKey) samplePhase = currentPhase;
      writeHash();
      return true;
    } catch (error) {
      console.error(error);
      toast(error instanceof Error ? error.message : String(error));
      return false;
    }
  }

  function loadSample(key) {
    if (!samples[key]) return false;
    return loadData(samples[key], key, key);
  }

  // ---------------------------------------------------------------------
  // Model lab
  // ---------------------------------------------------------------------

  const signedText = (value) => String(value).replace("-", "−");

  function populateWindings() {
    const n = Number(controls.labN.value);
    controls.labNValue.textContent = String(n);
    const previous = Number(controls.labWinding.value) || 3;
    controls.labWinding.replaceChildren();
    for (let m = 3; 2 * m <= n; m += 1) {
      const option = document.createElement("option");
      option.value = String(m);
      option.textContent = m === 3 && 2 * m < n
        ? "3 · principal"
        : 2 * m === n ? `${m} · right angle` : String(m);
      controls.labWinding.append(option);
    }
    controls.labWinding.value = String(Math.min(previous, Math.floor(n / 2)));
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
      { mirror: controls.labMirror.checked },
    );
  }

  function updateLabInfo() {
    controls.labInfo.classList.remove("error");
    try {
      if (labMode === "knot") {
        const cells = Number(controls.labCells.value);
        const turns = Number(controls.labTurns.value);
        const mirror = controls.labKnotMirror.checked;
        const selfLinking = signedText(mirror ? 1.5 * cells - cells * turns : cells * turns);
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
        `k = ${circle.family.modulus.toFixed(6)} · μ = ${(circle.torsionAngle / Math.PI).toFixed(5)}π · ` +
        `σ = ${circle.sign === 1 ? "+1" : "−1"} · ${inertia}`;
    } catch (error) {
      controls.labInfo.textContent = error instanceof Error ? error.message : String(error);
      controls.labInfo.classList.add("error");
    }
    if (analysisMode === "closing") drawAnalysis();
  }

  function showInModelLab(n, m, j, mirror) {
    controls.labN.value = String(n);
    populateWindings();
    controls.labWinding.value = String(m);
    populateLevels();
    controls.labLevel.value = String(j);
    controls.labMirror.checked = mirror;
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

  function criticalData(circle, phase) {
    const n = circle.n;
    const m = circle.family.winding;
    const j = circle.level;
    const star = circle.mirror ? "mirror " : "";
    const label = circle.rightAngle
      ? `Right-angle ${star}circle · N = ${n}, j = ${j}`
      : m === 3 && j === 1 && !circle.mirror
        ? `Principal family · N = ${n}`
        : `cn ${star}circle · N = ${n}, m = ${m}, j = ${j}`;
    const description = [
      `Exact torsion-critical cn circle κₙ = A cn(ω + nδ; k), δ = 2Km/N, generated in the browser.`,
      window.KaleidocycleAxialLab.classifyCircle(circle).description,
      circle.inertia
        ? `Torsion Hessian: ${inertiaType(circle.inertia)}.`
        : "With six hinges this circle is the whole anti-oriented configuration space: the ring closes only at μ = π/2.",
    ].join(" ");
    return {
      name: `cn_n${n}_m${m}_j${j}${circle.mirror ? "_mirror" : ""}`,
      n,
      hinges: circle.hingesAt(phase),
      metadata: {
        kind: "critical",
        label,
        description,
        oriented: circle.sign === 1,
        family_parameters: {
          family: "cn",
          N: n,
          m: circle.winding,
          m_base: m,
          j,
          k: circle.family.modulus,
          mirror: circle.mirror,
          phase,
          phase_period: circle.family.phasePeriod,
        },
        hessian_inertia: circle.inertia,
        generated_in: "Kaleidocycle Studio",
      },
    };
  }

  function generateCritical(n, m, j, mirror, phaseFraction = null) {
    const circle = Families.criticalCircle(n, m, j, { mirror });
    const phase = phaseFraction === null ? 0.3 : phaseFraction * circle.family.phasePeriod;
    const data = criticalData(circle, phase);
    return loadData(data, data.name, "", {
      circle,
      phase,
      generated: { type: "critical", n, m, j, mirror },
    });
  }

  function generateKnot(cells, turns, mirror) {
    const n = 3 * cells;
    const selfLinking = signedText(mirror ? 1.5 * cells - cells * turns : cells * turns);
    const knot = turns === 1 ? null : `T(${turns},${cells})`;
    const data = {
      name: `torus_knot_m${cells}_k${turns}${mirror ? "_mirror" : ""}`,
      n,
      hinges: Families.torusKnotHinges(cells, turns, { mirror }),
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
          controls.labMirror.checked,
        );
      }
    } catch (error) {
      console.error(error);
      toast(error instanceof Error ? error.message : String(error));
    }
  }

  const mirrorName = (name) => name.endsWith("_mirror")
    ? name.slice(0, -"_mirror".length) : `${name}_mirror`;

  function mirrorModel() {
    if (!model) return;
    const hingesNow = Families.mirrorHinges(model.hinges());
    const sourceMetadata = poseEdit ? {} : modelMetadata;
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
        ...modelMetadata.family_parameters,
        mirror: !modelMetadata.family_parameters.mirror,
      };
    }
    let circle = null;
    if (currentCircle && !poseEdit) {
      circle = Families.criticalCircle(
        currentCircle.n,
        currentCircle.family.winding,
        currentCircle.level,
        { mirror: !currentCircle.mirror },
      );
      metadata.description += " " + window.KaleidocycleAxialLab.classifyCircle(circle).description;
      metadata.family_parameters = {
        ...(modelMetadata.family_parameters || {}),
        family: "cn",
        N: circle.n,
        m: circle.winding,
        m_base: circle.family.winding,
        j: circle.level,
        k: circle.family.modulus,
        mirror: circle.mirror,
        phase: currentPhase,
        phase_period: circle.family.phasePeriod,
      };
    }
    const mirrored = !(generatedSource?.mirror || currentSampleMirror);
    const source = generatedSource && !poseEdit
      ? { ...generatedSource, mirror: !generatedSource.mirror }
      : null;
    const sampleKey = poseEdit ? "" : currentSampleKey;
    const ok = loadData(
      { name: mirrorName(model.name), n: model.n, hinges: hingesNow, metadata,
        comment: alternateMirrorComment },
      mirrorName(currentFileName),
      "",
      { circle, phase: currentPhase, generated: source, alternateComment: model.comment,
        libraryMirror: Boolean(sampleKey), halfWidth: controls.ribbonWidth.value },
    );
    if (ok && !source && sampleKey) {
      currentSampleKey = sampleKey;
      currentSampleMirror = mirrored;
      element("configurationTag").textContent = `N = ${model.n} · ${mirrored ? "mirror" : sampleSource}`;
      if (!mirrored) {
        element("selectedExample").textContent = friendlyName(sampleKey, samples[sampleKey]);
        modelMetadata = { ...(samples[sampleKey]?.metadata || modelMetadata) };
        updateAbout();
      }
      writeHash();
    }
    if (ok) toast("Mirror dual: μ ↦ π − μ, σ ↦ (−1)ᴺσ, SL ↦ N/2 − SL.");
  }

  let currentSampleMirror = false;

  // ---------------------------------------------------------------------
  // URL state
  // ---------------------------------------------------------------------

  // The phase in turns, to four places; a phase that rounds up to one full
  // period is the phase zero.
  const roundedPhase = (turns) => (Math.round((((turns % 1) + 1) % 1) * 1e4) % 1e4) / 1e4;

  function writeHash() {
    let hash = "";
    if (generatedSource?.type === "critical") {
      const { n, m, j, mirror } = generatedSource;
      const rounded = currentCircle
        ? roundedPhase(currentPhase / currentCircle.family.phasePeriod) : 0;
      hash = `critical=${n},${m},${j}${mirror ? "&mirror=1" : ""}&phase=${rounded.toFixed(4)}`;
    } else if (generatedSource?.type === "knot") {
      const { cells, turns, mirror } = generatedSource;
      hash = `knot=${cells},${turns}${mirror ? "&mirror=1" : ""}`;
    } else if (currentSampleKey) {
      hash = `sample=${encodeURIComponent(currentSampleKey)}${currentSampleMirror ? "&mirror=1" : ""}`;
      // On its circle a sample records a phase other than the one it was saved at.
      if (currentCircle && !poseEdit) {
        const period = currentCircle.family.phasePeriod;
        const rounded = roundedPhase(currentPhase / period);
        if (rounded !== roundedPhase(samplePhase / period)) hash += `&phase=${rounded.toFixed(4)}`;
      }
    }
    try {
      const url = new URL(window.location.href);
      url.hash = hash;
      window.history.replaceState(null, "", url);
    } catch (error) {
      // History updates are a convenience; ignore failures (e.g. sandboxed frames).
    }
  }

  function applyHash() {
    const hash = window.location.hash.replace(/^#/, "");
    if (!hash) return false;
    const parameters = new URLSearchParams(hash);
    const mirror = parameters.get("mirror") === "1";
    try {
      if (parameters.has("critical")) {
        const [n, m, j] = parameters.get("critical").split(",").map(Number);
        if (![n, m, j].every(Number.isInteger) ||
            n < Number(controls.labN.min) || n > Number(controls.labN.max)) {
          throw new RangeError("The link does not name a critical circle of the Model lab.");
        }
        const phase = parameters.has("phase") ? Number(parameters.get("phase")) : NaN;
        if (!generateCritical(n, m, j, mirror, Number.isFinite(phase) ? phase : null)) return false;
        showInModelLab(n, m, j, mirror);
        return true;
      }
      if (parameters.has("knot")) {
        const [cells, turns] = parameters.get("knot").split(",").map(Number);
        const listed = [...controls.labCells.options].some((option) => Number(option.value) === cells);
        if (!listed || !Number.isInteger(turns) || turns < 1 || 2 * turns >= cells ||
            Families.gcd(cells, turns) !== 1) {
          throw new RangeError("The link does not name a torus knot of the Model lab.");
        }
        if (!generateKnot(cells, turns, mirror)) return false;
        setLabMode("knot");
        controls.labCells.value = String(cells);
        populateKnotControls();
        controls.labTurns.value = String(turns);
        controls.labKnotMirror.checked = mirror;
        updateLabInfo();
        return true;
      }
      if (parameters.has("sample")) {
        const key = parameters.get("sample");
        if (!samples[key]) {
          toast("The link names an example that this studio does not have.");
          return false;
        }
        if (!loadSample(key)) return false;
        const phase = parameters.has("phase") ? Number(parameters.get("phase")) : NaN;
        if (Number.isFinite(phase) && currentCircle) {
          currentPhase = phase * currentCircle.family.phasePeriod;
          model.setHinges(currentCircle.hingesAt(currentPhase));
          rebuildGeometry();
        }
        if (mirror) mirrorModel();
        else writeHash();
        return true;
      }
    } catch (error) {
      console.warn("Ignoring an invalid link.", error);
      toast("The link describes a model that could not be built.");
    }
    return false;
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
    if (hit || !fittedWidth) return hit?.object || null;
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
    if (event.button !== 0 || !model) return;
    element("gestureHint").style.opacity = "0";
    const hit = pickHandle(event);
    renderer.domElement.setPointerCapture(event.pointerId);
    pointerState.x = event.clientX;
    pointerState.y = event.clientY;
    if (hit) {
      setRunning(false);
      optimizer.reset();
      pointerState.mode = "vertex";
      pointerState.vertex = hit.userData.vertex;
      const normal = camera.getWorldDirection(new THREE.Vector3());
      pointerState.plane.setFromNormalAndCoplanarPoint(normal, hit.position);
      renderer.domElement.style.cursor = "grabbing";
      element("editState").textContent = `Moving vertex ${pointerState.vertex}`;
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
        pendingDragTarget = rotateBack(displayRotation, target.toArray());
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
      if (pendingDragTarget !== null) {
        model.dragVertex(pointerState.vertex, pendingDragTarget);
        pendingDragTarget = null;
        invalidatePrintContacts();
        markEdited();
      }
      // Run the restoration to convergence: it is only linear at a torsion extremum.
      const restored = model.project(96);
      element("editState").textContent = restored ? "Constraints restored" : "Closure not restored";
      setTimeout(() => {
        if (element("editState").textContent === "Constraints restored") {
          element("editState").textContent = "Ready";
        }
      }, 1300);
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

  // ---------------------------------------------------------------------
  // Files, capture and sharing
  // ---------------------------------------------------------------------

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
        currentSampleMirror = false;
        loadData(JSON.parse(reader.result), file.name);
      } catch (error) {
        toast(`Could not read ${file.name}: ${error.message}`);
      }
    });
    reader.readAsText(file);
  }

  let dragDepth = 0;
  window.addEventListener("dragenter", (event) => {
    event.preventDefault();
    dragDepth += 1;
    element("dropZone").classList.add("visible");
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("dragleave", (event) => {
    event.preventDefault();
    dragDepth -= 1;
    if (dragDepth <= 0) element("dropZone").classList.remove("visible");
  });
  window.addEventListener("drop", (event) => {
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
    if (!model) return;
    model.comment = controls.comment.value;
    if (currentSampleKey && !currentSampleMirror && !poseEdit) {
      samples[currentSampleKey].comment = model.comment;
    }
    renderComment();
  });

  controls.export.addEventListener("click", () => {
    const payload = model.toJSON();
    const metadata = poseEdit
      ? { [poseEdit === "optimized" ? "optimized_from" : "edited_from"]: model.name, source_metadata: modelMetadata.source_metadata ?? modelMetadata }
      : { ...payload.metadata, ...modelMetadata };
    if (!poseEdit && currentCircle && metadata.family_parameters?.family === "cn") {
      metadata.family_parameters = { ...metadata.family_parameters, phase: currentPhase };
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
      `${currentFileName}${poseEdit ? "_edited" : ""}.json`,
    );
    toast("The current constrained configuration was exported.");
  });

  controls.surfaceStyle.addEventListener("change", () => {
    const style = controls.surfaceStyle.value;
    if (style !== "print") geometricSurface = style;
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
    for (const [input, value] of dimensions) {
      input.value = String(value);
      input.placeholder = String(value);
    }
    controls.printHinge.value = defaults.hinge_type;
    controls.printRing.checked = defaults.with_ring;
    controls.printMinClearance.value = String(Print.MIN_CLEARANCE);
    syncPrintFitFields();

    function applyPrintSettings() {
      syncPrintFitFields();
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
      if (printState.enabled) {
        setPrintTag("Updating…");
        schedulePrintBuild();
      } else setPrintTag("Off");
    }

    for (const [input] of dimensions) input.addEventListener("input", applyPrintSettings);
    controls.printKnuckleGap.addEventListener("input", applyPrintSettings);
    controls.printHinge.addEventListener("change", applyPrintSettings);
    controls.printRing.addEventListener("change", applyPrintSettings);
    controls.printMinClearance.addEventListener("input", () => {
      invalidatePrintContacts();
      showPrintSettingsStatus();
      if (printState.enabled) rebuildGeometry();
    });
    controls.printShow.addEventListener("change", () => setPrintEnabled(controls.printShow.checked));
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

  controls.capture.addEventListener("click", () => {
    renderer.render(scene, camera);
    const anchor = document.createElement("a");
    anchor.download = `${currentFileName}.png`;
    anchor.href = renderer.domElement.toDataURL("image/png");
    anchor.click();
  });

  function toggleRecording() {
    if (recorder) {
      recorder.stop();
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
      recorder = new MediaRecorder(
        renderer.domElement.captureStream(60),
        mimeType ? { mimeType, videoBitsPerSecond: 8e6 } : undefined,
      );
    } catch (error) {
      recorder = null;
      toast("Could not start the recorder.");
      return;
    }
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("stop", () => {
      const type = recorder.mimeType || mimeType || "video/webm";
      const extension = type.includes("mp4") ? "mp4" : "webm";
      download(new Blob(chunks, { type }), `${currentFileName}.${extension}`);
      recorder.stream.getTracks().forEach((track) => track.stop());
      recorder = null;
      controls.record.classList.remove("recording");
      controls.record.setAttribute("aria-pressed", "false");
      controls.record.title = "Record a video clip";
      toast("The clip was saved.");
    });
    recorder.start(250);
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
      toast(poseEdit ? "Copied the starting model link. Export JSON to save this pose."
        : "A link to this model was copied.");
    } catch (error) {
      window.prompt("Copy this link:", link);
    }
  });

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

  const studioTabs = Array.from(element("studioTabs").querySelectorAll('[role="tab"]'))
    .filter((tab) => !tab.hidden);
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

  function selectStudioTab(nextTab) {
    if (nextTab.id === "analysisTab" && !viewportAnalysis.hidden) returnAnalysisToSidebar(true);
    for (const tab of studioTabs) {
      const selected = tab === nextTab;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      element(tab.getAttribute("aria-controls")).hidden = !selected;
    }
    nextTab.closest(".panel").scrollTop = 0;
    refreshAnalysisLocation();
  }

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

  for (const [index, tab] of studioTabs.entries()) {
    tab.addEventListener("click", () => selectStudioTab(tab));
    tab.addEventListener("keydown", (event) => {
      const count = studioTabs.length;
      const targetIndex = {
        ArrowLeft: (index + count - 1) % count,
        ArrowRight: (index + 1) % count,
        Home: 0,
        End: count - 1,
      }[event.key];
      if (targetIndex === undefined) return;
      event.preventDefault();
      const next = studioTabs[targetIndex];
      next.focus();
      selectStudioTab(next);
    });
  }

  // maxTurn bounds the motion along a critical circle, in turns of its phase.
  function advanceSelectedFlow(target, maxCalls, deadline = Infinity, maxTurn = Infinity) {
    const kind = controls.flowKind.value;
    const order = Number(controls.flowOrder.value);
    const motion = circleMotion(model, kind, order);
    flowHeld = false;
    if (motion && Number.isFinite(model.flowTime + target)) {
      // A flow far faster than X(1) would pass many turns between two frames.
      flowHeld = Math.abs(motion.rate * target) > maxTurn;
      const time = flowHeld ? Math.sign(target) * maxTurn / Math.abs(motion.rate) : target;
      moveOnCircle(model, currentCircle, motion.fraction + motion.rate * time);
      model.flowTime += time;
      return time;
    }
    const sign = Math.sign(target);
    let remaining = Math.abs(target);
    let advanced = 0;
    try {
      for (let call = 0; call < maxCalls && remaining > 0; call += 1) {
        if (call > 0 && performance.now() >= deadline) break;
        const requested = sign * Math.min(maxSolverStep, remaining);
        const accepted = model.advanceFlow(kind, order, requested);
        if (!(accepted * sign > 0) || !Number.isFinite(accepted)) {
          throw new RangeError("The flow could not advance at this precision.");
        }
        advanced += accepted;
        remaining -= Math.abs(accepted);
        projectionCounter += 1;
        if (projectionCounter === 12) {
          projectionCounter = 0;
          model.project(2);
        }
      }
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      setRunning(false);
      toast(error.message);
    }
    if (advanced) keepOnCircle();
    return advanced;
  }

  // On a critical circle every flow moves the phase at a constant rate and
  // does nothing else. For X(j) = β(j) X(1) and for the sine–Gordon flow the
  // rate is the closed-form constant times the rate of X(1), so the ring is
  // moved along its circle with no numerical integration: this is exact at
  // every order, whereas an integrated higher flow is stiff, loses its field
  // to rounding error, and leaves the unstable circles with closing index
  // j ≥ 2. A higher negative flow has no closed-form constant here; its rate
  // is read from the computed field while that field is tangent to the circle.
  // Returns the phase in turns and its rate per unit of flow time, or null.
  let circleRate = { circle: null, kind: "", order: 0, value: null };
  function circleMotion(ring, kind, order) {
    if (!currentCircle || poseEdit || !Stationary) return null;
    const circle = currentCircle;
    const fraction = orbits.phaseOf(circle, ring);
    if (fraction === null) return null;
    if (circleRate.circle !== circle || circleRate.kind !== kind || circleRate.order !== order) {
      const inner = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
      const kappa = orbits.circleCurvatures(circle, fraction);
      const tangent = orbits.circleTangent(circle, fraction);
      const along = (field) => inner(field, tangent) / inner(tangent, tangent);
      const first = along(ring.vectorField("hierarchy", 1, kappa));
      const lambda = Mathematics.recurrenceDiagnostics(kappa, circle.torsionAngle, circle.sign).multiplier;
      let value = null;
      let closedForm = true;
      if (kind === "hierarchy") {
        const invariant = Stationary.stationaryInvariant(kappa, lambda, circle.sign);
        value = first * Stationary.flowProportionality(lambda, invariant, order)[order - 1];
      } else if (kind === "negative" && order === 1) {
        value = first * Stationary.sineGordonProportionality(kappa, lambda, circle.torsionAngle);
      } else if (kind === "negative") {
        closedForm = false;
        const field = ring.vectorField("negative", order, kappa);
        const rate = along(field);
        const transverse = Math.hypot(...field.map((v, index) => v - rate * tangent[index]));
        if (transverse <= 1e-6 * Math.hypot(...field)) value = rate;
      }
      circleRate = { circle, kind, order, value: Number.isFinite(value) ? value : null, closedForm };
    }
    return circleRate.value === null
      ? null : { fraction, rate: circleRate.value, closedForm: circleRate.closedForm };
  }

  function moveOnCircle(ring, circle, fraction) {
    ring.curvatures = orbits.circleCurvatures(circle, fraction);
    ring.torsionAngle = circle.torsionAngle;
    ring.update();
  }

  // An integrated flow that started on a critical circle is returned to the
  // point of the circle at its phase while the pose is still on the circle.
  function keepOnCircle() {
    if (!currentCircle || poseEdit) return;
    const phase = orbits.phaseOf(currentCircle, model);
    if (phase !== null) moveOnCircle(model, currentCircle, phase);
  }

  // A flow whose reliable time steps are far below one frame does not move:
  // say so instead of running at a frame or two per second.
  let slowFlowSince = null;
  let flowHeld = false;
  function watchFlowProgress(advanced, target, now) {
    if (!running || flowHeld || Math.abs(advanced) >= 1e-4 * Math.abs(target)) {
      slowFlowSince = null;
      return;
    }
    slowFlowSince ??= now;
    if (now - slowFlowSince < 3000) return;
    slowFlowSince = null;
    setRunning(false);
    toast(`${flowLabel()} needs time steps too small to animate here. Try a lower order.`);
  }

  function stepFlow() {
    setRunning(false);
    optimizer.reset();
    const requested = direction * playbackRate() * 0.0012;
    const calls = Math.ceil(Math.abs(requested) / maxSolverStep);
    if (!advanceSelectedFlow(requested, calls, Infinity, maxTurnsPerSecond / 60)) return;
    model.project(3);
    projectionCounter = 0;
    rebuildGeometry();
  }

  function reverseFlow() {
    direction *= -1;
    controls.reverse.textContent = direction < 0 ? "Forward" : "Reverse";
    updateFlowControls();
  }

  function resetShape() {
    setRunning(false);
    model.restore();
    optimizer.reset();
    currentPhase = Number(modelMetadata.family_parameters?.phase ?? currentPhase);
    showEditedPose(initialPoseEdit);
    writeHash();
    toast("The initial configuration was restored.");
  }

  element("analysisView").addEventListener("change", () => {
    const view = element("analysisView").value;
    for (const section of analysisWorkspace.querySelectorAll("[data-analysis-view]")) {
      section.hidden = section.dataset.analysisView !== view;
    }
    if (view !== "optimisation") optimizer.pause();
    else optimizer.resize();
    drawAnalysis();
    updateResearchPanels();
  });
  element("closingSource").addEventListener("change", drawAnalysis);
  const theoryToggle = element("analysisTheory");
  try { theoryToggle.checked = localStorage.getItem("kaleidocycle.analysis.theory") === "on"; } catch {}
  function showTheoryNotes() {
    analysisWorkspace.classList.toggle("show-theory", theoryToggle.checked);
  }
  theoryToggle.addEventListener("change", () => {
    showTheoryNotes();
    try { localStorage.setItem("kaleidocycle.analysis.theory", theoryToggle.checked ? "on" : "off"); } catch {}
  });
  showTheoryNotes();
  element("showConservedAxis").addEventListener("change", updateConservedAxis);
  function clearFlowComparison(message = "") {
    comparedConfiguration = null;
    element("flowComparisonResults").hidden = true;
    element("flowComparison").textContent = message;
  }
  element("compareField").addEventListener("change", () => clearFlowComparison());
  element("compareFlows").addEventListener("click", () => {
    if (!model) return;
    setRunning(false);
    optimizer.pause();
    const kind = element("compareField").value;
    const label = kind === "hierarchy" ? "X(2)" : "X(−1)";
    try {
      const result = model.compareFlowComposition(kind);
      const show = (x) => Number.isFinite(x) ? x.toExponential(2) : "—";
      element("compareEndpoint").textContent = show(result.endpointError);
      element("compareDrift").textContent = show(result.integralDrift);
      const values = [
        ["X(1) speed", show(result.speeds[0])], [label + " speed", show(result.speeds[1])],
        ["Transverse fraction", show(result.relativeTransverse)], ["Initial I₃", metric(result.initialIntegral)],
        ["Fold margin (rad)", metric(result.foldMargin)], ["Lower bound (rad)", show(result.energyBound)],
      ];
      element("compareNumbers").replaceChildren(...values.map(([name, value]) => {
        const row = document.createElement("div");
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = name; dd.textContent = value; row.append(dt, dd);
        return row;
      }));
      comparedConfiguration = model.configuration;
      element("flowComparison").textContent = "Current pose · t = " + metric(model.flowTime);
      element("flowComparisonResults").hidden = false;
    } catch (error) { clearFlowComparison(error.message); }
  });

  controls.play.addEventListener("click", () => setRunning(!running));
  controls.reverse.addEventListener("click", reverseFlow);
  controls.step.addEventListener("click", stepFlow);
  function changeContactFlow() {
    invalidatePrintContacts();
    updateFlowControls();
    if (printState.enabled) rebuildGeometry();
  }
  controls.flowKind.addEventListener("change", changeContactFlow);
  controls.flowOrder.addEventListener("input", changeContactFlow);
  controls.flowRate.addEventListener("input", updateFlowControls);

  controls.torsion.addEventListener("input", () => {
    setRunning(false);
    optimizer.reset();
    pendingTorsion = Number(controls.torsion.value);
    controls.torsionValue.textContent = `${pendingTorsion.toFixed(4)} rad`;
    element("editState").textContent = "Solving…";
  });
  controls.torsion.addEventListener("change", () => { torsionReleased = true; });
  controls.resetShape.addEventListener("click", resetShape);
  controls.setInitial.addEventListener("click", () => {
    optimizer.reset();
    model.initialState = model.snapshot();
    initialPoseEdit = poseEdit;
    model.flowTime = 0;
    updateDiagnostics();
    toast("The current shape is now the initial configuration.");
  });
  controls.mirror.addEventListener("click", mirrorModel);

  controls.labCriticalTab.addEventListener("click", () => setLabMode("critical"));
  controls.labKnotTab.addEventListener("click", () => setLabMode("knot"));
  controls.labN.addEventListener("input", populateWindings);
  controls.labWinding.addEventListener("change", populateLevels);
  controls.labLevel.addEventListener("change", updateLabInfo);
  controls.labMirror.addEventListener("change", updateLabInfo);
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
    controls.labMirror.checked = false;
    updateLabInfo();
    generateFromLab();
  });
  controls.phase.addEventListener("input", () => {
    if (!currentCircle || poseEdit) return;
    setRunning(false);
    optimizer.reset();
    pendingPhase = Number(controls.phase.value);
  });
  controls.phase.addEventListener("change", writeHash);

  Object.entries(controls.analysisButtons).forEach(([mode, button]) =>
    button.addEventListener("click", () => setAnalysisMode(mode)));

  controls.colourMode.addEventListener("change", rebuildGeometry);
  controls.ribbonWidth.addEventListener("input", () => {
    if (!fittedWidth) ordinaryWidth.value = controls.ribbonWidth.value;
    updateWidthLabel();
    rebuildGeometry();
  });
  controls.opacity.addEventListener("input", () => {
    controls.opacityValue.textContent = Number(controls.opacity.value).toFixed(2);
    surfaceMaterial.opacity = Number(controls.opacity.value);
  });
  [controls.centreline, controls.hinges, controls.handles, controls.stabilise].forEach(
    (control) => control.addEventListener("change", rebuildGeometry),
  );
  controls.resetView.addEventListener("click", resetCamera);

  window.addEventListener("keydown", (event) => {
    if (element("exampleLibrary").open) return;
    // Some keyboard layouts type the brackets with AltGr or Option.
    const bracket = event.key === "[" || event.key === "]";
    if (event.metaKey || (!bracket && (event.ctrlKey || event.altKey)) || !model) return;
    const target = event.target;
    const tag = target?.tagName;
    if (tag === "SELECT" || tag === "TEXTAREA") return;
    if (tag === "INPUT" && target.type !== "range" && target.type !== "checkbox") return;
    const key = event.key;
    if (key === " " && tag !== "BUTTON" && tag !== "SUMMARY" && target.type !== "checkbox") {
      event.preventDefault();
      if (!event.repeat) setRunning(!running);
    } else if (key === ".") stepFlow();
    else if (key === "[" || key === "]") {
      const next = Number(controls.flowOrder.value) + (key === "]" ? 1 : -1);
      controls.flowOrder.value = String(
        Math.max(1, Math.min(Number(controls.flowOrder.max), next)),
      );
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

  window.addEventListener("hashchange", () => {
    // Ignore our own replaceState updates; react to edited links only. A link
    // that cannot be followed gives way to the link of the model on screen.
    if (!applyHash() && model) writeHash();
  });

  function resizeRenderer() {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
    updatePrintContactOverlay();
    requestRender();
  }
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

    if (pendingTorsion !== null) {
      const requested = pendingTorsion;
      pendingTorsion = null;
      const previous = model.torsionAngle;
      const succeeded = model.setTorsion(requested);
      if (succeeded) invalidatePrintContacts();
      if (model.torsionAngle !== previous) markEdited();
      controls.torsion.value = String(model.torsionAngle);
      element("editState").textContent = succeeded ? "Constraints restored" : "Limit reached";
      if (!succeeded) {
        toast(model.n === 6 && model.sign === -1
          ? "An anti-oriented ring with six hinges closes only at μ = π/2."
          : "That torsion value is not reachable on this local branch.");
      }
      rebuildGeometry();
    }
    if (torsionReleased && pendingTorsion === null) {
      // Re-centre the window of the slider on the torsion that was reached.
      torsionReleased = false;
      if (model) syncTorsionSlider();
    }
    if (pendingPhase !== null && currentCircle) {
      const fraction = pendingPhase;
      pendingPhase = null;
      currentPhase = fraction * currentCircle.family.phasePeriod;
      try {
        model.setHinges(currentCircle.hingesAt(currentPhase));
        controls.torsion.value = String(model.torsionAngle);
        controls.phaseValue.textContent = `ω = ${phaseText(fraction)} · 4K`;
        element("editState").textContent = "On the critical circle";
      } catch (error) {
        console.error(error);
      }
      rebuildGeometry();
    }
    if (pendingDragTarget !== null && pointerState.vertex >= 0) {
      const target = pendingDragTarget;
      pendingDragTarget = null;
      model.dragVertex(pointerState.vertex, target);
      invalidatePrintContacts();
      markEdited();
      rebuildGeometry();
    }
    optimizer.tick();
    if (running && elapsed > 0) {
      const scaledElapsed = playbackRate() * elapsed;
      // Allow up to ten solver calls per 60 Hz frame at 1×, proportionally more at higher rates.
      const maxCalls = Math.min(96, Math.ceil(600 * scaledElapsed));
      const target = direction * flowTimePerSecond * scaledElapsed;
      const advanced = advanceSelectedFlow(
        target, maxCalls, performance.now() + 6, maxTurnsPerSecond * elapsed);
      if (advanced) rebuildGeometry();
      watchFlowProgress(advanced, target, now);
    } else slowFlowSince = null;
    if (autoRotate && pointerState.mode !== "orbit" && elapsed > 0) {
      cameraState.yaw += elapsed * 0.32;
      updateCamera();
    }
    // A recording takes its frames from the canvas as they are drawn.
    if (renderRequested || recorder) {
      renderRequested = false;
      renderer.render(scene, camera);
    }
  }

  async function start() {
    try {
      await loadSampleData();
      resizeRenderer();
      const openLibrary = window.KaleidocycleExampleLibrary.create(
        catalogue.samples, samples, friendlyName, loadSample,
      );
      controls.browse.disabled = false;
      controls.browse.addEventListener("click", () => openLibrary(currentSampleMirror ? "" : currentSampleKey));
      populateWindings();
      populateKnotControls();
      setLabMode("critical");
      updateFlowControls();
      if (!applyHash()) {
        const initialKey = samples[catalogue.default] ? catalogue.default : catalogue.samples[0]?.name;
        loadSample(initialKey);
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
})();

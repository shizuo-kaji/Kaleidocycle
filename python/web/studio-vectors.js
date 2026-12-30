/* Infinitesimal vertex displacements in the same rotation quotient as the
 * displayed ring. Both coordinate systems give a variation of each edge. */
(function initialiseStudioVectors(studio) {
  "use strict";
  if (!studio) return;
  const { THREE, Mathematics, element, threeVector, requestRender } = studio;
  const menu = element("motionVectors");
  const limit = 60;
  const tip = "Vertex directions without translation or rigid rotation. The longest arrow is half an edge. " +
    "Flow follows playback direction. To show a Hessian mode, measure a pose in Analysis → Hessian modes.";
  menu.title = tip;

  // The frame of the first edge stays fixed. Varying bending angle φᵢ
  // rotates each subsequent edge about Bᵢ, starting at edge i.
  function flowVariation(model, flow, direction) {
    const motion = studio.circleMotion(model, flow);
    if (!motion?.closedForm && studio.fieldRoundingError() > 0.1) {
      throw new Error("The flow field is unresolved at this order.");
    }
    const field = motion
      ? studio.currentCircle.tangent(motion.fraction).map(x => x * motion.rate)
      : model.vectorField(flow);
    if (Math.max(...field.map(Math.abs)) < 1e-11) {
      throw new Error(studio.flowSymbol(flow) + " is stationary to numerical precision here.");
    }
    const b = model.binormals, omega = new THREE.Vector3();
    return i => {
      if (i) omega.addScaledVector(threeVector(b[i]),
        direction * field[i] / (1 + model.curvatures[i] ** 2 / 4));
      const frame = model.configuration.frames[i];
      return new THREE.Vector3().crossVectors(omega, new THREE.Vector3(frame[0], frame[3], frame[6]));
    };
  }

  // Differentiate Tᵢ = normalise(Bᵢ × Bᵢ₊₁). The last variation is
  // δBₙ = σ δB₀, including for anti-oriented rings.
  function modeVariation(model, mode) {
    const b = model.binormals.map(threeVector);
    const db = model.curvatures.map((_, i) => new THREE.Vector3().fromArray(mode.vector, 3 * i));
    db.push(db[0].clone().multiplyScalar(model.sign));
    return i => {
      const edge = new THREE.Vector3().crossVectors(b[i], b[i + 1]);
      const length = edge.length();
      edge.divideScalar(length);
      const d = new THREE.Vector3().crossVectors(db[i], b[i + 1])
        .add(new THREE.Vector3().crossVectors(b[i], db[i + 1]));
      return d.addScaledVector(edge, -d.dot(edge)).divideScalar(length);
    };
  }

  function vertexDirections(model, edgeVariation) {
    const velocities = [], sum = new THREE.Vector3(), mean = new THREE.Vector3();
    for (let i = 0; i < model.n; i++) {
      velocities.push(sum.clone());
      mean.add(sum);
      sum.add(edgeVariation(i));
    }
    mean.divideScalar(model.n);
    const speed = Math.max(...velocities.map(v => v.sub(mean).length()));
    if (!(speed > 1e-11) || !Number.isFinite(speed) || !(sum.length() < speed * 1e-5)) {
      throw new Error("No resolved closed-chain motion at this pose.");
    }
    // Differentiate the least-squares fit at zero displacement. Scale the
    // perturbation to 10⁻⁵ edges even for a very fast flow. No model update.
    const points = model.displayVertices().slice(0, model.n).map(threeVector);
    const target = studio.lastDisplay.points.slice(0, model.n);
    function aligned(h) {
      const sample = points.map((p, i) => p.clone().addScaledVector(velocities[i], h / speed));
      const rotation = Mathematics.bestRotation(sample.map(p => p.toArray()), target);
      const matrix = new THREE.Matrix3().set(...rotation);
      return sample.map(p => p.applyMatrix3(matrix));
    }
    const step = 1e-5;
    const plus = aligned(step), minus = aligned(-step);
    const vectors = plus.map((p, i) => p.sub(minus[i]));
    const peak = Math.max(...vectors.map(v => v.length()));
    if (!(peak > 1e-10)) throw new Error("No resolved motion after removing rigid drift.");
    return vectors.map(v => v.multiplyScalar(0.5 / peak));
  }

  // A single instanced draw for all arrows. Each local +Y axis points to
  // the arrowhead. Depth-independent rendering keeps short arrows visible.
  const arrow = new THREE.LatheGeometry([[0, 0], [.016, 0], [.016, .72], [.063, .72], [0, 1]]
    .map(([r, y]) => new THREE.Vector2(r, y)), 10);
  const glyphs = new THREE.InstancedMesh(arrow, new THREE.MeshBasicMaterial({
    depthTest: false, depthWrite: false, transparent: true, toneMapped: false,
  }), limit);
  glyphs.name = "Vertex directions";
  glyphs.renderOrder = 5;
  glyphs.frustumCulled = false;
  glyphs.visible = false;
  studio.modelGroup.add(glyphs);
  const up = new THREE.Vector3(0, 1, 0), stamp = new THREE.Object3D();
  function draw(vectors, mode) {
    glyphs.material.color.set(mode === "flow" ? 0xff7729 : 0x2789e8).convertSRGBToLinear();
    glyphs.count = vectors.length;
    vectors.forEach((vector, i) => {
      const length = vector.length(), width = Math.min(1, length / .16);
      stamp.position.fromArray(studio.lastDisplay.points[i]);
      if (length > 0) stamp.quaternion.setFromUnitVectors(up, vector.normalize());
      stamp.scale.set(width, length, width);
      stamp.updateMatrix();
      glyphs.setMatrixAt(i, stamp.matrix);
    });
    glyphs.instanceMatrix.needsUpdate = true;
    glyphs.visible = true;
  }

  let previous = null;
  function updateVectors() {
    const { model, lastDisplay: display } = studio;
    const mode = menu.value;
    if (mode === "off" || !model || !display) {
      if (glyphs.visible) requestRender();
      glyphs.visible = false;
      previous = null;
      if (menu.title !== tip) menu.title = tip;
      return;
    }
    const flow = studio.selectedFlow(), direction = studio.playbackDirection();
    const eigen = mode === "hessian" && studio.selectedHessianMode();
    if (previous?.display === display && previous.mode === mode && previous.flow === flow &&
        previous.direction === direction && previous.eigen === eigen) return;
    previous = { display, mode, flow, direction, eigen };
    glyphs.visible = false;
    requestRender();
    try {
      if (studio.printState.enabled) throw new Error("Choose a geometric view to see vertex arrows.");
      if (model.n > limit) throw new Error("Vertex arrows are available up to 60 hinges.");
      if (mode === "hessian" && !eigen) throw new Error("Measure this pose in Analysis → Hessian modes first.");
      const variation = eigen ? modeVariation(model, eigen) : flowVariation(model, flow, direction);
      draw(vertexDirections(model, variation), mode);
      menu.title = tip;
    } catch (error) {
      if (menu.title !== error.message) {
        studio.toast(error.message);
        menu.title = error.message;
      }
    }
  }
  menu.addEventListener("change", updateVectors);
  studio.updateVectors = updateVectors;
})(window.KaleidocycleStudio);

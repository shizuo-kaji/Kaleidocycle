/* Conserved wrench, axial braid and screw monodromy of the elliptic circles. */
(function initialiseAxialLab(global) {
  "use strict";

  const Families = global.KaleidocycleFamilies;
  const Mathematics = global.Kaleidocycle;
  const TAU = 2 * Math.PI;
  const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const scale = (v, factor) => v.map(x => factor * x);
  const subtract = (a, b) => a.map((x, i) => x - b[i]);
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];
  const unit = v => scale(v, 1 / Math.hypot(...v));
  const determinant = (a, b) => a[0] * b[1] - a[1] * b[0];
  const applyFrame = (frame, v) => [0, 3, 6].map(i =>
    frame[i] * v[0] + frame[i + 1] * v[1] + frame[i + 2] * v[2]);

  function classifyCircle(circle) {
    const { n, level: p, mirror } = circle;
    const m = circle.family.winding;
    const cover = Families.gcd(n, Families.gcd(m, p));
    if (cover > 1 || (n === 2 * m && p > 1)) {
      const reason = cover > 1
        ? 'The centre line repeats a shorter closed polygon ' + cover + ' times.'
        : 'This is a multiple-turn right-angle branch.';
      return { embedded: false, exponent: null, selfLinking: null, knot: null,
        description: reason + ' The centre line intersects itself at every phase.' };
    }
    const threeEdges = n === 3 * m && Families.gcd(m, p) === 1;
    const finite = (m === 5 && p === 2 && [11, 12, 14, 15, 16, 17].includes(n))
      || (m === 7 && p === 3 && [17, 20].includes(n));
    if (p === 1 || threeEdges || finite) {
      const baseExponent = m * (p - 1);
      const exponent = mirror && baseExponent ? -baseExponent : baseExponent;
      const selfLinking = exponent + circle.winding / 2;
      const knot = p === 1 ? 'unknot' : 'T(' + p + ',' + m + ')' + (mirror ? ' (mirror image)' : '');
      return { embedded: true, exponent, selfLinking, knot,
        description: 'Every phase is an embedded ' + knot + ', with axial crossing sum w = ' +
          exponent + ' and SL = ' + selfLinking + '.' };
    }
    const limitType = Families.gcd(m, p) === 1
      ? ' For this fixed branch all sufficiently large hinge counts give ' +
        (mirror ? 'the mirror of ' : '') + 'T(' + p + ',' + m + ').'
      : '';
    return { embedded: null, exponent: null, selfLinking: null, knot: null,
      description: 'At each embedded phase the centre line is a closed ' + p +
        '-strand braid about the conserved axis. The axial diagram displays the current phase.' + limitType };
  }

  // Work with the actual pose, including the optimiser's initial-frame convention
  // and mirror duals. The force and moment use the positive-torsion Frenet frame.
  function axisGeometry(circle, model) {
    if (!circle || !model || model.n !== circle.n || model.sign !== circle.sign
      || Math.abs(model.torsionAngle - circle.torsionAngle) > 2e-6) return null;
    const { frames, vertices } = model.configuration;
    const q = model.curvatures;
    const mu = model.torsionAngle;
    const c = Math.cos(mu), s = Math.sin(mu);
    const lambda = (circle.mirror ? -1 : 1) * circle.family.multiplier;
    const recurrence = Mathematics.recurrenceDiagnostics(q, mu, model.sign);
    if (!(recurrence.residual < 1e-5) || Math.abs(lambda - recurrence.multiplier) > 2e-5
      || Math.hypot(...subtract(vertices[model.n], vertices[0])) > 1e-6) return null;
    const force = applyFrame(frames[0], [
      (lambda - 2 * c - q[0] * q[1] / 2) / s, (c * q[0] - q[1]) / s, q[0],
    ]);
    const magnitude = Math.hypot(...force);
    if (!(magnitude > 1e-14)) return null;
    const direction = scale(force, 1 / magnitude);
    const localMoment = applyFrame(frames[0], [2, -q[0], c * q[0] / s]);
    const point = scale(cross(direction, localMoment), 1 / magnitude)
      .map((v, i) => v + vertices[0][i]);
    const reference = subtract(vertices[0], point);
    const xAxis = unit(subtract(reference, scale(direction, dot(reference, direction))));
    const yAxis = cross(direction, xAxis);
    const projected = vertices.map(vertex => {
      const v = subtract(vertex, point);
      return [dot(v, xAxis), dot(v, yAxis), dot(v, direction)];
    });
    let angle = 0;
    const coordinates = projected.map(([x, y, z], i) => {
      if (i) {
        const previous = projected[i - 1];
        angle += Math.atan2(previous[0] * y - previous[1] * x, previous[0] * x + previous[1] * y);
      }
      return { radius: Math.hypot(x, y), angle, height: z };
    });
    // The axis vector V has height kappa[n] over the hinge direction B[n], and
    // pairs with the vector area A of the centre line to <V, A> = N.
    const heightError = Math.max(...q.map((value, i) =>
      Math.abs(dot(force, [frames[i][2], frames[i][5], frames[i][8]]) - value)));
    const area = [0, 0, 0];
    for (let i = 0; i < model.n; i++) {
      const product = cross(vertices[i], vertices[i + 1]);
      for (let d = 0; d < 3; d++) area[d] += product[d] / 2;
    }
    return { point, direction, projected, coordinates, turns: angle / TAU,
      force, area, pairing: dot(force, area), heightError };
  }

  // Count only regular diagrams. Endpoint hits, collinear overlaps, triple
  // crossings and spatial contacts must not produce a spurious braid exponent.
  function crossingDiagram(points) {
    const n = points.length - 1;
    const hits = [];
    let exponent = 0;
    const uncertain = reason => ({ hits: [], exponent: null, reason });
    const tol = 2e-8 * Math.max(1, ...points.map(p => Math.hypot(...p)));
    for (let i = 0; i < n; i++) {
      const a = points[i], u = subtract(points[i + 1], a);
      const lengthU = Math.hypot(u[0], u[1]);
      if (lengthU <= tol) return uncertain('An edge projects to a point.');
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const b = points[j], v = subtract(points[j + 1], b), d = subtract(b, a);
        const lengthV = Math.hypot(v[0], v[1]);
        if (lengthV <= tol) return uncertain('An edge projects to a point.');
        const det = determinant(u, v);
        if (Math.abs(det) <= tol * lengthU * lengthV) {
          if (Math.abs(determinant(u, d)) > tol * lengthU) continue;
          const k = Math.abs(u[0]) > Math.abs(u[1]) ? 0 : 1;
          const t0 = d[k] / u[k], t1 = (d[k] + v[k]) / u[k];
          if (Math.max(t0, t1) >= -tol && Math.min(t0, t1) <= 1 + tol)
            return uncertain('Projected edges overlap or have an unresolved near-contact.');
          continue;
        }
        const t = determinant(d, v) / det, h = determinant(d, u) / det;
        if (Math.min(t, h) < -tol || Math.max(t, h) > 1 + tol) continue;
        if (Math.min(t, h, 1 - t, 1 - h) <= tol)
          return uncertain('A crossing lies at a projected vertex.');
        const depth = a[2] + t * u[2] - b[2] - h * v[2];
        if (Math.abs(depth) <= tol) return uncertain('Two edges meet or are too close to resolve.');
        const x = a[0] + t * u[0], y = a[1] + t * u[1];
        if (hits.some(hit => Math.hypot(x - hit.x, y - hit.y) < tol))
          return uncertain('Three or more projected edges meet at one crossing.');
        const sign = Math.sign(det * depth);
        hits.push({ x, y, sign, over: depth > 0 ? i : j });
        exponent += sign;
      }
    }
    return { hits, exponent, reason: '' };
  }

  function screwParameters(circle) {
    const f = circle.family;
    const q = f.curvatures(0);
    const next = Mathematics.twistedShift(q, 1, f.sign);
    const mirrorSign = circle.mirror ? -1 : 1;
    const { sn, dn } = Families.jacobiFunctions(f.step, f.modulus);
    const invariant = 4 * f.modulus ** 2 * (1 - f.modulus ** 2) * (sn / dn) ** 4;
    return { products: q.map((v, i) => mirrorSign * v * next[i]), invariant,
      multiplier: mirrorSign * f.multiplier };
  }

  // Sum the exact per-edge cylindrical angle and height formulae. Θ is the
  // negative of the increasing geometric azimuth about the positive force.
  function screwMonodromy(parameters, torsion) {
    const { products, invariant, multiplier } = parameters;
    const c = Math.cos(torsion), s = Math.sin(torsion);
    const xi = multiplier - 2 * c;
    const magnitude = Math.hypot(xi, Math.sqrt(invariant)) / s;
    let theta = 0, rise = 0;
    for (const product of products) {
      theta -= Math.atan2(magnitude * (2 * invariant + xi * product),
        4 * invariant + c * magnitude ** 2 * product);
      rise += (xi - product / 2) / (s * magnitude);
    }
    return { theta, rise };
  }

  const lime = '#c9f28c', blue = '#75bff2', amber = '#f1bc6a', muted = '#98a59b';
  const format = (x, digits = 4) => Math.abs(x) < 5e-10 ? '0' : Number(x.toFixed(digits)).toString();

  function canvasSurface(canvas) {
    const width = Math.max(220, Math.round(canvas.clientWidth || 320)), height = 186;
    const pixelRatio = Math.min(global.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * pixelRatio) || canvas.height !== Math.round(height * pixelRatio)) {
      canvas.width = Math.round(width * pixelRatio); canvas.height = Math.round(height * pixelRatio);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px system-ui, sans-serif';
    ctx.lineCap = 'round';
    return { ctx, width, height };
  }

  function stroke(ctx, points, colour, width = 1.4) {
    ctx.strokeStyle = colour; ctx.lineWidth = width; ctx.beginPath();
    points.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
  }

  function marker(ctx, x, y, radius, colour) {
    ctx.fillStyle = colour; ctx.beginPath(); ctx.arc(x, y, radius, 0, TAU); ctx.fill();
  }

  function drawProjection(canvas, geometry, diagram, meridian, vertex) {
    const { ctx, width, height } = canvasSurface(canvas);
    const points = geometry.projected;
    const project = ([x, y, z]) => meridian ? [Math.hypot(x, y), z] : [x, y];
    // The radius along a straight spatial edge is nonlinear in the meridian.
    const path = [];
    points.slice(0, -1).forEach((point, i) => {
      const steps = meridian ? 18 : 1;
      for (let a = 0; a < steps; a++) {
        path.push(project(point.map((x, d) => x + (points[i + 1][d] - x) * a / steps)));
      }
    });
    path.push(project(points.at(-1)));
    const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
    const lowX = Math.min(0, ...xs), maxX = Math.max(0, ...xs);
    const lowY = Math.min(0, ...ys), maxY = Math.max(0, ...ys);
    const zoom = Math.min((width - 30) / Math.max(maxX - lowX, 1e-12),
      (height - 34) / Math.max(maxY - lowY, 1e-12));
    const screen = ([x, y]) => [width / 2 + (x - (lowX + maxX) / 2) * zoom,
      height / 2 - (y - (lowY + maxY) / 2) * zoom];
    const [cx, cy] = screen([0, 0]);
    if (meridian) stroke(ctx, [[cx, 8], [cx, height - 8]], muted);
    else {
      stroke(ctx, [[cx - 5, cy], [cx + 5, cy]], muted);
      stroke(ctx, [[cx, cy - 5], [cx, cy + 5]], muted);
    }
    stroke(ctx, path.map(screen), lime, 1.7);
    if (!meridian) {
      diagram.hits.forEach(hit => {
        const centre = screen([hit.x, hit.y]);
        const d = subtract(screen(points[hit.over + 1]), screen(points[hit.over]));
        const along = scale(d, 3.8 / Math.hypot(...d));
        const bridge = [subtract(centre, along), centre.map((v, i) => v + along[i])];
        stroke(ctx, bridge, '#141b17', 5);
        stroke(ctx, bridge, hit.sign > 0 ? blue : amber, 2.4);
      });
    }
    marker(ctx, ...screen(project(points[vertex])), 3.6, amber);
    ctx.fillStyle = muted;
    ctx.fillText(meridian ? 'radius →   height ↑' : 'Along the conserved axis', 6, height - 3);
  }

  function drawScrew(canvas, curve, selectedMu, selectedTheta, closingMu) {
    const { ctx, width, height } = canvasSurface(canvas);
    const left = 48, right = width - 12, top = 18, bottom = height - 25;
    const values = curve.map(p => p[1] / Math.PI);
    const min = Math.min(...values, selectedTheta / Math.PI), max = Math.max(...values, selectedTheta / Math.PI);
    const screen = (mu, theta) => [left + (right - left) * mu / Math.PI,
      bottom - (bottom - top) * (theta / Math.PI - min) / Math.max(max - min, 1e-12)];
    stroke(ctx, [[left, top], [left, bottom], [right, bottom]], muted, 1);
    stroke(ctx, curve.map(([mu, theta]) => screen(mu, theta)), lime, 2);
    const closeX = screen(closingMu, 0)[0];
    ctx.setLineDash([3, 4]); stroke(ctx, [[closeX, top], [closeX, bottom]], blue, 1); ctx.setLineDash([]);
    marker(ctx, ...screen(selectedMu, selectedTheta), 4, amber);
    ctx.fillStyle = muted;
    ctx.fillText('Θ/π', 3, 12);
    ctx.fillText(format(max, 2), 3, top + 6); ctx.fillText(format(min, 2), 3, bottom);
    ctx.fillText('0', left, height - 6); ctx.fillText('μ / π', (left + right) / 2 - 12, height - 6);
    ctx.fillText('1', right - 5, height - 6);
  }

  function create({ container, getCircle, getState }) {
    container.innerHTML = `
      <p class="hint" data-slot="empty">Select an elliptic critical circle to see its axis.</p>
      <div data-slot="body" hidden>
        <label class="control"><span class="label-line">View</span><select data-slot="view">
          <option value="braid">Axial braid</option><option value="meridian">Meridian (radius, height)</option>
          <option value="screw">Screw monodromy</option></select></label>
        <canvas data-slot="canvas" role="img" aria-label="Axial diagram"
          style="width:100%;height:186px;display:block;margin-top:9px"></canvas>
        <div data-slot="projection">
          <dl class="analysis-values">
            <div><dt>Centre line</dt><dd data-slot="knot"></dd></div>
            <div><dt>Axial turns</dt><dd data-slot="turns"></dd></div>
            <div><dt>Crossings</dt><dd data-slot="crossings"></dd></div>
            <div><dt>Signed sum w</dt><dd data-slot="exponent"></dd></div>
            <div><dt>Self-linking SL</dt><dd data-slot="linking"></dd></div>
            <div><dt>Pairing ⟨V, A⟩</dt><dd data-slot="pairing"></dd></div>
          </dl>
          <p class="hint" data-slot="crossingStatus" hidden></p>
          <label class="control"><span class="label-line">Vertex <strong data-slot="vertexNumber">0</strong></span>
            <input data-slot="vertex" type="range" min="0" max="1" value="0" step="1"></label>
          <dl class="analysis-values">
            <div><dt>Radius r</dt><dd data-slot="radius"></dd></div>
            <div><dt>Azimuth ψ/π</dt><dd data-slot="azimuth"></dd></div>
            <div><dt>Height z</dt><dd data-slot="height"></dd></div>
          </dl>
          <details class="theory-note"><summary>Braid and winding</summary>
            <p data-slot="classification"></p>
            <p>Blue and amber mark positive and negative crossings. Azimuth and height are relative to vertex 0.</p>
            <p>The axis vector V has height κₙ over each hinge direction Bₙ. With the vector area A of the centre line, ⟨V, A⟩ = N for every critical ring, so A ≠ 0 and the closing defect vanishes to order exactly four.</p>
            <dl class="analysis-values"><div><dt>Edge azimuth step (rad)</dt><dd data-slot="steps"></dd></div></dl>
          </details>
        </div>
        <div data-slot="experiment" hidden>
          <label class="control"><span class="label-line">Trial torsion μ (diagram only) <strong data-slot="mu"></strong></span>
            <input data-slot="detune" type="range" min="-1" max="1" value="0" step=".002"></label>
          <button type="button" class="ghost-button" data-slot="reset">Use model torsion</button>
          <dl class="analysis-values">
            <div><dt>Modulus k</dt><dd data-slot="modulus"></dd></div>
            <div><dt>Rotation Θ/π</dt><dd data-slot="rotation"></dd></div>
            <div><dt>Axial rise Δz</dt><dd data-slot="rise"></dd></div>
            <div><dt>Slope ∂Θ/∂μ</dt><dd data-slot="slope"></dd></div>
          </dl>
          <details class="theory-note"><summary>Rotation and axial rise</summary>
            <p>At fixed k the slope ∂Θ/∂μ equals −Δz. The dashed line marks the torsion of the closed model, where the axial rise vanishes.</p>
          </details>
        </div>
      </div>`;
    const slots = Object.fromEntries([...container.querySelectorAll('[data-slot]')].map(x => [x.dataset.slot, x]));
    let previousCircle = null, previousModel = null, parameters = null, topology = null, curve = [];
    const render = () => {
      const circle = getCircle(), state = getState(), model = state?.model ?? state;
      const geometry = axisGeometry(circle, model);
      slots.empty.hidden = Boolean(geometry); slots.body.hidden = !geometry;
      if (!geometry) { previousCircle = null; previousModel = null; return; }
      if (circle !== previousCircle || model !== previousModel) {
        previousCircle = circle;
        previousModel = model;
        slots.detune.value = 0; slots.vertex.value = 0;
        slots.vertex.max = circle.n;
        parameters = screwParameters(circle);
        curve = [];
        topology = classifyCircle(circle);
        slots.knot.textContent = topology.knot || (topology.embedded === false ? 'Self-intersecting' : 'Unclassified');
        slots.classification.textContent = topology.description;
      }
      const screw = slots.view.value === 'screw', meridian = slots.view.value === 'meridian';
      slots.projection.hidden = screw; slots.experiment.hidden = !screw;
      if (screw) {
        const limit = 1e-4, close = circle.torsionAngle, offset = Number(slots.detune.value);
        const mu = close + offset * (offset < 0 ? close - limit : Math.PI - limit - close);
        const { theta, rise } = screwMonodromy(parameters, mu);
        const d = Math.min(2e-5, mu / 4, (Math.PI - mu) / 4);
        const derivative = (screwMonodromy(parameters, mu + d).theta
          - screwMonodromy(parameters, mu - d).theta) / (2 * d);
        if (!curve.length) {
          curve = Array.from({ length: 121 }, (_, i) => {
            const t = limit + (Math.PI - 2 * limit) * i / 120;
            return [t, screwMonodromy(parameters, t).theta];
          });
          curve.push([close, screwMonodromy(parameters, close).theta]);
          curve.sort((a, b) => a[0] - b[0]);
        }
        slots.mu.textContent = format(mu / Math.PI, 5) + 'π';
        slots.modulus.textContent = format(circle.family.modulus, 6);
        slots.rotation.textContent = format(theta / Math.PI, 5);
        slots.rise.textContent = format(rise, 6);
        slots.slope.textContent = format(derivative, 6);
        slots.canvas.setAttribute('aria-label', 'Screw rotation versus trial torsion at fixed elliptic modulus');
        drawScrew(slots.canvas, curve, mu, theta, close);
      } else {
        const diagram = crossingDiagram(geometry.projected);
        const index = Number(slots.vertex.value);
        const at = geometry.coordinates[index];
        const steps = geometry.coordinates.slice(1).map((p, i) => p.angle - geometry.coordinates[i].angle);
        const count = diagram.exponent !== null && topology.embedded !== false;
        slots.turns.textContent = format(geometry.turns);
        slots.crossings.textContent = count ? diagram.hits.length : '—';
        slots.exponent.textContent = count ? diagram.exponent : '—';
        slots.linking.textContent = count ? diagram.exponent + circle.winding / 2 : '—';
        slots.pairing.textContent = format(geometry.pairing, 6) + ' (N = ' + circle.n + ')';
        slots.crossingStatus.hidden = count;
        slots.crossingStatus.textContent = count ? '' : topology.embedded === false
          ? 'The centre line intersects itself at this phase.' : diagram.reason;
        slots.steps.textContent = format(Math.min(...steps)) + ' … ' + format(Math.max(...steps));
        slots.vertexNumber.textContent = index;
        slots.radius.textContent = format(at.radius);
        slots.azimuth.textContent = format(at.angle / Math.PI);
        slots.height.textContent = format(at.height);
        slots.canvas.setAttribute('aria-label', meridian ? 'Meridional projection of the centre line'
          : 'Braid projected along the conserved axis with overpasses marked at crossings');
        drawProjection(slots.canvas, geometry, diagram, meridian, index);
      }
    };
    for (const item of [slots.vertex, slots.detune, slots.view]) item.addEventListener('input', render);
    slots.reset.addEventListener('click', () => { slots.detune.value = 0; render(); });
    render();
    return { refresh: render };
  }

  global.KaleidocycleAxialLab = Object.freeze({
    create, axisGeometry, classifyCircle, crossingDiagram, screwParameters, screwMonodromy,
  });
})(typeof window === 'undefined' ? globalThis : window);

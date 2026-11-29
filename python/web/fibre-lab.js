/* Fixed-torsion configuration spaces, in the labelled-hinge rotation quotient. */
(function (global) {
  'use strict';

  const K = global.Kaleidocycle;
  const F = global.KaleidocycleFamilies;
  const norm = (v) => Math.hypot(...v);
  const dot = (u, v) => u.reduce((sum, x, i) => sum + x * v[i], 0);
  const difference = (u, v) => u.map((x, i) => x - v[i]);
  const k8Offset = 0.01;
  // Two independent returns of the X¹,X² action at μ₈ + 0.01, obtained by
  // shooting on the full eight curvatures. Recheck both at the generated seed.
  const returns = [[3.320608519, 1.769807005], [1.199703365, -5.346354595]];
  const k7Upper = Math.PI - 0.10;
  const denseRankLimit = 120;

  function numericalRank(rows, relativeTolerance = 1e-9) {
    const matrix = rows.map((row) => Float64Array.from(row));
    const threshold = relativeTolerance * Math.max(...matrix.map(norm));
    let rank = 0;
    for (let col = 0; col < matrix[0].length && rank < matrix.length; col++) {
      let pivot = rank;
      for (let i = rank + 1; i < matrix.length; i++) {
        if (Math.abs(matrix[i][col]) > Math.abs(matrix[pivot][col])) pivot = i;
      }
      if (Math.abs(matrix[pivot][col]) <= threshold) continue;
      [matrix[rank], matrix[pivot]] = [matrix[pivot], matrix[rank]];
      const basis = matrix[rank];
      for (let i = rank + 1; i < matrix.length; i++) {
        const scale = matrix[i][col] / basis[col];
        if (scale === 0) continue;
        for (let j = col + 1; j < basis.length; j++) matrix[i][j] -= scale * basis[j];
      }
      rank++;
    }
    return rank;
  }

  // Differentiate |Bᵢ|², Bᵢ·Bᵢ₊₁ and Σ Bᵢ×Bᵢ₊₁ directly at fixed c.
  function fixedTorsionRank(model) {
    const n = model.n;
    const hinges = model.hinges();
    const rows = Array.from({ length: 2 * n + 3 }, () => new Float64Array(3 * n));
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const seam = j === 0 ? model.sign : 1;
      for (let axis = 0; axis < 3; axis++) {
        rows[i][3 * i + axis] = 2 * hinges[i][axis];
        rows[n + i][3 * i + axis] += hinges[i + 1][axis];
        rows[n + i][3 * j + axis] += seam * hinges[i][axis];
        const a = (axis + 1) % 3, b = (axis + 2) % 3;
        const row = rows[2 * n + axis];
        row[3 * i + a] += hinges[i + 1][b];
        row[3 * i + b] -= hinges[i + 1][a];
        row[3 * j + a] -= seam * hinges[i][b];
        row[3 * j + b] += seam * hinges[i][a];
      }
    }
    return numericalRank(rows);
  }

  function measure(model) {
    const rank = model.n <= denseRankLimit ? fixedTorsionRank(model) : null;
    const first = model.vectorField('mkdv', 1), second = model.vectorField('mkdv', 2);
    const coefficient = dot(first, second) / dot(first, first);
    const transverse = second.map((x, i) => x - coefficient * first[i]);
    const secondSpeed = norm(second), firstSpeed = norm(first);
    const sine = secondSpeed > 1e-9 * Math.max(1, firstSpeed)
      ? norm(transverse) / secondSpeed : null;
    const diagnostics = model.diagnostics();
    return { rank, linearisedDimension: rank === null ? null : 3 * model.n - 3 - rank, sine,
      span: norm(transverse) > 1e-8 * Math.max(1, norm(first), norm(second)) ? 2 : 1,
      criticality: diagnostics.criticality, closure: Math.max(diagnostics.closure, diagnostics.monodromy),
      linking: diagnostics.linking };
  }

  function checkClosed(model) {
    const d = model.diagnostics();
    if (!(Math.max(d.closure, d.monodromy) < 2e-7)) {
      throw new Error('Closure accuracy was insufficient at this torsion. Choose a closer angle.');
    }
  }

  function makeSeed(n, torsion, side = 1) {
    const circle = F.criticalCircle(n, 3, 1);
    const model = new K.Model({ n, hinges: circle.hingesAt(0.3) });
    const gap = torsion - circle.torsionAngle;
    if (gap < -1e-10) throw new RangeError('The requested torsion is below the minimum.');
    if (gap < 1e-12) return model;
    const firstStep = Math.min(n === 8 ? k8Offset : 0.005, gap);
    // Opposite transverse seeds at the fold distinguish the two K7 components.
    // Their alternating turning sums have opposite signs and are conserved by X¹.
    model.curvatures = model.curvatures.map((x, i) => 2 * Math.tan(
      Math.atan(x / 2) + side * (i % 2 ? -1 : 1) * Math.sqrt(firstStep)));
    model.torsionAngle = circle.torsionAngle + firstStep;
    for (;;) {
      if (!model.project(40, 1e-12)) throw new Error('Continuation did not close the ring.');
      if (torsion - model.torsionAngle < 1e-12) break;
      model.torsionAngle = Math.min(torsion, model.torsionAngle + 0.02);
    }
    checkClosed(model);
    return model;
  }

  function advance(model, order, duration) {
    let remaining = duration;
    for (let i = 0; i < 60000 && Math.abs(remaining) > 1e-12; i++) {
      const dt = Math.sign(remaining) * Math.min(0.008, Math.abs(remaining));
      remaining -= model.advanceFlow('mkdv', order, dt);
    }
    if (Math.abs(remaining) > 1e-10) throw new Error('The flow did not reach the requested time.');
  }

  // Find a positively oriented return to the seed's transverse section, then
  // accept it only when every labelled curvature has returned.
  function measurePeriod(model) {
    const seed = model.snapshot();
    const velocity = model.vectorField('mkdv', 1);
    const axis = velocity.map(Math.abs).indexOf(Math.max(...velocity.map(Math.abs)));
    const orientation = Math.sign(velocity[axis]);
    const displacement = () => model.curvatures[axis] - seed.curvatures[axis];
    let previous = 0, time = 0;
    try {
      for (let i = 0; i < 24000; i++) {
        const step = model.advanceFlow('mkdv', 1, 0.01);
        time += step;
        const next = orientation * displacement();
        if (previous < 0 && next >= 0) {
          const afterCrossing = model.snapshot();
          let correction = step * next / (next - previous);
          advance(model, 1, -correction);
          for (let pass = 0; pass < 2; pass++) {
            const dt = displacement() / model.vectorField('mkdv', 1)[axis];
            advance(model, 1, -dt);
            correction += dt;
          }
          const error = norm(difference(model.curvatures, seed.curvatures));
          if (error < 2e-5) return { period: time - correction, error };
          model.restore(afterCrossing);
        }
        previous = next;
      }
      throw new Error('A numerical return of the labelled ring could not be resolved.');
    } finally { model.restore(seed); }
  }

  function checkReturn(model, times) {
    const seed = model.snapshot();
    try {
      advance(model, 1, times[0]);
      advance(model, 2, times[1]);
      return norm(difference(model.curvatures, seed.curvatures));
    } finally { model.restore(seed); }
  }

  function cellCoordinates(t1, t2) {
    const [a, b] = returns;
    const det = a[0] * b[1] - a[1] * b[0];
    return [(b[1] * t1 - b[0] * t2) / det, (a[0] * t2 - a[1] * t1) / det];
  }

  function draw(canvas, mode, phase, height, t1, t2) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height, tau = 2 * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const project = ([x, y, z]) => [w / 2 + x * 49, h / 2 + (0.36 * y - z) * 42];
    const point = (a, b) => mode === '7'
      ? project([1.7 * Math.cos(a), 1.7 * Math.sin(a), b])
      : project([(1.52 + 0.69 * Math.cos(b)) * Math.cos(a),
        (1.52 + 0.69 * Math.cos(b)) * Math.sin(a), 0.69 * Math.sin(b)]);
    function trace(evaluate, colour, width = 1) {
      ctx.beginPath(); ctx.strokeStyle = colour; ctx.lineWidth = width;
      for (let i = 0; i <= 100; i++) {
        const p = evaluate(i / 100);
        if (i === 0) ctx.moveTo(...p); else ctx.lineTo(...p);
      }
      ctx.stroke();
    }
    const lines = 'rgba(160,190,182,.36)';
    for (let j = 0; j < 16; j++) trace((u) => point(j * tau / 16, mode === '7' ? 2 * u - 1 : tau * u), lines);
    let selected;
    if (mode === '7') {
      for (const z of [-1, 0, 1]) trace((u) => point(tau * u, z), lines);
      if (height) trace((u) => point(tau * u, -height), '#e3ac83', 2);
      trace((u) => point(tau * u, height), '#c9f28c', 2);
      selected = point(phase * tau, height);
    } else {
      for (let j = 0; j < 12; j++) trace((u) => point(u * tau, j * tau / 12), lines);
      const [a, b] = cellCoordinates(t1, t2);
      trace((u) => { const p = cellCoordinates(u * t1, 0); return point(p[0] * tau, p[1] * tau); }, '#e3ac83', 2);
      trace((u) => { const p = cellCoordinates(t1, u * t2); return point(p[0] * tau, p[1] * tau); }, '#c9f28c', 2);
      selected = point(a * tau, b * tau);
    }
    ctx.beginPath(); ctx.arc(...selected, 4.5, 0, tau); ctx.fillStyle = '#f6fbf9'; ctx.fill();
  }

  function create({ container, loadShape, getState }) {
    container.innerHTML = `
      <p class="hint">For N ≥ 7 the anti-oriented fibre at minimum torsion is one circle. Just above it the full fibre is S¹ × Sᴺ⁻⁷, with unknotted centre lines and SL = 3/2 (Corollary 7.5).</p>
      <label class="control"><span class="label-line">Configuration space</span><select data-field="mode"><option value="7">K7 · Two components</option><option value="8">K8 · Two flow directions</option></select></label>
      <div data-field="seven"><label class="control"><span class="label-line">Torsion μ (rad) <strong data-field="angle"></strong></span><input data-field="mu" type="range" min="0" max="200" step="1" value="20" aria-label="K7 torsion angle"></label>
      <label class="control" data-field="componentField"><span class="label-line">Component</span><select data-field="side"><option value="1">Positive alternating turning sum</option><option value="-1">Negative alternating turning sum</option></select></label>
      <label class="control"><span class="label-line">Fraction of one X¹ period <strong data-field="phaseLabel"></strong></span><input data-field="phase" type="range" min="0" max="1" step="0.005" value="0" aria-label="Fraction of K7 orbit"></label>
      <p class="hint">The labelled K7 design space is a cylinder. At every μ₇ &lt; μ &lt; π the two periodic orbits each have one degree of freedom, even though the torsion is noncritical. At regular configurations with N ≠ 7, one degree of freedom forces critical torsion. The numerical slider reaches π − 0.10 rad.</p></div>
      <div data-field="eight" hidden><p class="hint">Near the K8 minimum, X¹ and X² span every shape velocity and act as translations on the torus (Corollary 7.7). At μ₈ + 0.01 rad, move along X¹ then X². The diagram wraps flow time using two independent numerical returns. Their cell can cover the fibre more than once.</p>
      <label class="control"><span class="label-line">X¹ time <strong data-field="time1Label"></strong></span><input data-field="time1" type="range" min="-6" max="6" step="any" value="0" aria-label="First mKdV flow time"></label>
      <label class="control"><span class="label-line">X² time <strong data-field="time2Label"></strong></span><input data-field="time2" type="range" min="-6" max="6" step="any" value="0" aria-label="Second mKdV flow time"></label>
      <div class="button-grid control"><button type="button" class="ghost-button" data-field="returnA">Return A</button><button type="button" class="ghost-button" data-field="returnB">Return B</button></div></div>
      <canvas data-field="diagram" width="300" height="146" style="width:100%; height:auto" role="img"></canvas>
      <button type="button" class="primary-button" data-field="show">Load fibre configuration</button><p class="hint" data-field="readout" aria-live="polite"></p><p class="hint" data-field="chartStatus" aria-live="polite" hidden></p>
      <button type="button" class="ghost-button" data-field="measure" title="Numerical rank of the binormal constraint Jacobian by pivoted elimination, relative tolerance 10⁻⁹">Measure current mobility</button><p class="hint" data-field="mobility" aria-live="polite"></p>`;
    const el = Object.fromEntries([...container.querySelectorAll('[data-field]')].map((e) => [e.dataset.field, e]));
    const min7 = F.criticalCircle(7, 3, 1).torsionAngle;
    const min8 = F.criticalCircle(8, 3, 1).torsionAngle;
    const torsion = () => min7 + (k7Upper - min7) * (Number(el.mu.value) / 200) ** 2;
    let lastKey = '', cached, measuredModel, measuredCurvatures, chartModel, chartCurvatures;

    function preview() {
      const seven = el.mode.value === '7', mu = torsion();
      el.seven.hidden = !seven; el.eight.hidden = seven;
      el.angle.textContent = mu.toFixed(6);
      el.phaseLabel.textContent = Number(el.phase.value).toFixed(3);
      el.side.disabled = Number(el.mu.value) === 0;
      el.componentField.hidden = el.side.disabled;
      el.time1Label.textContent = Number(el.time1.value).toFixed(4);
      el.time2Label.textContent = Number(el.time2.value).toFixed(4);
      el.diagram.setAttribute('aria-label', seven ? 'K7 design cylinder. The selected component is green, the other orange.' : 'K8 numerical period torus. Orange follows the first flow and green follows the second.');
      draw(el.diagram, el.mode.value, Number(el.phase.value), Number(el.side.value) * Math.sqrt((mu - min7) / (Math.PI - min7)), Number(el.time1.value), Number(el.time2.value));
    }

    function reportMobility() {
      const model = getState();
      if (!model) return;
      const result = measure(model);
      measuredModel = model; measuredCurvatures = model.curvatures;
      const full = 2 * model.n + 3;
      const angle = result.sine === null ? 'X² is numerically zero here, so the angle is undefined.'
        : `The sine of their angle is ${result.sine.toExponential(2)}.`;
      const report = [`X¹ and X² span ${result.span} direction${result.span === 1 ? '' : 's'}.`, angle,
        `Recurrence residual ${result.criticality.toExponential(2)}.`];
      if (result.rank === null) {
        report.unshift(`The direct Jacobian rank calculation is available for up to ${denseRankLimit} hinges. This model has ${model.n}.`);
      } else {
        report.unshift(`Measured rank Jc = ${result.rank} of ${full}. Linearised fixed-torsion dimension modulo rotations ${result.linearisedDimension}.`);
        if (result.closure < 2e-6) {
          report.push(`The variable-torsion design space has dimension ${model.n - 5}.`);
          report.push(result.rank === full ? `The fixed-torsion fibre has ${model.n - 6} local degree${model.n === 7 ? '' : 's'} of freedom.`
            : 'At a critical point some linearised directions can be obstructed at second order.');
        } else report.push('The current configuration has appreciable closure error.');
      }
      el.mobility.textContent = report.join(' ');
    }

    function load() {
      const n = Number(el.mode.value), mu = n === 7 ? torsion() : min8 + k8Offset;
      const side = n === 7 && Number(el.mu.value) > 0 ? Number(el.side.value) : 1;
      const key = [n, mu, side].join('/');
      try {
        if (key !== lastKey) {
          const model = makeSeed(n, mu, side);
          const seed = model.snapshot();
          if (n === 7) cached = { model, seed, ...measurePeriod(model) };
          else {
            const error = Math.max(...returns.map((v) => checkReturn(model, v)));
            if (error > 1e-6) throw new Error('The numerical period cell failed its full-curvature return check.');
            cached = { model, seed, error };
          }
          lastKey = key;
        }
        const { model, seed, period, error } = cached;
        model.restore(seed);
        let details, label;
        if (n === 7) {
          const t = Number(el.phase.value) * period;
          advance(model, 1, t);
          const alternating = K.curvatureAngles(model.curvatures).reduce((s, x, i) => s + (i % 2 ? -x : x), 0);
          label = Number(el.mu.value) === 0 ? 'K7 minimum circle' : `K7 component ${side > 0 ? '+' : '−'}`;
          details = `Alternating turning sum ${alternating.toFixed(5)} rad. X¹ period ${period.toFixed(6)}. Full-curvature return error ${error.toExponential(2)}.`;
        } else {
          advance(model, 1, Number(el.time1.value)); advance(model, 2, Number(el.time2.value));
          label = 'K8 near-minimum torus';
          const fromStart = norm(difference(model.curvatures, seed.curvatures));
          details = `A = (3.32061, 1.76981), B = (1.19970, −5.34635). Largest return error ${error.toExponential(2)}. Curvature distance from start ${fromStart.toExponential(2)}.`;
        }
        checkClosed(model);
        const data = model.toJSON();
        data.name = label; data.metadata.label = label; data.metadata.name = label;
        const diagnostics = model.diagnostics();
        data.comment = `${label}. Torsion ${mu.toFixed(7)} rad. ${details}`;
        if (loadShape(data) === false) throw new Error('The selected configuration could not be loaded.');
        chartModel = getState(); chartCurvatures = chartModel?.curvatures;
        el.chartStatus.hidden = true;
        el.readout.textContent = `μ = ${mu.toFixed(7)} rad. ${details} Measured SL ${Number.isFinite(diagnostics.linking) ? diagnostics.linking.toFixed(4) : 'undefined'}.`;
        reportMobility();
      } catch (error) { el.readout.textContent = error.message; }
    }

    for (const control of [el.mu, el.phase, el.time1, el.time2]) {
      control.addEventListener('input', preview);
      control.addEventListener('change', () => { preview(); load(); });
    }
    for (const control of [el.mode, el.side]) control.addEventListener('change', () => { preview(); load(); });
    [el.returnA, el.returnB].forEach((button, i) => button.addEventListener('click', () => {
      el.time1.value = returns[i][0]; el.time2.value = returns[i][1]; preview(); load();
    }));
    el.show.addEventListener('click', load); el.measure.addEventListener('click', reportMobility);
    preview();
    return { update() {
      const current = getState();
      if (chartModel && (chartModel !== current || chartCurvatures !== current?.curvatures)) {
        chartModel = null;
        el.chartStatus.textContent = 'The diagram marks the selected fibre coordinates. The 3D pose has since changed.';
        el.chartStatus.hidden = false;
      }
      if (measuredModel && (measuredModel !== current || measuredCurvatures !== current?.curvatures)) {
        measuredModel = null; el.mobility.textContent = 'The shape has changed. Measure again for its current rank.';
      }
    } };
  }

  global.KaleidocycleFibreLab = Object.freeze({ create, makeSeed, measure, measurePeriod, checkReturn, cellCoordinates, returns });
})(typeof window === 'undefined' ? globalThis : window);

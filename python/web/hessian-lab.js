/* Second variation of torsion in binormal coordinates on the closed design space. */
(function initialiseHessianLab(global) {
  "use strict";

  const K = global.Kaleidocycle;
  const { dot, norm, cross } = global.KaleidocycleFormat;
  const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const dimensionLimit = 60;
  const zeros = size => new Float64Array(size);

  function designSystem(b, sigma, cosine) {
    const n = b.length, dimension = 3 * n + 1;
    const rotations = axes.map(() => zeros(dimension));
    const closure = [0, 0, 0];
    let squaredError = 0;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, seam = j === 0 ? sigma : 1;
      const next = b[j].map(value => seam * value);
      const edge = cross(b[i], next);
      squaredError += (dot(b[i], b[i]) - 1) ** 2 + (dot(b[i], next) - cosine) ** 2;
      for (let axis = 0; axis < 3; axis++) {
        closure[axis] += edge[axis];
        rotations[axis].set(cross(axes[axis], b[i]), 3 * i);
      }
    }
    return { rows: K.constraintJacobian(b, sigma, true), rotations,
      constraintError: Math.sqrt(squaredError + dot(closure, closure)) };
  }

  // Reorthogonalised modified Gram–Schmidt. Retain J=LQ so that Jᵀλ=e_c
  // is solved in the row space without squaring its condition number.
  function appendOrthonormal(basis, input, coefficients, tolerance) {
    const remaining = Float64Array.from(input);
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < basis.length; i++) {
        const weight = dot(remaining, basis[i]);
        if (coefficients) coefficients[i] += weight;
        for (let j = 0; j < input.length; j++) remaining[j] -= weight * basis[i][j];
      }
    }
    const size = norm(remaining);
    if (size <= tolerance) return false;
    if (coefficients) coefficients[basis.length] = size;
    for (let i = 0; i < remaining.length; i++) remaining[i] /= size;
    basis.push(remaining);
    return true;
  }

  function multipliersAndTangent(rows, rotations) {
    const dimension = rows[0].length, rank = rows.length;
    const basis = [], lower = [];
    for (const row of rows) {
      const coefficients = zeros(rank);
      if (!appendOrthonormal(basis, row, coefficients, 1e-10 * Math.max(1, norm(row))))
        throw new Error('The design constraints are numerically rank deficient at this pose.');
      lower.push(coefficients);
    }
    const multipliers = zeros(rank);
    for (let i = rank - 1; i >= 0; i--) {
      let value = basis[i][dimension - 1];
      for (let j = i + 1; j < rank; j++) value -= lower[j][i] * multipliers[j];
      multipliers[i] = value / lower[i][i];
    }
    const residual = zeros(dimension);
    residual[dimension - 1] = -1;
    for (let i = 0; i < rank; i++) {
      for (let j = 0; j < dimension; j++) residual[j] += multipliers[i] * rows[i][j];
    }
    // Slice perpendicular to all three rigid rotations before diagonalising;
    // this separates the phase zero mode from the rotational zero modes.
    for (const rotation of rotations) {
      if (!appendOrthonormal(basis, rotation, null, 1e-9))
        throw new Error('The rigid-rotation directions are numerically dependent.');
    }
    const complementStart = basis.length;
    for (let j = 0; j < dimension && basis.length < dimension; j++) {
      const candidate = zeros(dimension); candidate[j] = 1;
      appendOrthonormal(basis, candidate, null, 1e-8);
    }
    if (basis.length !== dimension) throw new Error('The tangent basis is unresolved at this pose.');
    return { multipliers, tangent: basis.slice(complementStart), stationarityError: norm(residual) };
  }

  function applyHessian(variation, multipliers, sigma, sine, n) {
    const out = zeros(variation.length), moment = multipliers.slice(2 * n);
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, seam = j === 0 ? sigma : 1;
      const vi = variation.subarray(3 * i, 3 * i + 3), vj = variation.subarray(3 * j, 3 * j + 3);
      const crossI = cross(moment, vi), crossJ = cross(moment, vj);
      for (let a = 0; a < 3; a++) {
        out[3 * i + a] += 2 * multipliers[i] * vi[a]
          + seam * (multipliers[n + i] * vj[a] - crossJ[a]);
        out[3 * j + a] += seam * (multipliers[n + i] * vi[a] + crossI[a]);
      }
    }
    // At a torsion-critical configuration dc=0 on the design tangent:
    // Hess(arccos c) = Hess(−c)/sin μ.
    return out.map(value => value / sine);
  }

  function diagonalise(matrix) {
    const n = matrix.length, a = matrix.map(row => Float64Array.from(row));
    const vectors = a.map((_, i) => { const row = zeros(n); row[i] = 1; return row; });
    const scale = Math.max(1, ...a.map(row => Math.max(...row.map(Math.abs))));
    const tolerance = 1e-13 * scale;
    for (let sweep = 0; sweep < 80; sweep++) {
      let changed = false;
      for (let p = 0; p < n; p++) {
        for (let q = p + 1; q < n; q++) {
          const off = a[p][q];
          if (Math.abs(off) <= tolerance) continue;
          changed = true;
          const tau = (a[q][q] - a[p][p]) / (2 * off);
          const t = (tau >= 0 ? 1 : -1) / (Math.abs(tau) + Math.hypot(1, tau));
          const c = 1 / Math.hypot(1, t), s = t * c;
          a[p][p] -= t * off; a[q][q] += t * off; a[p][q] = a[q][p] = 0;
          for (let k = 0; k < n; k++) {
            if (k !== p && k !== q) {
              const kp = a[k][p], kq = a[k][q];
              a[k][p] = a[p][k] = c * kp - s * kq;
              a[k][q] = a[q][k] = s * kp + c * kq;
            }
            const vp = vectors[k][p], vq = vectors[k][q];
            vectors[k][p] = c * vp - s * vq; vectors[k][q] = s * vp + c * vq;
          }
        }
      }
      if (!changed) return Array.from({ length: n }, (_, i) => ({
        value: a[i][i], coefficients: vectors.map(row => row[i]),
      })).sort((l, r) => l.value - r.value);
    }
    throw new Error('The symmetric eigensolver did not converge.');
  }

  function measure(model) {
    const n = model.n, sigma = model.sign, sine = Math.sin(model.torsionAngle);
    if (n < 7 || n > dimensionLimit) throw new Error('Select a circle with 7–60 hinges.');
    const b = model.binormals.slice(0, -1);
    const { rows, rotations, constraintError } = designSystem(b, sigma, Math.cos(model.torsionAngle));
    if (constraintError > 1e-6) throw new Error('The design constraints exceed the numerical tolerance.');
    const { multipliers, tangent, stationarityError } = multipliersAndTangent(rows, rotations);
    if (stationarityError > 1e-6) throw new Error('This pose is outside the torsion-critical locus.');
    const images = tangent.map(v => applyHessian(v, multipliers, sigma, sine, n));
    const reduced = tangent.map((u, i) => images.map((hv, j) => 0.5 * (dot(u, hv) + dot(tangent[j], images[i]))));
    const modes = diagonalise(reduced).map(({ value, coefficients }) => {
      const vector = zeros(3 * n + 1);
      for (let i = 0; i < tangent.length; i++) {
        for (let j = 0; j < vector.length; j++) vector[j] += coefficients[i] * tangent[i][j];
      }
      const profile = model.configuration.frames.slice(0, -1).map((frame, i) => {
        const v = vector.subarray(3 * i, 3 * i + 3);
        return [dot(v, [frame[0], frame[3], frame[6]]), dot(v, [frame[1], frame[4], frame[7]])];
      });
      return { value, vector, profile };
    });
    const cutoff = 1e-8 * Math.max(1, ...modes.map(mode => Math.abs(mode.value)));
    const positive = modes.filter(mode => mode.value > cutoff).length;
    const negative = modes.filter(mode => mode.value < -cutoff).length;
    return { modes, cutoff, constraintError, stationarityError,
      inertia: [positive, negative, modes.length - positive - negative] };
  }

  function drawMode(canvas, profile) {
    const width = Math.max(220, Math.round(canvas.clientWidth || 320)), height = 154;
    const ratio = Math.min(global.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.font = '11px system-ui, sans-serif';
    const peak = Math.max(...profile.map(v => Math.max(Math.abs(v[0]), Math.abs(v[1]))), 1e-12);
    const left = 39, right = width - 13, axis = 73;
    const px = index => left + (right - left) * index / (profile.length - 1);
    const py = value => axis - 53 * value / peak;
    ctx.strokeStyle = '#647069'; ctx.lineWidth = 1; ctx.beginPath();
    ctx.moveTo(left, 14); ctx.lineTo(left, 131); ctx.moveTo(left, axis); ctx.lineTo(right, axis); ctx.stroke();
    ctx.fillStyle = '#98a59b';
    [peak, 0, -peak].forEach(v => ctx.fillText(String(Number(v.toFixed(2))), 1, py(v) + 4));
    ctx.fillText('0', left - 2, height - 4); ctx.fillText('hinge', (width + left) / 2 - 11, height - 4);
    ctx.fillText(profile.length - 1, right - 4, height - 4);
    ['#c9f28c', '#75bff2'].forEach((colour, d) => {
      ctx.strokeStyle = colour; ctx.fillStyle = colour; ctx.lineWidth = 1.4;
      ctx.setLineDash(d ? [4, 3] : []); ctx.beginPath();
      profile.forEach((v, i) => { if (i) ctx.lineTo(px(i), py(v[d])); else ctx.moveTo(px(i), py(v[d])); });
      ctx.stroke(); ctx.setLineDash([]);
      profile.forEach((v, i) => { ctx.beginPath(); ctx.arc(px(i), py(v[d]), 1.7, 0, 2 * Math.PI); ctx.fill(); });
    });
  }

  function create({ container, getCircle, getState, onMeasure, vectorControl }) {
    container.innerHTML = `
      <p class="hint" data-h="unavailable" hidden>Select an elliptic critical circle with 7–60 hinges.</p>
      <button type="button" class="ghost-button" data-h="measure">Measure this pose</button>
      <p class="hint" data-h="status" role="status" hidden></p>
      <div data-h="result" hidden>
        <dl class="analysis-values" aria-label="Eigenvalue counts">
          <div><dt>Positive modes</dt><dd data-h="positive"></dd></div>
          <div><dt>Negative modes</dt><dd data-h="negative"></dd></div>
          <div><dt>Zero modes</dt><dd data-h="zero"></dd></div>
        </dl>
        <label class="control"><span class="label-line">Eigenmode <strong data-h="modeLabel"></strong></span>
          <input type="range" min="1" max="1" step="1" value="1" data-h="mode"></label>
        <dl class="analysis-values">
          <div><dt>Eigenvalue λ</dt><dd data-h="value"></dd></div>
          <div><dt>Torsion response</dt><dd data-h="response"></dd></div>
        </dl>
        <label class="switch-row control" data-h="arrowRow"
               title="Vertex displacements induced by this signed mode, without rigid motion. The longest arrow is half an edge. Measure again after changing the pose.">
          <span>Show mode in 3D</span><input type="checkbox" data-h="arrows">
        </label>
        <canvas data-h="profile" role="img" aria-label="Signed hinge tilts of the selected eigenmode"
          style="width:100%;height:154px;display:block"></canvas>
        <p class="hint">Solid green δB·T · dashed blue δB·N</p>
        <details class="theory-note"><summary>Constrained Hessian</summary>
          <p>The spectrum measures second-order torsion change on the closed design space after removing rigid rotations. The phase direction has zero eigenvalue.</p>
          <dl class="analysis-values">
            <div><dt>Expected (+, −, 0)</dt><dd data-h="expected"></dd></div>
            <div><dt>Stationarity residual</dt><dd data-h="residual"></dd></div>
            <div><dt>Zero threshold</dt><dd data-h="cutoff"></dd></div>
          </dl>
        </details>
      </div>`;
    const ui = Object.fromEntries([...container.querySelectorAll('[data-h]')].map(el => [el.dataset.h, el]));
    ui.arrowRow.hidden = !vectorControl;
    vectorControl?.addEventListener('change', () => { ui.arrows.checked = vectorControl.value === 'hessian'; });
    ui.arrows.addEventListener('change', () => {
      vectorControl.value = ui.arrows.checked ? 'hessian' : 'off';
      vectorControl.dispatchEvent(new Event('change', { bubbles: true }));
    });
    let measurement = null, previousModel = null, previousConfiguration = null, previousCircle = null;
    // The geometry can change while the Hessian panel is hidden.
    function selectedMode() {
      const state = getState(), model = state?.model ?? state;
      if (!measurement || model !== previousModel || model.configuration !== previousConfiguration ||
          getCircle() !== previousCircle) return null;
      return measurement.modes[Number(ui.mode.value) - 1];
    }
    function renderMode() {
      if (!measurement) return;
      const index = Number(ui.mode.value) - 1, { modes, cutoff } = measurement;
      const mode = modes[index];
      ui.modeLabel.textContent = (index + 1) + ' / ' + modes.length;
      ui.value.textContent = Number(mode.value.toPrecision(5)).toString();
      ui.response.textContent = Math.abs(mode.value) <= cutoff ? 'Phase direction'
        : mode.value > 0 ? 'Increases' : 'Decreases';
      drawMode(ui.profile, mode.profile);
    }
    function refresh() {
      ui.arrows.checked = vectorControl?.value === 'hessian';
      const circle = getCircle(), state = getState(), model = state?.model ?? state;
      const available = Boolean(circle && model && circle.n >= 7 && circle.n <= dimensionLimit);
      ui.measure.disabled = !available;
      ui.unavailable.hidden = available;
      if (previousModel !== model || previousCircle !== circle || previousConfiguration !== model?.configuration) {
        measurement = null;
        ui.result.hidden = true;
        ui.status.hidden = true;
        ui.status.textContent = '';
        previousModel = model;
        previousCircle = circle;
        previousConfiguration = model?.configuration;
      }
    }
    ui.mode.addEventListener('input', renderMode);
    ui.measure.addEventListener('click', () => {
      onMeasure?.();
      refresh();
      const circle = getCircle(), state = getState(), model = state?.model ?? state;
      if (!circle || !model || ui.measure.disabled) return;
      try {
        measurement = measure(model);
        ui.status.textContent = '';
        ui.status.hidden = true;
        ui.result.hidden = false;
        const { modes, inertia, stationarityError, cutoff } = measurement;
        [ui.positive.textContent, ui.negative.textContent, ui.zero.textContent] = inertia;
        ui.expected.textContent = circle.inertia.join(', ');
        ui.residual.textContent = stationarityError.toExponential(1);
        ui.cutoff.textContent = cutoff.toExponential(1);
        ui.mode.max = modes.length;
        ui.mode.value = Math.abs(modes[0].value) > Math.abs(modes.at(-1).value) ? 1 : modes.length;
        renderMode();
      } catch (error) {
        measurement = null; ui.result.hidden = true;
        ui.status.textContent = error.message; ui.status.hidden = false;
      }
    });
    refresh();
    return { refresh, selectedMode };
  }

  global.KaleidocycleHessianLab = Object.freeze({ create, measure });
})(typeof window === 'undefined' ? globalThis : window);

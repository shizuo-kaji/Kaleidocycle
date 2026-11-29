/* Local coordinates on the fixed-torsion fibre in labelled turning angles. */
(function (global) {
  'use strict';

  const K = global.Kaleidocycle;
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const norm = (a) => Math.sqrt(dot(a, a));
  const difference = (a, b) => a.map((v, i) => v - b[i]);
  const unit = (a) => { const length = norm(a); return a.map(v => v / length); };
  const curve = (angles) => angles.map(v => 2 * Math.tan(v / 2));
  const axes = (n) => Array.from({length: n}, (_, j) => Array.from({length: n}, (_, i) => +(i === j)));
  const closedTolerance = 3e-7;

  function perpendicular(vector, basis) {
    const rest = vector.slice();
    for (let pass = 0; pass < 2; pass++) {
      for (const row of basis) {
        const coefficient = dot(row, rest);
        for (let i = 0; i < rest.length; i++) rest[i] -= coefficient * row[i];
      }
    }
    return rest;
  }

  // Pivoted orthogonalisation gives the numerical rank and a well-conditioned
  // choice of independent closure equations without squaring singular values.
  function independentRows(rows) {
    const indices = [], basis = [];
    const threshold = 1e-8 * Math.max(1, ...rows.map(norm));
    for (;;) {
      let best = null, size = threshold, index;
      for (let i = 0; i < rows.length; i++) {
        if (indices.includes(i)) continue;
        const r = perpendicular(rows[i], basis), length = norm(r);
        if (length > size) { best = r; size = length; index = i; }
      }
      if (!best) break;
      indices.push(index); basis.push(unit(best));
    }
    return { indices, basis };
  }

  function tangentBasis(normals, candidates, count) {
    const tangent = [];
    for (const v of candidates) {
      if (tangent.length === count) break;
      const rest = perpendicular(v, [...normals, ...tangent]);
      if (norm(rest) > 1e-7 * Math.max(1, norm(v))) tangent.push(unit(rest));
    }
    return tangent;
  }

  function translated(base, basis, coefficients) {
    return base.map((v, i) => v + basis.reduce((s, e, j) => s + coefficients[j] * e[i], 0));
  }

  // Solve a square system of at most six equations, with partial pivoting.
  function solve(matrix, rhs) {
    const n = rhs.length, a = matrix.map((row, i) => [...row, rhs[i]]);
    for (let j = 0; j < n; j++) {
      let p = j;
      for (let i = j + 1; i < n; i++) if (Math.abs(a[i][j]) > Math.abs(a[p][j])) p = i;
      if (Math.abs(a[p][j]) < 1e-11) return null;
      [a[p], a[j]] = [a[j], a[p]];
      for (let i = j + 1; i < n; i++) {
        const s = a[i][j] / a[j][j];
        for (let k = j + 1; k <= n; k++) a[i][k] -= s * a[j][k];
      }
    }
    const x = rhs.slice();
    for (let i = n - 1; i >= 0; i--) {
      let v = a[i][n];
      for (let k = i + 1; k < n; k++) v -= a[i][k] * x[k];
      x[i] = v / a[i][i];
    }
    return x;
  }

  function geometry(model) {
    const frame = model.initialFrame.slice(), torsion = model.torsionAngle, sign = model.sign;
    return (angles) => {
      if (angles.some(a => !Number.isFinite(a) || Math.abs(a) >= Math.PI - 1e-7)) return null;
      const curvatures = curve(angles);
      const config = K.reconstruct(curvatures, torsion, sign, frame);
      const closure = K.closureData(config, sign);
      if (!closure.nearTarget) return null;
      return { curvatures, residual: closure.residual,
        jacobian: () => K.angleClosureJacobian(config, closure, sign, false) };
    };
  }

  // The independent coordinates remain fixed: Newton corrections lie entirely
  // in the normal slice at the seed. A failed inverse never changes the model.
  function correct(evaluate, guess, normals, rows, extraRow = null) {
    let angles = guess;
    for (let iteration = 0; iteration < 12; iteration++) {
      const g = evaluate(angles);
      if (!g) return null;
      const residual = rows.map(i => g.residual[i]);
      if (extraRow) residual.push(dot(extraRow, angles));
      if (norm(residual) < 2e-11) return { angles, ...g };
      const jacobian = g.jacobian(), selected = rows.map(i => jacobian[i]);
      if (extraRow) selected.push(extraRow);
      const square = selected.map(row => normals.map(v => dot(row, v)));
      const delta = solve(square, residual.map(x => -x));
      if (!delta || norm(delta) > 0.9) return null;
      angles = translated(angles, normals, delta);
    }
    return null;
  }

  function unavailable(reason, linearisedDimension = null, dimension = null) {
    return { kind: 'unavailable', reason, dimension, linearisedDimension, coordinates: () => null, target: () => null };
  }

  function create(model) {
    const origin = K.curvatureAngles(model.curvatures), evaluate = geometry(model);
    const g = evaluate(origin);
    if (!g || norm(g.residual) > closedTolerance)
      return unavailable('The shape must satisfy the closed-ring constraints to map its configuration space.');
    const { basis: normals, indices } = independentRows(g.jacobian());
    const d = model.n - indices.length;
    if (indices.length < 6) return unavailable(
      'The closure Jacobian is singular. Its linearised dimension alone does not determine the fibre.', d);
    if (d > 2) return unavailable('The regular fixed-torsion fibre has more than two dimensions.', d, d);
    const { n, sign, torsionAngle } = model;
    const compatible = m => m.n === n && m.sign === sign && Math.abs(m.torsionAngle - torsionAngle) < 1e-7;
    if (!d) return { kind: 'point', dimension: 0, linearisedDimension: 0, reason: '',
      coordinates: m => compatible(m) && norm(difference(K.curvatureAngles(m.curvatures), origin)) < 1e-4 ? [0, 0] : null,
      target: (x, y) => x === 0 && y === 0 ? { curvatures: curve(origin) } : null };
    const velocity = model.vectorField('hierarchy', 1).map((v, i) => v / (1 + model.curvatures[i] ** 2 / 4));
    const tangent = tangentBasis(normals, [velocity, ...axes(model.n)], d);
    let radius = 0.55;
    function target(x, y = 0) {
      if (!Number.isFinite(x) || !Number.isFinite(y) || Math.max(Math.abs(x), Math.abs(y)) > 1) return null;
      if (d === 1 && Math.abs(y) > 1e-8) return null;
      const guess = translated(origin, tangent, [radius * x, radius * y]);
      const result = correct(evaluate, guess, normals, indices);
      if (!result || norm(result.residual) > 1e-8 || norm(difference(result.angles, guess)) > 0.65 * radius) return null;
      return { curvatures: result.curvatures };
    }
    // Shrink the window around narrow folds before drawing it. Every actual
    // click still goes through the inverse solve and all six closure checks.
    const probes = d === 1 ? [[-1, 0], [1, 0]] :
      [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
    while (radius >= 0.0001 && !probes.every(p => target(...p))) radius /= 2;
    if (radius < 0.0001 || tangent.length !== d) return unavailable(
      'A reliable local inverse could not be resolved at this pose.', d, d);
    return { kind: 'local', dimension: d, linearisedDimension: d, radius, reason: '', target,
      coordinates(m) {
        if (!compatible(m)) return null;
        const offset = difference(K.curvatureAngles(m.curvatures), origin);
        const [x, y = 0] = tangent.map(t => dot(t, offset) / radius);
        if (Math.max(Math.abs(x), Math.abs(y)) > 1.000001 || norm(perpendicular(offset, tangent)) > 0.66 * radius) return null;
        return [x, y];
      } };
  }

  const tau = 2 * Math.PI;
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
  // K8 at right-angle torsion has a Morse–Bott saddle with inertia (1,1,1).
  // In turning angles the seam is (A,B,−A,−B) repeated twice and
  // cos(A/2) cos(B/2) = 1/√2. The argument of the projection onto this
  // two-plane supplies a phase coordinate on both sheets, including the seam.
  const rightA = [1, 0, -1, 0, 1, 0, -1, 0], rightB = [0, 1, 0, -1, 0, 1, 0, -1];
  const rightPhase = angles => Math.atan2(dot(angles, rightB), dot(angles, rightA));

  function seamAngles(beta) {
    const c = Math.cos(beta), s = Math.sin(beta);
    let low = 0, high = Math.PI / Math.max(Math.abs(c), Math.abs(s));
    for (let i = 0; i < 44; i++) {
      const r = (low + high) / 2;
      if (Math.cos(r * c / 2) * Math.cos(r * s / 2) > Math.SQRT1_2) low = r;
      else high = r;
    }
    const r = (low + high) / 2;
    return rightA.map((a, i) => r * (a * c + rightB[i] * s));
  }

  function createSaddle(model) {
    if (model.n !== 8 || model.sign !== 1 || Math.abs(model.torsionAngle - Math.PI / 2) > 1e-8) return null;
    const origin = K.curvatureAngles(model.curvatures), phase = rightPhase(origin);
    if (norm(difference(origin, seamAngles(phase))) > 1e-6) return null;
    const evaluate = geometry(model), phaseRadius = 0.48, radius = 0.30;
    let axesAtOrigin = null;
    function slice(x) {
      const beta = phase + phaseRadius * x, angles = seamAngles(beta);
      const g = evaluate(angles);
      if (!g || norm(g.residual) > 1e-8) return null;
      const jacobian = g.jacobian(), closure = independentRows(jacobian);
      if (closure.indices.length !== 5) return null;
      const missing = jacobian.findIndex((_, i) => !closure.indices.includes(i));
      const phaseRow = rightB.map((b, i) => b * Math.cos(beta) - rightA[i] * Math.sin(beta));
      const normals = [...closure.basis, unit(perpendicular(phaseRow, closure.basis))];
      const tangent = tangentBasis(normals, axesAtOrigin || axes(8), 2);
      if (tangent.length !== 2) return null;
      // At fixed phase and transverse radius, five independent closure rows
      // determine the normal correction. Only one scalar closure equation
      // remains; its four simple roots are the four sides of the two sheets.
      const at = (rho, alpha) => {
        const guess = translated(angles, tangent, [rho * Math.cos(alpha), rho * Math.sin(alpha)]);
        const point = correct(evaluate, guess, normals, closure.indices, phaseRow);
        return point && { point, value: point.residual[missing] };
      };
      return { angles, tangent, at };
    }

    function crossings(local, rho) {
      const result = [];
      // A fixed offset keeps an axis-aligned root away from the periodic cut.
      const samples = 24, start = 0.031;
      let left = start, lo = local.at(rho, left);
      for (let i = 1; i <= samples; i++) {
        const right = start + tau * i / samples, hi = local.at(rho, right);
        if (!lo || !hi) return null;
        if ((lo.value < 0) !== (hi.value < 0)) result.push([left, right, lo.value < 0]);
        left = right; lo = hi;
      }
      return result.length === 4 ? result : null;
    }

    const centre = slice(0);
    if (!centre) return null;
    axesAtOrigin = centre.tangent;
    const brackets = crossings(centre, radius);
    if (!brackets) return null;
    const reference = brackets.map(([a, b]) => (a + b) / 2);
    function nearest(alpha, targets) {
      let nearest = 0;
      for (let i = 1; i < targets.length; i++)
        if (Math.abs(wrap(alpha - targets[i])) < Math.abs(wrap(alpha - targets[nearest]))) nearest = i;
      return nearest;
    }
    function target(x, y, sheet = 0) {
      if (![x, y].every(Number.isFinite) || Math.max(Math.abs(x), Math.abs(y)) > 1 || (sheet !== 0 && sheet !== 1)) return null;
      const local = slice(x);
      if (!local) return null;
      if (!y) return { curvatures: curve(local.angles) };
      const rho = Math.abs(y) * radius, searchRadius = Math.max(rho, 0.002);
      const roots = crossings(local, searchRadius);
      if (!roots) return null;
      const selected = sheet + (y < 0 ? 2 : 0);
      const labels = roots.map(([lo, hi]) => nearest((lo + hi) / 2, reference));
      if (new Set(labels).size !== 4) return null;
      let [lo, hi, sign] = roots[labels.indexOf(selected)];
      let next, alpha;
      for (let i = 0; i < 36; i++) {
        alpha = (lo + hi) / 2;
        next = local.at(searchRadius, alpha);
        if (!next) return null;
        if (Math.abs(next.value) < 2e-12) break;
        if ((next.value < 0) === sign) lo = alpha; else hi = alpha;
      }
      if (searchRadius !== rho) next = local.at(rho, alpha);
      if (!next || norm(next.point.residual) > 1e-8) return null;
      return { curvatures: next.point.curvatures };
    }

    function locate(m) {
      if (m.n !== 8 || m.sign !== 1 || Math.abs(m.torsionAngle - Math.PI / 2) > 1e-8) return null;
      const angles = K.curvatureAngles(m.curvatures), x = wrap(rightPhase(angles) - phase) / phaseRadius;
      if (Math.abs(x) > 1.000001) return null;
      const local = slice(x);
      if (!local) return null;
      const offset = difference(angles, local.angles);
      const [a, b] = local.tangent.map(t => dot(t, offset));
      const y = Math.hypot(a, b) / radius;
      if (y > 1.000001 || norm(offset) > 1.5 * radius) return null;
      if (y < 1e-6) return { xy: [x, 0], sheet: null };
      const branch = nearest(Math.atan2(b, a), reference);
      return { xy: [x, branch < 2 ? y : -y], sheet: branch % 2 };
    }
    // Detect a bad chart/basis at this phase before presenting either sheet.
    for (const x of [-1, 1]) {
      const local = slice(x), roots = local && crossings(local, radius);
      if (!roots || new Set(roots.map(([a, b]) => nearest((a + b) / 2, reference))).size !== 4) return null;
    }
    return { kind: 'saddle', dimension: 2, linearisedDimension: 3, reason: '', target,
      coordinates: m => locate(m)?.xy ?? null, sheetOf: m => locate(m)?.sheet ?? null };
  }

  global.KaleidocycleConfigurationChart = Object.freeze({ create, createSaddle });
})(typeof window === 'undefined' ? globalThis : window);
